"""Join benchmark labels to scored variants and compute metrics."""

from __future__ import annotations

import bisect
import logging
from collections.abc import Iterable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

LOGGER = logging.getLogger(__name__)

Merged = dict[str, list[tuple[int, int]]]


def merge_intervals(
    intervals: Iterable[tuple[str, int, int]],
) -> Merged:
  """Merge overlapping half-open intervals, grouped by chromosome.

  prepare_intervals_from_fold emits ~42k heavily overlapping 1Mb windows, so
  only the union footprint is meaningful. Starts are clamped at 0 because
  windows can extend past the start of a chromosome.
  """
  by_chrom: dict[str, list[tuple[int, int]]] = {}
  for chrom, start, end in intervals:
    by_chrom.setdefault(chrom, []).append((max(0, start), end))

  merged: Merged = {}
  for chrom, spans in by_chrom.items():
    spans.sort()
    out: list[tuple[int, int]] = []
    for start, end in spans:
      if out and start <= out[-1][1]:
        out[-1] = (out[-1][0], max(out[-1][1], end))
      else:
        out.append((start, end))
    merged[chrom] = out
  return merged


def load_fold_intervals(
    fold: int = 3,
    organism: str = 'human',
) -> dict[str, Merged]:
  """Load and merge the train/test/valid windows for a Borzoi fold.

  Fold 3 is what our checkpoint used: Borzoi folds 3 and 4 were held out, so
  fold 3 appears as 'test' and fold 4 as 'valid'.
  """
  from alphagenome_ft.finetune.data import prepare_intervals_from_fold

  splits = dict(prepare_intervals_from_fold(fold=fold, organism=organism))
  return {
      name: merge_intervals(
          (iv.chromosome, iv.start, iv.end) for iv in intervals
      )
      for name, intervals in splits.items()
  }


def _in_merged(merged: Merged, chrom: str, pos_1based: int) -> bool:
  """Test 1-based position membership in 0-based half-open spans."""
  spans = merged.get(chrom)
  if not spans:
    return False
  offset = pos_1based - 1
  idx = bisect.bisect_right([start for start, _ in spans], offset) - 1
  return idx >= 0 and offset < spans[idx][1]


def add_fold_labels(
    df: pd.DataFrame,
    merged: dict[str, Merged],
) -> pd.DataFrame:
  """Append in_train / in_test / in_valid membership columns.

  Held out is `~in_train` (folds 3 and 4 together), not `in_test` alone.
  """
  out = df.copy()
  for name in ('train', 'test', 'valid'):
    spans = merged.get(name, {})
    out[f'in_{name}'] = [
        _in_merged(spans, chrom, pos)
        for chrom, pos in zip(out['chrom'], out['pos'])
    ]
  return out


def match_negatives_by_coverage(
    df: pd.DataFrame,
    *,
    rng: np.random.Generator,
    max_genomic_distance: int | None = None,
    max_coverage_ratio: float | None = None,
) -> pd.DataFrame:
  """Pick one negative per positive, nearest in coverage, without replacement.

  Coverage drives both ASB detectability and peak strength, so an unmatched
  positives-vs-all-negatives comparison is optimistic. Positives are visited
  in a random order so the matching is not biased by input order.

  When ``max_genomic_distance`` is set, negatives must be on the same
  chromosome and within that many base pairs of their positive. A
  ``max_coverage_ratio`` further requires their coverage values to differ by
  no more than that multiplicative factor. Constrained matching returns only
  complete positive-negative pairs.

  Rows with non-finite coverage are dropped from both classes first:
  `np.argmin` over an array containing NaN returns the NaN's own index, so
  a single NaN-coverage negative would otherwise be matched to the first
  positive regardless of true distance.
  """
  if max_genomic_distance is not None and max_genomic_distance < 0:
    raise ValueError('max_genomic_distance must be non-negative')
  if max_coverage_ratio is not None and max_coverage_ratio < 1:
    raise ValueError('max_coverage_ratio must be at least one')
  if max_coverage_ratio is not None and max_genomic_distance is None:
    raise ValueError(
        'max_coverage_ratio requires max_genomic_distance'
    )
  if max_genomic_distance is not None:
    missing = {'chrom', 'pos'} - set(df)
    if missing:
      raise ValueError(
          'local coverage matching requires columns: '
          f'{", ".join(sorted(missing))}'
      )
  finite_coverage = np.isfinite(df['coverage'].to_numpy(dtype='float64'))
  n_dropped = int((~finite_coverage).sum())
  if n_dropped > 0:
    dropped_is_pos = (
        df.loc[~finite_coverage, 'is_positive'].to_numpy(dtype=bool)
    )
    LOGGER.info(
        'match_negatives_by_coverage: dropping %d rows with non-finite '
        'coverage (%d positives, %d negatives)',
        n_dropped,
        int(dropped_is_pos.sum()),
        int((~dropped_is_pos).sum()),
    )
  df = df.loc[finite_coverage]

  positives = df[df['is_positive']]
  negatives = df[~df['is_positive']]
  if len(negatives) == 0 or len(positives) == 0:
    out = df.copy()
    out.attrs['coverage_match'] = {
        'n_requested': len(positives),
        'n_matched': 0,
        'median_distance': float('nan'),
        'p95_distance': float('nan'),
    }
    return out

  if max_genomic_distance is not None:
    positives = positives.reset_index(drop=True)
    negatives = negatives.reset_index(drop=True)
    by_chrom = {}
    for chrom, frame in negatives.groupby('chrom', sort=False):
      frame = frame.sort_values('pos', kind='stable')
      by_chrom[chrom] = (
          frame['pos'].to_numpy(dtype='int64'),
          frame['coverage'].to_numpy(dtype='float64'),
          frame.index.to_numpy(dtype='int64'),
      )

    used = np.zeros(len(negatives), dtype=bool)
    positive_indices: list[int] = []
    negative_indices: list[int] = []
    coverage_diffs: list[float] = []
    genomic_diffs: list[int] = []
    for index in rng.permutation(len(positives)):
      positive = positives.iloc[index]
      candidate = by_chrom.get(positive['chrom'])
      if candidate is None:
        continue
      positions, coverage, indices = candidate
      start = int(np.searchsorted(
          positions,
          positive['pos'] - max_genomic_distance,
          side='left',
      ))
      end = int(np.searchsorted(
          positions,
          positive['pos'] + max_genomic_distance,
          side='right',
      ))
      candidates = np.arange(start, end, dtype='int64')
      candidates = candidates[~used[indices[candidates]]]
      if max_coverage_ratio is not None:
        target = float(positive['coverage'])
        candidates = candidates[
            (coverage[candidates] >= target / max_coverage_ratio)
            & (coverage[candidates] <= target * max_coverage_ratio)
        ]
      if len(candidates) == 0:
        continue
      target = float(positive['coverage'])
      best = int(candidates[np.argmin(np.abs(coverage[candidates] - target))])
      used[indices[best]] = True
      positive_indices.append(int(index))
      negative_indices.append(int(indices[best]))
      coverage_diffs.append(abs(coverage[best] - target))
      genomic_diffs.append(abs(int(positions[best]) - int(positive['pos'])))

    positive_indices_array = np.asarray(positive_indices, dtype='int64')
    negative_indices_array = np.asarray(negative_indices, dtype='int64')
    order = np.argsort(positive_indices_array)
    matched_positives = positives.iloc[positive_indices_array[order]].copy()
    matched_positives['coverage_match_distance'] = np.nan
    matched = negatives.iloc[negative_indices_array[order]].copy()
    matched['coverage_match_distance'] = np.asarray(coverage_diffs)[order]
    out = pd.concat([matched_positives, matched], ignore_index=True)
    out.attrs['coverage_match'] = {
        'n_requested': len(positives),
        'n_matched': len(matched),
        'median_distance': (
            float(np.median(coverage_diffs)) if coverage_diffs else float('nan')
        ),
        'p95_distance': (
            float(np.percentile(coverage_diffs, 95))
            if coverage_diffs else float('nan')
        ),
        'median_genomic_distance': (
            float(np.median(genomic_diffs)) if genomic_diffs else float('nan')
        ),
        'p95_genomic_distance': (
            float(np.percentile(genomic_diffs, 95))
            if genomic_diffs else float('nan')
        ),
    }
    return out

  available = negatives.sort_values('coverage', kind='stable')
  avail_cov = available['coverage'].to_numpy(dtype='float64')
  n_available = len(available)

  def find(parent: np.ndarray, index: int) -> int:
    while parent[index] != index:
      parent[index] = parent[parent[index]]
      index = int(parent[index])
    return index

  # The two disjoint-set structures expose the closest remaining negative on
  # either side of an insertion point in near-constant amortized time. The
  # former exhaustive scan was quadratic for full ADASTRA candidate tables.
  previous = np.arange(n_available + 1, dtype='int64')
  following = np.arange(n_available + 1, dtype='int64')

  order = rng.permutation(len(positives))
  chosen: list[int] = []
  diffs: list[float] = []
  for idx in order:
    target = float(positives['coverage'].iloc[idx])
    insertion = int(np.searchsorted(avail_cov, target, side='left'))
    left_encoded = find(previous, insertion)
    right = find(following, insertion)
    left = left_encoded - 1
    if left < 0 and right == n_available:
      break
    if left < 0:
      best = right
    elif right == n_available:
      best = left
    elif abs(avail_cov[left] - target) <= abs(avail_cov[right] - target):
      best = left
    else:
      best = right
    previous[best + 1] = find(previous, best)
    following[best] = find(following, best + 1)
    chosen.append(best)
    diffs.append(abs(avail_cov[best] - target))

  # Greedy nearest-neighbour matching has no distance cap and can run out
  # of negatives, so make the resulting match quality observable rather
  # than reporting success unconditionally.
  if diffs:
    diffs_arr = np.asarray(diffs, dtype='float64')
    LOGGER.info(
        'match_negatives_by_coverage: matched %d of %d requested pairs '
        '(median |Δcoverage|=%.3g, p95=%.3g)',
        len(chosen),
        len(positives),
        float(np.median(diffs_arr)),
        float(np.percentile(diffs_arr, 95)),
    )
  else:
    LOGGER.info(
        'match_negatives_by_coverage: matched 0 of %d requested pairs',
        len(positives),
    )

  matched_positions = sorted(chosen)
  matched = available.iloc[matched_positions].copy()
  distances_by_position = dict(zip(chosen, diffs))
  matched['coverage_match_distance'] = [
      distances_by_position[position] for position in matched_positions
  ]
  positives = positives.copy()
  positives['coverage_match_distance'] = np.nan
  out = pd.concat([positives, matched], ignore_index=True)
  out.attrs['coverage_match'] = {
      'n_requested': len(positives),
      'n_matched': len(chosen),
      'median_distance': float(np.median(diffs)) if diffs else float('nan'),
      'p95_distance': (
          float(np.percentile(diffs, 95)) if diffs else float('nan')
      ),
  }
  return out


def bootstrap_auroc(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    n_boot: int = 1000,
    rng: np.random.Generator,
    groups: np.ndarray | None = None,
) -> tuple[float, float, float]:
  """AUROC with a stratified percentile bootstrap confidence interval."""
  scores = np.asarray(scores, dtype='float64')
  labels = np.asarray(labels, dtype=bool)
  point = float(roc_auc_score(labels, scores))

  positive = np.flatnonzero(labels)
  negative = np.flatnonzero(~labels)
  grouped = _classification_bootstrap_groups(labels, groups)
  draws = np.empty(n_boot, dtype='float64')
  for _ in range(n_boot):
    if grouped is None:
      indices = np.concatenate([
          rng.choice(positive, size=len(positive), replace=True),
          rng.choice(negative, size=len(negative), replace=True),
      ])
    else:
      sampled = rng.integers(0, len(grouped), size=len(grouped))
      indices = grouped[sampled].reshape(-1)
    draws[_] = roc_auc_score(labels[indices], scores[indices])
  lo, hi = np.percentile(draws, [2.5, 97.5])
  return point, float(lo), float(hi)


def bootstrap_auprc(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    n_boot: int = 1000,
    rng: np.random.Generator,
    groups: np.ndarray | None = None,
) -> tuple[float, float, float]:
  """AUPRC with a stratified percentile bootstrap confidence interval."""
  scores = np.asarray(scores, dtype='float64')
  labels = np.asarray(labels, dtype=bool)
  point = float(average_precision_score(labels, scores))
  positive = np.flatnonzero(labels)
  negative = np.flatnonzero(~labels)
  grouped = _classification_bootstrap_groups(labels, groups)
  draws = np.empty(n_boot, dtype='float64')
  for index in range(n_boot):
    if grouped is None:
      indices = np.concatenate([
          rng.choice(positive, size=len(positive), replace=True),
          rng.choice(negative, size=len(negative), replace=True),
      ])
    else:
      sampled = rng.integers(0, len(grouped), size=len(grouped))
      indices = grouped[sampled].reshape(-1)
    draws[index] = average_precision_score(labels[indices], scores[indices])
  lo, hi = np.percentile(draws, [2.5, 97.5])
  return point, float(lo), float(hi)


def _classification_bootstrap_groups(
    labels: np.ndarray,
    groups: np.ndarray | None,
) -> np.ndarray | None:
  """Return complete positive-negative groups for clustered resampling."""
  if groups is None:
    return None
  values = np.asarray(groups)
  if values.ndim != 1 or len(values) != len(labels):
    raise ValueError('classification bootstrap groups must align with labels')
  codes, _ = pd.factorize(values, sort=False)
  if (codes < 0).any():
    raise ValueError('classification bootstrap groups cannot be missing')
  order = np.argsort(codes, kind='stable')
  boundaries = np.flatnonzero(np.diff(codes[order])) + 1
  grouped = np.asarray(np.split(order, boundaries))
  if grouped.ndim != 2 or grouped.shape[1] != 2:
    raise ValueError(
        'each classification bootstrap group must contain one positive and '
        'one negative'
    )
  if not np.all(labels[grouped].sum(axis=1) == 1):
    raise ValueError(
        'each classification bootstrap group must contain one positive and '
        'one negative'
    )
  return grouped


def bootstrap_spearman(
    scores: np.ndarray,
    effects: np.ndarray,
    *,
    n_boot: int = 1000,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
  """Spearman correlation with a percentile bootstrap confidence interval."""
  scores = np.asarray(scores, dtype='float64')
  effects = np.asarray(effects, dtype='float64')
  point = _spearman(scores, effects)
  draws = np.empty(n_boot, dtype='float64')
  for index in range(n_boot):
    sampled = rng.integers(0, len(scores), size=len(scores))
    draws[index] = _spearman(scores[sampled], effects[sampled])
  finite_draws = draws[np.isfinite(draws)]
  if len(finite_draws) == 0:
    return point, float('nan'), float('nan')
  lo, hi = np.percentile(finite_draws, [2.5, 97.5])
  return point, float(lo), float(hi)


def _spearman(scores: np.ndarray, effects: np.ndarray) -> float:
  """Return Spearman rho without scipy warnings for constant inputs."""
  if np.ptp(scores) == 0 or np.ptp(effects) == 0:
    return float('nan')
  return float(stats.spearmanr(scores, effects).statistic)


def _bootstrap_delta(
    first: np.ndarray,
    second: np.ndarray,
    labels: np.ndarray,
    metric,
    *,
    n_boot: int,
    rng: np.random.Generator,
    groups: np.ndarray | None = None,
) -> tuple[float, float, float]:
  """Return a paired, stratified percentile interval for a metric difference."""
  point = float(metric(first, labels) - metric(second, labels))
  positive = np.flatnonzero(labels)
  negative = np.flatnonzero(~labels)
  grouped = _classification_bootstrap_groups(labels, groups)
  draws = np.empty(n_boot, dtype='float64')
  for index in range(n_boot):
    if grouped is None:
      sampled = np.concatenate([
          rng.choice(positive, size=len(positive), replace=True),
          rng.choice(negative, size=len(negative), replace=True),
      ])
    else:
      sampled_groups = rng.integers(0, len(grouped), size=len(grouped))
      sampled = grouped[sampled_groups].reshape(-1)
    draws[index] = metric(first[sampled], labels[sampled]) - metric(
        second[sampled], labels[sampled]
    )
  lo, hi = np.percentile(draws, [2.5, 97.5])
  return point, float(lo), float(hi)


def _auroc(scores: np.ndarray, labels: np.ndarray) -> float:
  return float(roc_auc_score(labels, scores))


def compute_metric_deltas(
    df: pd.DataFrame,
    *,
    first_summary: str,
    second_summary: str,
    n_boot: int = 1000,
    rng: np.random.Generator,
    classification_groups: np.ndarray | None = None,
) -> pd.DataFrame:
  """Compute paired AUROC and Spearman differences for two score summaries."""
  if n_boot <= 0:
    raise ValueError(f'n_boot must be positive, got {n_boot}')
  if (
      classification_groups is not None
      and len(classification_groups) != len(df)
  ):
    raise ValueError('classification_groups must align with metric rows')

  labels = df['is_positive'].to_numpy(dtype=bool)
  first = df[first_summary].to_numpy(dtype='float64')
  second = df[second_summary].to_numpy(dtype='float64')
  finite_scores = np.isfinite(first) & np.isfinite(second)
  class_groups = (
      None
      if classification_groups is None
      else np.asarray(classification_groups)[finite_scores]
  )
  rows: list[dict[str, object]] = []

  class_labels = labels[finite_scores]
  if class_labels.any() and (~class_labels).any():
    value, ci_lo, ci_hi = _bootstrap_delta(
        first[finite_scores],
        second[finite_scores],
        class_labels,
        _auroc,
        n_boot=n_boot,
        rng=rng,
        groups=class_groups,
    )
    rows.append({
        'metric': 'auroc_delta',
        'summary': f'{first_summary}-minus-{second_summary}',
        'value': value,
        'ci_lo': ci_lo,
        'ci_hi': ci_hi,
        'n_pos': int(class_labels.sum()),
        'n_neg': int((~class_labels).sum()),
        'n_used': len(class_labels),
    })

  effects = df['effect_size'].abs().to_numpy(dtype='float64')
  finite_continuous = finite_scores & np.isfinite(effects)
  if finite_continuous.sum() > 2:
    first_scores = first[finite_continuous]
    second_scores = second[finite_continuous]
    used_effects = effects[finite_continuous]
    point = _spearman(first_scores, used_effects) - _spearman(
        second_scores, used_effects
    )
    draws = np.empty(n_boot, dtype='float64')
    for index in range(n_boot):
      sampled = rng.integers(0, len(used_effects), size=len(used_effects))
      draws[index] = _spearman(
          first_scores[sampled], used_effects[sampled]
      ) - _spearman(second_scores[sampled], used_effects[sampled])
    finite_draws = draws[np.isfinite(draws)]
    ci_lo, ci_hi = (float('nan'), float('nan'))
    if len(finite_draws) > 0:
      ci_lo, ci_hi = np.percentile(finite_draws, [2.5, 97.5])
    rows.append({
        'metric': 'spearman_all_delta',
        'summary': f'{first_summary}-minus-{second_summary}',
        'value': point,
        'ci_lo': float(ci_lo),
        'ci_hi': float(ci_hi),
        'n_pos': int(labels[finite_continuous].sum()),
        'n_neg': int((~labels[finite_continuous]).sum()),
        'n_used': int(finite_continuous.sum()),
    })

  return pd.DataFrame(rows, columns=_METRIC_COLUMNS)


_METRIC_COLUMNS = (
    'metric', 'summary', 'value', 'ci_lo', 'ci_hi', 'n_pos', 'n_neg',
    'n_used',
)


def _binomial_ci(successes: int, total: int) -> tuple[float, float]:
  """Wilson score interval, which behaves near 0 and 1 unlike Wald."""
  if total == 0:
    return float('nan'), float('nan')
  z = 1.959963984540054
  phat = successes / total
  denom = 1 + z**2 / total
  centre = (phat + z**2 / (2 * total)) / denom
  half = (
      z * np.sqrt(phat * (1 - phat) / total + z**2 / (4 * total**2)) / denom
  )
  return float(centre - half), float(centre + half)


def compute_metrics(
    df: pd.DataFrame,
    *,
    summaries: list[str],
    signed_summary: str | None,
    include_signed_spearman: bool = False,
    include_auprc: bool,
    n_boot: int = 1000,
    rng: np.random.Generator,
    classification_groups: np.ndarray | None = None,
) -> pd.DataFrame:
  """Compute all metrics for one (benchmark, cell-line, subset) slice.

  Returns long format so the caller can concatenate slices freely. When
  ``include_signed_spearman`` is enabled, also reports signed Spearman
  correlation over positive calls. Always
  has the seven `_METRIC_COLUMNS`, in order, even when no rows qualify
  (e.g. `summaries` is empty), so callers can filter `out['metric']`
  unconditionally.

  spearman_all and spearman_positives both exclude rows with a non-finite
  effect_size: ADASTRA leaves effect_size unassigned (NaN) when all raw
  p-values equal 1, and scipy.stats.spearmanr propagates a single NaN into
  the whole correlation by default. Some of those rows can be positives, so
  spearman_positives needs its own finite-effect mask rather than assuming
  spearman_all's exclusion covers it. sign_concordance has the same
  NaN-propagation risk from a different source (a NaN predicted or measured
  value for a positive) and is guarded separately below.
  """
  if n_boot <= 0:
    raise ValueError(f'n_boot must be positive, got {n_boot}')
  if include_signed_spearman and signed_summary is None:
    raise ValueError('signed_summary is required for signed Spearman')
  if (
      classification_groups is not None
      and len(classification_groups) != len(df)
  ):
    raise ValueError('classification_groups must align with metric rows')

  labels = df['is_positive'].to_numpy(dtype=bool)
  n_pos, n_neg = int(labels.sum()), int((~labels).sum())
  rows: list[dict[str, object]] = []

  def add(
      metric,
      summary,
      value,
      ci_lo=float('nan'),
      ci_hi=float('nan'),
    *,
    row_n_pos=None,
    row_n_neg=None,
    n_used=None,
  ):
    rows.append({
        'metric': metric,
        'summary': summary,
        'value': float(value),
        'ci_lo': float(ci_lo),
        'ci_hi': float(ci_hi),
        'n_pos': n_pos if row_n_pos is None else row_n_pos,
        'n_neg': n_neg if row_n_neg is None else row_n_neg,
        'n_used': len(df) if n_used is None else n_used,
    })

  abs_effect = df['effect_size'].abs().to_numpy(dtype='float64')
  finite_effect = np.isfinite(abs_effect)
  n_excluded = int((~finite_effect).sum())
  # Only claimed against spearman_all when it will actually be emitted, so
  # the log line never references a metric that was never computed.
  emits_spearman_all = bool(summaries) and finite_effect.sum() > 2
  if emits_spearman_all and n_excluded > 0:
    LOGGER.info(
        'compute_metrics: excluding %d of %d rows with non-finite '
        'effect_size from spearman_all',
        n_excluded, len(abs_effect),
    )

  for summary in summaries:
    score = df[summary].to_numpy(dtype='float64')
    finite_score = np.isfinite(score)
    finite_classification = finite_score
    finite_continuous = finite_score & finite_effect
    finite_positive_continuous = finite_continuous & labels
    class_labels = labels[finite_classification]
    class_scores = score[finite_classification]
    class_groups = (
        None
        if classification_groups is None
        else np.asarray(classification_groups)[finite_classification]
    )
    class_n_pos = int(class_labels.sum())
    class_n_neg = int((~class_labels).sum())
    n_nonfinite_score = int((~finite_score).sum())
    if n_nonfinite_score > 0:
      LOGGER.info(
          'compute_metrics: excluding %d of %d rows with non-finite %s',
          n_nonfinite_score,
          len(score),
          summary,
      )

    if class_n_pos > 0 and class_n_neg > 0:
      auroc, lo, hi = bootstrap_auroc(
          class_scores, class_labels, n_boot=n_boot, rng=rng,
          groups=class_groups,
      )
      add(
          'auroc', summary, auroc, lo, hi,
          row_n_pos=class_n_pos,
          row_n_neg=class_n_neg,
          n_used=len(class_scores),
      )
      if include_auprc:
        auprc, lo, hi = bootstrap_auprc(
            class_scores, class_labels, n_boot=n_boot, rng=rng,
            groups=class_groups,
        )
        add(
            'auprc', summary, auprc, lo, hi,
            row_n_pos=class_n_pos,
            row_n_neg=class_n_neg,
            n_used=len(class_scores),
        )

    # Primary metric: threshold-free, over every tested variant.
    if finite_continuous.sum() > 2:
      spearman, lo, hi = bootstrap_spearman(
          score[finite_continuous],
          abs_effect[finite_continuous],
          n_boot=n_boot,
          rng=rng,
      )
      add(
          'spearman_all',
          summary,
          spearman,
          lo,
          hi,
          n_used=int(finite_continuous.sum()),
      )
    if finite_positive_continuous.sum() > 2:
      spearman, lo, hi = bootstrap_spearman(
          score[finite_positive_continuous],
          abs_effect[finite_positive_continuous],
          n_boot=n_boot,
          rng=rng,
      )
      add(
          'spearman_positives',
          summary,
          spearman,
          lo,
          hi,
          n_used=int(finite_positive_continuous.sum()),
      )

  if signed_summary is not None and n_pos > 0:
    signed = df[signed_summary].to_numpy(dtype='float64')[labels]
    measured = df['effect_size'].to_numpy(dtype='float64')[labels]
    finite_signed = np.isfinite(signed) & np.isfinite(measured)
    if include_signed_spearman and finite_signed.sum() > 2:
      spearman, lo, hi = bootstrap_spearman(
          signed[finite_signed],
          measured[finite_signed],
          n_boot=n_boot,
          rng=rng,
      )
      add(
          'spearman_signed_positives',
          signed_summary,
          spearman,
          lo,
          hi,
          n_used=int(finite_signed.sum()),
      )
    # Finite as well as non-zero: `np.sign(nan) == np.sign(x)` is False, so
    # a NaN signed prediction or NaN measured effect on a positive would
    # otherwise silently count as a disagreement rather than being
    # excluded, deflating the reported rate.
    usable = (
        finite_signed & (signed != 0) & (measured != 0)
    )
    if usable.any():
      agree = int(
          (np.sign(signed[usable]) == np.sign(measured[usable])).sum()
      )
      total = int(usable.sum())
      lo, hi = _binomial_ci(agree, total)
      # n_pos on this row is the usable count, not every positive in the
      # slice: the value is agree / total, so the denominator that
      # survives in the row must match it exactly.
      add(
          'sign_concordance',
          signed_summary,
          agree / total,
          lo,
          hi,
          row_n_pos=total,
          n_used=total,
        )

  return pd.DataFrame(rows, columns=_METRIC_COLUMNS)
