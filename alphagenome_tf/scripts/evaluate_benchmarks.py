"""Compute benchmark metrics from compact canonical predictions."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from alphagenome_tf.benchmarking.evaluate import (
    add_fold_labels,
    compute_metric_deltas,
    compute_metrics,
    load_fold_intervals,
    match_negatives_by_coverage,
)

BENCHMARKS = ('adastra', 'adastra_cltf', 'raqtl', 'encode_mpra')
CELL_LINES = ('HepG2', 'K562')
AUPRC_BENCHMARKS = {'adastra', 'encode_mpra'}


def _adastra_pair_groups(frame: pd.DataFrame) -> np.ndarray:
  """Recover matched-pair IDs from canonical ADASTRA row ordering."""
  ordered = frame.sort_values('benchmark_row', kind='stable').copy()
  ordered['_pair_order'] = ordered.groupby(
      ['benchmark_split', 'is_positive'], sort=False
  ).cumcount()
  keys = pd.MultiIndex.from_arrays([
      ordered['benchmark_split'], ordered['_pair_order'],
  ])
  ordered['_pair_group'] = pd.factorize(keys)[0]
  counts = ordered.groupby('_pair_group')['is_positive'].agg(['size', 'sum'])
  if not ((counts['size'] == 2) & (counts['sum'] == 1)).all():
    raise ValueError('ADASTRA rows do not form complete matched pairs')
  return ordered['_pair_group'].reindex(frame.index).to_numpy()


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
      description='Evaluate compact benchmark prediction tables'
  )
  parser.add_argument(
      '--predictions_csv', type=Path,
      default=Path('results/benchmarks/tf-alphagenome/predictions.csv'),
  )
  parser.add_argument('--benchmark_labels', type=Path, default=None)
  parser.add_argument(
      '--output_dir', type=Path, default=Path('results/benchmarks')
  )
  parser.add_argument(
      '--targets_csv', type=Path, default=Path('data/targets.csv')
  )
  parser.add_argument('--fold', type=int, default=3)
  parser.add_argument('--n_boot', type=int, default=1000)
  parser.add_argument('--seed', type=int, default=0)
  parser.add_argument(
      '--benchmarks', nargs='+', choices=BENCHMARKS, default=BENCHMARKS
  )
  return parser


def _slices(labels: pd.DataFrame, benchmark: str, rng: np.random.Generator):
  for subset, mask in (
      ('all', np.ones(len(labels), dtype=bool)),
      ('heldout', (~labels['in_train']).to_numpy()),
  ):
    frame = labels[mask]
    if len(frame) == 0:
      continue
    selection = (
        frame['benchmark_selection'].iloc[0]
        if 'benchmark_selection' in frame else 'source'
    )
    if benchmark == 'adastra' and selection == 'coverage_matched_within_split':
      yield subset, 'coverage_matched', frame
      continue
    if benchmark == 'encode_mpra' and selection == 'active_element':
      yield subset, 'active_only', frame
      continue
    yield subset, 'source', frame
    if benchmark == 'adastra':
      yield subset, 'coverage_matched', match_negatives_by_coverage(
          frame, rng=rng
      )
    if benchmark == 'encode_mpra':
      yield subset, 'active_only', frame[
          frame['is_positive'] | frame['active_element']
      ]


def _coverage_rows(
    benchmark: str,
    benchmark_labels: pd.DataFrame,
    predictions: pd.DataFrame,
) -> list[dict[str, object]]:
  """Return score coverage against the selected benchmark labels."""
  rows = []
  for label_cell in CELL_LINES:
    for subset, mask in (
        ('all', np.ones(len(benchmark_labels), dtype=bool)),
        ('heldout', (~benchmark_labels['in_train']).to_numpy()),
    ):
      input_frame = benchmark_labels[
          mask & (benchmark_labels['cell_line'].to_numpy() == label_cell)
      ]
      scored_frame = predictions[predictions['cell_line'] == label_cell]
      if subset == 'heldout':
        scored_frame = scored_frame[~scored_frame['in_train']]
      n_input = len(input_frame)
      n_scored = len(scored_frame)
      rows.append({
          'benchmark': benchmark,
          'label_cell': label_cell,
          'subset': subset,
          'n_input': n_input,
          'n_input_pos': int(input_frame['is_positive'].sum()),
          'n_scored': n_scored,
          'n_scored_pos': int(scored_frame['is_positive'].sum()),
          'scored_fraction': 0.0 if n_input == 0 else n_scored / n_input,
      })
  return rows


def _matching_diagnostics(frame: pd.DataFrame) -> dict[str, object]:
  """Read saved matching distances or fall back to runtime match metadata."""
  diagnostics = frame.attrs.get('coverage_match')
  if diagnostics is not None:
    return diagnostics
  if 'coverage_match_distance' not in frame:
    return {
        'n_requested': int(frame['is_positive'].sum()),
        'n_matched': int((~frame['is_positive']).sum()),
        'median_distance': float('nan'),
        'p95_distance': float('nan'),
    }
  distances = frame.loc[
      ~frame['is_positive'], 'coverage_match_distance'
  ].to_numpy(dtype='float64')
  finite = distances[np.isfinite(distances)]
  return {
      'n_requested': int(frame['is_positive'].sum()),
      'n_matched': len(finite),
      'median_distance': (
          float(np.median(finite)) if len(finite) else float('nan')
      ),
      'p95_distance': (
          float(np.percentile(finite, 95)) if len(finite) else float('nan')
      ),
  }


def _with_context(
    metrics: pd.DataFrame,
    *,
    benchmark: str,
    label_cell: str,
    score_cell: str,
    subset: str,
    negatives: str,
) -> pd.DataFrame:
  metrics = metrics.copy()
  metrics.insert(0, 'benchmark', benchmark)
  metrics.insert(1, 'label_cell', label_cell)
  metrics.insert(2, 'score_cell', score_cell)
  metrics.insert(3, 'subset', subset)
  metrics.insert(4, 'negatives', negatives)
  return metrics


def _load_benchmark_labels(args: argparse.Namespace) -> pd.DataFrame:
  path = (
      args.benchmark_labels
      or args.predictions_csv.parent / 'benchmark_labels.parquet'
  )
  if path.is_file():
    return pd.read_parquet(path)
  return pd.read_csv(args.predictions_csv)


def main() -> None:
  logging.basicConfig(
      level=logging.INFO, format='%(levelname)s %(name)s: %(message)s'
  )
  args = build_parser().parse_args()
  if args.n_boot <= 0:
    print(f'Error: n_boot must be positive, got {args.n_boot}', file=sys.stderr)
    raise SystemExit(1)
  if not args.predictions_csv.is_file():
    print(
        f'Error: predictions CSV not found: {args.predictions_csv}',
        file=sys.stderr,
    )
    raise SystemExit(1)
  if args.narrowpeak_manifest is not None and not args.targets_csv.is_file():
    print(f'Error: targets CSV not found: {args.targets_csv}', file=sys.stderr)
    raise SystemExit(1)

  predictions = pd.read_csv(args.predictions_csv)
  required = {
      'benchmark', 'cell_line', 'is_positive', 'effect_size', 'coverage',
      'max_abs_lfc_all', 'abs_lfc_target', 'signed_lfc_target',
      'max_abs_lfc_overlap', 'max_abs_lfc_cell_HepG2', 'l2_cell_HepG2',
      'signed_lfc_top_HepG2', 'max_abs_lfc_overlap_cell_HepG2',
      'l2_overlap_cell_HepG2', 'signed_lfc_overlap_top_HepG2',
      'max_abs_lfc_cell_K562', 'l2_cell_K562', 'signed_lfc_top_K562',
      'max_abs_lfc_overlap_cell_K562', 'l2_overlap_cell_K562',
      'signed_lfc_overlap_top_K562',
  }
  missing = required - set(predictions)
  if missing:
    print(
        f'Error: predictions CSV missing columns: {", ".join(sorted(missing))}',
        file=sys.stderr,
    )
    raise SystemExit(1)
  merged_folds = load_fold_intervals(fold=args.fold)
  predictions = add_fold_labels(predictions, merged_folds)
  benchmark_labels = add_fold_labels(_load_benchmark_labels(args), merged_folds)

  rng = np.random.default_rng(args.seed)
  all_rows = []
  coverage_rows = []
  matching_rows = []
  for benchmark in args.benchmarks:
    labels = predictions[predictions['benchmark'] == benchmark].copy()
    benchmark_input = benchmark_labels[
        benchmark_labels['benchmark'] == benchmark
    ].copy()
    if len(benchmark_input) == 0:
      logging.warning('skipping %s: absent from benchmark labels', benchmark)
      continue
    coverage_rows.extend(_coverage_rows(benchmark, benchmark_input, labels))
    if len(labels) == 0:
      logging.warning('skipping %s: no predictions', benchmark)
      continue
    for label_cell in CELL_LINES:
      cell_frame = labels[labels['cell_line'] == label_cell]
      if len(cell_frame) == 0:
        continue
      if benchmark == 'adastra_cltf':
        for subset, negatives, frame in _slices(cell_frame, benchmark, rng):
          metrics = compute_metrics(
              frame,
              summaries=['abs_lfc_target'],
              signed_summary='signed_lfc_target',
              include_signed_spearman=True,
              include_auprc=False,
              n_boot=args.n_boot,
              rng=rng,
          )
          metrics = metrics[metrics['metric'].isin([
              'spearman_positives', 'spearman_signed_positives',
              'sign_concordance',
          ])]
          all_rows.append(_with_context(
              metrics, benchmark=benchmark, label_cell=label_cell,
              score_cell='target', subset=subset, negatives=negatives,
          ))
        continue
      for subset, negatives, frame in _slices(cell_frame, benchmark, rng):
        classification_groups = (
            _adastra_pair_groups(frame)
            if benchmark == 'adastra' and negatives == 'coverage_matched'
            else None
        )
        if negatives == 'coverage_matched':
          matching_rows.append({
              'benchmark': benchmark,
              'label_cell': label_cell,
              'subset': subset,
              **_matching_diagnostics(frame),
          })
        for score_scope, summary in (
            ('all', 'max_abs_lfc_all'),
            ('overlap', 'max_abs_lfc_overlap'),
        ):
          all_rows.append(_with_context(
              compute_metrics(
                  frame,
                  summaries=[summary],
                  signed_summary=None,
                  include_auprc=benchmark in AUPRC_BENCHMARKS,
                  n_boot=args.n_boot,
                  rng=rng,
                  classification_groups=classification_groups,
              ),
              benchmark=benchmark, label_cell=label_cell,
              score_cell=score_scope, subset=subset, negatives=negatives,
          ))
        mismatched_cell = next(
            cell for cell in CELL_LINES if cell != label_cell
        )
        for score_scope in ('cell', 'overlap_cell'):
          matched = f'max_abs_lfc_{score_scope}_{label_cell}'
          mismatch = f'max_abs_lfc_{score_scope}_{mismatched_cell}'
          all_rows.append(_with_context(
              compute_metric_deltas(
                  frame, first_summary=matched, second_summary=mismatch,
                  n_boot=args.n_boot, rng=rng,
                  classification_groups=classification_groups,
              ),
              benchmark=benchmark, label_cell=label_cell,
              score_cell=f'{score_scope}-matched-minus-mismatched',
              subset=subset, negatives=negatives,
          ))
          for score_cell in CELL_LINES:
            summaries = [
                f'max_abs_lfc_{score_scope}_{score_cell}',
                f'l2_{score_scope}_{score_cell}',
            ]
            signed_summary = (
                f'signed_lfc_top_{score_cell}'
                if score_scope == 'cell'
                else f'signed_lfc_overlap_top_{score_cell}'
            )
            context_cell = (
                score_cell if score_scope == 'cell' else f'overlap-{score_cell}'
            )
            all_rows.append(_with_context(
                compute_metrics(
                    frame, summaries=summaries, signed_summary=signed_summary,
                    include_auprc=benchmark in AUPRC_BENCHMARKS,
                    n_boot=args.n_boot, rng=rng,
                    classification_groups=classification_groups,
                ),
                benchmark=benchmark, label_cell=label_cell,
                score_cell=context_cell, subset=subset, negatives=negatives,
            ))
      permuted = cell_frame.copy()
      permuted['is_positive'] = rng.permutation(
          permuted['is_positive'].to_numpy()
      )
      control = compute_metrics(
          permuted,
          summaries=[f'max_abs_lfc_cell_{label_cell}'],
          signed_summary=f'signed_lfc_top_{label_cell}',
          include_auprc=False,
          n_boot=min(args.n_boot, 200),
          rng=rng,
      )
      control = control[control['metric'] == 'auroc'].copy()
      all_rows.append(_with_context(
          control, benchmark=benchmark, label_cell=label_cell,
          score_cell=label_cell, subset='permuted', negatives='source',
      ))

  if not all_rows:
    print('Error: no benchmarks evaluated', file=sys.stderr)
    raise SystemExit(1)
  args.output_dir.mkdir(parents=True, exist_ok=True)
  pd.concat(all_rows, ignore_index=True).to_csv(
      args.output_dir / 'metrics.csv', index=False
  )
  pd.DataFrame(coverage_rows).to_csv(
      args.output_dir / 'coverage.csv', index=False
  )
  predictions.to_csv(args.predictions_csv, index=False)
  if matching_rows:
    pd.DataFrame(matching_rows).to_csv(
        args.output_dir / 'matching.csv', index=False
    )
  logging.info('wrote benchmark metrics and diagnostics to %s', args.output_dir)


if __name__ == '__main__':
  main()
