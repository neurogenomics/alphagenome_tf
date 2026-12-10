"""Plot maximum-across-tracks background sensitivity by ancestry, matching D.

Run from the repository root with:
  python -m figures.fig5.plot_score_exceedance

Replot cached curves without reading HDF5 matrices:
  python -m figures.fig5.plot_score_exceedance --input results/fig5/max_track_score_exceedance.csv

Each autosomal variant-haplotype pair contributes its maximum absolute score
change across all tracks. No backgrounds are median-aggregated and zero changes
are retained. D's pooled tail cutoffs are included exactly in the threshold grid;
both strict exceedance and inclusive tail counts are cached.
The figure shows approximate score-change quantiles over the full percentile
range, with a symmetric-log score axis that is linear below 0.0005 LFC.
Quantiles are limited to the cached threshold range and resolution.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figures.fig5.local_context_utils import (
    AUTOSOMES,
    DEFAULT_METADATA,
    DEFAULT_REFERENCE,
    DEFAULT_SCORES_DIR,
    SCORE_DATASET,
    SUPERPOPULATIONS,
    discover_haplotypes,
    sample_superpopulations,
)
from figures.fig5.calculate_background_effect_distance_confidence import (
    DEFAULT_HISTOGRAMS,
    DEFAULT_TAIL_FRACTIONS,
    load_tail_thresholds,
)
from alphagenome_tf.visualisation.style import apply_plot_style, palette

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUMMARY = ROOT / "results" / "fig5" / "max_track_score_exceedance.csv"
DEFAULT_OUTPUT = ROOT / "analysis" / "fig5" / "score_exceedance"
AGGREGATION = "max_absolute_change_across_tracks"
POPULATION_COLORS = dict(zip(
    SUPERPOPULATIONS,
    (palette[key] for key in (
        "orange", "bluish_green", "blue", "vermillion", "purple"
    )),
))


def exceedance_counts(
    values: np.ndarray, thresholds: np.ndarray, inclusive: bool = False
) -> np.ndarray:
  """Count > threshold for curves, or >= threshold for D's tail membership."""
  if not np.all(np.isfinite(values)):
    raise ValueError("Scores must be finite; refusing to drop observations")
  bins = np.searchsorted(
      thresholds, values.ravel(), side="right" if inclusive else "left"
  )
  counts = np.bincount(bins, minlength=len(thresholds) + 1)
  return np.cumsum(counts[::-1], dtype=np.int64)[::-1][1:]


def score_thresholds(
    min_score: float, max_score: float, n_thresholds: int
) -> np.ndarray:
  """Resolve small changes while retaining zero and the larger-effect tail."""
  if (
      not np.isfinite(min_score) or not np.isfinite(max_score)
      or not 0 < min_score < max_score or n_thresholds < 3
  ):
    raise ValueError(
        "Require finite 0 < --min-score < --max-score and --n-thresholds >= 3"
    )
  return np.r_[0.0, np.geomspace(min_score, max_score, n_thresholds - 1)]


def calculate_curves(
    scores_dir: Path,
    reference_path: Path,
    metadata_path: Path,
    thresholds: np.ndarray,
    chunk_rows: int = 512,
    max_variants: int | None = None,
    tail_thresholds: dict[float, float] | None = None,
) -> pd.DataFrame:
  """Stream aligned HDF5 matrices into ancestry-level exceedance counts."""
  thresholds = np.asarray(thresholds, dtype=np.float64)
  if (
      thresholds.ndim != 1 or len(thresholds) < 2
      or not np.all(np.isfinite(thresholds))
      or thresholds[0] < 0 or np.any(np.diff(thresholds) <= 0)
  ):
    raise ValueError("Thresholds must be finite, nonnegative and increasing")
  if chunk_rows <= 0 or (max_variants is not None and max_variants <= 0):
    raise ValueError("Chunk rows and max variants must be positive")
  tail_thresholds = tail_thresholds or {}
  if any(
      not 0 < fraction < 1 or not np.isfinite(threshold) or threshold < 0
      for fraction, threshold in tail_thresholds.items()
  ):
    raise ValueError("Invalid distance-analysis tail thresholds")
  thresholds = np.unique(np.r_[thresholds, list(tail_thresholds.values())])

  haplotypes = discover_haplotypes(scores_dir)
  populations = sample_superpopulations(
      metadata_path, {sample for sample, _, _ in haplotypes}
  )
  grouped = {
      group: [(sample, path) for sample, _, path in haplotypes
              if populations[sample] == group]
      for group in SUPERPOPULATIONS
  }
  grouped = {group: paths for group, paths in grouped.items() if paths}
  counts = {group: np.zeros(len(thresholds), dtype=np.int64) for group in grouped}
  inclusive_counts = {group: np.zeros_like(counts[group]) for group in grouped}

  with ExitStack() as stack:
    reference = stack.enter_context(h5py.File(reference_path, "r"))
    panel_rows, n_tracks = reference[SCORE_DATASET].shape
    panel_rows = min(panel_rows, max_variants or panel_rows)
    autosomal = np.isin(reference["chr"][:panel_rows].astype(str), AUTOSOMES)
    n_variants = int(np.count_nonzero(autosomal))
    if n_variants == 0 or n_tracks == 0:
      raise ValueError("Score matrix must contain variants and tracks")
    backgrounds = {}
    for group, paths in grouped.items():
      backgrounds[group] = []
      for _, path in paths:
        handle = stack.enter_context(h5py.File(path, "r"))
        if handle[SCORE_DATASET].shape != reference[SCORE_DATASET].shape:
          raise ValueError(f"Score matrix shape differs from hg38: {path}")
        if not np.array_equal(handle["target_ids"][:], reference["target_ids"][:]):
          raise ValueError(f"Track ordering differs from hg38: {path}")
        backgrounds[group].append(handle)

    for start in range(0, panel_rows, chunk_rows):
      stop = min(start + chunk_rows, panel_rows)
      selected = autosomal[start:stop]
      if not np.any(selected):
        continue
      reference_chunk = reference[SCORE_DATASET][start:stop].astype(np.float32)
      if not np.all(np.isfinite(reference_chunk[selected])):
        raise ValueError(f"Nonfinite hg38 scores in rows {start}:{stop}")
      # Alleles/IDs, when present, distinguish variants at the same position.
      identity_keys = [key for key in ("chr", "pos", "ref", "alt", "variant_id")
                       if key in reference]
      identities = {key: reference[key][start:stop] for key in identity_keys}
      for group, handles in backgrounds.items():
        for handle in handles:
          for key, expected in identities.items():
            if key not in handle or not np.array_equal(handle[key][start:stop], expected):
              raise ValueError(f"Variant ordering ({key}) differs: {handle.filename}")
          scores = handle[SCORE_DATASET][start:stop].astype(np.float32)
          differences = np.max(
              np.abs(scores[selected] - reference_chunk[selected]), axis=1
          )
          counts[group] += exceedance_counts(differences, thresholds)
          inclusive_counts[group] += exceedance_counts(
              differences, thresholds, inclusive=True
          )
      if start == 0 or stop == panel_rows or stop // 10_000 != start // 10_000:
        print(f"Processed {stop:,}/{panel_rows:,} panel rows", flush=True)

    score_definition = str(reference.attrs.get("score_definition", ""))

  frames = []
  for group, above in counts.items():
    paths = grouped[group]
    total = n_variants * len(paths)
    frame = pd.DataFrame({
        "ancestry": group,
        "quantity": "change",
        "threshold": thresholds,
        "n_exceeding": above,
        "n_at_or_above": inclusive_counts[group],
        "n_variant_haplotypes": total,
        "fraction_exceeding": above / total,
        "fraction_at_or_above": inclusive_counts[group] / total,
        "n_variants": n_variants,
        "n_tracks": n_tracks,
        "n_haplotypes": len(paths),
        "n_samples": len({sample for sample, _ in paths}),
        "aggregation": AGGREGATION,
        "observation_unit": "variant_haplotype",
        "chromosome_scope": "autosomes",
        "score_dataset": SCORE_DATASET,
        "score_definition": score_definition,
    })
    for fraction, threshold in tail_thresholds.items():
      frame[f"d_top_{100 * fraction:g}pct_threshold"] = threshold
    frames.append(frame)
  return pd.concat(frames, ignore_index=True)


def plot_curves(data: pd.DataFrame, output_prefix: Path) -> None:
  """Plot full-range quantiles with a zero-preserving symmetric-log score axis."""
  data = data[
      (data["quantity"] == "change")
      & data["ancestry"].isin(SUPERPOPULATIONS)
  ]
  if data.empty:
    raise ValueError("Summary contains no ancestry-specific score-change curves")
  if "aggregation" not in data or not data["aggregation"].eq(AGGREGATION).all():
    raise ValueError(
        "C now requires maximum-across-tracks, per-haplotype curves. "
        "Recalculate; the old median/all-track cache cannot be reused."
    )
  apply_plot_style()
  fig, ax = plt.subplots(figsize=(4,4))
  max_score = 0.0
  groups = [group for group in SUPERPOPULATIONS
             if group in set(data["ancestry"])]
  for group in groups:
    curve = data[data["ancestry"] == group].sort_values("threshold")
    thresholds = curve["threshold"].to_numpy()
    fractions = curve["fraction_exceeding"].to_numpy()
    if (
        not np.all(np.isfinite(thresholds)) or np.any(thresholds < 0)
        or not np.all(np.isfinite(fractions))
        or np.any((fractions < 0) | (fractions > 1))
        or np.any(np.diff(fractions) > 0)
    ):
      raise ValueError(f"Invalid cached exceedance curve for {group}")
    percentiles = 100 * (1 - fractions)
    if thresholds[0] == 0:
      # Preserve the exact-zero mass before the first nonzero quantile.
      percentiles = np.r_[0.0, percentiles]
      thresholds = np.r_[0.0, thresholds]
    # The inverse CDF uses the first threshold attaining each percentile.
    # In particular, stop at the first zero-exceedance threshold, not the
    # grid maximum. If exceedance stays positive, do not extend to 100%.
    percentiles, first = np.unique(percentiles, return_index=True)
    thresholds = thresholds[first]
    max_score = max(max_score, float(thresholds[-1]))
    ax.plot(
        percentiles, thresholds,
        color=POPULATION_COLORS[group], label=group, linestyle="-",
        linewidth=0.8, alpha=0.7,
    )
  ax.set_xlim(0, 100)
  ax.set_xticks([0, 25, 50, 75, 100])
  ax.set_xlabel("Variant-haplotype pairs at\nor below threshold (%)")
  ax.set_ylabel(r"Max $|\Delta |$ across tracks ")
  ax.set_yscale("symlog", linthresh=1e-3, linscale=0.3)
  top = max(max_score * 1.2, 1e-4)
  ax.set_ylim(0, top)
  ticks = np.r_[0.0, 10.0 ** np.arange(-4, int(np.floor(np.log10(top))) + 1)]
  ax.set_yticks(ticks, [f"{tick:g}" for tick in ticks])
  ax.minorticks_off()
  ax.spines[["top", "right"]].set_visible(False)
  if "d_top_1pct_threshold" in data:
    cutoffs = data["d_top_1pct_threshold"].unique()
    if len(cutoffs) != 1 or not np.isfinite(cutoffs[0]):
      raise ValueError("D's top-1% cutoff must be shared by all ancestries")
    
  ax.legend(
      handles=ax.lines[:len(groups)], loc="upper left", frameon=False, ncol=2,
      title="Ancestry",
  )

  for line in ax.get_legend().get_lines():
    line.set_linewidth(1.3)

  ax.set_yticks([0, 0.001, 0.01, 0.1, 1])

  fig.tight_layout()
  output_prefix.parent.mkdir(parents=True, exist_ok=True)
  for suffix in (".pdf", ".png", ".svg"):
    fig.savefig(output_prefix.with_suffix(suffix), dpi=300)
  plt.close(fig)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--scores-dir", type=Path, default=DEFAULT_SCORES_DIR)
  parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
  parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
  parser.add_argument(
      "--distance-histograms", type=Path, default=DEFAULT_HISTOGRAMS,
      help="D's completed histogram file, defining the shared pooled-tail cutoffs",
  )
  parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
  parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
  parser.add_argument("--input", type=Path, help="Replot an existing summary CSV without reading HDF5")
  parser.add_argument("--chunk-rows", type=int, default=512)
  parser.add_argument(
      "--min-score", type=float, default=1e-8,
      help="Smallest positive cached threshold (LFC); zero is also included",
  )
  parser.add_argument(
      "--max-score", type=float, default=10.0,
      help="Largest cached threshold (LFC)",
  )
  parser.add_argument(
      "--n-thresholds", type=int, default=2001,
      help="Number of thresholds, including zero (positive values are log-spaced)",
  )
  parser.add_argument("--max-variants", type=int, help="Use only the first N variants for a preview")
  args = parser.parse_args()
  if args.input:
    data = pd.read_csv(args.input)
  else:
    try:
      thresholds = score_thresholds(
          args.min_score, args.max_score, args.n_thresholds
      )
    except ValueError as error:
      parser.error(str(error))
    tail_thresholds = dict(zip(
        DEFAULT_TAIL_FRACTIONS, load_tail_thresholds(args.distance_histograms)
    ))
    data = calculate_curves(
        args.scores_dir, args.reference, args.metadata,
        thresholds,
        args.chunk_rows, args.max_variants,
        tail_thresholds,
    )
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.summary, index=False)
    print(f"Saved exceedance summary: {args.summary}")
  plot_curves(data, args.output)
  print(f"Saved PDF, PNG and SVG: {args.output}")


if __name__ == "__main__":
  main()
