"""Calculate genetic-background score changes by nearest-SNP distance."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from figures.fig5.local_context_utils import (
    AUTOSOMES,
    REFERENCE_PATH,
    discover_haplotypes,
    load_nonreference_positions,
    nearest_background_distance,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    ROOT / "results" / "fig5" / "background_effect_by_distance.h5"
)
DEFAULT_SUMMARY = (
    ROOT / "results" / "fig5" / "background_effect_by_distance.csv"
)
DISTANCE_UPPER_BP = np.asarray(
    (32, 64, 128, 256, 512, 1_000, 2_000, 5_000, 10_000, 50_000),
    dtype=np.int64,
)
DISTANCE_LABELS = (
    "1-32 bp",
    "33-64 bp",
    "65-128 bp",
    "129-256 bp",
    "257-512 bp",
    "0.5-1 kb",
    "1-2 kb",
    "2-5 kb",
    "5-10 kb",
    "10-50 kb",
    ">50 kb",
)
DIFFERENCE_EDGES = np.concatenate(([0.0], np.geomspace(1e-6, 100.0, 4_001)))
DEFAULT_TOP_FRACTION = 0.01


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
  parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
  parser.add_argument("--chunk-rows", type=int, default=20_000)
  parser.add_argument(
      "--top-fraction",
      type=float,
      default=DEFAULT_TOP_FRACTION,
      help="Global upper-tail fraction summarized in the CSV.",
  )
  parser.add_argument(
      "--force", action="store_true", help="Replace existing outputs."
  )
  args = parser.parse_args()
  if args.chunk_rows <= 0:
    parser.error("--chunk-rows must be positive")
  if not 0 < args.top_fraction < 1:
    parser.error("--top-fraction must be between zero and one")
  return args


def update_histograms(
    histograms: np.ndarray,
    distances: np.ndarray,
    differences: np.ndarray,
) -> None:
  """Accumulate a score-difference chunk by distance and effect-size bin."""
  if not np.all(np.isfinite(differences)):
    raise ValueError("Score differences must be finite")
  if differences.max(initial=0) > DIFFERENCE_EDGES[-1]:
    raise OverflowError(
        "Score difference exceeds the configured histogram range"
    )

  distance_bins = np.searchsorted(
      DISTANCE_UPPER_BP, distances, side="left"
  )
  difference_bins = np.searchsorted(
      DIFFERENCE_EDGES, differences, side="right"
  ) - 1
  difference_bins = np.minimum(difference_bins, histograms.shape[1] - 1)
  flattened_bins = distance_bins * histograms.shape[1] + difference_bins
  histograms += np.bincount(
      flattened_bins,
      minlength=histograms.size,
  ).reshape(histograms.shape)


def calculate_histograms(chunk_rows: int) -> np.ndarray:
  """Calculate effect-size histograms for every nearest-SNP distance bin."""
  haplotypes = discover_haplotypes()
  histograms = np.zeros(
      (len(DISTANCE_LABELS), len(DIFFERENCE_EDGES) - 1),
      dtype=np.int64,
  )

  with ExitStack() as stack:
    reference_file = stack.enter_context(h5py.File(REFERENCE_PATH, "r"))
    reference_scores = reference_file["centre_mask_lfc"]
    panel_chromosomes = reference_file["chr"][:].astype(str)
    panel_positions = reference_file["pos"][:].astype(np.int64)
    haplotype_scores = {
        (sample, hap): stack.enter_context(h5py.File(path, "r"))[
            "centre_mask_lfc"
        ]
        for sample, hap, path in haplotypes
    }

    for chromosome in AUTOSOMES:
      chromosome_rows = np.flatnonzero(panel_chromosomes == chromosome)
      if not len(chromosome_rows):
        continue
      chromosome_start = int(chromosome_rows[0])
      chromosome_stop = int(chromosome_rows[-1]) + 1
      background_positions = load_nonreference_positions(
          chromosome, haplotypes
      )

      for start in range(chromosome_start, chromosome_stop, chunk_rows):
        stop = min(start + chunk_rows, chromosome_stop)
        focal_positions = panel_positions[start:stop]
        reference_chunk = reference_scores[start:stop].astype(np.float32)

        for sample, hap, _ in haplotypes:
          personalized_chunk = haplotype_scores[(sample, hap)][
              start:stop
          ].astype(np.float32)
          differences = np.max(
              np.abs(personalized_chunk - reference_chunk), axis=1
          )
          distances = nearest_background_distance(
              focal_positions, background_positions[(sample, hap)]
          )
          update_histograms(histograms, distances, differences)

      print(f"Processed {chromosome}", flush=True)

  return histograms


def upper_tail_bin(
    counts: np.ndarray, top_fraction: float
) -> tuple[int, int]:
  """Return the narrowest histogram tail containing the requested fraction."""
  total = int(counts.sum())
  if total == 0:
    raise ValueError("Histogram contains no observations")
  target = int(np.ceil(total * top_fraction))
  tail_counts = np.cumsum(counts[::-1], dtype=np.int64)[::-1]
  eligible = np.flatnonzero(tail_counts >= target)
  if not len(eligible):
    raise ValueError("Could not identify the requested histogram tail")
  index = int(eligible[-1])
  return index, int(tail_counts[index])


def summarize_histograms(
    histograms: np.ndarray, top_fraction: float
) -> tuple[pd.DataFrame, float, float]:
  """Summarize enrichment in the global upper tail for each distance bin."""
  pooled = histograms.sum(axis=0)
  tail_index, pooled_tail_n = upper_tail_bin(pooled, top_fraction)
  totals = histograms.sum(axis=1)
  tail_counts = histograms[:, tail_index:].sum(axis=1)
  global_percentage = 100 * pooled_tail_n / pooled.sum()
  percentages = np.divide(
      100 * tail_counts,
      totals,
      out=np.full(len(totals), np.nan),
      where=totals > 0,
  )
  threshold = float(DIFFERENCE_EDGES[tail_index])

  summary = pd.DataFrame({
      "distance_bin": np.arange(len(DISTANCE_LABELS)),
      "distance_label": DISTANCE_LABELS,
      "n_variant_haplotypes": totals,
      "n_strongest_effects": tail_counts,
      "requested_top_fraction": top_fraction,
      "observed_global_percentage": global_percentage,
      "effect_threshold": threshold,
      "percent_strongest_effects": percentages,
      "fold_enrichment": percentages / global_percentage,
  })
  return summary, threshold, global_percentage


def write_outputs(
    output_path: Path,
    summary_path: Path,
    histograms: np.ndarray,
    top_fraction: float,
) -> None:
  """Write reusable histograms and the requested upper-tail summary."""
  summary, threshold, global_percentage = summarize_histograms(
      histograms, top_fraction
  )
  output_path.parent.mkdir(parents=True, exist_ok=True)
  summary_path.parent.mkdir(parents=True, exist_ok=True)

  string_dtype = h5py.string_dtype(encoding="utf-8")
  with h5py.File(output_path, "w") as output:
    output.attrs.update({
        "complete": True,
        "reference_h5": str(REFERENCE_PATH.resolve()),
        "score_dataset": "centre_mask_lfc",
        "difference_definition": (
            "max(abs(personalized_lfc - hg38_lfc), axis=track)"
        ),
        "top_fraction": top_fraction,
        "effect_threshold": threshold,
        "observed_global_percentage": global_percentage,
    })
    output.create_dataset("difference_edges", data=DIFFERENCE_EDGES)
    output.create_dataset("distance_upper_bp", data=DISTANCE_UPPER_BP)
    output.create_dataset(
        "distance_labels",
        data=np.asarray(DISTANCE_LABELS, dtype=object),
        dtype=string_dtype,
    )
    output.create_dataset(
        "histogram_counts", data=histograms, compression="gzip"
    )

  summary.to_csv(summary_path, index=False)


def main() -> None:
  args = parse_args()
  for path in (args.output, args.summary):
    if path.exists() and not args.force:
      raise FileExistsError(f"Output exists; pass --force to replace: {path}")

  histograms = calculate_histograms(args.chunk_rows)
  write_outputs(
      args.output,
      args.summary,
      histograms,
      args.top_fraction,
  )
  print(f"Wrote {args.output}")
  print(f"Wrote {args.summary}")


if __name__ == "__main__":
  main()
