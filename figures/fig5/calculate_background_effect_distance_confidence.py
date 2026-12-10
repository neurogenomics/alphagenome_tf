"""Calculate cluster-bootstrap intervals for distance-stratified effects."""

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
from figures.fig5.calculate_background_effect_distance import (
    DISTANCE_LABELS,
    DISTANCE_UPPER_BP,
    upper_tail_bin,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HISTOGRAMS = (
    ROOT / "results" / "fig5" / "background_effect_by_distance.h5"
)
DEFAULT_OUTPUT = (
    ROOT / "results" / "fig5" / "background_effect_by_distance_confidence.h5"
)
DEFAULT_SUMMARY = (
    ROOT / "results" / "fig5" / "background_effect_by_distance_confidence.csv"
)
DEFAULT_TAIL_FRACTIONS = (0.1, 0.05, 0.01, 0.005, 0.001)
DEFAULT_BLOCK_SIZE_BP = 5_000_000
DEFAULT_BOOTSTRAP_REPLICATES = 2_000
DEFAULT_RANDOM_SEED = 20260928


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--histograms", type=Path, default=DEFAULT_HISTOGRAMS)
  parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
  parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
  parser.add_argument("--chunk-rows", type=int, default=20_000)
  parser.add_argument("--block-size-bp", type=int, default=DEFAULT_BLOCK_SIZE_BP)
  parser.add_argument(
      "--bootstrap-replicates",
      type=int,
      default=DEFAULT_BOOTSTRAP_REPLICATES,
  )
  parser.add_argument("--random-seed", type=int, default=DEFAULT_RANDOM_SEED)
  parser.add_argument(
      "--force", action="store_true", help="Replace existing outputs."
  )
  args = parser.parse_args()
  if args.chunk_rows <= 0:
    parser.error("--chunk-rows must be positive")
  if args.block_size_bp <= 0:
    parser.error("--block-size-bp must be positive")
  if args.bootstrap_replicates < 2:
    parser.error("--bootstrap-replicates must be at least two")
  return args


def load_tail_thresholds(
    path: Path,
    tail_fractions: tuple[float, ...] = DEFAULT_TAIL_FRACTIONS,
) -> np.ndarray:
  """Return histogram-aligned thresholds for pooled empirical tails."""
  with h5py.File(path, "r") as handle:
    if not bool(handle.attrs.get("complete", False)):
      raise ValueError(f"Calculation output is incomplete: {path}")
    edges = handle["difference_edges"][:]
    pooled = handle["histogram_counts"][:].sum(axis=0)

  thresholds = []
  for fraction in tail_fractions:
    tail_index, _ = upper_tail_bin(pooled, fraction)
    thresholds.append(edges[tail_index])
  return np.asarray(thresholds, dtype=np.float64)


def assign_genomic_blocks(
    chromosomes: np.ndarray,
    positions: np.ndarray,
    block_size_bp: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Assign panel rows to chromosome-specific fixed-width genomic blocks."""
  block_indices = np.full(len(positions), -1, dtype=np.int32)
  block_chromosomes: list[str] = []
  block_starts: list[int] = []
  block_ends: list[int] = []

  for chromosome in AUTOSOMES:
    rows = np.flatnonzero(chromosomes == chromosome)
    if not len(rows):
      continue
    chromosome_blocks, inverse = np.unique(
        (positions[rows] - 1) // block_size_bp,
        return_inverse=True,
    )
    offset = len(block_chromosomes)
    block_indices[rows] = offset + inverse
    for block in chromosome_blocks:
      start = int(block) * block_size_bp
      block_chromosomes.append(chromosome)
      block_starts.append(start)
      block_ends.append(start + block_size_bp)

  if np.any(block_indices < 0):
    missing = np.unique(chromosomes[block_indices < 0]).tolist()
    raise ValueError(f"Panel contains unsupported chromosomes: {missing}")
  return (
      block_indices,
      np.asarray(block_chromosomes, dtype=object),
      np.asarray(block_starts, dtype=np.int64),
      np.asarray(block_ends, dtype=np.int64),
  )


def calculate_grouped_counts(
    thresholds: np.ndarray,
    chunk_rows: int,
    block_size_bp: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[str],
]:
  """Count totals and tail events by block, individual, and distance."""
  haplotypes = discover_haplotypes()
  samples = sorted({sample for sample, _, _ in haplotypes})
  sample_indices = {sample: index for index, sample in enumerate(samples)}
  n_distance_bins = len(DISTANCE_LABELS)

  with h5py.File(REFERENCE_PATH, "r") as reference_file:
    panel_chromosomes = reference_file["chr"][:].astype(str)
    panel_positions = reference_file["pos"][:].astype(np.int64)
  block_indices, block_chromosomes, block_starts, block_ends = (
      assign_genomic_blocks(
          panel_chromosomes,
          panel_positions,
          block_size_bp,
      )
  )

  totals = np.zeros(
      (len(block_chromosomes), len(samples), n_distance_bins),
      dtype=np.int64,
  )
  events = np.zeros(
      (
          len(block_chromosomes),
          len(samples),
          len(thresholds),
          n_distance_bins,
      ),
      dtype=np.int64,
  )

  with ExitStack() as stack:
    reference_file = stack.enter_context(h5py.File(REFERENCE_PATH, "r"))
    reference_scores = reference_file["centre_mask_lfc"]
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
        focal_blocks = block_indices[start:stop]
        reference_chunk = reference_scores[start:stop].astype(np.float32)

        for sample, hap, _ in haplotypes:
          sample_index = sample_indices[sample]
          personalized_chunk = haplotype_scores[(sample, hap)][
              start:stop
          ].astype(np.float32)
          differences = np.max(
              np.abs(personalized_chunk - reference_chunk), axis=1
          )
          distances = nearest_background_distance(
              focal_positions, background_positions[(sample, hap)]
          )
          distance_bins = np.searchsorted(
              DISTANCE_UPPER_BP, distances, side="left"
          )
          flattened = focal_blocks * n_distance_bins + distance_bins
          totals[:, sample_index, :] += np.bincount(
              flattened,
              minlength=len(block_chromosomes) * n_distance_bins,
          ).reshape(len(block_chromosomes), n_distance_bins)

          for threshold_index, threshold in enumerate(thresholds):
            tail_flattened = flattened[differences >= threshold]
            events[:, sample_index, threshold_index, :] += np.bincount(
                tail_flattened,
                minlength=len(block_chromosomes) * n_distance_bins,
            ).reshape(len(block_chromosomes), n_distance_bins)

      print(f"Processed {chromosome}", flush=True)

  return (
      totals,
      events,
      block_chromosomes,
      block_starts,
      block_ends,
      samples,
  )


def cluster_bootstrap_percentages(
    totals: np.ndarray,
    events: np.ndarray,
    block_chromosomes: np.ndarray,
    replicates: int,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Estimate percentages and crossed block/individual bootstrap intervals."""
  if totals.ndim != 3 or events.ndim != 4:
    raise ValueError("Grouped totals or events have unexpected dimensions")
  if events.shape[:2] != totals.shape[:2] or events.shape[3] != totals.shape[2]:
    raise ValueError("Grouped totals and events do not align")
  if len(block_chromosomes) != totals.shape[0]:
    raise ValueError("Block chromosome labels do not align with counts")
  if np.any(events < 0) or np.any(totals < 0):
    raise ValueError("Grouped counts must be non-negative")
  if np.any(events > totals[:, :, None, :]):
    raise ValueError("Event counts cannot exceed total counts")

  pooled_totals = totals.sum(axis=(0, 1))
  pooled_events = events.sum(axis=(0, 1))
  if np.any(pooled_totals == 0):
    raise ValueError("Every distance bin must contain observations")
  percentages = 100 * pooled_events / pooled_totals[None, :]

  rng = np.random.default_rng(random_seed)
  n_blocks, n_individuals, _ = totals.shape
  chromosome_groups = [
      np.flatnonzero(block_chromosomes == chromosome)
      for chromosome in np.unique(block_chromosomes)
  ]
  bootstrap = np.empty(
      (replicates, events.shape[2], events.shape[3]), dtype=np.float64
  )

  for replicate in range(replicates):
    block_weights = np.zeros(n_blocks, dtype=np.int64)
    for group in chromosome_groups:
      sampled = rng.choice(group, size=len(group), replace=True)
      block_weights += np.bincount(sampled, minlength=n_blocks)
    individual_weights = np.bincount(
        rng.integers(0, n_individuals, size=n_individuals),
        minlength=n_individuals,
    )

    totals_by_block = np.tensordot(
        totals, individual_weights, axes=(1, 0)
    )
    events_by_block = np.tensordot(
        events, individual_weights, axes=(1, 0)
    )
    replicate_totals = np.tensordot(
        block_weights, totals_by_block, axes=(0, 0)
    )
    replicate_events = np.tensordot(
        block_weights, events_by_block, axes=(0, 0)
    )
    bootstrap[replicate] = np.divide(
        100 * replicate_events,
        replicate_totals[None, :],
        out=np.full_like(replicate_events, np.nan, dtype=np.float64),
        where=replicate_totals[None, :] > 0,
    )

  valid_fraction = np.mean(np.isfinite(bootstrap), axis=0)
  if np.any(valid_fraction < 0.9):
    sparse_cells = np.argwhere(valid_fraction < 0.9).tolist()
    raise ValueError(
        "Too few bootstrap replicates contain observations for tail/distance "
        f"cells: {sparse_cells}"
    )
  confidence_low, confidence_high = np.nanpercentile(
      bootstrap, (2.5, 97.5), axis=0
  )
  return percentages, confidence_low, confidence_high


def confidence_summary(
    tail_fractions: np.ndarray,
    thresholds: np.ndarray,
    totals: np.ndarray,
    events: np.ndarray,
    percentages: np.ndarray,
    confidence_low: np.ndarray,
    confidence_high: np.ndarray,
) -> pd.DataFrame:
  """Return a long-form summary of tail percentages and intervals."""
  pooled_totals = totals.sum(axis=(0, 1))
  pooled_events = events.sum(axis=(0, 1))
  rows = []
  for tail_index, (tail_fraction, threshold) in enumerate(
      zip(tail_fractions, thresholds)
  ):
    observed_global_percentage = 100 * pooled_events[tail_index].sum() / (
        pooled_totals.sum()
    )
    for distance_index, distance_label in enumerate(DISTANCE_LABELS):
      rows.append({
          "requested_top_fraction": tail_fraction,
          "observed_global_percentage": observed_global_percentage,
          "effect_threshold": threshold,
          "distance_bin": distance_index,
          "distance_label": distance_label,
          "n_variant_haplotypes": pooled_totals[distance_index],
          "n_strongest_effects": pooled_events[tail_index, distance_index],
          "percent_strongest_effects": percentages[
              tail_index, distance_index
          ],
          "confidence_low": confidence_low[tail_index, distance_index],
          "confidence_high": confidence_high[tail_index, distance_index],
      })
  return pd.DataFrame(rows)


def write_outputs(
    output_path: Path,
    summary_path: Path,
    tail_fractions: np.ndarray,
    thresholds: np.ndarray,
    totals: np.ndarray,
    events: np.ndarray,
    block_chromosomes: np.ndarray,
    block_starts: np.ndarray,
    block_ends: np.ndarray,
    samples: list[str],
    percentages: np.ndarray,
    confidence_low: np.ndarray,
    confidence_high: np.ndarray,
    block_size_bp: int,
    replicates: int,
    random_seed: int,
) -> None:
  """Write grouped counts, estimates, confidence intervals, and a CSV."""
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
        "bootstrap_method": (
            "chromosome-stratified genomic-block and individual resampling"
        ),
        "haplotype_handling": "both haplotypes retained within individual",
        "confidence_level": 0.95,
        "block_size_bp": block_size_bp,
        "bootstrap_replicates": replicates,
        "random_seed": random_seed,
    })
    output.create_dataset("tail_fractions", data=tail_fractions)
    output.create_dataset("effect_thresholds", data=thresholds)
    output.create_dataset(
        "distance_labels",
        data=np.asarray(DISTANCE_LABELS, dtype=object),
        dtype=string_dtype,
    )
    output.create_dataset(
        "sample_labels",
        data=np.asarray(samples, dtype=object),
        dtype=string_dtype,
    )
    output.create_dataset(
        "block_chromosomes",
        data=block_chromosomes,
        dtype=string_dtype,
    )
    output.create_dataset("block_starts", data=block_starts)
    output.create_dataset("block_ends", data=block_ends)
    output.create_dataset("grouped_totals", data=totals, compression="gzip")
    output.create_dataset("grouped_events", data=events, compression="gzip")
    output.create_dataset("percentages", data=percentages)
    output.create_dataset("confidence_low", data=confidence_low)
    output.create_dataset("confidence_high", data=confidence_high)

  summary = confidence_summary(
      tail_fractions,
      thresholds,
      totals,
      events,
      percentages,
      confidence_low,
      confidence_high,
  )
  summary.to_csv(summary_path, index=False)


def main() -> None:
  args = parse_args()
  for path in (args.output, args.summary):
    if path.exists() and not args.force:
      raise FileExistsError(f"Output exists; pass --force to replace: {path}")

  tail_fractions = np.asarray(DEFAULT_TAIL_FRACTIONS, dtype=np.float64)
  thresholds = load_tail_thresholds(args.histograms)
  (
      totals,
      events,
      block_chromosomes,
      block_starts,
      block_ends,
      samples,
  ) = calculate_grouped_counts(
      thresholds,
      args.chunk_rows,
      args.block_size_bp,
  )
  percentages, confidence_low, confidence_high = (
      cluster_bootstrap_percentages(
          totals,
          events,
          block_chromosomes,
          args.bootstrap_replicates,
          args.random_seed,
      )
  )
  write_outputs(
      args.output,
      args.summary,
      tail_fractions,
      thresholds,
      totals,
      events,
      block_chromosomes,
      block_starts,
      block_ends,
      samples,
      percentages,
      confidence_low,
      confidence_high,
      args.block_size_bp,
      args.bootstrap_replicates,
      args.random_seed,
  )
  print(f"Wrote {args.output}")
  print(f"Wrote {args.summary}")


if __name__ == "__main__":
  main()
