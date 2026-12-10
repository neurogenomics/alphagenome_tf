"""Test <=64-bp enrichment using saved block/individual counts."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from figures.fig5.calculate_background_effect_distance import DISTANCE_LABELS


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "results/fig5/background_effect_by_distance_confidence.h5"
DEFAULT_OUTPUT = ROOT / "results/fig5/background_effect_distance_enrichment.csv"


def centred_bootstrap_p_value(observed: float, bootstrap: np.ndarray) -> tuple[float, int]:
  """Approximate a two-sided null test using centred bootstrap deviations."""
  extreme = int(np.count_nonzero(np.abs(bootstrap - observed) >= abs(observed)))
  return (extreme + 1) / (len(bootstrap) + 1), extreme


def calculate_enrichment(
    totals: np.ndarray,
    events: np.ndarray,
    block_chromosomes: np.ndarray,
    replicates: int = 10_000,
    random_seed: int = 20260928,
) -> dict:
  """Return a near/far OR and crossed cluster-bootstrap inference."""
  if totals.ndim != 3 or totals.shape != events.shape:
    raise ValueError("Totals and events must have matching block/individual/bin shapes")
  if totals.shape[2] != len(DISTANCE_LABELS) or min(totals.shape[:2]) == 0:
    raise ValueError("Expected nonempty groups and all configured distance bins")
  if block_chromosomes.shape != (totals.shape[0],):
    raise ValueError("Block chromosome labels do not align with counts")
  if replicates < 2:
    raise ValueError("Bootstrap replicates must be at least two")
  if (not np.all(np.isfinite(totals)) or not np.all(np.isfinite(events))
      or np.any(totals < 0) or np.any(events < 0) or np.any(events > totals)
      or np.any(totals != np.floor(totals)) or np.any(events != np.floor(events))):
    raise ValueError("Counts must be finite nonnegative integers with events <= totals")

  grouped_totals = np.stack((totals[:, :, :2].sum(axis=2),
                            totals[:, :, 2:].sum(axis=2)), axis=2)
  grouped_events = np.stack((events[:, :, :2].sum(axis=2),
                            events[:, :, 2:].sum(axis=2)), axis=2)
  # Rows are near/far; columns are top-tail events/non-events.
  tables = np.stack((grouped_events, grouped_totals - grouped_events), axis=3)
  pooled = tables.sum(axis=(0, 1))
  if np.any(pooled <= 0):
    raise ValueError("Pooled odds ratio is undefined: contingency table has zero cells")
  log_or = float(np.log(pooled[0, 0]) + np.log(pooled[1, 1])
                 - np.log(pooled[0, 1]) - np.log(pooled[1, 0]))

  rng = np.random.default_rng(random_seed)
  n_blocks, n_individuals = totals.shape[:2]
  chromosome_groups = [
      np.flatnonzero(block_chromosomes == chromosome)
      for chromosome in np.unique(block_chromosomes)
  ]
  bootstrap = np.empty(replicates)
  for replicate in range(replicates):
    block_weights = np.zeros(n_blocks, dtype=np.int64)
    for group in chromosome_groups:
      sampled = rng.choice(group, size=len(group), replace=True)
      block_weights += np.bincount(sampled, minlength=n_blocks)
    individual_weights = np.bincount(
        rng.integers(0, n_individuals, size=n_individuals), minlength=n_individuals
    )
    table = np.einsum("b,i,biuv->uv", block_weights, individual_weights, tables)
    if np.any(table <= 0):
      raise ValueError("Bootstrap odds ratio is undefined: contingency table has zero cells")
    bootstrap[replicate] = (np.log(table[0, 0]) + np.log(table[1, 1])
                            - np.log(table[0, 1]) - np.log(table[1, 0]))

  low, high = np.exp(np.percentile(bootstrap, (2.5, 97.5)))
  p_value, extreme = centred_bootstrap_p_value(log_or, bootstrap)
  return {
      "near_events": int(pooled[0, 0]),
      "near_non_events": int(pooled[0, 1]),
      "far_events": int(pooled[1, 0]),
      "far_non_events": int(pooled[1, 1]),
      "near_percentage": 100 * pooled[0, 0] / pooled[0].sum(),
      "far_percentage": 100 * pooled[1, 0] / pooled[1].sum(),
      "odds_ratio": np.exp(log_or),
      "confidence_low": low,
      "confidence_high": high,
      "p_value": p_value,
      "extreme_replicates": extreme,
      "monte_carlo_resolution": 1 / (replicates + 1),
      "p_value_at_resolution_limit": extreme == 0,
      "bootstrap_replicates": replicates,
      "random_seed": random_seed,
      "distance_cutoff_bp": 64,
      "confidence_level": 0.95,
      "alternative": "two-sided",
      "null_hypothesis": "OR = 1",
      "test_method": "null-centred crossed cluster bootstrap of log odds ratio",
      "bootstrap_method": "chromosome-stratified genomic-block and individual resampling",
      "haplotype_handling": "both haplotypes retained within individual",
      "threshold_handling": "fixed pooled full-data threshold",
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
  parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
  parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
  parser.add_argument("--random-seed", type=int, default=20260928)
  parser.add_argument("--force", action="store_true")
  args = parser.parse_args()
  if args.output.resolve() == args.input.resolve():
    parser.error("Output must not overwrite input")
  if args.output.exists() and not args.force:
    raise FileExistsError(f"Output exists; pass --force to replace: {args.output}")

  with h5py.File(args.input, "r") as handle:
    if not bool(handle.attrs.get("complete", False)):
      raise ValueError("Input calculation is incomplete")
    labels = tuple(handle["distance_labels"].asstr()[:])
    if labels != DISTANCE_LABELS:
      raise ValueError("Input distance labels do not match the configured bins")
    tail_indices = np.flatnonzero(np.isclose(handle["tail_fractions"][:], 0.01))
    if len(tail_indices) != 1:
      raise ValueError("Input must contain exactly one global top-1% tail")
    tail_index = int(tail_indices[0])
    result = calculate_enrichment(
        handle["grouped_totals"][:],
        handle["grouped_events"][:, :, tail_index, :],
        handle["block_chromosomes"].asstr()[:],
        args.bootstrap_replicates,
        args.random_seed,
    )
    result.update({
        "input_path": str(args.input.resolve()),
        "requested_top_fraction": float(handle["tail_fractions"][tail_index]),
        "effect_threshold": float(handle["effect_thresholds"][tail_index]),
        "block_size_bp": int(handle.attrs["block_size_bp"]),
    })
  args.output.parent.mkdir(parents=True, exist_ok=True)
  pd.DataFrame([result]).to_csv(args.output, index=False)
  print(f"OR = {result['odds_ratio']:.3f}, 95% CI "
        f"{result['confidence_low']:.3f}-{result['confidence_high']:.3f}")
  print(f"Two-sided bootstrap p = {result['p_value']:.6g}; "
        f"{result['extreme_replicates']} extreme replicates")
  if result["p_value_at_resolution_limit"]:
    print("P-value is at the Monte Carlo resolution limit, not an exact tail probability.")
  print(f"Wrote {args.output}")


if __name__ == "__main__":
  main()
