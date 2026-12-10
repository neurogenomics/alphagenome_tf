"""Benchmark full AlphaGenome against its decoder-free CHIP_TF path."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import time
from typing import Any, Callable

import numpy as np
import pandas as pd

DEFAULT_BASE_CHECKPOINT_PATH = Path("assets/all_folds")
DEFAULT_BASE_TARGETS_CSV = Path("data/base_alphagenome_targets.csv")
DEFAULT_SEQ_LENGTH = 1_048_576
DEFAULT_BATCH_SIZES = (4, 2, 1)
DEFAULT_CSV_OUTPUT = Path("decoder_inference_benchmark.csv")


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
      description=(
          "Measure forward-only throughput for full base AlphaGenome versus "
          "the same base model restricted to its decoder-free CHIP_TF path."
      )
  )
  parser.add_argument(
      "--base_checkpoint_path",
      type=Path,
      default=DEFAULT_BASE_CHECKPOINT_PATH,
  )
  parser.add_argument(
      "--base_targets_csv", type=Path, default=DEFAULT_BASE_TARGETS_CSV
  )
  parser.add_argument("--seq_length", type=int, default=DEFAULT_SEQ_LENGTH)
  parser.add_argument(
      "--batch_sizes",
      type=int,
      nargs="+",
      default=DEFAULT_BATCH_SIZES,
      help="Batch sizes to benchmark, in execution order.",
  )
  parser.add_argument("--warmup_iterations", type=int, default=1)
  parser.add_argument("--sequences_per_repeat", type=int, default=100)
  parser.add_argument("--repeats", type=int, default=10)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument(
      "--matmul_precision",
      type=str,
      default="default",
      help="Value assigned to JAX_DEFAULT_MATMUL_PRECISION.",
  )
  parser.add_argument(
      "--mode",
      choices=("both", "full_alphagenome", "decoder_inactive"),
      default="both",
  )
  parser.add_argument(
      "--csv_output",
      type=Path,
      default=DEFAULT_CSV_OUTPUT,
      help="Write figure-ready repeat measurements to this CSV file.",
  )
  parser.add_argument(
      "--json_output",
      type=Path,
      default=None,
      help="Optionally write machine-readable repeat results.",
  )
  return parser


def validate_args(args: argparse.Namespace) -> None:
  for name in ("base_checkpoint_path", "base_targets_csv"):
    path = getattr(args, name)
    if not path.exists():
      raise FileNotFoundError(f"{name} not found: {path}")
  if args.seq_length <= 0 or args.seq_length % 128:
    raise ValueError("seq_length must be positive and divisible by 128")
  if not args.batch_sizes or any(size <= 0 for size in args.batch_sizes):
    raise ValueError("batch_sizes must contain only positive values")
  if args.warmup_iterations <= 0:
    raise ValueError(
        "warmup_iterations must be positive to exclude compilation"
    )
  if args.sequences_per_repeat <= 0:
    raise ValueError("sequences_per_repeat must be positive")
  incompatible_sizes = [
      size for size in args.batch_sizes if args.sequences_per_repeat % size != 0
  ]
  if incompatible_sizes:
    raise ValueError(
        "sequences_per_repeat must be divisible by every batch size; "
        f"incompatible batch sizes: {incompatible_sizes}"
    )
  if args.repeats <= 0:
    raise ValueError("repeats must be positive")


def create_forwards(
    model: Any, track_indices: np.ndarray, *, batch_size: int
) -> dict[str, Callable[[Any], Any]]:
  """Create full and decoder-free forwards sharing one base checkpoint."""
  import jax
  from alphagenome.models import dna_model as ag_dna_model
  from alphagenome_research.model import dna_model as research_dna_model

  from alphagenome_tf.vep.base import create_fast_chip_tf_predictor

  device = model._device_context._device
  organism = ag_dna_model.Organism.HOMO_SAPIENS
  organism_index_value = research_dna_model.convert_to_organism_index(organism)
  strand_reindexing = jax.device_put(
      model._metadata[organism].strand_reindexing, device
  )
  organism_indices = jax.device_put(
      np.full(batch_size, organism_index_value, dtype=np.int32), device
  )
  negative_strand_mask = jax.device_put(
      np.zeros(batch_size, dtype=bool), device
  )
  decoder_free_predict = create_fast_chip_tf_predictor(
      model=model, track_indices=track_indices
  )

  def full_alphagenome(sequences: Any) -> Any:
    if int(sequences.shape[0]) != batch_size:
      raise ValueError(
          f"Expected batch size {batch_size}, got {sequences.shape[0]}"
      )
    with model._device_context:
      return model._predict(
          model._params,
          model._state,
          sequences,
          organism_indices,
          negative_strand_mask=negative_strand_mask,
          strand_reindexing=strand_reindexing,
      )

  def decoder_inactive(sequences: Any) -> Any:
    if int(sequences.shape[0]) != batch_size:
      raise ValueError(
          f"Expected batch size {batch_size}, got {sequences.shape[0]}"
      )
    with model._device_context:
      return decoder_free_predict(
          model._params,
          model._state,
          sequences,
          organism_indices,
      )

  return {
      "full_alphagenome": full_alphagenome,
      "decoder_inactive": decoder_inactive,
  }


def benchmark_forward(
    args: argparse.Namespace,
    *,
    batch_size: int,
    mode: str,
    forward: Callable[[Any], Any],
    sequences: Any,
) -> list[dict[str, object]]:
  """Warm up a forward, then collect fixed-sequence-count measurements."""
  import jax

  for warmup in range(args.warmup_iterations):
    print(f"  warmup {warmup + 1}/{args.warmup_iterations}", flush=True)
    jax.block_until_ready(forward(sequences))

  results = []
  iterations = args.sequences_per_repeat // batch_size
  for repeat in range(args.repeats):
    print(f"  timed repeat {repeat + 1}/{args.repeats}", flush=True)
    iteration_seconds = []
    for _ in range(iterations):
      start = time.perf_counter()
      jax.block_until_ready(forward(sequences))
      iteration_seconds.append(time.perf_counter() - start)

    elapsed_seconds = sum(iteration_seconds)
    sequence_count = args.sequences_per_repeat
    results.append({
        "mode": mode,
        "repeat": repeat + 1,
        "batch_size": batch_size,
        "seq_length": args.seq_length,
        "iterations": iterations,
        "sequence_count": sequence_count,
        "elapsed_seconds": elapsed_seconds,
        "sequences_per_second": sequence_count / elapsed_seconds,
        "amortized_milliseconds_per_sequence": (
            1e3 * elapsed_seconds / sequence_count
        ),
        "median_batch_seconds": statistics.median(iteration_seconds),
    })
  return results


def results_dataframe(results: list[dict[str, object]]) -> pd.DataFrame:
  """Return the figure-ready measurements, one row per timed repeat."""
  return pd.DataFrame.from_records(
      [
          {
              "inference_time_per_sequence_ms": result[
                  "amortized_milliseconds_per_sequence"
              ],
              "batch_size": result["batch_size"],
              "decoder_active": result["mode"] == "full_alphagenome",
          }
          for result in results
      ],
      columns=(
          "inference_time_per_sequence_ms",
          "batch_size",
          "decoder_active",
      ),
  )


def print_summary(results: list[dict[str, object]]) -> None:
  print("\nForward-only inference results")
  print("batch  mode                 repeat     seq/s    amortized ms/seq")
  for result in results:
    print(
        f"{int(result['batch_size']):>5d}  "
        f"{str(result['mode']):20s} {int(result['repeat']):>6d} "
        f"{float(result['sequences_per_second']):9.3f} "
        f"{float(result['amortized_milliseconds_per_sequence']):19.3f}"
    )

  print("\nMedian throughput")
  batch_sizes = dict.fromkeys(int(result["batch_size"]) for result in results)
  for batch_size in batch_sizes:
    medians = {}
    for mode in ("full_alphagenome", "decoder_inactive"):
      values = [
          float(result["sequences_per_second"])
          for result in results
          if result["mode"] == mode and result["batch_size"] == batch_size
      ]
      if values:
        medians[mode] = statistics.median(values)
        print(
            f"- batch {batch_size} {mode:20s} {medians[mode]:.3f} sequences/s"
        )
    if len(medians) == 2:
      speedup = medians["decoder_inactive"] / medians["full_alphagenome"]
      print(f"- batch {batch_size} decoder-free speedup: {speedup:.3f}x")


def main() -> None:
  args = build_parser().parse_args()
  validate_args(args)
  os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = args.matmul_precision

  import jax
  import jax.numpy as jnp

  from alphagenome_tf.vep.base import (
      load_base_model,
      load_base_target_metadata,
  )

  gpu_devices = jax.devices("gpu")
  if not gpu_devices:
    raise RuntimeError("No JAX GPU device is available")
  device = gpu_devices[0]

  print("AlphaGenome decoder ablation benchmark")
  print(f"base checkpoint      {args.base_checkpoint_path}")
  print(f"device               {device} ({device.device_kind})")
  print(f"sequence length      {args.seq_length}")
  print(f"batch sizes          {', '.join(map(str, args.batch_sizes))}")
  print(f"warmup iterations    {args.warmup_iterations}")
  print(f"sequences per repeat {args.sequences_per_repeat}")
  print(f"repeats              {args.repeats}")
  print(f"matmul precision     {args.matmul_precision}")
  print(
      "comparison scope     full standard outputs vs transformer-only CHIP_TF"
  )

  print("Loading base AlphaGenome once...", flush=True)
  model = load_base_model(args.base_checkpoint_path)
  targets = load_base_target_metadata(args.base_targets_csv)
  modes = (
      [args.mode]
      if args.mode != "both"
      else ["full_alphagenome", "decoder_inactive"]
  )
  results = []
  key = jax.random.PRNGKey(args.seed)
  track_indices = targets.index.to_numpy(dtype=np.int64)
  for batch_size in args.batch_sizes:
    print(f"\nPreparing batch size {batch_size}", flush=True)
    forwards = create_forwards(
        model,
        track_indices,
        batch_size=batch_size,
    )
    batch_key = jax.device_put(jax.random.fold_in(key, batch_size), device)
    base_indices = jax.random.randint(
        batch_key,
        (batch_size, args.seq_length),
        minval=0,
        maxval=4,
        dtype=jnp.int8,
    )
    sequences = jax.nn.one_hot(base_indices, 4, dtype=jnp.float32)
    sequences.block_until_ready()

    for mode in modes:
      print(f"Running {mode}", flush=True)
      results.extend(
          benchmark_forward(
              args,
              batch_size=batch_size,
              mode=mode,
              forward=forwards[mode],
              sequences=sequences,
          )
      )
  print_summary(results)

  args.csv_output.parent.mkdir(parents=True, exist_ok=True)
  results_dataframe(results).to_csv(args.csv_output, index=False)
  print(f"Wrote figure-ready results to {args.csv_output}")

  if args.json_output is not None:
    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote detailed results to {args.json_output}")


if __name__ == "__main__":
  main()
