"""Run test-set evaluation and decoder latency benchmarks for Fig. 1C–D and S1–S2.

Wraps the core ``alphagenome_tf`` evaluation and latency scripts so all Figure 1
quantitative inputs can be regenerated from one entry point.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from alphagenome_tf.constants import DATA_PATH, TARGETS_PATH
from figures.common import DEFAULT_CHECKPOINT_DIR, DEFAULT_FIGURE_DATA_DIR


def parse_args(cli_args: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--step",
      choices=("eval_agtf", "eval_base", "decoder_latency", "all"),
      default="eval_agtf",
      help="Which evaluation step to run.",
  )
  parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
  parser.add_argument("--base-checkpoint-path", type=Path, default=None)
  parser.add_argument("--data-dir", type=Path, default=DATA_PATH)
  parser.add_argument("--targets", type=Path, default=TARGETS_PATH)
  parser.add_argument(
      "--output-dir", type=Path, default=DEFAULT_FIGURE_DATA_DIR / "fig1"
  )
  parser.add_argument("--batch-size", type=int, default=4)
  parser.add_argument("--tfrecord-dir", type=Path, default=None)
  return parser.parse_args(cli_args)


def _run(cmd: list[str]) -> None:
  print("Running:", " ".join(cmd), flush=True)
  subprocess.run(cmd, check=True)


def main(cli_args: list[str] | None = None) -> int:
  args = parse_args(cli_args)
  args.output_dir.mkdir(parents=True, exist_ok=True)
  steps = (
      ("eval_agtf", "eval_base", "decoder_latency")
      if args.step == "all"
      else (args.step,)
  )

  for step in steps:
    if step == "eval_agtf":
      cmd = [
          sys.executable,
          "-m",
          "alphagenome_tf.scripts.eval_checkpoint",
          "--checkpoint_dir",
          str(args.checkpoint_dir),
          "--data_dir",
          str(args.data_dir),
          "--targets",
          str(args.targets),
          "--batch_size",
          str(args.batch_size),
          "--output_csv",
          str(args.output_dir / "shuffled_per_track_eval_test.csv"),
      ]
      if args.base_checkpoint_path is not None:
        cmd.extend(["--base_checkpoint_path", str(args.base_checkpoint_path)])
      _run(cmd)
    elif step == "eval_base":
      if args.tfrecord_dir is None:
        raise SystemExit(
            "--tfrecord-dir is required for eval_base (AlphaGenome test TFRecords)."
        )
      cmd = [
          sys.executable,
          "-m",
          "alphagenome_tf.scripts.base_alphagenome.evaluate_base_alphagenome",
          "--tfrecord_dir",
          str(args.tfrecord_dir),
          "--output_csv",
          str(args.output_dir / "base_per_track_test.csv"),
      ]
      if args.base_checkpoint_path is not None:
        cmd.extend(["--checkpoint_path", str(args.base_checkpoint_path)])
      _run(cmd)
    elif step == "decoder_latency":
      cmd = [
          sys.executable,
          "-m",
          "alphagenome_tf.scripts.helpers.benchmark_decoder_inference",
          "--output_csv",
          str(args.output_dir / "decoder_inference_benchmark.csv"),
      ]
      if args.base_checkpoint_path is not None:
        cmd.extend(["--checkpoint_path", str(args.base_checkpoint_path)])
      _run(cmd)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
