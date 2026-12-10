"""Validate compact benchmark prediction shards and create predictions.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

from alphagenome_tf.benchmarking.predictions import concatenate_prediction_shards


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
      description='Concatenate compatible benchmark prediction shards'
  )
  parser.add_argument('shards', type=Path, nargs='+')
  parser.add_argument('--benchmark_labels', type=Path, required=True)
  parser.add_argument('--output_csv', type=Path, required=True)
  return parser


def main() -> None:
  args = build_parser().parse_args()
  summary = concatenate_prediction_shards(
      args.shards,
      args.benchmark_labels,
      args.output_csv,
  )
  print(
      f"wrote {summary['n_prediction_rows']} predictions across "
      f"{summary['n_unique_alleles']} alleles to {args.output_csv}"
  )


if __name__ == '__main__':
  main()
