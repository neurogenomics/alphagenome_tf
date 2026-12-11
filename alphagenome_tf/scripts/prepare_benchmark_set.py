"""Select benchmark labels and write a deduplicated VCF for inference."""

from __future__ import annotations

import argparse
from pathlib import Path

from alphagenome_tf.benchmarking.benchmark_set import (
    BENCHMARKS,
    prepare_benchmark_set,
)


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
      description='Prepare selected benchmark labels and an inference VCF'
  )
  parser.add_argument('--labels_dir', type=Path, required=True)
  parser.add_argument('--output_dir', type=Path, required=True)
  parser.add_argument('--fai', type=Path, required=True)
  parser.add_argument('--benchmarks', choices=BENCHMARKS, nargs='+', default=BENCHMARKS)
  parser.add_argument('--fold', type=int, default=3)
  parser.add_argument('--seed', type=int, default=0)
  return parser


def main() -> None:
  args = build_parser().parse_args()
  summary = prepare_benchmark_set(
      args.labels_dir,
      args.output_dir,
      args.fai,
      benchmarks=tuple(args.benchmarks),
      fold=args.fold,
      seed=args.seed,
  )
  print(
      f"wrote {summary['n_label_rows']} label rows and "
      f"{summary['n_unique_alleles']} unique alleles to {args.output_dir}"
  )


if __name__ == '__main__':
  main()
