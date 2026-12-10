"""Build harmonised hg38 benchmark label tables.

Reads the three benchmark sources, lifts the two hg19 sources to hg38 in one
combined pass, and writes one parquet per benchmark.

Example:
  python alphagenome_tf/scripts/build_labels.py \
    --benchmarking_dir data/benchmarking \
    --output_dir results/benchmarks/labels
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from alphagenome_tf.benchmarking import (
    lift_hg19_to_hg38,
    load_adastra,
    load_adastra_cltf,
    load_encode_mpra,
    load_raqtl,
)


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
      description='Build hg38 benchmark label tables'
  )
  parser.add_argument(
      '--benchmarking_dir', type=Path, default=Path('data/benchmarking')
  )
  parser.add_argument(
      '--output_dir', type=Path, default=Path('results/benchmarks/labels')
  )
  parser.add_argument('--hg19_fasta', type=Path, default=Path('data/hg19.fa'))
  parser.add_argument('--hg38_fasta', type=Path, default=Path('data/hg38.fa'))
  parser.add_argument(
      '--chain', type=Path, default=Path('data/hg19ToHg38.over.chain.gz')
  )
  parser.add_argument('--max_drop_frac', type=float, default=0.05)
  parser.add_argument('--tmp_dir', type=Path, default=None)
  parser.add_argument('--targets_csv', type=Path, default=Path('data/targets.csv'))
  return parser


def main() -> None:
  logging.basicConfig(
      level=logging.INFO, format='%(levelname)s %(name)s: %(message)s'
  )
  args = build_parser().parse_args()

  for path in (args.hg19_fasta, args.hg38_fasta, args.chain, args.targets_csv):
    if not path.exists():
      print(f'Error: required file not found: {path}', file=sys.stderr)
      raise SystemExit(1)

  src_fai_path = args.hg19_fasta.with_suffix(args.hg19_fasta.suffix + '.fai')
  if not src_fai_path.exists():
    print(f'Error: FASTA index not found: {src_fai_path}', file=sys.stderr)
    raise SystemExit(1)

  args.output_dir.mkdir(parents=True, exist_ok=True)

  logging.info('loading ADASTRA (already hg38)')
  adastra = load_adastra(args.benchmarking_dir / 'ADASTRA')
  logging.info('loading ADASTRA v5.1 CLTF calls (already hg38)')
  adastra_cltf = load_adastra_cltf(
      args.benchmarking_dir / 'ADASTRA', args.targets_csv
  )

  logging.info('loading raQTL and ENCODE MPRA (hg19)')
  raqtl = load_raqtl(args.benchmarking_dir / 'raqtl')
  mpra = load_encode_mpra(args.benchmarking_dir / 'encode_mpra')

  # One combined liftover: the two sources share many variants, and a single
  # bcftools invocation over the union is both faster and easier to audit.
  hg19 = pd.concat([raqtl, mpra], ignore_index=True)
  logging.info('lifting %d hg19 rows to hg38', len(hg19))
  lifted = lift_hg19_to_hg38(
      hg19,
      hg19_fasta=args.hg19_fasta,
      hg38_fasta=args.hg38_fasta,
      chain=args.chain,
      fai_path=src_fai_path,
      max_drop_frac=args.max_drop_frac,
      tmp_dir=args.tmp_dir,
  )

  # Concatenating a 10-column frame with an 11-column one leaves
  # active_element as object dtype with NaN on the raQTL rows, so drop it
  # there and cast it back to bool on the MPRA side.
  raqtl_out = lifted[lifted['benchmark'] == 'raqtl'].drop(
      columns=['active_element'], errors='ignore'
  )
  mpra_out = lifted[lifted['benchmark'] == 'encode_mpra'].copy()
  mpra_out['active_element'] = mpra_out['active_element'].astype(bool)

  outputs = {
      'adastra': adastra,
      'adastra_cltf': adastra_cltf,
      'raqtl': raqtl_out,
      'encode_mpra': mpra_out,
  }
  for name, frame in outputs.items():
    path = args.output_dir / f'{name}.parquet'
    frame.reset_index(drop=True).to_parquet(path, index=False)
    n_pos = int(frame['is_positive'].sum())
    logging.info(
        '%s: wrote %d rows (%d positive) to %s',
        name, len(frame), n_pos, path,
    )


if __name__ == '__main__':
  main()
