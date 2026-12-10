"""Score benchmark variants with base AlphaGenome CHIP_TF tracks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pysam

from alphagenome_tf.benchmarking.benchmark_set import KEY_COLUMNS, normalise_keys
from alphagenome_tf.benchmarking.overlap import (
    base_cell_line_masks,
    resolve_base_track_overlap,
)
from alphagenome_tf.benchmarking.predictions import (
    SUMMARY_COLUMNS,
    write_prediction_shard,
)
from alphagenome_tf.scripts.score_benchmark_predictions import (
    score_benchmark_predictions,
)
from alphagenome_tf.vep import (
    CENTRE_MASK_BINS,
    DEFAULT_SEQ_LENGTH,
    parse_vcf,
)
from alphagenome_tf.vep.base import (
    BaseAlphaGenomePredictor,
    load_base_model,
    load_base_target_metadata,
)


DEFAULT_BASE_TARGETS_CSV = Path('data/base_alphagenome_targets.csv')
DEFAULT_MODEL_TARGETS_CSV = Path('data/targets.csv')

def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
      description='Score compact benchmark shards with base AlphaGenome CHIP_TF'
  )
  parser.add_argument('--benchmark_labels', type=Path, required=True)
  parser.add_argument('--vcf', type=Path, required=True)
  parser.add_argument('--fasta', type=Path, required=True)
  parser.add_argument('--output_dir', type=Path, required=True)
  parser.add_argument(
      '--model_targets_csv', type=Path, default=DEFAULT_MODEL_TARGETS_CSV
  )
  parser.add_argument(
      '--base_targets_csv', type=Path, default=DEFAULT_BASE_TARGETS_CSV
  )
  parser.add_argument('--base_checkpoint_path', type=Path, default=None)
  parser.add_argument('--batch_size', type=int, default=8)
  parser.add_argument('--seq_length', type=int, default=DEFAULT_SEQ_LENGTH)
  parser.add_argument('--centre_mask_bins', type=int, default=CENTRE_MASK_BINS)
  parser.add_argument('--start_idx', type=int, default=None)
  parser.add_argument('--stop_idx', type=int, default=None)
  parser.add_argument('--checkpoint_interval', type=int, default=2000)
  return parser


def _validate_args(args: argparse.Namespace) -> None:
  if args.start_idx is not None and args.start_idx < 0:
    raise ValueError(f'start_idx must be non-negative, got {args.start_idx}')
  start_idx = args.start_idx or 0
  if args.stop_idx is not None and args.stop_idx <= start_idx:
    raise ValueError('stop_idx must be greater than start_idx')
  if args.batch_size <= 0:
    raise ValueError('batch_size must be positive')
  if args.seq_length <= 0 or args.seq_length % 128:
    raise ValueError('seq_length must be positive and divisible by 128')
  if args.centre_mask_bins <= 0:
    raise ValueError('centre_mask_bins must be positive')
  if args.checkpoint_interval <= 0:
    raise ValueError('checkpoint_interval must be positive')
  for path in (
      args.benchmark_labels,
      args.vcf,
      args.fasta,
      args.model_targets_csv,
      args.base_targets_csv,
  ):
    if not path.exists():
      raise FileNotFoundError(path)
  if (
      args.base_checkpoint_path is not None
      and not args.base_checkpoint_path.exists()
  ):
    raise FileNotFoundError(args.base_checkpoint_path)


def _checkpoint_slices(
    n_snps: int, checkpoint_interval: int
) -> list[tuple[int, int]]:
  return [
      (start, min(start + checkpoint_interval, n_snps))
      for start in range(0, n_snps, checkpoint_interval)
  ]


def _labels_for_snps(
    labels: pd.DataFrame,
    label_rows_by_key: dict[tuple[str, int, str, str], np.ndarray],
    snps,
) -> pd.DataFrame:
  row_indices = []
  for snp in snps:
    key = (snp.chrom, snp.pos, snp.ref_allele, snp.alt_allele)
    if key not in label_rows_by_key:
      raise ValueError(f'scored allele is absent from benchmark labels: {key}')
    row_indices.extend(label_rows_by_key[key])
  return labels.iloc[row_indices]


def _validate_completed_checkpoint(
    path: Path, expected_labels: pd.DataFrame
) -> None:
  try:
    predictions = normalise_keys(pd.read_csv(path), path)
  except Exception as error:
    raise ValueError(f'invalid checkpoint {path}: could not read CSV') from error
  required = {'benchmark_row', *KEY_COLUMNS, *SUMMARY_COLUMNS}
  missing = required - set(predictions)
  if missing:
    raise ValueError(
        f'invalid checkpoint {path}: missing columns '
        f'{", ".join(sorted(missing))}'
    )
  actual_rows = pd.to_numeric(
      predictions['benchmark_row'], errors='raise'
  ).to_numpy()
  expected_rows = pd.to_numeric(
      expected_labels['benchmark_row'], errors='raise'
  ).to_numpy()
  actual_keys = dict(
      zip(
          actual_rows,
          predictions[KEY_COLUMNS].itertuples(index=False, name=None),
      )
  )
  expected_keys = dict(
      zip(
          expected_rows,
          expected_labels[KEY_COLUMNS].itertuples(index=False, name=None),
      )
  )
  if (
      len(actual_keys) != len(actual_rows)
      or len(expected_keys) != len(expected_rows)
      or actual_keys != expected_keys
  ):
    raise ValueError(
        f'invalid checkpoint {path}: benchmark rows do not match its VCF range'
    )


def main() -> None:
  args = build_parser().parse_args()
  try:
    _validate_args(args)
  except (FileNotFoundError, ValueError) as error:
    print(f'Error: {error}', file=sys.stderr)
    raise SystemExit(1) from error

  automatic_checkpoints = args.start_idx is None and args.stop_idx is None
  start_idx = args.start_idx or 0
  snps = parse_vcf(args.vcf, start_idx=start_idx, stop_idx=args.stop_idx)
  if not snps:
    print('No variants to process.')
    return
  keys = [(snp.chrom, snp.pos, snp.ref_allele, snp.alt_allele) for snp in snps]
  if len(set(keys)) != len(keys):
    print('Error: VCF slice contains duplicate allele keys', file=sys.stderr)
    raise SystemExit(1)

  labels = normalise_keys(
      pd.read_parquet(args.benchmark_labels), args.benchmark_labels
  )
  if 'benchmark_row' not in labels:
    raise ValueError(
        f'{args.benchmark_labels} missing required column: benchmark_row'
    )
  label_rows_by_key = {
      key: indices
      for key, indices in labels.groupby(KEY_COLUMNS, sort=False).indices.items()
  }

  if automatic_checkpoints:
    checkpoints = _checkpoint_slices(len(snps), args.checkpoint_interval)
  else:
    checkpoints = [(0, len(snps))]
  pending = []
  for relative_start, relative_stop in checkpoints:
    absolute_start = start_idx + relative_start
    absolute_stop = start_idx + relative_stop
    output_path = args.output_dir / f'{absolute_start}_{absolute_stop}.csv'
    checkpoint_snps = snps[relative_start:relative_stop]
    checkpoint_labels = _labels_for_snps(
        labels, label_rows_by_key, checkpoint_snps
    )
    if automatic_checkpoints and output_path.exists():
      _validate_completed_checkpoint(output_path, checkpoint_labels)
      print(f'Skipping completed checkpoint {output_path}')
      continue
    if output_path.exists():
      raise FileExistsError(output_path)
    pending.append((output_path, checkpoint_snps, checkpoint_labels))

  if not pending:
    print('All checkpoints are complete.')
    return

  base_targets = load_base_target_metadata(args.base_targets_csv)
  overlap = resolve_base_track_overlap(
      pd.read_csv(args.model_targets_csv), base_targets
  )
  print(
      f'Scoring {len(base_targets)} base tracks; '
      f'{int(overlap.base_mask.sum())} are one-to-one overlaps.'
  )
  predictor = BaseAlphaGenomePredictor(
      model=load_base_model(args.base_checkpoint_path),
      track_indices=base_targets.index.to_numpy(dtype=np.int64),
  )
  masks = base_cell_line_masks(base_targets)
  with pysam.FastaFile(str(args.fasta)) as genome:
    for output_path, checkpoint_snps, checkpoint_labels in pending:
      predictions = score_benchmark_predictions(
          predictor,
          checkpoint_snps,
          genome,
          checkpoint_labels,
          masks,
          batch_size=args.batch_size,
          seq_length=args.seq_length,
          centre_mask_bins=args.centre_mask_bins,
          overlap_mask=overlap.base_mask,
          target_index_map=overlap.base_target_index_by_model_target,
      )
      write_prediction_shard(output_path, predictions)
      print(f'Wrote {len(predictions)} benchmark rows to {output_path}')


if __name__ == '__main__':
  main()
