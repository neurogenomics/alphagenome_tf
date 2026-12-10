"""Infer compact benchmark prediction shards without writing score HDF5 files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pysam

from alphagenome_tf.benchmarking.benchmark_set import KEY_COLUMNS, normalise_keys
from alphagenome_tf.benchmarking.overlap import resolve_base_track_overlap
from alphagenome_tf.benchmarking.predictions import (
    expand_prediction_rows,
    load_cell_line_masks,
    write_prediction_shard,
)
from alphagenome_tf.vep import (
    CENTRE_MASK_BINS,
    DEFAULT_MODEL_CROP,
    DEFAULT_RESOLUTION,
    DEFAULT_SEQ_LENGTH,
    load_predictor_from_checkpoint,
    parse_vcf,
    predict_centre_lfc_batch,
    prepare_sequences,
)


DEFAULT_BASE_TARGETS_CSV = Path('data/base_alphagenome_targets.csv')


def score_benchmark_predictions(
    predictor,
    snps,
    genome: pysam.FastaFile,
    labels: pd.DataFrame,
    masks: dict[str, np.ndarray],
    *,
    batch_size: int,
    seq_length: int,
    centre_mask_bins: int,
    overlap_mask: np.ndarray | None = None,
    target_index_map: dict[int, int] | None = None,
) -> pd.DataFrame:
  """Infer a VCF slice and reduce LFCs before they leave the batch."""
  if batch_size <= 0:
    raise ValueError(f'batch_size must be positive, got {batch_size}')
  all_keys = []
  all_lfcs = []
  for start in range(0, len(snps), batch_size):
    batch = snps[start:start + batch_size]
    prepared = [prepare_sequences(snp, genome, seq_length=seq_length) for snp in batch]
    ref_batch = np.stack([item[0] for item in prepared], axis=0)
    alt_batch = np.stack([item[1] for item in prepared], axis=0)
    _, _, lfcs = predict_centre_lfc_batch(
        predictor,
        ref_batch,
        alt_batch,
        np.asarray([item[2] for item in prepared], dtype=np.int64),
        np.asarray([snp.pos for snp in batch], dtype=np.int64),
        model_crop=DEFAULT_MODEL_CROP,
        model_resolution=DEFAULT_RESOLUTION,
        window_bins=centre_mask_bins,
    )
    all_keys.extend(
        (snp.chrom, snp.pos, snp.ref_allele, snp.alt_allele) for snp in batch
    )
    all_lfcs.append(lfcs)
  if not all_lfcs:
    return pd.DataFrame(columns=[*labels.columns])
  return expand_prediction_rows(
      all_keys,
      np.concatenate(all_lfcs, axis=0),
      labels,
      masks,
      overlap_mask=overlap_mask,
      target_index_map=target_index_map,
  )


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
      description='Save scores for VEP benchmarks'
  )
  parser.add_argument('--checkpoint_dir', type=Path, required=True)
  parser.add_argument('--benchmark_labels', type=Path, required=True)
  parser.add_argument('--vcf', type=Path, required=True)
  parser.add_argument('--fasta', type=Path, required=True)
  parser.add_argument('--output_dir', type=Path, required=True)
  parser.add_argument('--targets_csv', type=Path, default=Path("data/targets.csv"))
  parser.add_argument('--base_targets_csv', type=Path, default=DEFAULT_BASE_TARGETS_CSV)
  parser.add_argument('--head_name', type=str, default=None)
  parser.add_argument('--base_checkpoint_path', type=str, default=None)
  parser.add_argument('--base_model_version', type=str, default='all_folds')
  parser.add_argument('--batch_size', type=int, default=8)
  parser.add_argument('--seq_length', type=int, default=DEFAULT_SEQ_LENGTH)
  parser.add_argument('--centre_mask_bins', type=int, default=CENTRE_MASK_BINS)
  parser.add_argument('--start_idx', type=int, default=0)
  parser.add_argument('--stop_idx', type=int, default=None)
  return parser


def _validate_args(args: argparse.Namespace) -> None:
  if args.start_idx < 0:
    raise ValueError(f'start_idx must be non-negative, got {args.start_idx}')
  if args.stop_idx is not None and args.stop_idx <= args.start_idx:
    raise ValueError('stop_idx must be greater than start_idx')
  if args.batch_size <= 0:
    raise ValueError('batch_size must be positive')
  if args.seq_length <= 0 or args.seq_length % DEFAULT_RESOLUTION:
    raise ValueError(f'seq_length must be positive and divisible by {DEFAULT_RESOLUTION}')
  if args.centre_mask_bins <= 0:
    raise ValueError('centre_mask_bins must be positive')
  for path in (
      args.checkpoint_dir,
      args.benchmark_labels,
      args.vcf,
      args.fasta,
      args.targets_csv,
      args.base_targets_csv,
  ):
    if not path.exists():
      raise FileNotFoundError(path)


def main() -> None:
  args = build_parser().parse_args()
  try:
    _validate_args(args)
  except (FileNotFoundError, ValueError) as error:
    print(f'Error: {error}', file=sys.stderr)
    raise SystemExit(1) from error

  snps = parse_vcf(args.vcf, start_idx=args.start_idx, stop_idx=args.stop_idx)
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
  model_targets = pd.read_csv(args.targets_csv)
  base_targets = pd.read_csv(args.base_targets_csv, index_col=0)
  overlap = resolve_base_track_overlap(model_targets, base_targets)
  masks = load_cell_line_masks(args.targets_csv)
  print(
      f'Using {int(overlap.model_mask.sum())} overlapping tracks of '
      f'{len(overlap.model_mask)} fine-tuned tracks.'
  )
  predictor = load_predictor_from_checkpoint(
      args.checkpoint_dir,
      targets_csv=args.targets_csv,
      head_name=args.head_name,
      seq_length=args.seq_length,
      base_model_version=args.base_model_version,
      base_checkpoint_path=args.base_checkpoint_path,
  )
  with pysam.FastaFile(str(args.fasta)) as genome:
    predictions = score_benchmark_predictions(
        predictor,
        snps,
        genome,
        labels,
        masks,
        batch_size=args.batch_size,
        seq_length=args.seq_length,
        centre_mask_bins=args.centre_mask_bins,
        overlap_mask=overlap.model_mask,
    )
  stop_idx = args.start_idx + len(snps)
  output_path = args.output_dir / f'{args.start_idx}_{stop_idx}.csv'
  write_prediction_shard(output_path, predictions)
  print(f'Wrote {len(predictions)} compact predictions to {output_path}')


if __name__ == '__main__':
  main()
