"""Tests for resumable base benchmark prediction scoring."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from alphagenome_tf.benchmarking.predictions import (
    SUMMARY_COLUMNS,
    write_prediction_shard,
)
from alphagenome_tf.scripts.base_alphagenome import score_base_benchmark_predictions as module
from alphagenome_tf.vep.variants import SNP


def _labels() -> pd.DataFrame:
  return pd.DataFrame({
      'benchmark_row': [0, 1, 2],
      'benchmark': ['test', 'test', 'test'],
      'chrom': ['chr1', 'chr1', 'chr1'],
      'pos': [10, 20, 30],
      'ref': ['A', 'C', 'G'],
      'alt': ['G', 'T', 'A'],
  })


def _predictions(labels: pd.DataFrame) -> pd.DataFrame:
  predictions = labels.copy()
  for column in SUMMARY_COLUMNS:
    predictions[column] = 0.0
  return predictions


def test_checkpoint_defaults_and_slices():
  parser = module.build_parser()
  args = parser.parse_args([
      '--benchmark_labels', 'labels.parquet',
      '--vcf', 'variants.vcf',
      '--fasta', 'genome.fa',
      '--output_dir', 'predictions',
  ])

  assert args.start_idx is None
  assert args.stop_idx is None
  assert args.checkpoint_interval == 2000
  assert module._checkpoint_slices(4500, 2000) == [
      (0, 2000), (2000, 4000), (4000, 4500)
  ]


def test_completed_checkpoint_requires_matching_rows_and_keys(tmp_path):
  labels = _labels().iloc[:2]
  path = tmp_path / '0_2.csv'
  write_prediction_shard(path, _predictions(labels))

  module._validate_completed_checkpoint(path, labels)
  wrong_labels = labels.copy()
  wrong_labels.loc[0, 'pos'] = 11
  with pytest.raises(ValueError, match='benchmark rows do not match'):
    module._validate_completed_checkpoint(path, wrong_labels)


def test_no_range_mode_skips_completed_checkpoint(monkeypatch, tmp_path):
  labels = _labels()
  labels_path = tmp_path / 'labels.parquet'
  labels.to_parquet(labels_path, index=False)
  vcf_path = tmp_path / 'variants.vcf'
  fasta_path = tmp_path / 'genome.fa'
  model_targets_path = tmp_path / 'model_targets.csv'
  base_targets_path = tmp_path / 'base_targets.csv'
  for path in (vcf_path, fasta_path, model_targets_path, base_targets_path):
    path.touch()
  output_dir = tmp_path / 'predictions'
  output_dir.mkdir()
  write_prediction_shard(output_dir / '0_2.csv', _predictions(labels.iloc[:2]))

  snps = [
      SNP('chr1', 10, 'one', 'A', 'G'),
      SNP('chr1', 20, 'two', 'C', 'T'),
      SNP('chr1', 30, 'three', 'G', 'A'),
  ]
  scored_sizes = []

  class _FastaFile:

    def __init__(self, _path):
      pass

    def __enter__(self):
      return self

    def __exit__(self, *_args):
      return False

  def _score(
      _predictor,
      checkpoint_snps,
      _genome,
      checkpoint_labels,
      _masks,
      **_kwargs,
  ):
    scored_sizes.append(len(checkpoint_snps))
    return _predictions(checkpoint_labels)

  base_targets = pd.DataFrame(index=pd.Index([0]))
  read_csv = pd.read_csv
  monkeypatch.setattr(module, 'parse_vcf', lambda *_args, **_kwargs: snps)
  monkeypatch.setattr(
      module, 'load_base_target_metadata', lambda _path: base_targets
  )
  monkeypatch.setattr(
      module,
      'resolve_base_track_overlap',
      lambda *_args: SimpleNamespace(
          base_mask=np.array([True]),
          base_target_index_by_model_target={},
      ),
  )
  monkeypatch.setattr(
      module.pd,
      'read_csv',
      lambda path: (
          pd.DataFrame() if path == model_targets_path else read_csv(path)
      ),
  )
  monkeypatch.setattr(module, 'load_base_model', lambda _path: object())
  monkeypatch.setattr(
      module, 'BaseAlphaGenomePredictor', lambda **_kwargs: object()
  )
  monkeypatch.setattr(
      module, 'base_cell_line_masks', lambda _targets: {'test': np.array([True])}
  )
  monkeypatch.setattr(module.pysam, 'FastaFile', _FastaFile)
  monkeypatch.setattr(module, 'score_benchmark_predictions', _score)
  monkeypatch.setattr(
      'sys.argv',
      [
          'score_base_benchmark_predictions',
          '--benchmark_labels', str(labels_path),
          '--vcf', str(vcf_path),
          '--fasta', str(fasta_path),
          '--model_targets_csv', str(model_targets_path),
          '--base_targets_csv', str(base_targets_path),
          '--output_dir', str(output_dir),
          '--checkpoint_interval', '2',
      ],
  )

  module.main()

  assert scored_sizes == [1]
  assert (output_dir / '2_3.csv').is_file()
  assert not list(output_dir.glob('*.tmp'))
