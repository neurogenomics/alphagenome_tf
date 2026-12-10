"""Tests for compact benchmark predictions and metric helpers."""

import numpy as np
import pandas as pd
import pytest

from alphagenome_tf.benchmarking.benchmark_set import prepare_benchmark_set
from alphagenome_tf.benchmarking.overlap import resolve_base_track_overlap
from alphagenome_tf.benchmarking.evaluate import (
    add_fold_labels,
    compute_metric_deltas,
    compute_metrics,
    match_negatives_by_coverage,
    merge_intervals,
)
from alphagenome_tf.benchmarking.predictions import (
    SUMMARY_COLUMNS,
    concatenate_prediction_shards,
    expand_prediction_rows,
    load_cell_line_masks,
    summarise_lfc,
    write_prediction_shard,
)
from alphagenome_tf.scripts import score_benchmark_predictions as score_module
from alphagenome_tf.vep.variants import SNP


def _labels():
  return pd.DataFrame({
      'benchmark_row': [0, 1, 2],
      'benchmark': ['adastra', 'adastra_cltf', 'adastra_cltf'],
      'cell_line': ['HepG2', 'K562', 'K562'],
      'chrom': ['chr1', 'chr1', 'chr2'],
      'pos': [10, 10, 20],
      'ref': ['A', 'A', 'C'],
      'alt': ['G', 'G', 'T'],
      'is_positive': [True, True, True],
      'effect_size': [1.0, -1.0, 0.5],
      'coverage': [10.0, 20.0, 30.0],
      'target_index': [np.nan, 1, 2],
  })


def _masks():
  return {
      'HepG2': np.array([True, False, True]),
      'K562': np.array([False, True, False]),
  }


def test_merge_intervals_and_fold_labels():
  merged = merge_intervals([('chr1', -10, 100), ('chr1', 100, 200)])
  assert merged == {'chr1': [(0, 200)]}
  frame = pd.DataFrame({'chrom': ['chr1', 'chr2'], 'pos': [100, 10]})
  out = add_fold_labels(frame, {'train': merged, 'test': {}})
  assert out['in_train'].tolist() == [True, False]
  assert out['in_test'].tolist() == [False, False]
  assert out['in_valid'].tolist() == [False, False]
  assert 'in_train' not in frame


def test_match_negatives_by_coverage_uses_nearest_without_replacement():
  frame = pd.DataFrame({
      'is_positive': [True, True, False, False, False],
      'coverage': [100.0, 500.0, 98.0, 480.0, 5000.0],
  })
  out = match_negatives_by_coverage(frame, rng=np.random.default_rng(0))
  assert sorted(out.loc[~out['is_positive'], 'coverage']) == [98.0, 480.0]
  assert out.loc[~out['is_positive'], 'coverage_match_distance'].tolist() == [2.0, 20.0]
  assert out.attrs['coverage_match']['n_matched'] == 2


def test_match_negatives_by_coverage_can_require_local_twofold_pairs():
  frame = pd.DataFrame({
      'chrom': ['chr1', 'chr1', 'chr1', 'chr1', 'chr1', 'chr1', 'chr1',
                'chr1', 'chr2'],
      'pos': [100, 20_000, 40_000, 180, 5_000, 20_100, 20_150, 39_000,
              40_000],
      'is_positive': [True, True, True, False, False, False, False, False,
                      False],
      'coverage': [100.0, 300.0, 100.0, 110.0, 101.0, 400.0, 350.0,
                   300.0, 100.0],
  })

  out = match_negatives_by_coverage(
      frame,
      rng=np.random.default_rng(0),
      max_genomic_distance=10_000,
      max_coverage_ratio=2.0,
  )

  assert out.loc[out['is_positive'], 'pos'].tolist() == [100, 20_000]
  assert out.loc[~out['is_positive'], 'pos'].tolist() == [5_000, 20_150]
  assert out.loc[
      ~out['is_positive'], 'coverage_match_distance'
  ].tolist() == [1.0, 50.0]
  assert out.attrs['coverage_match']['n_requested'] == 3
  assert out.attrs['coverage_match']['n_matched'] == 2


def test_summarise_lfc_and_target_expansion():
  out = summarise_lfc(
      np.array([3.0, -4.0, 0.2]), _masks(), np.array([True, True, False])
  )
  assert out['max_abs_lfc_all'] == pytest.approx(4.0)
  assert out['max_abs_lfc_overlap'] == pytest.approx(4.0)
  assert out['l2_cell_HepG2'] == pytest.approx(np.sqrt(9.04))
  assert out['l2_overlap_cell_HepG2'] == pytest.approx(3.0)
  rows = expand_prediction_rows(
      [('chr1', 10, 'A', 'G'), ('chr2', 20, 'C', 'T')],
      np.array([[3.0, -4.0, 0.2], [0.1, 0.2, -5.0]]),
      _labels(),
      _masks(),
  )
  assert rows['benchmark_row'].tolist() == [0, 1, 2]
  assert pd.isna(rows.loc[0, 'signed_lfc_target'])
  assert rows.loc[1, 'signed_lfc_target'] == pytest.approx(-4.0)
  assert rows.loc[2, 'abs_lfc_target'] == pytest.approx(5.0)


def test_base_overlap_prefers_unmodified_base_track():
  model = pd.DataFrame({
      'index': [0, 1, 2],
      'cell_type': ['hepg2', 'hepg2', 'k562'],
      'TF': ['A', 'B', 'C'],
  })
  base = pd.DataFrame(
      {
          'biosample_name': ['HepG2', 'HepG2', 'HepG2', 'K562'],
          'transcription_factor': ['A', 'A', 'B', 'C'],
          'genetically_modified': [True, False, True, True],
      },
      index=pd.Index([20, 21, 22, 23], name='track_index'),
  )

  overlap = resolve_base_track_overlap(model, base)

  assert overlap.model_mask.tolist() == [True, True, True]
  assert overlap.base_mask.tolist() == [False, True, True, True]
  assert overlap.base_target_index_by_model_target == {0: 1, 1: 2, 2: 3}
  assert overlap.selected['base_track_index'].tolist() == [21, 22, 23]


def test_target_index_map_uses_base_prediction_vector_positions():
  labels = _labels().iloc[[1, 2]].copy()

  rows = expand_prediction_rows(
      [('chr1', 10, 'A', 'G'), ('chr2', 20, 'C', 'T')],
      np.array([[2.0, 7.0, 11.0], [3.0, 5.0, 13.0]]),
      labels,
      _masks(),
      target_index_map={1: 2},
  )

  assert rows['signed_lfc_target'].iloc[0] == pytest.approx(11.0)
  assert pd.isna(rows['signed_lfc_target'].iloc[1])


def test_direct_scorer_reduces_lfcs_before_writing(monkeypatch):
  class Predictor:
    def predict_with_rc(self, sequences):
      out = np.zeros((len(sequences), 3, 8), dtype=np.float32)
      for index, sequence in enumerate(sequences):
        out[index, :, :4] = sequence[0, 0] * np.array([[1.0], [2.0], [3.0]])
      return out

  def fake_prepare(snp, _genome, *, seq_length):
    del seq_length
    ref = np.zeros((16, 4), dtype=np.float32)
    alt = np.zeros((16, 4), dtype=np.float32)
    alt[0, 0] = 1.0 if snp.snp_id == 'first' else 2.0
    return ref, alt, 0

  monkeypatch.setattr(score_module, 'prepare_sequences', fake_prepare)
  rows = score_module.score_benchmark_predictions(
      Predictor(),
      [SNP('chr1', 10, 'first', 'A', 'G'), SNP('chr2', 20, 'second', 'C', 'T')],
      object(),
      _labels(),
      _masks(),
      batch_size=2,
      seq_length=16,
      centre_mask_bins=4,
  )
  assert len(rows) == 3
  assert set(SUMMARY_COLUMNS) <= set(rows)
  assert rows.loc[1, 'signed_lfc_target'] == pytest.approx(np.log2(9.0))


def test_load_cell_line_masks_requires_prediction_order(tmp_path):
  targets = tmp_path / 'targets.csv'
  pd.DataFrame({
      'index': [0, 1, 2],
      'cell_type': ['hepg2', 'k562', 'hepg2'],
      'TF': ['A', 'B', 'C'],
  }).to_csv(targets, index=False)
  masks = load_cell_line_masks(targets)
  assert masks['HepG2'].tolist() == [True, False, True]
  bad = tmp_path / 'bad.csv'
  pd.DataFrame({
      'index': [1, 0], 'cell_type': ['hepg2', 'k562'], 'TF': ['A', 'B'],
  }).to_csv(bad, index=False)
  with pytest.raises(ValueError, match='prediction-vector order'):
    load_cell_line_masks(bad)


def test_prepare_benchmark_set_defaults_to_all_selected_inputs(tmp_path):
  labels_dir = tmp_path / 'labels'
  labels_dir.mkdir()
  for benchmark in ('adastra', 'adastra_cltf', 'raqtl', 'encode_mpra'):
    pd.DataFrame({
        'benchmark': [benchmark], 'cell_line': ['HepG2'],
        'chrom': ['chr1'], 'pos': [10], 'ref': ['a'], 'alt': ['g'],
        'is_positive': [True], 'coverage': [10.0], 'active_element': [True],
    }).to_parquet(labels_dir / f'{benchmark}.parquet')
  fai = tmp_path / 'genome.fa.fai'
  fai.write_text('chr1\t1000\t0\t0\t0\n')
  summary = prepare_benchmark_set(labels_dir, tmp_path / 'benchmark_set', fai)
  assert summary['n_label_rows'] == 4
  assert summary['n_unique_alleles'] == 1
  labels = pd.read_parquet(tmp_path / 'benchmark_set' / 'benchmark_labels.parquet')
  assert labels['benchmark_row'].tolist() == [0, 1, 2, 3]
  records = [
      line for line in (
          tmp_path / 'benchmark_set' / 'benchmark_variants.vcf'
      ).read_text().splitlines()
      if not line.startswith('#')
  ]
  assert records == ['chr1\t10\tchr1:10:A:G\tA\tG\t.\t.\t.']


def test_prepare_benchmark_set_drops_multiallelic_labels(tmp_path, caplog):
  labels_dir = tmp_path / 'labels'
  labels_dir.mkdir()
  pd.DataFrame({
      'benchmark': ['raqtl', 'raqtl'],
      'cell_line': ['HepG2', 'HepG2'],
      'chrom': ['chr1', 'chr1'],
      'pos': [10, 20],
      'ref': ['A', 'C'],
      'alt': ['G', 'T,A'],
  }).to_parquet(labels_dir / 'raqtl.parquet')
  fai = tmp_path / 'genome.fa.fai'
  fai.write_text('chr1\t1000\t0\t0\t0\n')

  summary = prepare_benchmark_set(
      labels_dir, tmp_path / 'benchmark_set', fai, benchmarks=('raqtl',)
  )

  assert summary['n_label_rows'] == 1
  assert 'dropping 1 invalid or non-biallelic rows' in caplog.text


def test_prepare_benchmark_set_matches_adastra_within_model_split(
    tmp_path, monkeypatch
):
  import alphagenome_tf.benchmarking.benchmark_set as benchmark_set

  labels_dir = tmp_path / 'labels'
  labels_dir.mkdir()
  pd.DataFrame({
      'benchmark': ['adastra', 'adastra', 'adastra'],
      'cell_line': ['HepG2', 'HepG2', 'HepG2'],
      'chrom': ['chr1', 'chr1', 'chr1'],
      'pos': [150, 151, 50],
      'ref': ['A', 'A', 'A'],
      'alt': ['G', 'C', 'T'],
      'is_positive': [True, False, False],
      'coverage': [100.0, 110.0, 100.0],
  }).to_parquet(labels_dir / 'adastra.parquet')
  fai = tmp_path / 'genome.fa.fai'
  fai.write_text('chr1\t1000\t0\t0\t0\n')
  monkeypatch.setattr(
      benchmark_set,
      'load_fold_intervals',
      lambda fold: {
          'train': {'chr1': [(0, 100)]},
          'test': {'chr1': [(100, 200)]},
          'valid': {},
      },
  )

  prepare_benchmark_set(
      labels_dir, tmp_path / 'benchmark_set', fai, benchmarks=('adastra',)
  )
  labels = pd.read_parquet(tmp_path / 'benchmark_set' / 'benchmark_labels.parquet')
  assert labels['pos'].tolist() == [150, 151]
  assert labels['benchmark_split'].tolist() == ['test', 'test']
  assert labels['benchmark_selection'].eq(
      'coverage_matched_within_split'
  ).all()


def test_assign_splits_keeps_test_valid_overlap_distinct():
  from alphagenome_tf.benchmarking.benchmark_set import _assign_splits

  labels = pd.DataFrame({
      'in_train': [True, False, False, False, False],
      'in_test': [False, True, False, True, False],
      'in_valid': [False, False, True, True, False],
  })
  assert _assign_splits(labels).tolist() == [
      'train', 'test', 'valid', 'test_valid', 'outside',
  ]


def test_prepare_benchmark_set_keeps_only_active_mpra_rows(tmp_path):
  labels_dir = tmp_path / 'labels'
  labels_dir.mkdir()
  pd.DataFrame({
      'benchmark': ['encode_mpra', 'encode_mpra'],
      'cell_line': ['HepG2', 'HepG2'],
      'chrom': ['chr1', 'chr1'],
      'pos': [10, 20],
      'ref': ['A', 'C'],
      'alt': ['G', 'T'],
      'active_element': [True, False],
  }).to_parquet(labels_dir / 'encode_mpra.parquet')
  fai = tmp_path / 'genome.fa.fai'
  fai.write_text('chr1\t1000\t0\t0\t0\n')

  prepare_benchmark_set(
      labels_dir, tmp_path / 'benchmark_set', fai, benchmarks=('encode_mpra',)
  )
  labels = pd.read_parquet(tmp_path / 'benchmark_set' / 'benchmark_labels.parquet')
  assert labels['pos'].tolist() == [10]
  assert labels['benchmark_selection'].tolist() == ['active_element']


def test_concatenate_prediction_shards_validates_complete_benchmark_set(tmp_path):
  labels = _labels()
  labels_path = tmp_path / 'benchmark_labels.parquet'
  labels.to_parquet(labels_path, index=False)
  predictions = expand_prediction_rows(
      [('chr1', 10, 'A', 'G'), ('chr2', 20, 'C', 'T')],
      np.array([[1.0, -2.0, 0.5], [0.2, 0.1, -3.0]]), labels, _masks(),
  )
  first = tmp_path / '0_1.csv'
  second = tmp_path / '1_2.csv'
  write_prediction_shard(first, predictions.iloc[:2])
  write_prediction_shard(second, predictions.iloc[2:])
  output = tmp_path / 'predictions.csv'
  result = concatenate_prediction_shards([first, second], labels_path, output)
  assert result['n_prediction_rows'] == 3
  assert pd.read_csv(output)['benchmark_row'].tolist() == [0, 1, 2]
  assert result['n_unique_alleles'] == 2


def test_metrics_and_paired_delta():
  rng = np.random.default_rng(2)
  frame = pd.DataFrame({
      'is_positive': [True] * 20 + [False] * 20,
      'effect_size': [2.0] * 20 + [0.1] * 20,
      'coverage': np.linspace(1, 100, 40),
      'model': [1.0] * 20 + [0.1] * 20,
      'baseline': [0.5] * 40,
      'signed': [1.0] * 20 + [0.1] * 20,
  })
  metrics = compute_metrics(
      frame, summaries=['model'], signed_summary='signed', include_auprc=True,
      n_boot=20, rng=rng,
  )
  assert {'auroc', 'auprc', 'spearman_all', 'sign_concordance'} <= set(metrics['metric'])
  delta = compute_metric_deltas(
      frame, first_summary='model', second_summary='baseline', n_boot=20, rng=rng
  )
  assert delta.loc[delta['metric'] == 'auroc_delta', 'value'].iloc[0] == pytest.approx(0.5)


def test_metrics_can_compute_signed_spearman_for_positives():
  rng = np.random.default_rng(2)
  frame = pd.DataFrame({
      'is_positive': [True, True, True, False],
      'effect_size': [-3.0, -1.0, 2.0, 0.0],
      'target_score': [-4.0, -2.0, 1.0, 0.0],
  })

  metrics = compute_metrics(
      frame,
      summaries=['target_score'],
      signed_summary='target_score',
      include_signed_spearman=True,
      include_auprc=False,
      n_boot=20,
      rng=rng,
  )

  signed = metrics.loc[
      metrics['metric'] == 'spearman_signed_positives'
  ].iloc[0]
  assert signed['summary'] == 'target_score'
  assert signed['value'] == pytest.approx(1.0)
  assert signed['n_used'] == 3
