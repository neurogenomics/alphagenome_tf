"""Unit tests for the three benchmark source loaders."""

import gzip

import pandas as pd
import pytest

from alphagenome_tf.benchmarking.sources import (
  LABEL_COLUMNS,
  load_adastra,
  load_adastra_cltf,
)

ADASTRA_HEADER = (
    '#chr\tstart\tend\tID\tref\talt\trepeat_type\tmean_BAD\t'
    'mean_SNP_per_segment\tn_aggregated\ttotal_cover\tes_mean_ref\t'
    'es_mean_alt\tfdrp_bh_ref\tfdrp_bh_alt\n'
)


def _adastra_row(pos, rsid, es_ref, es_alt, fdr_ref, fdr_alt, cover=100):
  return (
      f'chr1\t{pos - 1}\t{pos}\t{rsid}\tA\tG\tNone\t1.0\t500.0\t5\t{cover}\t'
      f'{es_ref}\t{es_alt}\t{fdr_ref}\t{fdr_alt}\n'
  )


@pytest.fixture(name='adastra_dir')
def fixture_adastra_dir(tmp_path):
  cl = tmp_path / 'CL'
  cl.mkdir()
  # Alt-preferring ASB, ref-preferring ASB, and a non-significant variant.
  (cl / 'K562__myelogenous_leukemia_.tsv').write_text(
      ADASTRA_HEADER
      + _adastra_row(1000, 'rs1', -0.5, 1.8, 1.0, 0.001)
      + _adastra_row(2000, 'rs2', 2.2, -0.3, 0.002, 1.0)
      + _adastra_row(3000, 'rs3', 0.1, 0.1, 0.9, 0.8, cover=40)
  )
  (cl / 'HepG2__hepatoblastoma_.tsv').write_text(
      ADASTRA_HEADER + _adastra_row(4000, 'rs4', -0.2, 0.9, 1.0, 0.01)
  )
  return tmp_path


def test_load_adastra_returns_exact_label_columns(adastra_dir):
  out = load_adastra(adastra_dir)
  assert list(out.columns) == LABEL_COLUMNS


def test_load_adastra_reads_both_cell_lines_with_capitalised_names(adastra_dir):
  out = load_adastra(adastra_dir)
  assert sorted(out['cell_line'].unique()) == ['HepG2', 'K562']
  assert (out['benchmark'] == 'adastra').all()


def test_load_adastra_uses_one_based_end_as_position(adastra_dir):
  out = load_adastra(adastra_dir)
  assert sorted(out['pos'].tolist()) == [1000, 2000, 3000, 4000]


def test_load_adastra_calls_positives_at_fdr_threshold(adastra_dir):
  out = load_adastra(adastra_dir, fdr_threshold=0.05).set_index('rsid')
  assert bool(out.loc['rs1', 'is_positive']) is True
  assert bool(out.loc['rs2', 'is_positive']) is True
  assert bool(out.loc['rs3', 'is_positive']) is False


def test_load_adastra_signs_effect_by_preferred_allele(adastra_dir):
  out = load_adastra(adastra_dir).set_index('rsid')
  # rs1 prefers alt (fdrp_bh_alt is smaller) -> +es_mean_alt
  assert out.loc['rs1', 'effect_size'] == pytest.approx(1.8)
  # rs2 prefers ref -> -es_mean_ref, i.e. alt DECREASES signal
  assert out.loc['rs2', 'effect_size'] == pytest.approx(-2.2)


def test_load_adastra_uses_total_cover_as_coverage(adastra_dir):
  out = load_adastra(adastra_dir).set_index('rsid')
  assert out.loc['rs3', 'coverage'] == pytest.approx(40.0)


CLTF_HEADER = (
    '#chr\tpos\tID\tref\talt\ttotal_cover\tes_mean_ref\tes_mean_alt\t'
    'fdrp_bh_ref\tfdrp_bh_alt\n'
)


@pytest.fixture(name='adastra_cltf_inputs')
def fixture_adastra_cltf_inputs(tmp_path):
  data_dir = tmp_path / 'release' / 'data'
  data_dir.mkdir(parents=True)
  (data_dir / 'CTCF_HUMAN@HepG2__hepatoblastoma_.tsv').write_text(
      CLTF_HEADER
      + 'chr1\t1000\trs1\tA\tG\t100\t-0.5\t1.8\t1.0\t0.001\n'
      + 'chr1\t2000\trs2\tA\tG\t100\t2.2\t-0.3\t0.002\t1.0\n'
      + 'chr1\t3000\trs3\tA\tG\t40\t0.1\t0.1\t0.9\t0.8\n'
  )
  (data_dir / 'NOT_A_TARGET_HUMAN@HepG2__hepatoblastoma_.tsv').write_text(
      CLTF_HEADER + 'chr1\t4000\trs4\tA\tG\t100\t-0.5\t1.8\t1.0\t0.001\n'
  )
  targets = tmp_path / 'targets.csv'
  targets.write_text(
      'index,cell_type,TF,file_path\n'
      '0,hepg2,CTCF,/x\n'
      '1,k562,GATA1,/y\n'
  )
  return tmp_path, targets


def test_load_adastra_cltf_keeps_targeted_positive_calls(adastra_cltf_inputs):
  adastra_dir, targets_csv = adastra_cltf_inputs
  out = load_adastra_cltf(adastra_dir, targets_csv)
  assert list(out.columns) == LABEL_COLUMNS + ['target_index', 'target_tf']
  out = out.set_index('rsid')
  assert out.index.tolist() == ['rs1', 'rs2']
  assert (out['benchmark'] == 'adastra_cltf').all()
  assert out['target_index'].tolist() == [0, 0]
  assert out['target_tf'].tolist() == ['CTCF', 'CTCF']
  assert out['effect_size'].tolist() == pytest.approx([2.3, -2.5])


def test_load_adastra_cltf_uses_alt_minus_ref_effect(adastra_cltf_inputs):
  adastra_dir, targets_csv = adastra_cltf_inputs
  out = load_adastra_cltf(adastra_dir, targets_csv).set_index('rsid')

  assert out.loc['rs1', 'effect_size'] == pytest.approx(1.8 - (-0.5))
  assert out.loc['rs2', 'effect_size'] == pytest.approx(-0.3 - 2.2)


def test_load_adastra_cltf_accepts_repository_directory_layout(
    adastra_cltf_inputs,
):
  adastra_dir, targets_csv = adastra_cltf_inputs
  release_data = adastra_dir / 'release' / 'data'
  repository_data = adastra_dir / 'CLTF' / 'data'
  repository_data.parent.mkdir()
  release_data.rename(repository_data)

  out = load_adastra_cltf(adastra_dir, targets_csv)

  assert out['rsid'].tolist() == ['rs1', 'rs2']


RAQTL_HEADER = (
    'chr\tSNP_ID\tSNPabspos\tref.element.count\talt.element.count\t'
    '{c}.ref.mean\t{c}.alt.mean\t{c}.wilcox.p.value\t'
    '{c}.wilcox.p.value.random\tref\talt\n'
)


def _raqtl_row(rsid, pos, ref_mean, alt_mean, ref_n=200, alt_n=150):
  return (
      f'chr1\t{rsid}\t{pos}\t{ref_n}\t{alt_n}\t{ref_mean}\t{alt_mean}\t'
      f'1e-20\t0.5\tA\tG\n'
  )


@pytest.fixture(name='raqtl_dir')
def fixture_raqtl_dir(tmp_path):
  for cell in ('hepg2', 'k562'):
    header = RAQTL_HEADER.format(c=cell)
    with gzip.open(
        tmp_path / f'{cell}.sign.id.LP190708.txt.gz', 'wt'
    ) as handle:
      handle.write(header)
      handle.write(_raqtl_row(f'rs{cell}1', 1000, 1.0, 16.0))
      handle.write(_raqtl_row(f'rs{cell}2', 2000, 8.0, 1.0))
    with gzip.open(
        tmp_path / f'{cell}.matched.control.LP190708.txt.gz', 'wt'
    ) as handle:
      handle.write(header)
      handle.write(_raqtl_row(f'rs{cell}c', 3000, 4.0, 4.2))
  return tmp_path


def test_load_raqtl_returns_exact_label_columns(raqtl_dir):
  from alphagenome_tf.benchmarking.sources import load_raqtl

  out = load_raqtl(raqtl_dir)
  assert list(out.columns) == LABEL_COLUMNS


def test_load_raqtl_labels_positives_and_matched_controls(raqtl_dir):
  from alphagenome_tf.benchmarking.sources import load_raqtl

  out = load_raqtl(raqtl_dir)
  hepg2 = out[out['cell_line'] == 'HepG2']
  assert int(hepg2['is_positive'].sum()) == 2
  assert int((~hepg2['is_positive']).sum()) == 1


def test_load_raqtl_effect_is_log2_alt_over_ref(raqtl_dir):
  import numpy as np

  from alphagenome_tf.benchmarking.sources import load_raqtl

  out = load_raqtl(raqtl_dir, pseudocount=0.0).set_index('rsid')
  assert out.loc['rshepg21', 'effect_size'] == pytest.approx(np.log2(16.0))
  assert out.loc['rshepg22', 'effect_size'] == pytest.approx(np.log2(1 / 8))


def test_load_raqtl_coverage_sums_element_counts(raqtl_dir):
  from alphagenome_tf.benchmarking.sources import load_raqtl

  out = load_raqtl(raqtl_dir).set_index('rsid')
  assert out.loc['rshepg21', 'coverage'] == pytest.approx(350.0)


def test_load_raqtl_keeps_hg19_positions(raqtl_dir):
  from alphagenome_tf.benchmarking.sources import load_raqtl

  out = load_raqtl(raqtl_dir)
  assert sorted(out[out['cell_line'] == 'K562']['pos']) == [1000, 2000, 3000]


MPRA_COLUMNS = [
    'ID', 'comb', 'SNP', 'chr', 'pos', 'ref_allele', 'alt_allele', 'allele',
    'window', 'strand', 'haplotype', 'A_Ctrl_Mean', 'A_Exp_Mean', 'A_log2FC',
    'A_log2FC_SE', 'A_logP', 'A_logPadj_BH', 'A_logPadj_BF', 'B_Ctrl_Mean',
    'B_Exp_Mean', 'B_log2FC', 'B_log2FC_SE', 'B_logP', 'B_logPadj_BH',
    'B_logPadj_BF', 'Log2Skew', 'Skew_SE', 'skewStat', 'Skew_logP',
    'Skew_logFDR', 'Skew_logFDR_act',
]


def _mpra_frame(rows):
  """rows: (pos, log2skew, skew_log_fdr_act, a_ctrl, b_ctrl)."""
  records = []
  for pos, skew, fdr_act, a_ctrl, b_ctrl in rows:
    rec = {col: 0.0 for col in MPRA_COLUMNS}
    rec.update({
        'ID': f'1:{pos}:A:G:R:wC',
        'comb': f'1:{pos}:A:G_center_fwd_ref',
        'SNP': f'1:{pos}:A:G',
        'chr': '1',
        'pos': pos,
        'ref_allele': 'A',
        'alt_allele': 'G',
        'allele': 'ref',
        'window': 'center',
        'strand': 'fwd',
        'haplotype': 'ref',
        'A_Ctrl_Mean': a_ctrl,
        'B_Ctrl_Mean': b_ctrl,
        'Log2Skew': skew,
        'Skew_logFDR_act': fdr_act,
    })
    records.append(rec)
  return pd.DataFrame(records)[MPRA_COLUMNS]


@pytest.fixture(name='mpra_dir')
def fixture_mpra_dir(tmp_path, monkeypatch):
  import alphagenome_tf.benchmarking.sources as sources

  # Library 1: low coverage. Library 2: high coverage, opposite emVar call at
  # the shared variant, so the coverage tie-break is observable.
  _mpra_frame([
      (1000, 1.5, 2.0, 100.0, 100.0),
      (2000, -0.4, 'NA', 50.0, 50.0),
  ]).to_csv(tmp_path / 'ENCFF000AAA.tsv', sep='\t', index=False)
  _mpra_frame([
      (1000, 0.2, 0.1, 900.0, 900.0),
  ]).to_csv(tmp_path / 'ENCFF000BBB.tsv', sep='\t', index=False)
  _mpra_frame([
      (5000, 2.5, 3.0, 400.0, 400.0),
  ]).to_csv(tmp_path / 'ENCFF000CCC.tsv', sep='\t', index=False)

  monkeypatch.setattr(
      sources,
      'ENCODE_MPRA_FILES',
      {'HepG2': ['ENCFF000AAA', 'ENCFF000BBB'], 'K562': ['ENCFF000CCC']},
  )
  return tmp_path


def test_load_encode_mpra_returns_label_columns_plus_active_flag(mpra_dir):
  from alphagenome_tf.benchmarking.sources import load_encode_mpra

  out = load_encode_mpra(mpra_dir)
  assert list(out.columns) == LABEL_COLUMNS + ['active_element']


def test_load_encode_mpra_prefixes_chromosome_names(mpra_dir):
  from alphagenome_tf.benchmarking.sources import load_encode_mpra

  out = load_encode_mpra(mpra_dir)
  assert set(out['chrom']) == {'chr1'}


def test_load_encode_mpra_deduplicates_by_highest_coverage(mpra_dir):
  from alphagenome_tf.benchmarking.sources import load_encode_mpra

  out = load_encode_mpra(mpra_dir)
  hepg2 = out[out['cell_line'] == 'HepG2'].set_index('pos')
  assert len(hepg2) == 2
  # The 1800-coverage library wins over the 200-coverage one, so the variant
  # is NOT an emVar and its effect size comes from the deeper library.
  assert hepg2.loc[1000, 'coverage'] == pytest.approx(1800.0)
  assert hepg2.loc[1000, 'effect_size'] == pytest.approx(0.2)
  assert bool(hepg2.loc[1000, 'is_positive']) is False


def test_load_encode_mpra_marks_inactive_elements(mpra_dir):
  from alphagenome_tf.benchmarking.sources import load_encode_mpra

  out = load_encode_mpra(mpra_dir)
  hepg2 = out[out['cell_line'] == 'HepG2'].set_index('pos')
  # Skew_logFDR_act is NA when the element was not active.
  assert bool(hepg2.loc[2000, 'active_element']) is False
  assert bool(hepg2.loc[2000, 'is_positive']) is False


def test_load_encode_mpra_calls_emvars_above_threshold(mpra_dir):
  from alphagenome_tf.benchmarking.sources import load_encode_mpra

  out = load_encode_mpra(mpra_dir)
  k562 = out[out['cell_line'] == 'K562'].set_index('pos')
  assert bool(k562.loc[5000, 'is_positive']) is True
  assert k562.loc[5000, 'effect_size'] == pytest.approx(2.5)
