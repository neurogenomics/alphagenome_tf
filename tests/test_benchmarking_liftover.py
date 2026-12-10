"""Unit tests for hg19->hg38 liftover allele reconciliation."""

from pathlib import Path

import pandas as pd
import pytest

from alphagenome_tf.benchmarking.sources import (
  read_lifted_vcf,
  reconcile_alleles,
  write_variant_vcf,
)


@pytest.fixture(name='fai')
def fixture_fai(tmp_path):
  path = tmp_path / 'ref.fa.fai'
  path.write_text('chr1\t248956422\t0\t60\t61\nchr2\t242193529\t0\t60\t61\n')
  return path


def test_reconcile_clean_match_needs_no_negation():
  resolved, negate = reconcile_alleles('chr1:100:A:G', 'A', 'G')
  assert (resolved, negate) == (True, False)


def test_reconcile_swapped_alleles_negates_effect():
  # hg38 reference carries what hg19 called the alt allele.
  resolved, negate = reconcile_alleles('chr1:100:A:G', 'G', 'A')
  assert (resolved, negate) == (True, True)


def test_reconcile_strand_flip_alone_does_not_negate():
  # A/G on the plus strand becomes T/C on the minus strand; alt is still alt.
  resolved, negate = reconcile_alleles('chr1:100:A:G', 'T', 'C')
  assert (resolved, negate) == (True, False)


def test_reconcile_strand_flip_with_swap_negates():
  resolved, negate = reconcile_alleles('chr1:100:A:G', 'C', 'T')
  assert (resolved, negate) == (True, True)


def test_reconcile_unrelated_alleles_is_unresolved():
  resolved, negate = reconcile_alleles('chr1:100:A:G', 'A', 'T')
  assert resolved is False
  assert negate is False


def test_reconcile_palindromic_variant_is_unresolved():
  # A/T is its own reverse complement, so swap and flip are indistinguishable
  # from alleles alone. Without a SWAP tag (tag_swap=None) it stays
  # unresolved.
  resolved, negate = reconcile_alleles('chr1:100:A:T', 'T', 'A', tag_swap=None)
  assert (resolved, negate) == (False, False)


def test_reconcile_palindromic_variant_resolved_by_swap_tag_true():
  resolved, negate = reconcile_alleles('chr1:100:A:T', 'T', 'A', tag_swap=True)
  assert (resolved, negate) == (True, True)


def test_reconcile_palindromic_variant_resolved_by_swap_tag_false():
  resolved, negate = reconcile_alleles(
      'chr1:100:A:T', 'T', 'A', tag_swap=False
  )
  assert (resolved, negate) == (True, False)


def test_reconcile_palindromic_cg_variant_resolved_by_swap_tag_false():
  resolved, negate = reconcile_alleles(
      'chr1:100:C:G', 'G', 'C', tag_swap=False
  )
  assert (resolved, negate) == (True, False)


def test_reconcile_non_palindromic_ignores_swap_tag():
  # Clean allele match on the non-palindromic path must not consult
  # tag_swap even when the tag says a swap happened.
  resolved, negate = reconcile_alleles('chr1:100:A:G', 'A', 'G', tag_swap=True)
  assert (resolved, negate) == (True, False)


def test_write_variant_vcf_is_sorted_and_has_contig_header(fai, tmp_path):
  df = pd.DataFrame({
      'chrom': ['chr2', 'chr1', 'chr1'],
      'pos': [500, 900, 100],
      'ref': ['C', 'A', 'G'],
      'alt': ['T', 'G', 'A'],
  })
  out = tmp_path / 'in.vcf'
  write_variant_vcf(df, out, fai)
  lines = out.read_text().splitlines()
  header = [ln for ln in lines if ln.startswith('##')]
  body = [ln for ln in lines if not ln.startswith('#')]
  assert '##contig=<ID=chr1,length=248956422>' in header
  assert [ln.split('\t')[:2] for ln in body] == [
      ['chr1', '100'], ['chr1', '900'], ['chr2', '500'],
  ]
  assert body[0].split('\t')[2] == 'chr1:100:G:A'


def test_write_variant_vcf_deduplicates_identical_variants(fai, tmp_path):
  df = pd.DataFrame({
      'chrom': ['chr1', 'chr1'],
      'pos': [100, 100],
      'ref': ['G', 'G'],
      'alt': ['A', 'A'],
  })
  out = tmp_path / 'in.vcf'
  write_variant_vcf(df, out, fai)
  body = [ln for ln in out.read_text().splitlines() if not ln.startswith('#')]
  assert len(body) == 1


def test_read_lifted_vcf_parses_key_and_coordinates(tmp_path):
  path = tmp_path / 'out.vcf'
  path.write_text(
      '##fileformat=VCFv4.2\n'
      '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n'
      'chr1\t911428\tchr1:846808:C:T\tC\tT\t.\t.\tSWAP=0\n'
      'chr1\t100200\tchr1:35580:A:G\tG\tA\t.\t.\tSWAP=-1\n'
  )
  out = read_lifted_vcf(path)
  assert out['key'].tolist() == ['chr1:846808:C:T', 'chr1:35580:A:G']
  assert out['pos'].tolist() == [911428, 100200]
  assert out['ref'].tolist() == ['C', 'G']


def test_read_lifted_vcf_parses_tag_swap_from_info(tmp_path):
  path = tmp_path / 'out.vcf'
  path.write_text(
      '##fileformat=VCFv4.2\n'
      '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n'
      'chr1\t100\tchr1:1:A:T\tA\tT\t.\t.\t.\n'
      'chr1\t200\tchr1:2:A:T\tT\tA\t.\t.\tSWAP=1\n'
      'chr1\t300\tchr1:3:A:C\tT\tG\t.\t.\tFLIP\n'
      'chr1\t400\tchr1:4:A:T\tT\tA\t.\t.\tFLIP;SWAP=1\n'
  )
  out = read_lifted_vcf(path)
  assert out['tag_swap'].tolist() == [False, True, False, True]


def test_lift_negates_effect_size_for_swapped_alleles(monkeypatch, fai, tmp_path):
  import alphagenome_tf.benchmarking.sources as sources

  df = pd.DataFrame({
      'chrom': ['chr1', 'chr1'],
      'pos': [100, 200],
      'ref': ['A', 'C'],
      'alt': ['G', 'T'],
      'effect_size': [2.0, 3.0],
  })

  def fake_liftover(in_vcf, out_vcf, **kwargs):
    # chr1:100 lifts cleanly; chr1:200 comes back with alleles swapped.
    Path(out_vcf).write_text(
        '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n'
        'chr1\t1100\tchr1:100:A:G\tA\tG\t.\t.\t.\n'
        'chr1\t1200\tchr1:200:C:T\tT\tC\t.\t.\t.\n'
    )

  monkeypatch.setattr(sources, 'run_bcftools_liftover', fake_liftover)
  out = sources.lift_hg19_to_hg38(
      df,
      hg19_fasta=tmp_path / 'hg19.fa',
      hg38_fasta=tmp_path / 'hg38.fa',
      chain=tmp_path / 'c.chain.gz',
      fai_path=fai,
  )
  by_pos = dict(zip(out['pos'], out['effect_size']))
  assert by_pos[1100] == pytest.approx(2.0)
  assert by_pos[1200] == pytest.approx(-3.0)

  # The returned frame must carry post-liftover chrom/ref/alt, not the
  # hg19 originals, and must not leak any *_hg19/key/negate merge columns.
  by_pos_chrom_ref_alt = {
      row.pos: (row.chrom, row.ref, row.alt) for row in out.itertuples()
  }
  assert by_pos_chrom_ref_alt[1100] == ('chr1', 'A', 'G')
  assert by_pos_chrom_ref_alt[1200] == ('chr1', 'T', 'C')
  assert not any(c.endswith('_hg19') for c in out.columns)
  assert 'key' not in out.columns
  assert 'negate' not in out.columns


def test_lift_preserves_input_column_order(monkeypatch, fai, tmp_path):
  import alphagenome_tf.benchmarking.sources as sources

  # A deliberately non-canonical order, with chrom/pos/ref/alt in the
  # middle rather than adjacent to benchmark/cell_line, plus an extra
  # column beyond LABEL_COLUMNS (as MPRA's active_element is).
  df = pd.DataFrame({
      'benchmark': ['encode_mpra'],
      'cell_line': ['HepG2'],
      'rsid': [''],
      'is_positive': [True],
      'effect_size': [2.0],
      'coverage': [10.0],
      'active_element': [True],
      'chrom': ['chr1'],
      'pos': [100],
      'ref': ['A'],
      'alt': ['G'],
  })

  def fake_liftover(in_vcf, out_vcf, **kwargs):
    Path(out_vcf).write_text(
        '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n'
        'chr1\t1100\tchr1:100:A:G\tA\tG\t.\t.\t.\n'
    )

  monkeypatch.setattr(sources, 'run_bcftools_liftover', fake_liftover)
  out = sources.lift_hg19_to_hg38(
      df,
      hg19_fasta=tmp_path / 'hg19.fa',
      hg38_fasta=tmp_path / 'hg38.fa',
      chain=tmp_path / 'c.chain.gz',
      fai_path=fai,
  )
  assert list(out.columns) == list(df.columns)


def test_lift_raises_when_drop_fraction_exceeds_threshold(
    monkeypatch, fai, tmp_path
):
  import alphagenome_tf.benchmarking.sources as sources

  df = pd.DataFrame({
      'chrom': ['chr1'] * 10,
      'pos': list(range(100, 110)),
      'ref': ['A'] * 10,
      'alt': ['G'] * 10,
      'effect_size': [1.0] * 10,
  })

  def fake_liftover(in_vcf, out_vcf, **kwargs):
    Path(out_vcf).write_text(
        '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n'
        'chr1\t1100\tchr1:100:A:G\tA\tG\t.\t.\t.\n'
    )

  monkeypatch.setattr(sources, 'run_bcftools_liftover', fake_liftover)
  with pytest.raises(RuntimeError, match='dropped'):
    sources.lift_hg19_to_hg38(
        df,
        hg19_fasta=tmp_path / 'hg19.fa',
        hg38_fasta=tmp_path / 'hg38.fa',
        chain=tmp_path / 'c.chain.gz',
        fai_path=fai,
    )


def test_lift_recovers_palindromic_variant_via_swap_tag(
    monkeypatch, fai, tmp_path
):
  import alphagenome_tf.benchmarking.sources as sources

  df = pd.DataFrame({
      'chrom': ['chr1'],
      'pos': [100],
      'ref': ['A'],
      'alt': ['T'],
      'effect_size': [4.0],
  })

  def fake_liftover(in_vcf, out_vcf, **kwargs):
    # Palindromic A/T comes back as T/A with the plugin's SWAP tag set.
    Path(out_vcf).write_text(
        '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n'
        'chr1\t1100\tchr1:100:A:T\tT\tA\t.\t.\tSWAP=1\n'
    )

  monkeypatch.setattr(sources, 'run_bcftools_liftover', fake_liftover)
  out = sources.lift_hg19_to_hg38(
      df,
      hg19_fasta=tmp_path / 'hg19.fa',
      hg38_fasta=tmp_path / 'hg38.fa',
      chain=tmp_path / 'c.chain.gz',
      fai_path=fai,
  )
  assert len(out) == 1
  assert out['effect_size'].iloc[0] == pytest.approx(-4.0)


def test_lift_raises_on_duplicated_lifted_key(monkeypatch, fai, tmp_path):
  import alphagenome_tf.benchmarking.sources as sources

  df = pd.DataFrame({
      'chrom': ['chr1', 'chr1'],
      'pos': [100, 200],
      'ref': ['A', 'C'],
      'alt': ['G', 'T'],
      'effect_size': [1.0, 2.0],
  })

  def fake_liftover(in_vcf, out_vcf, **kwargs):
    # Both hg19 sites collapse onto the same lifted key.
    Path(out_vcf).write_text(
        '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n'
        'chr1\t1100\tchr1:100:A:G\tA\tG\t.\t.\t.\n'
        'chr1\t1100\tchr1:100:A:G\tA\tG\t.\t.\t.\n'
    )

  monkeypatch.setattr(sources, 'run_bcftools_liftover', fake_liftover)
  with pytest.raises(RuntimeError, match='duplicat'):
    sources.lift_hg19_to_hg38(
        df,
        hg19_fasta=tmp_path / 'hg19.fa',
        hg38_fasta=tmp_path / 'hg38.fa',
        chain=tmp_path / 'c.chain.gz',
        fai_path=fai,
    )
