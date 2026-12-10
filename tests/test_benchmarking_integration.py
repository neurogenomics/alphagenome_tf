"""Integration tests against the real benchmark data on disk."""

from pathlib import Path

import pandas as pd
import pytest

DATA = Path('data/benchmarking')
ADASTRA_DIR = DATA / 'ADASTRA'
RAQTL_DIR = DATA / 'raqtl'
MPRA_DIR = DATA / 'encode_mpra'

requires_adastra = pytest.mark.skipif(
    not (ADASTRA_DIR / 'CL').is_dir(), reason='ADASTRA data not present'
)
requires_adastra_cltf = pytest.mark.skipif(
    not any(
        path.is_dir()
        for path in (
            ADASTRA_DIR / 'CLTF' / 'data',
            ADASTRA_DIR / 'release' / 'data',
        )
    ),
    reason='ADASTRA CLTF data not present',
)
requires_raqtl = pytest.mark.skipif(
    not RAQTL_DIR.is_dir(), reason='raQTL data not present'
)
requires_mpra = pytest.mark.skipif(
    not MPRA_DIR.is_dir(), reason='ENCODE MPRA data not present'
)


@requires_adastra
def test_real_adastra_matches_measured_counts():
  from alphagenome_tf.benchmarking import load_adastra

  out = load_adastra(ADASTRA_DIR)
  counts = out.groupby('cell_line').size().to_dict()
  assert counts['K562'] == 327939
  assert counts['HepG2'] == 286296
  positives = out[out['is_positive']].groupby('cell_line').size().to_dict()
  assert positives['K562'] == 27468
  assert positives['HepG2'] == 9580


@requires_adastra_cltf
def test_real_adastra_cltf_matches_model_target_universe():
  from alphagenome_tf.benchmarking import load_adastra_cltf

  out = load_adastra_cltf(ADASTRA_DIR, DATA.parent / 'targets.csv')
  counts = out.groupby('cell_line').size().to_dict()
  assert counts == {'HepG2': 4482, 'K562': 9243}
  assert out['is_positive'].all()
  assert len(out.drop_duplicates(['chrom', 'pos', 'ref', 'alt'])) == 10480


@requires_raqtl
def test_real_raqtl_matches_measured_counts():
  from alphagenome_tf.benchmarking import load_raqtl

  out = load_raqtl(RAQTL_DIR)
  positives = out[out['is_positive']].groupby('cell_line').size().to_dict()
  assert positives['HepG2'] == 14183
  assert positives['K562'] == 19237
  negatives = out[~out['is_positive']].groupby('cell_line').size().to_dict()
  assert negatives['HepG2'] == 14183
  assert negatives['K562'] == 19237


@requires_mpra
def test_real_mpra_variant_counts_are_in_expected_range():
  from alphagenome_tf.benchmarking import load_encode_mpra

  out = load_encode_mpra(MPRA_DIR)
  counts = out.groupby('cell_line').size().to_dict()
  # ~360.6k HepG2 and ~360.4k K562 unique variants after dedup.
  assert 355_000 < counts['HepG2'] < 365_000
  assert 355_000 < counts['K562'] < 365_000
  assert out['active_element'].mean() > 0.3


@requires_raqtl
@requires_mpra
def test_raqtl_and_mpra_agree_on_effect_direction():
  """Two independent reporter assays must agree on which allele wins.

  This is the guard on the shared effect_size sign convention. Measured on
  HepG2: Spearman +0.671 over all shared variants, +0.838 over MPRA emVars.
  """
  from scipy import stats

  from alphagenome_tf.benchmarking import load_encode_mpra, load_raqtl

  raqtl = load_raqtl(RAQTL_DIR)
  mpra = load_encode_mpra(MPRA_DIR)
  raqtl = raqtl[raqtl['cell_line'] == 'HepG2']
  mpra = mpra[mpra['cell_line'] == 'HepG2']

  merged = raqtl.merge(
      mpra,
      on=['chrom', 'pos', 'ref', 'alt'],
      suffixes=('_raqtl', '_mpra'),
  )
  assert len(merged) > 100, f'only {len(merged)} shared variants'

  result = stats.spearmanr(
      merged['effect_size_mpra'], merged['effect_size_raqtl']
  )
  assert (
      result.statistic > 0.4
  ), f'sign conventions disagree: rho={result.statistic:.3f}'

  emvars = merged[merged['is_positive_mpra']]
  if len(emvars) > 30:
    strong = stats.spearmanr(
        emvars['effect_size_mpra'], emvars['effect_size_raqtl']
    )
    assert strong.statistic > 0.6


@pytest.mark.skipif(
    not Path('results/benchmarks/labels/raqtl.parquet').exists()
    or not Path('data/snps/1000G_hm3_noMHC.vcf.gz').exists()
    or not Path('data/snps/1000G_hm3_noMHC_hg38_primary.vcf.gz').exists(),
    reason='built labels or paired 1000G VCFs not present',
)
def test_liftover_agrees_with_rsid_derived_positions():
  """Validate liftover against an independent rsID-based mapping.

  The paired hg19/hg38 1000G HapMap3 VCFs share rsIDs, so for raQTL variants
  carrying an rsID we can derive the hg38 position without any chain file and
  require the liftover to agree.
  """
  import gzip

  def read_positions(path):
    out = {}
    with gzip.open(path, 'rt') as handle:
      for line in handle:
        if line.startswith('#'):
          continue
        chrom, pos, rsid = line.split('\t', 3)[:3]
        out[rsid] = (chrom, int(pos))
    return out

  hg38_by_rsid = read_positions(
      Path('data/snps/1000G_hm3_noMHC_hg38_primary.vcf.gz')
  )
  labels = pd.read_parquet('results/benchmarks/labels/raqtl.parquet')
  labels = labels[labels['rsid'].isin(hg38_by_rsid)]
  assert len(labels) > 3000, f'only {len(labels)} rsID-matched variants'

  expected = labels['rsid'].map(lambda r: hg38_by_rsid[r][1])
  agreement = (labels['pos'].to_numpy() == expected.to_numpy()).mean()
  assert agreement > 0.999, f'liftover/rsID agreement only {agreement:.4f}'


@pytest.mark.skipif(
    not Path('results/benchmarks/metrics.csv').exists(),
    reason='metrics not yet computed',
)
def test_permuted_labels_give_chance_auroc():
  """A permutation control must land on 0.5; anything else is a pipeline bug."""
  metrics = pd.read_csv('results/benchmarks/metrics.csv')
  permuted = metrics[
      (metrics['subset'] == 'permuted') & (metrics['metric'] == 'auroc')
  ]
  assert len(permuted) > 0
  assert permuted['value'].between(0.45, 0.55).all()
