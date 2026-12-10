"""Load and harmonise variant-effect benchmark sources to hg38."""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

LOGGER = logging.getLogger(__name__)

LABEL_COLUMNS = [
    'benchmark',
    'cell_line',
    'chrom',
    'pos',
    'ref',
    'alt',
    'rsid',
    'is_positive',
    'effect_size',
    'coverage',
]

_COMPLEMENT = str.maketrans('ACGTacgt', 'TGCAtgca')


def _revcomp(seq: str) -> str:
  return seq.translate(_COMPLEMENT)[::-1]


def reconcile_alleles(
    key: str,
    out_ref: str,
    out_alt: str,
    *,
    tag_swap: bool | None = None,
) -> tuple[bool, bool]:
  """Compare post-liftover alleles against the originals in `key`.

  For non-palindromic variants we deliberately ignore the liftover plugin's
  SWAP/FLIP INFO tags and derive the outcome from the alleles themselves, so
  the result cannot drift with the plugin version.

  Palindromic variants (A/T, C/G) cannot be resolved from alleles alone,
  because swap and strand-flip produce identical output. For those we fall
  back to `tag_swap`, the presence of the plugin's SWAP INFO key: if it is
  `None` (tag unavailable) the variant stays unresolved; otherwise it is
  resolved with `negate_effect = tag_swap`.

  Returns (resolved, negate_effect).
  """
  _, _, in_ref, in_alt = key.split(':')
  if _revcomp(in_ref) == in_alt:
    if tag_swap is None:
      return False, False
    return True, tag_swap

  if (out_ref, out_alt) == (in_ref, in_alt):
    return True, False
  if (out_ref, out_alt) == (in_alt, in_ref):
    return True, True
  if (out_ref, out_alt) == (_revcomp(in_ref), _revcomp(in_alt)):
    return True, False
  if (out_ref, out_alt) == (_revcomp(in_alt), _revcomp(in_ref)):
    return True, True
  return False, False


def write_variant_vcf(
    df: pd.DataFrame,
    path: Path,
    fai_path: Path,
) -> None:
  """Write a minimal sorted, deduplicated sites-only VCF.

  The ID column carries `chrom:pos:ref:alt` in the INPUT assembly and is the
  join key used to map lifted records back to label rows.
  """
  lengths: list[tuple[str, str]] = []
  for line in Path(fai_path).read_text().splitlines():
    if not line.strip():
      continue
    name, length = line.split('\t')[:2]
    lengths.append((name, length))

  sites = (
      df[['chrom', 'pos', 'ref', 'alt']]
      .drop_duplicates()
      .sort_values(['chrom', 'pos', 'ref', 'alt'], kind='stable')
  )

  with open(path, 'w', encoding='utf-8') as handle:
    handle.write('##fileformat=VCFv4.2\n')
    for name, length in lengths:
      handle.write(f'##contig=<ID={name},length={length}>\n')
    handle.write('#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n')
    for chrom, pos, ref, alt in sites.itertuples(index=False):
      key = f'{chrom}:{pos}:{ref}:{alt}'
      handle.write(f'{chrom}\t{pos}\t{key}\t{ref}\t{alt}\t.\t.\t.\n')


def _has_info_key(info: str, name: str) -> bool:
  """True iff `name` appears as a bare flag or `name=...` field in INFO."""
  return any(
      field == name or field.startswith(f'{name}=')
      for field in info.split(';')
  )


def read_lifted_vcf(path: Path) -> pd.DataFrame:
  """Parse a lifted sites-only VCF into key/chrom/pos/ref/alt/tag_swap.

  `tag_swap` is True iff the plugin's SWAP INFO key is present, detected by
  key presence alone (never by matching a specific value): some plugin
  versions emit `SWAP=1` for a swap despite documenting `-1`.
  """
  rows = []
  opener = open
  if str(path).endswith('.gz'):
    import gzip

    opener = gzip.open
  with opener(path, 'rt', encoding='utf-8') as handle:
    for line in handle:
      if line.startswith('#'):
        continue
      fields = line.rstrip('\n').split('\t')
      chrom, pos, key, ref, alt = fields[:5]
      info = fields[7] if len(fields) > 7 else '.'
      tag_swap = info != '.' and _has_info_key(info, 'SWAP')
      rows.append((key, chrom, int(pos), ref, alt, tag_swap))
  return pd.DataFrame(
      rows, columns=['key', 'chrom', 'pos', 'ref', 'alt', 'tag_swap']
  )


def run_bcftools_liftover(
    in_vcf: Path,
    out_vcf: Path,
    *,
    hg19_fasta: Path,
    hg38_fasta: Path,
    chain: Path,
    reject_vcf: Path,
) -> None:
  """Run `bcftools +liftover`, then sort the result.

  Requires bcftools >= 1.21 with the liftover plugin from freeseek/score,
  installed via bioconda as `bcftools-liftover-plugin` at a matching version.
  """
  if shutil.which('bcftools') is None:
    raise RuntimeError(
        'bcftools not found on PATH. Install with:\n'
        '  mamba create -n biotools -c conda-forge -c bioconda '
        'bcftools=1.22 bcftools-liftover-plugin=1.22'
    )
  unsorted = out_vcf.with_suffix('.unsorted.vcf')
  command = [
      'bcftools', '+liftover', '--no-version', '-Ov', '-o', str(unsorted),
      str(in_vcf), '--',
      '-s', str(hg19_fasta),
      '-f', str(hg38_fasta),
      '-c', str(chain),
      '--reject', str(reject_vcf),
      '--reject-type', 'v',
  ]
  result = subprocess.run(command, text=True, capture_output=True, check=False)
  if result.returncode:
    raise RuntimeError(
        f'bcftools +liftover failed with exit status {result.returncode}:\n'
        f'command: {" ".join(command)}\n'
        f'stdout:\n{result.stdout}\n'
        f'stderr:\n{result.stderr}'
    )
  subprocess.run(
      ['bcftools', 'sort', '-Ov', '-o', str(out_vcf), str(unsorted)],
      check=True,
  )
  unsorted.unlink()


def lift_hg19_to_hg38(
    df: pd.DataFrame,
    *,
    hg19_fasta: Path,
    hg38_fasta: Path,
    chain: Path,
    fai_path: Path,
    max_drop_frac: float = 0.05,
    tmp_dir: Path | None = None,
) -> pd.DataFrame:
  """Lift a label DataFrame from hg19 to hg38.

  Replaces chrom/pos/ref/alt with hg38 values and NEGATES effect_size wherever
  the reference and alternate alleles swapped. Rows that fail to lift or whose
  alleles cannot be reconciled are dropped.

  Raises RuntimeError if the drop fraction exceeds max_drop_frac, so a broken
  chain file or fasta mismatch fails loudly instead of silently shrinking the
  benchmark.
  """
  with tempfile.TemporaryDirectory(dir=tmp_dir) as work_str:
    work = Path(work_str)
    in_vcf = work / 'in.vcf'
    out_vcf = work / 'out.vcf'
    reject_vcf = work / 'reject.vcf'
    write_variant_vcf(df, in_vcf, fai_path)
    run_bcftools_liftover(
        in_vcf,
        out_vcf,
        hg19_fasta=hg19_fasta,
        hg38_fasta=hg38_fasta,
        chain=chain,
        reject_vcf=reject_vcf,
    )
    lifted = read_lifted_vcf(out_vcf)

  dup_counts = lifted['key'].value_counts()
  n_dup_keys = int((dup_counts > 1).sum())
  if n_dup_keys:
    raise RuntimeError(
        f'liftover produced {n_dup_keys} duplicated key(s) in the output '
        'VCF; refusing to merge, as this would silently duplicate rows'
    )

  resolutions = [
      reconcile_alleles(key, ref, alt, tag_swap=tag_swap)
      for key, ref, alt, tag_swap in zip(
          lifted['key'], lifted['ref'], lifted['alt'], lifted['tag_swap']
      )
  ]
  lifted['resolved'] = [r for r, _ in resolutions]
  lifted['negate'] = [n for _, n in resolutions]
  lifted = lifted[lifted['resolved']]

  out = df.copy()
  out['_key'] = (
      out['chrom'].astype(str)
      + ':' + out['pos'].astype(str)
      + ':' + out['ref'].astype(str)
      + ':' + out['alt'].astype(str)
  )
  merged = out.merge(
      lifted[['key', 'chrom', 'pos', 'ref', 'alt', 'negate']],
      left_on='_key',
      right_on='key',
      how='inner',
      suffixes=('_hg19', ''),
  )

  n_in, n_out = len(out), len(merged)
  drop_frac = 0.0 if n_in == 0 else 1.0 - n_out / n_in
  n_negated = int(merged['negate'].sum())
  LOGGER.info(
      'liftover: %d -> %d rows (dropped %.2f%%), %d effect signs negated',
      n_in, n_out, 100 * drop_frac, n_negated,
  )
  if drop_frac > max_drop_frac:
    raise RuntimeError(
        f'liftover dropped {drop_frac:.1%} of rows, above the '
        f'{max_drop_frac:.1%} threshold; check the chain file and fastas'
    )

  merged.loc[merged['negate'], 'effect_size'] *= -1.0
  drop_cols = [
      c for c in ('_key', 'key', 'negate', 'chrom_hg19', 'pos_hg19',
                  'ref_hg19', 'alt_hg19') if c in merged.columns
  ]
  merged = merged.drop(columns=drop_cols)
  # Return the caller's column order rather than whatever order the merge
  # happened to produce, so the output schema matches the input schema.
  return merged.reindex(columns=df.columns).reset_index(drop=True)


_ADASTRA_CELL_FILES = {
    'K562': 'K562__myelogenous_leukemia_.tsv',
    'HepG2': 'HepG2__hepatoblastoma_.tsv',
}


def load_adastra(
    adastra_dir: Path,
    *,
    fdr_threshold: float = 0.05,
) -> pd.DataFrame:
  """Load cell-type-level allele-specific binding calls from ADASTRA.

  Uses the CL/ files, which aggregate across ALL TFs for a cell type, so this
  is a cell-type-level benchmark. Coordinates are already hg38; `end` is the
  1-based position.

  effect_size is signed toward the alt allele: ADASTRA reports separate
  allele-wise effect sizes, so we take +es_mean_alt when the alt FDR is the
  smaller of the two and -es_mean_ref otherwise.
  """
  frames = []
  for cell_line, filename in _ADASTRA_CELL_FILES.items():
    path = Path(adastra_dir) / 'CL' / filename
    raw = pd.read_csv(
        path,
        sep='\t',
        usecols=[
            '#chr', 'end', 'ID', 'ref', 'alt', 'total_cover',
            'es_mean_ref', 'es_mean_alt', 'fdrp_bh_ref', 'fdrp_bh_alt',
        ],
    )
    prefer_alt = raw['fdrp_bh_alt'] <= raw['fdrp_bh_ref']
    effect = pd.Series(0.0, index=raw.index, dtype='float64')
    effect[prefer_alt] = raw.loc[prefer_alt, 'es_mean_alt']
    effect[~prefer_alt] = -raw.loc[~prefer_alt, 'es_mean_ref']

    frames.append(pd.DataFrame({
        'benchmark': 'adastra',
        'cell_line': cell_line,
        'chrom': raw['#chr'].astype(str),
        'pos': raw['end'].astype('int64'),
        'ref': raw['ref'].astype(str),
        'alt': raw['alt'].astype(str),
        'rsid': raw['ID'].fillna('').astype(str),
        'is_positive': (
            raw[['fdrp_bh_ref', 'fdrp_bh_alt']].min(axis=1) < fdr_threshold
        ),
        'effect_size': effect.astype('float64'),
        'coverage': raw['total_cover'].astype('float64'),
    }))

  out = pd.concat(frames, ignore_index=True)
  return out[LABEL_COLUMNS]


_ADASTRA_CLTF_CELLS = {
    'HepG2': 'HepG2__hepatoblastoma_',
    'K562': 'K562__myelogenous_leukemia_',
}


def load_adastra_cltf(
    adastra_dir: Path,
    targets_csv: Path,
    *,
    fdr_threshold: float = 0.05,
) -> pd.DataFrame:
  """Load v5.1 positive ASB calls for exact model TF/cell pairs.

  The CLTF add-on contains significant ASB calls only, not the full set of
  eligible non-calls. It therefore supports effect-direction and magnitude
  evaluation, but not case-control metrics such as AUROC. Its experimental
  effect is the signed allelic enrichment contrast ``es_mean_alt -
  es_mean_ref``, matching the established CLTF regression analyses.
  """
  targets = pd.read_csv(targets_csv)
  required_targets = {'index', 'cell_type', 'TF'}
  missing_targets = required_targets - set(targets)
  if missing_targets:
    raise ValueError(
        f'{targets_csv} missing required columns: '
        f'{", ".join(sorted(missing_targets))}'
    )

  target_lookup: dict[tuple[str, str], int] = {}
  for cell_line, cell_slug in (('HepG2', 'hepg2'), ('K562', 'k562')):
    subset = targets[targets['cell_type'].astype(str).str.lower() == cell_slug]
    for row in subset.itertuples(index=False):
      key = (cell_line, str(row.TF).upper())
      if key in target_lookup:
        raise ValueError(f'{targets_csv} has duplicate target: {key}')
      target_lookup[key] = int(row.index)

  frames = []
  data_dirs = (
      Path(adastra_dir) / 'CLTF' / 'data',
      Path(adastra_dir) / 'release' / 'data',
  )
  data_dir = next((path for path in data_dirs if path.is_dir()), data_dirs[0])
  for cell_line, cell_slug in _ADASTRA_CLTF_CELLS.items():
    for path in sorted(data_dir.glob(f'*@{cell_slug}.tsv')):
      target_tf = path.name.split('@', maxsplit=1)[0].removesuffix('_HUMAN')
      target_index = target_lookup.get((cell_line, target_tf.upper()))
      if target_index is None:
        continue
      raw = pd.read_csv(
          path,
          sep='\t',
          usecols=[
              '#chr', 'pos', 'ID', 'ref', 'alt', 'total_cover',
              'es_mean_ref', 'es_mean_alt', 'fdrp_bh_ref', 'fdrp_bh_alt',
          ],
      )
      is_positive = raw[['fdrp_bh_ref', 'fdrp_bh_alt']].min(axis=1).lt(
          fdr_threshold
      )
      raw = raw.loc[is_positive].copy()
      effect = (
          pd.to_numeric(raw['es_mean_alt'], errors='coerce')
          - pd.to_numeric(raw['es_mean_ref'], errors='coerce')
      )
      frames.append(pd.DataFrame({
          'benchmark': 'adastra_cltf',
          'cell_line': cell_line,
          'chrom': raw['#chr'].astype(str),
          'pos': pd.to_numeric(raw['pos'], errors='raise').astype('int64'),
          'ref': raw['ref'].astype(str),
          'alt': raw['alt'].astype(str),
          'rsid': raw['ID'].fillna('').astype(str),
          'is_positive': True,
          'effect_size': effect.astype('float64'),
          'coverage': raw['total_cover'].astype('float64'),
          'target_index': target_index,
          'target_tf': target_tf,
      }))

  if not frames:
    raise ValueError(
        f'no model-targeted ADASTRA CLTF files found in {data_dir}'
    )
  out = pd.concat(frames, ignore_index=True)
  return out[LABEL_COLUMNS + ['target_index', 'target_tf']]


_RAQTL_CELLS = {'hepg2': 'HepG2', 'k562': 'K562'}


def load_raqtl(
    raqtl_dir: Path,
    *,
    pseudocount: float = 0.1,
) -> pd.DataFrame:
  """Load SuRE raQTLs and their matched controls.

  Returns hg19 coordinates; the caller is responsible for liftover.

  Positives come from `*.sign.id.*` and negatives from
  `*.matched.control.*`, which the authors matched 1:1 on fragment counts and
  expression. Using their matched set is preferable to constructing our own.
  """
  import numpy as np

  frames = []
  for slug, cell_line in _RAQTL_CELLS.items():
    for kind, is_positive in (
        ('sign.id', True),
        ('matched.control', False),
    ):
      path = Path(raqtl_dir) / f'{slug}.{kind}.LP190708.txt.gz'
      raw = pd.read_csv(path, sep='\t', compression='gzip')
      ref_mean = raw[f'{slug}.ref.mean'].astype('float64')
      alt_mean = raw[f'{slug}.alt.mean'].astype('float64')
      frames.append(pd.DataFrame({
          'benchmark': 'raqtl',
          'cell_line': cell_line,
          'chrom': raw['chr'].astype(str),
          'pos': raw['SNPabspos'].astype('int64'),
          'ref': raw['ref'].astype(str),
          'alt': raw['alt'].astype(str),
          'rsid': raw['SNP_ID'].astype(str),
          'is_positive': is_positive,
          'effect_size': np.log2(
              (alt_mean + pseudocount) / (ref_mean + pseudocount)
          ),
          'coverage': (
              raw['ref.element.count'].astype('float64')
              + raw['alt.element.count'].astype('float64')
          ),
      }))

  out = pd.concat(frames, ignore_index=True)
  return out[LABEL_COLUMNS]


# Tewhey-lab ENCODE MPRA variant-effect quantifications, hg19.
# 9 HepG2 and 8 K562 libraries (OL27-OL33, OL41, OL42).
ENCODE_MPRA_FILES = {
    'HepG2': [
        'ENCFF723IJU', 'ENCFF590WME', 'ENCFF660AQG', 'ENCFF409HLO',
        'ENCFF629BDS', 'ENCFF162EAI', 'ENCFF405HLW', 'ENCFF810EGX',
        'ENCFF592VHT',
    ],
    'K562': [
        'ENCFF190GIK', 'ENCFF484NRP', 'ENCFF467ZQU', 'ENCFF161KFE',
        'ENCFF793IQS', 'ENCFF684JVF', 'ENCFF438TIX', 'ENCFF409FRY',
    ],
}


def load_encode_mpra(
    mpra_dir: Path,
    *,
    emvar_log_fdr: float = 1.0,
) -> pd.DataFrame:
  """Load ENCODE MPRA per-variant allelic skew, hg19.

  `Log2Skew` is alt - ref (A_* is reference, B_* is alternate), verified
  empirically against SuRE raQTL: Spearman +0.671 over shared HepG2 variants,
  +0.838 restricted to emVars.

  A variant appears in up to 9 libraries. Calling it an emVar if ANY library
  says so would inflate positives through multiple testing, so we keep the
  single record with the highest control coverage. `active_element` is False
  when Skew_logFDR_act is NA, which is how the source encodes an element that
  was not active in that cell type.
  """
  frames = []
  for cell_line, accessions in ENCODE_MPRA_FILES.items():
    per_library = []
    for accession in accessions:
      raw = pd.read_csv(
          Path(mpra_dir) / f'{accession}.tsv',
          sep='\t',
          usecols=[
              'SNP', 'chr', 'pos', 'ref_allele', 'alt_allele',
              'A_Ctrl_Mean', 'B_Ctrl_Mean', 'Log2Skew', 'Skew_logFDR_act',
          ],
          low_memory=False,
      )
      log_fdr_act = pd.to_numeric(raw['Skew_logFDR_act'], errors='coerce')
      per_library.append(pd.DataFrame({
          'chrom': 'chr' + raw['chr'].astype(str),
          'pos': raw['pos'].astype('int64'),
          'ref': raw['ref_allele'].astype(str),
          'alt': raw['alt_allele'].astype(str),
          'effect_size': raw['Log2Skew'].astype('float64'),
          'coverage': (
              raw['A_Ctrl_Mean'].astype('float64')
              + raw['B_Ctrl_Mean'].astype('float64')
          ),
          'active_element': log_fdr_act.notna(),
          'is_positive': log_fdr_act.fillna(-1.0) > emvar_log_fdr,
      }))

    combined = pd.concat(per_library, ignore_index=True)
    combined = (
        combined.sort_values('coverage', ascending=False, kind='stable')
        .drop_duplicates(subset=['chrom', 'pos', 'ref', 'alt'], keep='first')
        .reset_index(drop=True)
    )
    combined['benchmark'] = 'encode_mpra'
    combined['cell_line'] = cell_line
    combined['rsid'] = ''
    frames.append(combined)

  out = pd.concat(frames, ignore_index=True)
  return out[LABEL_COLUMNS + ['active_element']]
