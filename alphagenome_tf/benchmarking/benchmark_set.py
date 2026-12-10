"""Prepare selected benchmark labels and variants for direct inference."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from alphagenome_tf.benchmarking.evaluate import (
    add_fold_labels,
    load_fold_intervals,
    match_negatives_by_coverage,
)
from alphagenome_tf.benchmarking.sources import write_variant_vcf

BENCHMARKS = ('adastra', 'adastra_cltf', 'raqtl', 'encode_mpra')
KEY_COLUMNS = ['chrom', 'pos', 'ref', 'alt']
LOGGER = logging.getLogger(__name__)


def normalise_keys(
    df: pd.DataFrame,
    source: Path | str,
    *,
    drop_invalid: bool = False,
) -> pd.DataFrame:
  """Return a copy with validated, canonical exact allele keys."""
  missing = set(KEY_COLUMNS) - set(df)
  if missing:
    raise ValueError(
        f'{source} missing required columns: {", ".join(sorted(missing))}'
    )
  out = df.copy()
  out['chrom'] = out['chrom'].astype(str)
  out['pos'] = pd.to_numeric(out['pos'], errors='raise').astype('int64')
  out[['ref', 'alt']] = out[['ref', 'alt']].apply(
      lambda column: column.astype(str).str.upper()
  )
  invalid = (
      (out['pos'] <= 0)
      | out['ref'].eq('')
      | out['alt'].eq('')
      | out['ref'].str.contains(',', regex=False)
      | out['alt'].str.contains(',', regex=False)
  )
  if invalid.any():
    if not drop_invalid:
      raise ValueError(f'{source} contains invalid or non-biallelic alleles')
    LOGGER.warning(
        'dropping %d invalid or non-biallelic rows from %s',
        int(invalid.sum()), source,
    )
    out = out.loc[~invalid].copy()
  return out


def _assign_splits(labels: pd.DataFrame) -> pd.Series:
  """Assign exact model split memberships to matching strata.

  Test and valid windows can overlap after their sequence-context extensions.
  Retaining a distinct ``test_valid`` stratum keeps every matched pair together
  for all, held-out, test, and valid downstream slices.
  """
  train = labels['in_train'].to_numpy(dtype=bool)
  test = labels['in_test'].to_numpy(dtype=bool)
  valid = labels['in_valid'].to_numpy(dtype=bool)
  if (train & (test | valid)).any():
    raise ValueError('training intervals overlap test or valid intervals')
  splits = np.full(len(labels), 'outside', dtype=object)
  splits[train] = 'train'
  splits[~train & test & ~valid] = 'test'
  splits[~train & ~test & valid] = 'valid'
  splits[~train & test & valid] = 'test_valid'
  return pd.Series(
      splits,
      index=labels.index,
      name='benchmark_split',
  )


def _select_adastra(
    labels: pd.DataFrame,
    merged_folds,
    *,
    rng: np.random.Generator,
) -> pd.DataFrame:
  """Keep locally matched 1:1 ASB labels within cell and model split."""
  labels = add_fold_labels(labels, merged_folds)
  labels['benchmark_split'] = _assign_splits(labels)
  selected = []
  for (cell_line, split), df in labels.groupby(
      ['cell_line', 'benchmark_split'], sort=False
  ):
    if not df['is_positive'].any():
      LOGGER.info(
          'adastra %s/%s: dropping %d negatives with no positive match',
          cell_line, split, len(df),
      )
      continue
    matched = match_negatives_by_coverage(
        df,
        rng=rng,
        max_genomic_distance=10_000,
        max_coverage_ratio=2.0,
    )
    diagnostics = matched.attrs['coverage_match']
    LOGGER.info(
        'adastra %s/%s: selected %d rows from %d '
        '(matched %d of %d positives within 10 kb and 2x coverage)',
        cell_line,
        split,
        len(matched),
        len(df),
        diagnostics['n_matched'],
        diagnostics['n_requested'],
    )
    selected.append(matched)
  out = pd.concat(selected, ignore_index=True)
  out['benchmark_selection'] = 'coverage_matched_within_split'
  return out


def _select_mpra(labels: pd.DataFrame) -> pd.DataFrame:
  """Retain reporter-active elements, the MPRA headline evaluation set."""
  if 'active_element' not in labels:
    raise ValueError('encode_mpra labels missing required column: active_element')
  out = labels.loc[labels['active_element'].fillna(False).astype(bool)].copy()
  out['benchmark_selection'] = 'active_element'
  return out


def prepare_benchmark_set(
    labels_dir: Path,
    output_dir: Path,
    fai_path: Path,
    *,
    benchmarks: tuple[str, ...] = BENCHMARKS,
    fold: int = 3,
    seed: int = 0,
) -> dict[str, object]:
  """Persist selected label rows and their deduplicated inference VCF."""
  if not benchmarks:
    raise ValueError('at least one benchmark must be selected')
  unknown = set(benchmarks) - set(BENCHMARKS)
  if unknown:
    raise ValueError(f'unknown benchmarks: {", ".join(sorted(unknown))}')
  if len(set(benchmarks)) != len(benchmarks):
    raise ValueError('benchmarks must not contain duplicates')
  if fold < 0:
    raise ValueError(f'fold must be non-negative, got {fold}')
  if not fai_path.is_file():
    raise FileNotFoundError(fai_path)

  merged_folds = load_fold_intervals(fold=fold) if 'adastra' in benchmarks else None
  rng = np.random.default_rng(seed)
  df_list = []
  benchmark_rows = {}
  for benchmark in benchmarks:
    path = labels_dir / f'{benchmark}.parquet'
    if not path.is_file():
      raise FileNotFoundError(path)
    df = normalise_keys(pd.read_parquet(path), path, drop_invalid=True)
    if 'benchmark' not in df:
      raise ValueError(f'{path} missing required column: benchmark')
    if not df['benchmark'].eq(benchmark).all():
      raise ValueError(f'{path} does not contain only {benchmark} rows')
    if benchmark == 'adastra':
      assert merged_folds is not None
      df = _select_adastra(df, merged_folds, rng=rng)
    elif benchmark == 'encode_mpra':
      df = _select_mpra(df)
    else:
      df['benchmark_selection'] = 'source'
    df_list.append(df)
    benchmark_rows[benchmark] = len(df)

  labels = pd.concat(df_list, ignore_index=True)
  labels.insert(0, 'benchmark_row', range(len(labels)))
  variants = labels[KEY_COLUMNS].drop_duplicates(keep='first')

  output_dir.mkdir(parents=True, exist_ok=True)
  labels_path = output_dir / 'benchmark_labels.parquet'
  vcf_path = output_dir / 'benchmark_variants.vcf'
  labels.to_parquet(labels_path, index=False)
  write_variant_vcf(variants, vcf_path, fai_path)

  return {
      'benchmarks': list(benchmarks),
      'fold': fold,
      'seed': seed,
      'n_label_rows': len(labels),
      'n_unique_alleles': len(variants),
      'benchmark_rows': benchmark_rows,
  }
