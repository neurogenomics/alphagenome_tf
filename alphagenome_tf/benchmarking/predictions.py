"""Compact benchmark prediction shards and their canonical assembly."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from alphagenome_tf.benchmarking.benchmark_set import KEY_COLUMNS, normalise_keys

SUMMARY_COLUMNS = [
    'max_abs_lfc_all',
    'max_abs_lfc_overlap',
    'max_abs_lfc_cell_HepG2',
    'l2_cell_HepG2',
    'signed_lfc_top_HepG2',
    'max_abs_lfc_overlap_cell_HepG2',
    'l2_overlap_cell_HepG2',
    'signed_lfc_overlap_top_HepG2',
    'max_abs_lfc_cell_K562',
    'l2_cell_K562',
    'signed_lfc_top_K562',
    'max_abs_lfc_overlap_cell_K562',
    'l2_overlap_cell_K562',
    'signed_lfc_overlap_top_K562',
    'abs_lfc_target',
    'signed_lfc_target',
]


def load_cell_line_masks(targets_csv: Path) -> dict[str, np.ndarray]:
  """Load benchmark cell-line masks and validate target-vector indexing."""
  targets = pd.read_csv(targets_csv)
  required = {'index', 'cell_type'}
  missing = required - set(targets)
  if missing:
    raise ValueError(
        f'{targets_csv} missing required columns: {", ".join(sorted(missing))}'
    )
  target_indices = pd.to_numeric(targets['index'], errors='raise').to_numpy()
  expected = np.arange(len(targets))
  if not np.array_equal(target_indices, expected):
    raise ValueError(
        f'{targets_csv} index column must equal its prediction-vector order'
    )
  lowered = targets['cell_type'].astype(str).str.lower()
  masks = {
      'HepG2': (lowered == 'hepg2').to_numpy(),
      'K562': (lowered == 'k562').to_numpy(),
  }
  if any(not mask.any() for mask in masks.values()):
    raise ValueError(f'{targets_csv} has no tracks for a required cell line')
  return masks


def summarise_lfc(
    lfc: np.ndarray,
    masks: dict[str, np.ndarray],
    overlap_mask: np.ndarray | None = None,
) -> dict[str, float]:
  """Reduce one centre-window LFC vector over all and overlap scopes."""
  values = np.asarray(lfc, dtype=np.float32)
  if values.ndim != 1:
    raise ValueError(f'lfc must be one-dimensional, got shape {values.shape}')
  if overlap_mask is None:
    overlap = np.ones(len(values), dtype=bool)
  else:
    overlap = np.asarray(overlap_mask, dtype=bool)
    if overlap.ndim != 1 or len(overlap) != len(values) or not overlap.any():
      raise ValueError('overlap_mask must select at least one LFC track')
  abs_values = np.abs(values)
  out = {
      'max_abs_lfc_all': float(abs_values.max()),
      'max_abs_lfc_overlap': float(abs_values[overlap].max()),
  }
  for cell_line, mask in masks.items():
    if mask.ndim != 1 or len(mask) != len(values) or not mask.any():
      raise ValueError(f'invalid LFC mask for {cell_line}')
    overlap_cell = mask & overlap
    if not overlap_cell.any():
      raise ValueError(f'overlap_mask has no tracks for {cell_line}')
    for scope, scope_mask in (('cell', mask), ('overlap_cell', overlap_cell)):
      subset = values[scope_mask]
      abs_subset = np.abs(subset)
      top = int(np.argmax(abs_subset))
      if scope == 'cell':
        out[f'max_abs_lfc_cell_{cell_line}'] = float(abs_subset[top])
        out[f'l2_cell_{cell_line}'] = float(np.linalg.norm(subset))
        out[f'signed_lfc_top_{cell_line}'] = float(subset[top])
      else:
        out[f'max_abs_lfc_overlap_cell_{cell_line}'] = float(abs_subset[top])
        out[f'l2_overlap_cell_{cell_line}'] = float(np.linalg.norm(subset))
        out[f'signed_lfc_overlap_top_{cell_line}'] = float(subset[top])
  return out


def expand_prediction_rows(
    snp_keys: Iterable[tuple[str, int, str, str]],
    lfcs: np.ndarray,
    labels: pd.DataFrame,
    masks: dict[str, np.ndarray],
    *,
    overlap_mask: np.ndarray | None = None,
    target_index_map: Mapping[int, int] | None = None,
) -> pd.DataFrame:
  """Attach compact summaries to every benchmark label row for scored alleles."""
  labels = normalise_keys(labels, 'benchmark labels')
  required = {'benchmark_row', *KEY_COLUMNS}
  missing = required - set(labels)
  if missing:
    raise ValueError(
        'benchmark labels missing required columns: '
        f'{", ".join(sorted(missing))}'
    )
  if labels['benchmark_row'].duplicated().any():
    raise ValueError('benchmark labels contain duplicate benchmark_row values')
  if 'target_index' in labels:
    labels['target_index'] = pd.to_numeric(
        labels['target_index'], errors='coerce'
    )

  by_key = {
      key: df
      for key, df in labels.groupby(KEY_COLUMNS, sort=False)
  }
  rows = []
  values = np.asarray(lfcs, dtype=np.float32)
  keys = list(snp_keys)
  if values.ndim != 2 or len(values) != len(keys):
    raise ValueError('one LFC vector is required for every scored allele')
  for key, lfc in zip(keys, values):
    df = by_key.get(key)
    if df is None:
      raise ValueError(f'scored allele is absent from benchmark labels: {key}')
    summary = summarise_lfc(lfc, masks, overlap_mask)
    for label in df.to_dict('records'):
      row = {**label, **summary}
      row['abs_lfc_target'] = np.nan
      row['signed_lfc_target'] = np.nan
      target = label.get('target_index')
      if pd.notna(target):
        target_index = int(target)
        if target_index_map is not None:
          target_index = target_index_map.get(target_index, -1)
        if target_index < 0:
          rows.append(row)
          continue
        if target_index < 0 or target_index >= len(lfc):
          raise ValueError('target_index is outside the scored target range')
        signed = float(lfc[target_index])
        row['signed_lfc_target'] = signed
        row['abs_lfc_target'] = abs(signed)
      rows.append(row)
  return pd.DataFrame(rows, columns=[*labels.columns, *SUMMARY_COLUMNS])


def write_prediction_shard(
    path: Path,
    predictions: pd.DataFrame,
) -> None:
  """Atomically write a compact prediction shard without overwriting it."""
  if path.exists():
    raise FileExistsError(path)
  required = {'benchmark_row', *KEY_COLUMNS, *SUMMARY_COLUMNS}
  missing = required - set(predictions)
  if missing:
    raise ValueError(
        'prediction shard missing required columns: '
        f'{", ".join(sorted(missing))}'
    )
  path.parent.mkdir(parents=True, exist_ok=True)
  temporary_path = None
  try:
    with tempfile.NamedTemporaryFile(
        mode='w',
        encoding='utf-8',
        newline='',
        prefix=f'.{path.name}.',
        suffix='.tmp',
        dir=path.parent,
        delete=False,
    ) as temporary:
      temporary_path = Path(temporary.name)
      predictions.to_csv(temporary, index=False)
      temporary.flush()
      os.fsync(temporary.fileno())
    if path.exists():
      raise FileExistsError(path)
    temporary_path.replace(path)
  finally:
    if temporary_path is not None:
      temporary_path.unlink(missing_ok=True)


def concatenate_prediction_shards(
    shard_paths: Iterable[Path],
    benchmark_labels_path: Path,
    output_path: Path,
) -> dict[str, object]:
  """Validate compact shards and assemble one complete canonical prediction CSV."""
  paths = sorted({Path(path) for path in shard_paths})
  if not paths:
    raise ValueError('at least one prediction shard is required')
  if output_path.exists():
    raise FileExistsError(output_path)
  labels = normalise_keys(
      pd.read_parquet(benchmark_labels_path), benchmark_labels_path
  )
  if 'benchmark_row' not in labels:
    raise ValueError(
        f'{benchmark_labels_path} missing required column: benchmark_row'
    )
  expected_rows = set(pd.to_numeric(labels['benchmark_row'], errors='raise'))

  df_list = []
  scored_keys: set[tuple[str, int, str, str]] = set()
  for path in paths:
    df = normalise_keys(pd.read_csv(path), path)
    required = {'benchmark_row', *KEY_COLUMNS, *SUMMARY_COLUMNS}
    missing = required - set(df)
    if missing:
      raise ValueError(
          f'{path} missing required columns: {", ".join(sorted(missing))}'
      )
    keys = set(df[KEY_COLUMNS].drop_duplicates().itertuples(index=False, name=None))
    overlap = scored_keys & keys
    if overlap:
      raise ValueError(f'prediction shards overlap at allele key: {next(iter(overlap))}')
    scored_keys.update(keys)
    df_list.append(df)

  predictions = pd.concat(df_list, ignore_index=True)
  benchmark_rows = set(pd.to_numeric(predictions['benchmark_row'], errors='raise'))
  if predictions['benchmark_row'].duplicated().any() or benchmark_rows != expected_rows:
    raise ValueError(
        'prediction shards do not cover every benchmark label row exactly once'
    )
  predictions = predictions.sort_values(
      'benchmark_row', kind='stable'
  ).reset_index(drop=True)
  output_path.parent.mkdir(parents=True, exist_ok=True)
  predictions.to_csv(output_path, index=False)
  return {
      'n_prediction_rows': len(predictions),
      'n_unique_alleles': len(scored_keys),
  }
