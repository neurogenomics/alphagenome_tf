"""Track metadata selection for ChIP locus visualisations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from alphagenome_tf.constants import DATA_PATH, TARGETS_PATH


DEFAULT_TARGETS_ROOT = Path("data")
DEFAULT_DATA_ROOT = DATA_PATH
_REQUIRED_COLUMNS = ("index", "cell_type", "TF", "file_path")
_CELL_TYPE_DISPLAY_NAMES = {
    "hepg2": "HepG2",
    "k562": "K562",
}


@dataclass(frozen=True)
class TrackSelection:
  """Selected target metadata and corresponding model channel indices."""

  metadata: pd.DataFrame
  indices: np.ndarray


def load_targets(targets_csv: str | Path = TARGETS_PATH) -> pd.DataFrame:
  """Load and validate a targets CSV in model-channel order."""
  path = Path(targets_csv).expanduser()
  targets = pd.read_csv(path)
  missing = [column for column in _REQUIRED_COLUMNS if column not in targets]
  if missing:
    raise ValueError(
        f"Targets CSV {path} is missing required columns: {', '.join(missing)}"
    )
  if targets.empty:
    raise ValueError(f"No tracks found in {path}")
  if targets[list(_REQUIRED_COLUMNS)].isnull().any().any():
    raise ValueError(f"Targets CSV {path} contains missing required values")

  try:
    indices = targets["index"].astype(np.int64)
  except (TypeError, ValueError) as error:
    raise ValueError(f"Targets CSV {path} has non-integer channel indices") from error
  if not np.array_equal(indices.to_numpy(), targets["index"].to_numpy()):
    raise ValueError(f"Targets CSV {path} has non-integer channel indices")
  if indices.duplicated().any():
    raise ValueError(f"Targets CSV {path} has duplicate channel indices")

  targets = targets.assign(index=indices).sort_values("index", kind="stable")
  expected = np.arange(len(targets), dtype=np.int64)
  if not np.array_equal(targets["index"].to_numpy(), expected):
    raise ValueError(
        f"Targets CSV {path} indices must be contiguous from 0 to {len(targets) - 1}"
    )
  pairs = targets[["cell_type", "TF"]]
  if pairs.duplicated().any():
    raise ValueError(f"Targets CSV {path} has duplicate (cell_type, TF) rows")
  return targets.reset_index(drop=True)


def select_tracks(
    targets: pd.DataFrame | str | Path,
    *,
    tf: str | Sequence[str],
    cell_type: str | Sequence[str] | None = None,
    data_root: str | Path | None = DEFAULT_DATA_ROOT,
    targets_root: str | Path = DEFAULT_TARGETS_ROOT,
) -> TrackSelection:
  """Select model tracks by TF and optional cell type."""
  if not isinstance(targets, pd.DataFrame):
    targets = load_targets(targets)
  else:
    targets = targets.copy()

  requested_tfs = _normalise_filter(tf, "TF", required=True)
  requested_cells = _normalise_filter(cell_type, "cell type", required=False)
  _validate_requested(requested_tfs, targets["TF"], "TF")
  if requested_cells is not None:
    _validate_requested(requested_cells, targets["cell_type"], "cell type")

  mask = targets["TF"].astype(str).isin(requested_tfs)
  if requested_cells is not None:
    mask &= targets["cell_type"].astype(str).isin(requested_cells)
  selected = targets.loc[mask].sort_values("index", kind="stable").copy()
  if selected.empty:
    raise ValueError(
        "No tracks match the requested TF and cell-type combination"
    )

  selected["name"] = (
      selected["TF"].astype(str)
      + " ("
      + selected["cell_type"].astype(str).map(_format_cell_type)
      + ")"
  )
  selected["strand"] = "."
  selected["measured_path"] = [
      _resolve_measured_path(
          path,
          data_root=data_root,
          targets_root=targets_root,
      )
      for path in selected["file_path"]
  ]
  metadata = selected.reset_index(drop=True)
  return TrackSelection(
      metadata=metadata,
      indices=metadata["index"].to_numpy(dtype=np.int64),
  )


def _format_cell_type(cell_type: str) -> str:
  return _CELL_TYPE_DISPLAY_NAMES.get(cell_type.casefold(), cell_type)


def _normalise_filter(
    value: str | Sequence[str] | None,
    label: str,
    *,
    required: bool,
) -> list[str] | None:
  if value is None:
    if required:
      raise ValueError(f"At least one {label} must be requested")
    return None
  values = [value] if isinstance(value, str) else list(value)
  values = [str(item) for item in values if str(item)]
  if not values:
    if required:
      raise ValueError(f"At least one {label} must be requested")
    raise ValueError(f"{label.capitalize()} selection cannot be empty")
  return list(dict.fromkeys(values))


def _validate_requested(
    requested: Sequence[str], available: pd.Series, label: str
) -> None:
  available_values = sorted(available.astype(str).unique())
  unknown = sorted(set(requested).difference(available_values))
  if unknown:
    raise ValueError(
        f"Unknown {label}: {', '.join(unknown)}. Available values: "
        f"{', '.join(available_values)}"
    )


def _resolve_measured_path(
    path: str | Path,
    *,
    data_root: str | Path | None,
    targets_root: str | Path,
) -> Path:
  source = Path(path).expanduser()
  if data_root is None:
    return source
  try:
    relative = source.relative_to(Path(targets_root).expanduser())
  except ValueError:
    return source
  return Path(data_root).expanduser() / relative


__all__ = [
    "DEFAULT_DATA_ROOT",
    "DEFAULT_TARGETS_ROOT",
    "TrackSelection",
    "load_targets",
    "select_tracks",
]
