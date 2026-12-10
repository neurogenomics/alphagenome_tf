"""Shared path and table-loading helpers for figure plotting scripts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIGURE_DATA_DIR = REPO_ROOT / "figure_data"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "figures"
DEFAULT_CHECKPOINT_DIR = REPO_ROOT / "assets" / "alphagenome_tf" / "best"


def resolve_data_file(directory: Path, filename: str) -> Path:
  """Resolve a data file, checking exact name, ``.gz`` variant, or plain stem."""
  candidates = [directory / filename]
  if filename.endswith(".gz"):
    candidates.append(directory / filename[:-3])
  else:
    candidates.append(directory / f"{filename}.gz")
  for path in candidates:
    if path.exists():
      return path
  tried = ", ".join(str(p) for p in candidates)
  raise FileNotFoundError(f"Could not find {filename}; tried: {tried}")


def read_csv_table(directory: Path, filename: str, **kwargs: Any) -> pd.DataFrame:
  """Read a CSV or gzipped CSV table from ``directory``."""
  path = resolve_data_file(directory, filename)
  return pd.read_csv(path, **kwargs)
