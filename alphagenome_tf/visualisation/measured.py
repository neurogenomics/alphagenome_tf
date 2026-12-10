"""Measured ChIP signal loading for locus visualisations."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from alphagenome.data import genome as ag_genome

from alphagenome_tf.visualisation.tracks import TrackSelection


def read_measured_signal(
    h5_path: str | Path,
    chrom: str,
    start: int,
    end: int,
    *,
    resolution: int = 128,
) -> np.ndarray:
  """Read a base-resolution HDF5 slice and mean-pool it into bins."""
  path = Path(h5_path).expanduser()
  if not path.exists():
    raise FileNotFoundError(f"Measured signal file not found: {path}")
  if resolution <= 0:
    raise ValueError("resolution must be positive")
  if start < 0 or end <= start:
    raise ValueError(f"Invalid measured interval {chrom}:{start}-{end}")
  width = end - start
  if width % resolution:
    raise ValueError(
        f"Interval width {width} is not divisible by resolution {resolution}"
    )

  with h5py.File(path, "r") as handle:
    if chrom not in handle:
      keys = list(handle.keys())[:5]
      raise KeyError(
          f"Chromosome {chrom!r} not found in {path}. First few keys: {keys}"
      )
    dataset = handle[chrom]
    if end > dataset.shape[0]:
      raise ValueError(
          f"Interval {chrom}:{start}-{end} exceeds measured chromosome length "
          f"{dataset.shape[0]} in {path}"
      )
    raw = np.asarray(dataset[start:end], dtype=np.float32)

  if raw.shape != (width,):
    raise ValueError(
        f"Expected {width} bp, read shape {raw.shape} from {chrom}:{start}-{end}"
    )
  return raw.reshape(-1, resolution).mean(axis=1).astype(np.float32)


def read_measured_tracks(
    selection: TrackSelection,
    interval: ag_genome.Interval,
    *,
    resolution: int = 128,
) -> np.ndarray:
  """Read selected measured tracks as a ``[tracks, bins]`` array."""
  values = []
  for row in selection.metadata.itertuples(index=False):
    try:
      values.append(
          read_measured_signal(
              row.measured_path,
              interval.chromosome,
              interval.start,
              interval.end,
              resolution=resolution,
          )
      )
    except FileNotFoundError as error:
      raise FileNotFoundError(
          f"Measured signal for {row.name} not found: {row.measured_path}"
      ) from error
  return np.stack(values, axis=0).astype(np.float32, copy=False)


__all__ = ["read_measured_signal", "read_measured_tracks"]
