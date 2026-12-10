"""Runtime alignment of fine-tuned and base AlphaGenome CHIP_TF tracks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BaseTrackOverlap:
  """Selected one-to-one base tracks and their fine-tuned counterparts."""

  model_mask: np.ndarray
  base_mask: np.ndarray
  base_target_index_by_model_target: dict[int, int]
  selected: pd.DataFrame


def base_cell_line_masks(base_targets: pd.DataFrame) -> dict[str, np.ndarray]:
  """Return HepG2 and K562 masks in base prediction-vector order."""
  if "biosample_name" not in base_targets:
    raise ValueError("base target metadata is missing biosample_name")
  cells = base_targets["biosample_name"].astype(str).str.lower()
  masks = {
      "HepG2": (cells == "hepg2").to_numpy(),
      "K562": (cells == "k562").to_numpy(),
  }
  if any(not mask.any() for mask in masks.values()):
    raise ValueError("base target metadata must contain HepG2 and K562 tracks")
  return masks


def resolve_base_track_overlap(
    model_targets: pd.DataFrame, base_targets: pd.DataFrame
) -> BaseTrackOverlap:
  """Match TF/cell pairs, preferring unmodified base experiments.

  The base metadata index is the original CHIP_TF channel index. The returned
  base mask follows the supplied base metadata row order, which is the order
  used by the base predictor.
  """
  required_model = {"index", "cell_type", "TF"}
  required_base = {
      "biosample_name", "transcription_factor", "genetically_modified"
  }
  missing_model = required_model - set(model_targets)
  missing_base = required_base - set(base_targets)
  if missing_model:
    raise ValueError(
        "model targets missing columns: " + ", ".join(sorted(missing_model))
    )
  if missing_base:
    raise ValueError(
        "base targets missing columns: " + ", ".join(sorted(missing_base))
    )

  model = model_targets.copy()
  model["model_target_index"] = pd.to_numeric(
      model["index"], errors="raise"
  ).astype(np.int64)
  expected_model_indices = np.arange(len(model), dtype=np.int64)
  if not np.array_equal(
      model["model_target_index"].to_numpy(), expected_model_indices
  ):
    raise ValueError("model target index must equal prediction-vector order")
  model["cell"] = model["cell_type"].astype(str).str.lower()
  model["tf"] = model["TF"].astype(str).str.upper()

  base = base_targets.copy()
  if not pd.api.types.is_integer_dtype(base.index):
    try:
      base.index = base.index.astype(np.int64)
    except (TypeError, ValueError) as error:
      raise ValueError("base target indices must be integers") from error
  if not base.index.is_unique:
    raise ValueError("base target metadata has duplicate channel indices")
  base["base_track_index"] = base.index.to_numpy(dtype=np.int64)
  base["cell"] = base["biosample_name"].astype(str).str.lower()
  base["tf"] = base["transcription_factor"].astype(str).str.upper()
  base["genetically_modified"] = base["genetically_modified"].astype(bool)

  candidates = model[["model_target_index", "cell", "tf"]].merge(
      base[["base_track_index", "cell", "tf", "genetically_modified"]],
      on=["cell", "tf"],
      how="inner",
      validate="one_to_many",
  )
  if candidates.empty:
    raise ValueError("no fine-tuned targets overlap the base target metadata")
  candidates["modified_priority"] = candidates["genetically_modified"].astype(
      np.int8
  )
  selected = candidates.sort_values(
      ["model_target_index", "modified_priority", "base_track_index"],
      kind="stable",
  ).drop_duplicates("model_target_index", keep="first")
  selected = selected.sort_values(
      "model_target_index", kind="stable"
  ).reset_index(drop=True)

  base_position = {
      int(track_index): position
      for position, track_index in enumerate(
          base.index.to_numpy(dtype=np.int64)
      )
  }
  model_mask = np.zeros(len(model), dtype=bool)
  model_mask[selected["model_target_index"].to_numpy(dtype=np.int64)] = True
  base_mask = np.zeros(len(base), dtype=bool)
  base_positions = np.asarray(
      [base_position[int(index)] for index in selected["base_track_index"]],
      dtype=np.int64,
  )
  base_mask[base_positions] = True
  target_index_map = dict(
      zip(
          selected["model_target_index"].astype(int),
          base_positions.astype(int),
          strict=True,
      )
  )
  return BaseTrackOverlap(
      model_mask=model_mask,
      base_mask=base_mask,
      base_target_index_by_model_target=target_index_map,
      selected=selected.drop(columns="modified_priority"),
  )
