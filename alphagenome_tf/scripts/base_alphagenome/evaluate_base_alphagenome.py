"""Evaluate base AlphaGenome CHIP_TF tracks on its held-out test set.

The evaluator streams only the CHIP_TF TFRecords and computes one Pearson
correlation per track over all valid 128 bp bins in the selected test batches.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np
import pandas as pd

from alphagenome_tf.vep.base import (
    create_fast_chip_tf_predictor as create_no_decoder_predictor,
    load_base_model,
    load_base_target_metadata as load_target_metadata,
)


DEFAULT_TARGETS_CSV = Path("data/base_alphagenome_targets.csv")


@dataclass
class PerTrackMoments:
  """Streaming sufficient statistics for masked Pearson correlations."""

  sum_pred: np.ndarray
  sum_target: np.ndarray
  sum_pred_sq: np.ndarray
  sum_target_sq: np.ndarray
  sum_pred_target: np.ndarray
  count: np.ndarray

  @classmethod
  def create(cls, num_tracks: int) -> "PerTrackMoments":
    zeros = np.zeros(num_tracks, dtype=np.float64)
    return cls(
        sum_pred=zeros.copy(),
        sum_target=zeros.copy(),
        sum_pred_sq=zeros.copy(),
        sum_target_sq=zeros.copy(),
        sum_pred_target=zeros.copy(),
        count=zeros.copy(),
    )

  def update(
      self,
      predictions: np.ndarray,
      targets: np.ndarray,
      mask: np.ndarray,
  ) -> None:
    pred = np.asarray(predictions, dtype=np.float64)
    target = np.asarray(targets, dtype=np.float64)
    if pred.shape != target.shape:
      raise ValueError(
          "Predictions and targets must match, got "
          f"{pred.shape} and {target.shape}."
      )
    if pred.ndim != 3 or pred.shape[-1] != self.count.size:
      raise ValueError(
          "Expected [batch, bins, tracks] values with "
          f"{self.count.size} tracks, got {pred.shape}."
      )

    try:
      valid = np.broadcast_to(np.asarray(mask, dtype=bool), pred.shape).copy()
    except ValueError as error:
      raise ValueError(
          f"Mask shape {np.shape(mask)} is not broadcastable to {pred.shape}."
      ) from error
    valid &= np.isfinite(pred) & np.isfinite(target)

    pred = np.where(valid, pred, 0.0)
    target = np.where(valid, target, 0.0)
    self.sum_pred += pred.sum(axis=(0, 1))
    self.sum_target += target.sum(axis=(0, 1))
    self.sum_pred_sq += np.square(pred).sum(axis=(0, 1))
    self.sum_target_sq += np.square(target).sum(axis=(0, 1))
    self.sum_pred_target += np.multiply(pred, target).sum(axis=(0, 1))
    self.count += valid.sum(axis=(0, 1))

  def pearson_r(self) -> np.ndarray:
    numerator = self.count * self.sum_pred_target - self.sum_pred * self.sum_target
    pred_var = self.count * self.sum_pred_sq - np.square(self.sum_pred)
    target_var = self.count * self.sum_target_sq - np.square(self.sum_target)
    denominator = np.sqrt(np.maximum(pred_var * target_var, 0.0))

    result = np.full(self.count.size, np.nan, dtype=np.float64)
    valid = denominator > 1e-10
    result[valid] = numerator[valid] / denominator[valid]
    return result


def centre_crop_predictions(
    predictions: np.ndarray, target_bins: int
) -> np.ndarray:
  """Crop model output to the centred label window."""
  if predictions.ndim != 3:
    raise ValueError(f"Expected 3D predictions, got {predictions.shape}.")
  prediction_bins = predictions.shape[1]
  if prediction_bins < target_bins:
    raise ValueError(
        f"Predictions have {prediction_bins} bins, fewer than {target_bins} labels."
    )
  excess_bins = prediction_bins - target_bins
  if excess_bins % 2:
    raise ValueError(
        "Cannot centre-crop predictions with an odd bin difference: "
        f"{prediction_bins} versus {target_bins}."
    )
  start = excess_bins // 2
  return predictions[:, start : start + target_bins, :]


def _unwrap_chip_tf_element(element: Any) -> Mapping[str, np.ndarray]:
  """Normalize the single-bundle dataset element returned by TensorFlow."""
  if isinstance(element, tuple):
    if len(element) != 1:
      raise ValueError(f"Expected one CHIP_TF bundle, received {len(element)}.")
    element = element[0]
  if not isinstance(element, Mapping):
    raise TypeError(f"Expected a mapping dataset element, got {type(element)!r}.")
  return element


def iter_test_batches(
    *, batch_size: int, dataset_path: str | None
) -> Iterator[Mapping[str, np.ndarray]]:
  """Yield all test batches, including a final partial batch."""
  from alphagenome.data import fold_intervals
  from alphagenome_research.io import bundles, dataset
  from alphagenome_research.model import dna_model

  ds = dataset.create_dataset(
      organism=dna_model.Organism.HOMO_SAPIENS,
      fold_split=dna_model.ModelVersion.ALL_FOLDS,
      subset=fold_intervals.Subset.TEST,
      bundles=[bundles.BundleName.CHIP_TF],
      path=dataset_path,
  )
  ds = ds.batch(batch_size, drop_remainder=False).prefetch(1)
  for element in ds.as_numpy_iterator():
    yield _unwrap_chip_tf_element(element)


def evaluate(
    *,
    model: Any,
    targets: pd.DataFrame,
    batch_size: int,
    dataset_path: str | None,
    max_batches: int | None,
    log_every: int,
) -> pd.DataFrame:
  """Evaluate selected tracks and return their global test-set metrics."""
  import jax
  from alphagenome_research.model import dna_model as research_dna_model

  track_indices = targets.index.to_numpy(dtype=np.int64)
  predictor = create_no_decoder_predictor(
      model=model, track_indices=track_indices
  )
  moments = PerTrackMoments.create(len(targets))
  organism_index = research_dna_model.convert_to_organism_index(
      research_dna_model.Organism.HOMO_SAPIENS
  )
  num_intervals = 0

  with model._device_context:
    for batch_number, batch in enumerate(
        iter_test_batches(batch_size=batch_size, dataset_path=dataset_path), start=1
    ):
      if max_batches is not None and batch_number > max_batches:
        break
      sequences = np.asarray(batch["dna_sequence"], dtype=np.float32)
      all_targets = np.asarray(batch["chip_tf"], dtype=np.float32)
      all_masks = np.asarray(batch["chip_tf_mask"], dtype=bool)
      if track_indices.max() >= all_targets.shape[-1]:
        raise ValueError(
            f"Largest selected track index is {track_indices.max()}, but test "
            f"targets contain {all_targets.shape[-1]} tracks."
        )

      batch_organism_index = np.full(
          sequences.shape[0], organism_index, dtype=np.int32
      )
      predictions = predictor(
          model._params,
          model._state,
          jax.device_put(sequences, model._device_context._device),
          jax.device_put(batch_organism_index, model._device_context._device),
      )
      predictions = centre_crop_predictions(
          np.asarray(predictions), all_targets.shape[1]
      )
      selected_targets = all_targets[..., track_indices]
      selected_masks = all_masks[..., track_indices]
      moments.update(predictions, selected_targets, selected_masks)
      num_intervals += sequences.shape[0]

      if log_every and batch_number % log_every == 0:
        print(f"Processed {batch_number} batches ({num_intervals} intervals).")

  if num_intervals == 0:
    raise ValueError("No test batches were evaluated.")

  results = targets.copy()
  results.insert(0, "track_index", results.index)
  results["n_observations"] = moments.count.astype(np.int64)
  results["test_pearson_r"] = moments.pearson_r()
  return results.reset_index(drop=True)


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description="Evaluate base AlphaGenome HepG2/K562 CHIP_TF test Pearson R."
  )
  parser.add_argument(
      "--targets-csv", type=Path, default=DEFAULT_TARGETS_CSV,
      help="Indexed original AlphaGenome CHIP_TF metadata CSV.",
  )
  parser.add_argument(
      "--checkpoint-path", type=Path, default=None,
      help="Local ALL_FOLDS checkpoint. Defaults to the Kaggle loader.",
  )
  parser.add_argument("--output-csv", type=Path, required=True)
  parser.add_argument(
      "--dataset-path", type=str, default=None,
      help="Override the default gs:// AlphaGenome TFRecord root.",
  )
  parser.add_argument("--batch-size", type=int, default=1)
  parser.add_argument(
      "--max-batches", type=int, default=None,
      help="Evaluate at most this many batches for a smoke test.",
  )
  parser.add_argument("--log-every", type=int, default=10)
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  if args.batch_size < 1:
    raise ValueError("--batch-size must be at least one.")
  if args.max_batches is not None and args.max_batches < 1:
    raise ValueError("--max-batches must be at least one.")
  if args.log_every < 0:
    raise ValueError("--log-every cannot be negative.")

  targets = load_target_metadata(args.targets_csv)
  print(
      f"Loaded {len(targets)} tracks: "
      f"{targets['biosample_name'].value_counts().to_dict()}."
  )
  model = load_base_model(args.checkpoint_path)
  results = evaluate(
      model=model,
      targets=targets,
      batch_size=args.batch_size,
      dataset_path=args.dataset_path,
      max_batches=args.max_batches,
      log_every=args.log_every,
  )
  output_csv = args.output_csv.expanduser().resolve()
  output_csv.parent.mkdir(parents=True, exist_ok=True)
  results.to_csv(output_csv, index=False)
  print(f"Wrote {len(results)} per-track metrics to {output_csv}.")


if __name__ == "__main__":
  main()
