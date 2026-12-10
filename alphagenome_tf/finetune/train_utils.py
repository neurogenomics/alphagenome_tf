"""Training-time metric helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def unshard_pmap_array(value: Any) -> np.ndarray:
    """Collapse a pmapped array from [devices, per_device, ...] to [batch, ...]."""
    array = np.asarray(value)
    if array.ndim < 2:
        return array
    return array.reshape((-1, *array.shape[2:]))


def get_head_prediction_array(predictions: Any, head_config: Any) -> np.ndarray:
    """Extract the prediction tensor used for scalar metrics for a head."""
    if not isinstance(predictions, Mapping):
        raise TypeError(
            f"Expected head predictions to be a mapping, got {type(predictions)!r}."
        )

    if "predictions" in predictions:
        return np.asarray(predictions["predictions"])

    resolutions = getattr(head_config, "resolutions", None)
    if resolutions:
        resolution = sorted(int(r) for r in resolutions)[0]
        key = f"predictions_{resolution}bp"
        if key in predictions:
            return np.asarray(predictions[key])

    available_keys = ", ".join(str(key) for key in predictions.keys())
    raise KeyError(
        "Could not determine prediction tensor for head metrics. "
        f"Available keys: {available_keys}"
    )


class MeanPearsonR:
    """Memory-efficient mean Pearson correlation across tracks."""

    def __init__(self, num_tracks: int):
        self._num_tracks = int(num_tracks)
        self.reset()

    def reset(self) -> None:
        self._sum_pred = np.zeros(self._num_tracks, dtype=np.float64)
        self._sum_target = np.zeros(self._num_tracks, dtype=np.float64)
        self._sum_pred_sq = np.zeros(self._num_tracks, dtype=np.float64)
        self._sum_target_sq = np.zeros(self._num_tracks, dtype=np.float64)
        self._sum_pred_target = np.zeros(self._num_tracks, dtype=np.float64)
        self._count = np.zeros(self._num_tracks, dtype=np.float64)

    def update(self, predictions: Any, targets: Any) -> None:
        pred = np.asarray(predictions, dtype=np.float64)
        tgt = np.asarray(targets, dtype=np.float64)
        if pred.shape != tgt.shape:
            raise ValueError(
                f"Predictions and targets must have the same shape, got {pred.shape} and {tgt.shape}."
            )
        if pred.ndim < 2:
            raise ValueError(
                f"Expected predictions/targets with trailing track dimension, got shape {pred.shape}."
            )
        if pred.shape[-1] != self._num_tracks:
            raise ValueError(
                f"Expected {self._num_tracks} tracks, got {pred.shape[-1]}."
            )

        pred_flat = pred.reshape(-1, pred.shape[-1])
        tgt_flat = tgt.reshape(-1, tgt.shape[-1])

        self._sum_pred += pred_flat.sum(axis=0)
        self._sum_target += tgt_flat.sum(axis=0)
        self._sum_pred_sq += np.square(pred_flat).sum(axis=0)
        self._sum_target_sq += np.square(tgt_flat).sum(axis=0)
        self._sum_pred_target += np.multiply(pred_flat, tgt_flat).sum(axis=0)
        self._count += pred_flat.shape[0]

    def compute(self) -> dict[str, float | int]:
        numerator = (
            self._count * self._sum_pred_target - self._sum_pred * self._sum_target
        )
        pred_var = self._count * self._sum_pred_sq - np.square(self._sum_pred)
        target_var = self._count * self._sum_target_sq - np.square(self._sum_target)
        denominator = np.sqrt(np.maximum(pred_var * target_var, 0.0))

        valid_mask = denominator > 1e-10
        valid_tracks = int(np.sum(valid_mask))
        if valid_tracks == 0:
            return {"pearson_r": 0.0, "num_tracks_evaluated": 0}

        correlations = np.zeros(self._num_tracks, dtype=np.float64)
        correlations[valid_mask] = numerator[valid_mask] / denominator[valid_mask]
        return {
            "pearson_r": float(np.mean(correlations[valid_mask])),
            "num_tracks_evaluated": valid_tracks,
        }
