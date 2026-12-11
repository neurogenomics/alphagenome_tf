"""Calculates per-track test set metrics for a trained checkpoint."""
from __future__ import annotations

import argparse
import functools
from dataclasses import dataclass
from pathlib import Path

import jax
import numpy as np
import pandas as pd
from alphagenome.models import dna_model as ag_dna_model
from alphagenome_research.model import dna_model as research_dna_model
from alphagenome_ft.finetune.data import prepare_batch

from alphagenome_tf.finetune import H5DataModule, prepare_head_specs_from_targets_csv
from alphagenome_tf.finetune.custom_model_local import load_checkpoint
from alphagenome_tf.finetune.train import _shard_batch, register_predefined_heads
from alphagenome_tf.finetune.train_utils import (
    get_head_prediction_array,
    unshard_pmap_array,
)


_SOFT_CLIP_VALUE = 10.0
_POSITIONAL_WEIGHT = 5.0
_BASE_MODEL_OUTPUT_LENGTH_BP = 196_608


@dataclass
class PerTrackMoments:
    sum_pred: np.ndarray
    sum_target: np.ndarray
    sum_pred_sq: np.ndarray
    sum_target_sq: np.ndarray
    sum_pred_target: np.ndarray
    count: np.ndarray

    @classmethod
    def create(cls, num_tracks: int) -> "PerTrackMoments":
        zeros = np.zeros((num_tracks,), dtype=np.float64)
        return cls(
            sum_pred=zeros.copy(),
            sum_target=zeros.copy(),
            sum_pred_sq=zeros.copy(),
            sum_target_sq=zeros.copy(),
            sum_pred_target=zeros.copy(),
            count=zeros.copy(),
        )

    def update(self, predictions: np.ndarray, targets: np.ndarray) -> None:
        pred = np.asarray(predictions, dtype=np.float64)
        tgt = np.asarray(targets, dtype=np.float64)
        if pred.shape != tgt.shape:
            raise ValueError(
                f"Predictions and targets must match shape, got {pred.shape} vs {tgt.shape}."
            )
        pred_flat = pred.reshape(-1, pred.shape[-1])
        tgt_flat = tgt.reshape(-1, tgt.shape[-1])

        self.sum_pred += pred_flat.sum(axis=0)
        self.sum_target += tgt_flat.sum(axis=0)
        self.sum_pred_sq += np.square(pred_flat).sum(axis=0)
        self.sum_target_sq += np.square(tgt_flat).sum(axis=0)
        self.sum_pred_target += np.multiply(pred_flat, tgt_flat).sum(axis=0)
        self.count += pred_flat.shape[0]

    def pearson_per_track(self) -> np.ndarray:
        numerator = self.count * self.sum_pred_target - self.sum_pred * self.sum_target
        pred_var = self.count * self.sum_pred_sq - np.square(self.sum_pred)
        target_var = self.count * self.sum_target_sq - np.square(self.sum_target)
        denominator = np.sqrt(np.maximum(pred_var * target_var, 0.0))

        out = np.full_like(denominator, np.nan, dtype=np.float64)
        valid = denominator > 1e-10
        out[valid] = numerator[valid] / denominator[valid]
        return out


def center_crop_bins(values: np.ndarray, num_bins: int) -> np.ndarray:
    """Return a centered bin window without changing batch or track axes."""
    array = np.asarray(values)
    if array.ndim != 3:
        raise ValueError(
            f"Expected [batch, bins, tracks] values, got shape {array.shape}."
        )
    if num_bins <= 0:
        raise ValueError(f"num_bins must be positive, got {num_bins}.")

    available_bins = array.shape[1]
    if num_bins > available_bins:
        raise ValueError(
            f"Cannot crop {available_bins} bins to a larger {num_bins}-bin window."
        )
    excess_bins = available_bins - num_bins
    if excess_bins % 2:
        raise ValueError(
            "Cannot center-crop an odd bin difference: "
            f"{available_bins} versus {num_bins}."
        )
    start = excess_bins // 2
    return array[:, start : start + num_bins, :]


def crop_to_base_model_window(
    predictions: np.ndarray,
    targets: np.ndarray,
    target_bin_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Center-crop metric inputs to AlphaGenome's 196,608 bp output window."""
    if _BASE_MODEL_OUTPUT_LENGTH_BP % target_bin_size:
        raise ValueError(
            f"Base output length {_BASE_MODEL_OUTPUT_LENGTH_BP} is not divisible "
            f"by target_bin_size={target_bin_size}."
        )
    num_bins = _BASE_MODEL_OUTPUT_LENGTH_BP // target_bin_size
    return center_crop_bins(predictions, num_bins), center_crop_bins(
        targets, num_bins
    )


def _targets_scaling(
    targets: np.ndarray,
    track_means: np.ndarray,
    resolution: int,
    apply_squashing: bool,
) -> np.ndarray:
    scaled = targets / (track_means[None, None, :] * float(resolution)).astype(
        targets.dtype, copy=False
    )
    if apply_squashing:
        scaled = np.power(scaled, 0.75)
    return np.where(
        scaled > _SOFT_CLIP_VALUE,
        2.0 * np.sqrt(scaled * _SOFT_CLIP_VALUE) - _SOFT_CLIP_VALUE,
        scaled,
    ).astype(np.float32, copy=False)


def _safe_masked_mean_keep_track(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    mask_f = mask.astype(np.float32, copy=False)
    numer = np.sum(values * mask_f, axis=(0, 1, 2), dtype=np.float64)
    denom = np.sum(mask_f, axis=(0, 1, 2), dtype=np.float64)
    denom = np.maximum(1.0, denom)
    return (numer / denom).astype(np.float64, copy=False)


def poisson_multinomial_loss_per_track(
    *,
    scaled_predictions: np.ndarray,
    targets: np.ndarray,
    track_means: np.ndarray,
    resolution: int,
    apply_squashing: bool,
) -> np.ndarray:
    y_pred = np.asarray(scaled_predictions, dtype=np.float32)
    y_true = _targets_scaling(
        np.asarray(targets, dtype=np.float32),
        np.asarray(track_means, dtype=np.float32),
        resolution=resolution,
        apply_squashing=apply_squashing,
    )

    multinomial_resolution = int(2**17) // int(resolution)
    if y_pred.shape[-2] % multinomial_resolution != 0:
        raise ValueError(
            f"y_pred.shape[-2]={y_pred.shape[-2]} must be divisible by multinomial_resolution={multinomial_resolution}."
        )

    mask = np.ones((y_pred.shape[0], 1, y_pred.shape[-1]), dtype=bool)
    y_true = np.maximum(y_true, 0.0) * mask
    y_pred = y_pred * mask

    num_segments = y_pred.shape[-2] // multinomial_resolution
    y_true = y_true.reshape(
        y_true.shape[0], num_segments, multinomial_resolution, y_true.shape[-1]
    )
    y_pred = y_pred.reshape(
        y_pred.shape[0], num_segments, multinomial_resolution, y_pred.shape[-1]
    )

    total_pred = np.sum(y_pred, axis=2, keepdims=True, dtype=np.float32)
    total_true = np.sum(y_true, axis=2, keepdims=True, dtype=np.float32)
    seg_mask = np.broadcast_to(mask[:, None, :, :], total_pred.shape)

    y_pred_logits = np.log(total_pred + 1e-7)
    min_value = total_true - total_true * np.log(total_true + 1e-7)
    poisson = (total_pred - total_true * y_pred_logits) - min_value
    loss_total = _safe_masked_mean_keep_track(poisson, seg_mask)
    loss_total /= float(multinomial_resolution)

    prob_predictions = y_pred / (total_pred + 1e-7)
    positional = -y_true * np.log(prob_predictions + 1e-7)
    pos_mask = np.broadcast_to(seg_mask, positional.shape)
    loss_positional = _safe_masked_mean_keep_track(positional, pos_mask)

    return loss_total + _POSITIONAL_WEIGHT * loss_positional


def load_track_names(targets_csv: Path, fallback_names: list[str]) -> list[str]:
    df = pd.read_csv(targets_csv)
    if "index" in df.columns:
        df = df.sort_values("index", kind="stable")

    if {"cell_type", "TF"}.issubset(df.columns):
        names = [f"{row.cell_type}/{row.TF}" for row in df.itertuples(index=False)]
    else:
        names = fallback_names

    if len(names) != len(fallback_names):
        raise ValueError(
            f"Track count mismatch between targets CSV ({len(names)}) and head spec ({len(fallback_names)})."
        )
    return names


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained checkpoint on valid/test with per-track loss and Pearson R."
    )
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--checkpoint_dir", type=Path, required=True)
    parser.add_argument("--output_csv", type=Path, required=True)
    parser.add_argument("--head_name", type=str, default="chip_tf_901")
    parser.add_argument(
        "--head_kind",
        type=str,
        default="chip_tf",
        choices=("chip_tf", "chip_histone"),
    )
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--target_bin_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seq_length", type=int, default=1_048_576)
    parser.add_argument("--base_model_version", type=str, default="all_folds")
    parser.add_argument("--base_checkpoint_path", type=str, default=None)
    parser.add_argument("--max_eval_steps", type=int, default=None)
    parser.add_argument(
        "--match-base",
        action="store_true",
        help=(
            "Compute Pearson correlations over the central 196,608 bp, matching "
            "the base AlphaGenome evaluation window. Loss remains full-window."
        ),
    )
    args = parser.parse_args()

    data_path = args.data_dir.expanduser()
    if data_path.is_file():
        if data_path.suffix != ".h5":
            raise ValueError(f"Expected an H5 input file, got {data_path}.")
        metadata_h5_path = data_path
        required_splits = ("test",)
        eval_splits = ("test",)
    else:
        metadata_h5_path = data_path / "train.h5"
        required_splits = ("train",)
        eval_splits = ("valid", "test")

    num_devices = jax.device_count()
    global_batch_size = args.batch_size * num_devices
    head_specs = prepare_head_specs_from_targets_csv(
        targets_csv=args.targets,
        head_id=args.head_name,
        h5_path=metadata_h5_path,
        source="predefined",
        kind=args.head_kind,
        organism="HOMO_SAPIENS",
    )
    register_predefined_heads(head_specs)

    data_module = H5DataModule(
        head_specs=head_specs,
        h5_path=data_path,
        batch_size=global_batch_size,
        shuffle=False,
        drop_last=True,
        target_bin_size=args.target_bin_size,
        target_pooling="mean",
        num_workers=args.num_workers,
        required_splits=required_splits,
    )

    model = load_checkpoint(
        args.checkpoint_dir,
        base_model_version=args.base_model_version,
        base_checkpoint_path=args.base_checkpoint_path,
        init_seq_len=args.seq_length,
    )

    head_names = [spec.head_id for spec in head_specs]
    if len(head_names) != 1:
        raise ValueError(f"Expected one head spec, found {len(head_names)}")
    head_name = head_names[0]
    head_spec = head_specs[0]
    head_config = model.get_head_config(head_name)

    if not hasattr(head_config, "resolutions"):
        raise ValueError(
            "Per-track poisson multinomial loss requires genome tracks head."
        )
    resolutions = sorted(int(r) for r in head_config.resolutions)
    apply_squashing = bool(getattr(head_config, "apply_squashing", False))
    track_means = np.asarray(
        [
            1.0 if t.nonzero_mean is None else float(t.nonzero_mean)
            for t in head_spec.tracks
        ],
        dtype=np.float32,
    )

    organism_enum = ag_dna_model.Organism.HOMO_SAPIENS
    organism_index_value = research_dna_model.convert_to_organism_index(organism_enum)
    strand_reindexing = model._metadata[organism_enum].strand_reindexing

    loss_fn = model.create_loss_fn_for_head(head_name)
    devices = jax.local_devices()
    num_local_devices = len(devices)

    @functools.partial(jax.pmap, axis_name="data")
    def eval_step(params, state, batch):
        predictions = model._predict(
            params,
            state,
            batch["sequences"],
            batch["organism_index"],
            negative_strand_mask=batch["negative_strand_mask"],
            strand_reindexing=batch["strand_reindexing"],
        )
        loss_dict = loss_fn(
            predictions[head_name],
            {
                "targets": batch[f"targets_{head_name}"],
                "organism_index": batch["organism_index"],
            },
        )
        loss_value = jax.lax.pmean(loss_dict["loss"], axis_name="data")
        return loss_value, predictions[head_name]

    def evaluate_split(split: str) -> tuple[np.ndarray, np.ndarray]:
        loss_values: list[np.ndarray] = []
        pearson = PerTrackMoments.create(len(head_spec.tracks))
        seen_steps = 0

        for batch_np in data_module.iter_batches(split):
            if args.max_eval_steps is not None and seen_steps >= args.max_eval_steps:
                break

            batch = prepare_batch(batch_np, organism_index_value, head_names)
            batch = _shard_batch(batch, num_local_devices)
            batch["strand_reindexing"] = strand_reindexing_replicated

            _, predictions = eval_step(replicated_params, replicated_state, batch)

            pred_array = get_head_prediction_array(predictions, head_config)
            pred_unsharded = unshard_pmap_array(pred_array)
            target_unsharded = unshard_pmap_array(batch[f"targets_{head_name}"])
            pearson_predictions = pred_unsharded
            pearson_targets = target_unsharded
            if args.match_base:
                pearson_predictions, pearson_targets = crop_to_base_model_window(
                    pearson_predictions,
                    pearson_targets,
                    args.target_bin_size,
                )
            pearson.update(pearson_predictions, pearson_targets)

            batch_track_loss = np.zeros((len(head_spec.tracks),), dtype=np.float64)
            for resolution in resolutions:
                key = f"scaled_predictions_{resolution}bp"
                if key not in predictions:
                    raise KeyError(
                        f"Expected prediction key '{key}' for head '{head_name}'."
                    )
                scaled_pred = unshard_pmap_array(predictions[key])
                targets = target_unsharded
                if resolution != args.target_bin_size:
                    raise ValueError(
                        f"Unsupported resolution {resolution} for target_bin_size={args.target_bin_size}."
                    )
                batch_track_loss += poisson_multinomial_loss_per_track(
                    scaled_predictions=scaled_pred,
                    targets=targets,
                    track_means=track_means,
                    resolution=resolution,
                    apply_squashing=apply_squashing,
                )
            loss_values.append(batch_track_loss)
            seen_steps += 1

        if not loss_values:
            return (
                np.full((len(head_spec.tracks),), np.nan, dtype=np.float64),
                np.full((len(head_spec.tracks),), np.nan, dtype=np.float64),
            )
        return np.mean(
            np.stack(loss_values, axis=0), axis=0
        ), pearson.pearson_per_track()

    with model._device_context:
        replicated_params = jax.device_put_replicated(model._params, devices)
        replicated_state = jax.device_put_replicated(model._state, devices)
        strand_reindexing_replicated = jax.device_put_replicated(
            strand_reindexing, devices
        )

        split_metrics = {
            split: evaluate_split(split) for split in eval_splits
        }

    fallback_track_names = [track.name for track in head_spec.tracks]
    track_names = load_track_names(args.targets, fallback_track_names)
    output_columns: dict[str, np.ndarray | list[str]] = {
        "track_idx": np.arange(len(track_names), dtype=np.int64),
        "track_name": track_names,
    }
    for split, (loss, pearson) in split_metrics.items():
        prefix = "eval" if split == "valid" else split
        output_columns[f"{prefix}_loss"] = loss
        output_columns[f"{prefix}_pearson"] = pearson
    df = pd.DataFrame(output_columns)

    output_csv = args.output_csv.expanduser().resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Wrote per-track metrics to {output_csv}")


if __name__ == "__main__":
    main()
