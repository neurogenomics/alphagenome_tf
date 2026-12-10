"""Inference helpers for AlphaGenome variant effect prediction."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_SEQ_LENGTH = 1_048_576
DEFAULT_RESOLUTION = 128
DEFAULT_MODEL_CROP = 0


def reverse_complement_one_hot(sequence: np.ndarray) -> np.ndarray:
    """Reverse complement a one-hot DNA sequence with A/C/G/T channel order."""
    return sequence[::-1][:, [3, 2, 1, 0]]


def infer_head_name_from_checkpoint(checkpoint_dir: Path) -> str:
    """Infer the trained head alias from checkpoint metadata."""
    config_path = checkpoint_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Checkpoint config not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    custom_heads = list(config.get("custom_heads", ()))
    if not custom_heads:
        raise ValueError(f"Checkpoint config contains no custom_heads: {config_path}")
    return str(custom_heads[0])


def _extract_head_predictions(head_output: Any) -> Any:
    """Extract the prediction array from a head output mapping."""
    if not hasattr(head_output, "keys"):
        raise TypeError(f"Expected head output mapping, got {type(head_output)!r}")
    if "predictions" in head_output:
        return head_output["predictions"]
    if "predictions_128bp" in head_output:
        return head_output["predictions_128bp"]
    available = ", ".join(str(key) for key in head_output.keys())
    raise KeyError(f"Could not find prediction tensor. Available keys: {available}")


def _normalize_prediction_axes(predictions: np.ndarray) -> np.ndarray:
    """Normalize predictions to [batch, tracks, bins]."""
    array = np.asarray(predictions)
    if array.ndim != 3:
        raise ValueError(f"Expected 3D predictions, got shape {array.shape}")

    # Expected AlphaGenome layout is [batch, bins, tracks].
    if array.shape[1] >= array.shape[2]:
        return np.transpose(array, (0, 2, 1))
    return array


def prediction_only_organism_settings() -> dict[Any, Any]:
    """Build organism settings needed only for direct sequence prediction."""
    from alphagenome_research.model import dna_model as research_dna_model

    return {
        organism: research_dna_model.OrganismSettings()
        for organism in research_dna_model.Organism
    }


@dataclass
class AlphaGenomePredictor:
    """Thin wrapper around a loaded finetuned AlphaGenome checkpoint."""

    model: Any
    head_name: str
    seq_length: int = DEFAULT_SEQ_LENGTH
    model_resolution: int = DEFAULT_RESOLUTION
    model_crop: int = DEFAULT_MODEL_CROP
    organism: str = "HOMO_SAPIENS"

    def __post_init__(self) -> None:
        self.seq_length = int(self.seq_length)
        self.model_resolution = int(self.model_resolution)
        self.model_crop = int(self.model_crop)

        try:
            from alphagenome.models import dna_model as ag_dna_model
            from alphagenome_research.model import dna_model as research_dna_model
        except ImportError:
            self._organism_enum = None
            self._organism_index_value = 0
            self._strand_reindexing = None
            return

        organism_enum = ag_dna_model.Organism[self.organism]
        self._organism_enum = organism_enum
        self._organism_index_value = research_dna_model.convert_to_organism_index(
            organism_enum
        )
        self._strand_reindexing = self.model._metadata[organism_enum].strand_reindexing

    def _predict_batch(self, sequences: np.ndarray) -> np.ndarray:
        """Run a forward pass and return [batch, tracks, bins]."""
        return np.asarray(self._predict_batch_jax(sequences))

    def _predict_batch_jax(self, sequences: Any) -> Any:
        """Run a differentiable forward pass returning [batch, tracks, bins]."""
        import jax
        import jax.numpy as jnp

        batch_size = int(sequences.shape[0])
        with self.model._device_context:
            predictions = self.model._predict(
                self.model._params,
                self.model._state,
                jnp.asarray(sequences, dtype=jnp.float32),
                jnp.full((batch_size,), self._organism_index_value, dtype=jnp.int32),
                negative_strand_mask=jnp.zeros((batch_size,), dtype=bool),
                strand_reindexing=jax.device_put(
                    self._strand_reindexing,
                    self.model._device_context._device,
                ),
            )
        head_output = predictions[self.head_name]
        prediction_array = _extract_head_predictions(head_output)
        if prediction_array.shape[1] >= prediction_array.shape[2]:
            return jnp.transpose(prediction_array, (0, 2, 1))
        return prediction_array

    def predict_jax(self, sequences: Any, *, rc: bool = False) -> Any:
        """Return differentiable batched predictions for attribution methods."""
        import jax.numpy as jnp

        sequence_batch = jnp.asarray(sequences, dtype=jnp.float32)
        predictions = self._predict_batch_jax(sequence_batch)
        if not rc:
            return predictions
        rc_batch = sequence_batch[:, ::-1, :][:, :, jnp.array([3, 2, 1, 0])]
        rc_predictions = self._predict_batch_jax(rc_batch)[:, :, ::-1]
        return (predictions + rc_predictions) / 2.0

    def predict(self, sequences: np.ndarray) -> np.ndarray:
        """Predict the fine-tuned head without reverse-complement averaging."""
        sequence_batch = np.asarray(sequences, dtype=np.float32)
        if sequence_batch.ndim == 2:
            sequence_batch = sequence_batch[np.newaxis, ...]
            squeeze = True
        else:
            squeeze = False

        predictions = self._predict_batch(sequence_batch)
        if squeeze:
            return predictions[0]
        return predictions

    def predict_with_rc(self, sequences: np.ndarray) -> np.ndarray:
        """Predict and average forward and reverse-complement outputs."""
        sequence_batch = np.asarray(sequences, dtype=np.float32)
        if sequence_batch.ndim == 2:
            sequence_batch = sequence_batch[np.newaxis, ...]
            squeeze = True
        else:
            squeeze = False

        pred = self._predict_batch(sequence_batch)
        rc_batch = np.stack(
            [reverse_complement_one_hot(sequence) for sequence in sequence_batch],
            axis=0,
        )
        pred_rc = self._predict_batch(rc_batch)[:, :, ::-1]
        pred_avg = (pred + pred_rc) / 2.0
        if squeeze:
            return pred_avg[0]
        return pred_avg


def load_predictor_from_checkpoint(
    checkpoint_dir: Path,
    *,
    targets_csv: Path,
    head_name: str | None,
    seq_length: int,
    base_model_version: str = "all_folds",
    base_checkpoint_path: str | None = None,
    device: Any = None,
    organism_settings: Any | None = None,
    use_transformer_output_only: bool | None = None,
) -> AlphaGenomePredictor:
    """Load a trained AlphaGenome checkpoint and wrap it for VEP inference."""
    from alphagenome_tf.finetune import prepare_head_specs_from_targets_csv
    from alphagenome_tf.finetune.custom_model_local import load_checkpoint
    from alphagenome_tf.finetune.train import register_predefined_heads

    resolved_head_name = head_name or infer_head_name_from_checkpoint(checkpoint_dir)
    head_specs = prepare_head_specs_from_targets_csv(
        targets_csv=targets_csv,
        head_id=resolved_head_name,
        h5_path=targets_csv,
        source="predefined",
        kind="chip_tf",
        organism="HOMO_SAPIENS",
    )
    register_predefined_heads(head_specs)
    if organism_settings is None:
        organism_settings = prediction_only_organism_settings()
    model = load_checkpoint(
        checkpoint_dir,
        base_model_version=base_model_version,
        organism_settings=organism_settings,
        base_checkpoint_path=base_checkpoint_path,
        device=device,
        init_seq_len=seq_length,
        use_transformer_output_only=use_transformer_output_only,
    )
    return AlphaGenomePredictor(
        model=model,
        head_name=resolved_head_name,
        seq_length=seq_length,
    )
