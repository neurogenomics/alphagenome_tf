"""Prediction helpers for the original AlphaGenome CHIP_TF head."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from alphagenome_tf.vep.inference import (
    _normalize_prediction_axes,
    prediction_only_organism_settings,
    reverse_complement_one_hot,
)


def load_base_target_metadata(path: Path) -> pd.DataFrame:
  """Load HepG2/K562 base CHIP_TF metadata by original channel index."""
  targets = pd.read_csv(path, index_col=0)
  if targets.index.hasnans:
    raise ValueError(f"Target metadata has missing track indices: {path}")
  try:
    targets.index = pd.Index(targets.index.astype(np.int64), name="track_index")
  except (TypeError, ValueError) as error:
    raise ValueError(
        f"Target metadata indices must be integers: {path}"
    ) from error
  if not targets.index.is_unique:
    raise ValueError(f"Target metadata has duplicate track indices: {path}")
  if "biosample_name" not in targets:
    raise ValueError(f"Target metadata is missing 'biosample_name': {path}")
  expected_cells = {"HepG2", "K562"}
  observed_cells = set(targets["biosample_name"])
  if not observed_cells.issubset(expected_cells):
    raise ValueError(
        "Target metadata must contain only HepG2/K562 tracks, found "
        f"{sorted(observed_cells)}."
    )
  if observed_cells != expected_cells:
    raise ValueError(
        "Target metadata must contain both HepG2 and K562 tracks, found "
        f"{sorted(observed_cells)}."
    )
  if (targets.index < 0).any():
    raise ValueError(f"Target metadata has negative track indices: {path}")
  return targets


def load_base_model(checkpoint_path: Path | None):
  """Load the ALL_FOLDS base model without reference genome resources."""
  from alphagenome_research.model import dna_model

  settings = prediction_only_organism_settings()
  if checkpoint_path is not None:
    return dna_model.create(
        checkpoint_path.expanduser().resolve(), organism_settings=settings
    )
  return dna_model.create_from_kaggle(
      dna_model.ModelVersion.ALL_FOLDS, organism_settings=settings
  )


def create_fast_chip_tf_predictor(*, model: Any, track_indices: np.ndarray):
  """Return a JIT forward that omits unrelated base-model heads."""
  import haiku as hk
  import jax
  import jmp
  from alphagenome_research.model import embeddings as embeddings_lib
  from alphagenome_research.model import heads as heads_lib
  from alphagenome_research.model import model as model_lib

  metadata = model._metadata
  num_organisms = len(metadata)
  policy = jmp.get_policy("params=float32,compute=bfloat16,output=bfloat16")
  head_config = heads_lib.get_head_config(heads_lib.HeadName.CHIP_TF)
  selected_indices = np.asarray(track_indices, dtype=np.int32)

  @hk.transform_with_state
  def forward(dna_sequence, organism_index):
    # CHIP_TF is a 128 bp head, so it only needs transformer embeddings.
    with hk.mixed_precision.push_policy(model_lib.AlphaGenome, policy):
      with hk.mixed_precision.push_policy(model_lib.SequenceEncoder, policy):
        with hk.mixed_precision.push_policy(model_lib.TransformerTower, policy):
          with hk.mixed_precision.push_policy(
              embeddings_lib.OutputEmbedder, policy
          ):
            with hk.name_scope("alphagenome"):
              trunk, _ = model_lib.SequenceEncoder()(
                  dna_sequence, is_training=False
              )
              organism_embedding = hk.Embed(
                  num_organisms, trunk.shape[-1]
              )(organism_index)
              trunk += organism_embedding[:, None, :]
              trunk, _ = model_lib.TransformerTower()(
                  trunk, is_training=False
              )
              embeddings = embeddings_lib.Embeddings(
                  embeddings_128bp=embeddings_lib.OutputEmbedder(num_organisms)(
                      trunk, organism_index, is_training=False
                  )
              )
              with hk.name_scope("head"):
                head = heads_lib.create_head(
                    head_config, metadata, num_organisms=num_organisms
                )
                predictions = head(embeddings, organism_index)[
                    "predictions_128bp"
                ]
    return predictions[..., selected_indices]

  @jax.jit
  def predict(params, state, dna_sequence, organism_index):
    predictions, _ = forward.apply(
        params, state, None, dna_sequence, organism_index
    )
    return predictions

  return predict


@dataclass
class BaseAlphaGenomePredictor:
  """Predict selected base CHIP_TF channels in benchmark scorer layout."""

  model: Any
  track_indices: np.ndarray
  _predictor: Any = field(init=False, repr=False)
  _organism_index: int = field(init=False, repr=False)

  def __post_init__(self) -> None:
    from alphagenome_research.model import dna_model

    self.track_indices = np.asarray(self.track_indices, dtype=np.int64)
    if self.track_indices.ndim != 1 or len(self.track_indices) == 0:
      raise ValueError(
          "track_indices must be a non-empty one-dimensional array"
      )
    self._predictor = create_fast_chip_tf_predictor(
        model=self.model, track_indices=self.track_indices
    )
    self._organism_index = dna_model.convert_to_organism_index(
        dna_model.Organism.HOMO_SAPIENS
    )

  def _predict_batch(self, sequences: np.ndarray) -> np.ndarray:
    """Run the selected base channels and return [batch, tracks, bins]."""
    import jax

    sequences = np.asarray(sequences, dtype=np.float32)
    organism_index = np.full(
        len(sequences), self._organism_index, dtype=np.int32
    )
    with self.model._device_context:
      predictions = self._predictor(
          self.model._params,
          self.model._state,
          jax.device_put(sequences, self.model._device_context._device),
          jax.device_put(organism_index, self.model._device_context._device),
      )
    return _normalize_prediction_axes(np.asarray(predictions))

  def predict(self, sequences: np.ndarray) -> np.ndarray:
    """Predict the selected base channels without RC averaging."""
    sequence_batch = np.asarray(sequences, dtype=np.float32)
    if sequence_batch.ndim == 2:
      sequence_batch = sequence_batch[np.newaxis, ...]
      squeeze = True
    else:
      squeeze = False
    predictions = self._predict_batch(sequence_batch)
    return predictions[0] if squeeze else predictions

  def predict_with_rc(self, sequences: np.ndarray) -> np.ndarray:
    """Predict and RC-average unstranded base CHIP_TF tracks."""
    sequence_batch = np.asarray(sequences, dtype=np.float32)
    if sequence_batch.ndim == 2:
      sequence_batch = sequence_batch[np.newaxis, ...]
      squeeze = True
    else:
      squeeze = False
    predictions = self._predict_batch(sequence_batch)
    reverse_predictions = self._predict_batch(
        np.stack(
            [
                reverse_complement_one_hot(sequence)
                for sequence in sequence_batch
            ],
            axis=0,
        )
    )[:, :, ::-1]
    averaged = (predictions + reverse_predictions) / 2.0
    return averaged[0] if squeeze else averaged
