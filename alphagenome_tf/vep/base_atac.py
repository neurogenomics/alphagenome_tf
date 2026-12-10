"""Local 1-bp HepG2 ATAC inference for target-peak scoring."""

from pathlib import Path

import numpy as np

from alphagenome_tf.vep.inference import (
    prediction_only_organism_settings,
    reverse_complement_one_hot,
)

HEPG2 = "EFO:0001187"


class BaseAtacPredictor:
    """Return RC-averaged HepG2 predictions in [batch, tracks, bases] order."""

    model_resolution = 1
    model_crop = 0

    def __init__(self, model):
        import jax
        import jax.numpy as jnp
        from alphagenome_research.model import dna_model

        self.model = model
        organism = dna_model.Organism.HOMO_SAPIENS
        output_type = dna_model.OutputType.ATAC
        # Use padded model metadata: its row positions are tensor channel indices.
        metadata = model._metadata[organism]
        tracks = metadata.get(output_type)
        indices = np.flatnonzero(
            (tracks["ontology_curie"] == HEPG2).to_numpy()
            & ~np.asarray(metadata.padding[output_type])
        )
        if len(indices) != 1:
            raise ValueError(f"Expected one HepG2 ATAC track, found {len(indices)}")
        track_index = int(indices[0])
        self.targets = tracks.iloc[indices].copy()
        self.targets["track_index"] = indices
        organism_index = dna_model.convert_to_organism_index(organism)

        @jax.jit
        def predict(params, state, sequences):
            predictions = model._predict(
                params, state, sequences,
                jnp.full((sequences.shape[0],), organism_index, dtype=jnp.int32),
                requested_outputs=(output_type,),
                negative_strand_mask=jnp.zeros((sequences.shape[0],), dtype=bool),
                strand_reindexing=metadata.strand_reindexing,
            )
            return predictions[output_type][:, :, track_index:track_index + 1]

        self._predict = predict

    def predict_with_rc(self, sequences):
        import jax

        def predict(batch):
            with self.model._device_context:
                result = self._predict(
                    self.model._params, self.model._state,
                    jax.device_put(batch, self.model._device_context._device),
                )
                return np.asarray(result, dtype=np.float32).transpose(0, 2, 1)

        sequences = np.asarray(sequences, dtype=np.float32)
        forward = predict(sequences)
        reverse = predict(np.stack([
            reverse_complement_one_hot(sequence) for sequence in sequences
        ]))[:, :, ::-1]
        return (forward + reverse) / 2.0


def load_base_atac_predictor(checkpoint_path: str | None, model_version: str):
    from alphagenome_research.model import dna_model

    settings = prediction_only_organism_settings()
    if checkpoint_path is not None:
        model = dna_model.create(
            Path(checkpoint_path).expanduser().resolve(), organism_settings=settings
        )
    else:
        model = dna_model.create_from_kaggle(
            dna_model.ModelVersion[model_version.upper()], organism_settings=settings
        )
    return BaseAtacPredictor(model)
