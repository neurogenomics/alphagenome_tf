from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from alphagenome_tf.vep.inference import (
    AlphaGenomePredictor,
    reverse_complement_one_hot,
)
from alphagenome_tf.vep.base import BaseAlphaGenomePredictor
from alphagenome_tf.vep.scoring import predict_centre_lfc_batch


def _predictor_with(fake_predict_batch):
    predictor = object.__new__(AlphaGenomePredictor)
    predictor._predict_batch = fake_predict_batch
    return predictor


def test_predict_returns_forward_predictions_with_existing_shapes() -> None:
    calls: list[np.ndarray] = []

    def fake_predict_batch(sequences: np.ndarray) -> np.ndarray:
        calls.append(np.array(sequences, copy=True))
        return np.repeat(sequences[:, :1, 0, np.newaxis], 3, axis=2)

    predictor = _predictor_with(fake_predict_batch)
    sequence = np.zeros((2, 4), dtype=np.float32)
    sequence[0, 0] = 1.0

    prediction = predictor.predict(sequence)

    assert len(calls) == 1
    assert calls[0].shape == (1, 2, 4)
    np.testing.assert_array_equal(prediction, np.array([[1.0, 1.0, 1.0]]))


def test_predict_with_rc_retains_forward_reverse_average() -> None:
    calls: list[np.ndarray] = []
    outputs = (
        np.array([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]]),
        np.array([[[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]]]),
    )

    def fake_predict_batch(sequences: np.ndarray) -> np.ndarray:
        calls.append(np.array(sequences, copy=True))
        return outputs[len(calls) - 1]

    predictor = _predictor_with(fake_predict_batch)
    sequence = np.eye(4, dtype=np.float32)[:2]

    prediction = predictor.predict_with_rc(sequence)

    assert len(calls) == 2
    np.testing.assert_array_equal(calls[1][0], reverse_complement_one_hot(sequence))
    np.testing.assert_array_equal(
        prediction,
        np.array([[15.5, 11.0, 6.5], [32.0, 27.5, 23.0]]),
    )


def test_predict_jax_preserves_input_gradients() -> None:
    predictor = object.__new__(AlphaGenomePredictor)
    predictor._predict_batch_jax = lambda sequences: jnp.sum(
        sequences[:, :, 0], axis=1
    )[:, None, None]
    sequence = jnp.eye(4, dtype=jnp.float32)

    gradients = jax.grad(
        lambda one_hot: predictor.predict_jax(one_hot[None])[0, 0, 0]
    )(sequence)

    np.testing.assert_array_equal(gradients[:, 0], np.ones(4))
    np.testing.assert_array_equal(gradients[:, 1:], np.zeros((4, 3)))


def test_base_predictor_rc_reverses_output_bins() -> None:
    predictor = object.__new__(BaseAlphaGenomePredictor)
    outputs = (
        np.array([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]]),
        np.array([[[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]]]),
    )
    calls = []

    def fake_predict_batch(sequences: np.ndarray) -> np.ndarray:
        calls.append(np.array(sequences, copy=True))
        return outputs[len(calls) - 1]

    predictor._predict_batch = fake_predict_batch
    sequence = np.eye(4, dtype=np.float32)[:2]

    prediction = predictor.predict_with_rc(sequence)

    np.testing.assert_array_equal(calls[1][0], reverse_complement_one_hot(sequence))
    np.testing.assert_array_equal(
        prediction,
        np.array([[15.5, 11.0, 6.5], [32.0, 27.5, 23.0]]),
    )


def test_predict_centre_lfc_batch_can_skip_reverse_complement() -> None:
    class RecordingPredictor:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def predict(self, sequences: np.ndarray) -> np.ndarray:
            self.calls.append("forward")
            return self._prediction(sequences)

        def predict_with_rc(self, sequences: np.ndarray) -> np.ndarray:
            self.calls.append("rc")
            return self._prediction(sequences)

        @staticmethod
        def _prediction(sequences: np.ndarray) -> np.ndarray:
            batch = np.asarray(sequences, dtype=np.float32)
            prediction = np.zeros((len(batch), 2, 6), dtype=np.float32)
            prediction[:, 0, :4] = batch[:, 0, 0, np.newaxis]
            return prediction

    predictor = RecordingPredictor()
    ref_batch = np.zeros((1, 8, 4), dtype=np.float32)
    alt_batch = np.zeros_like(ref_batch)
    ref_batch[0, 0, 0] = 1.0
    alt_batch[0, 0, 0] = 2.0

    _, _, lfc = predict_centre_lfc_batch(
        predictor,
        ref_batch,
        alt_batch,
        np.array([100]),
        np.array([102]),
        model_crop=0,
        model_resolution=1,
        rc=False,
    )

    assert predictor.calls == ["forward", "forward"]
    np.testing.assert_allclose(
        lfc,
        np.array([[np.log2(9.0) - np.log2(5.0), 0.0]], dtype=np.float32),
    )

    predict_centre_lfc_batch(
        predictor,
        ref_batch,
        alt_batch,
        np.array([100]),
        np.array([102]),
        model_crop=0,
        model_resolution=1,
    )

    assert predictor.calls == ["forward", "forward", "rc", "rc"]
