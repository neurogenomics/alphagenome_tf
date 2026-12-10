from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from alphagenome_tf.vep.attribution import (
    AttributionTarget,
    evaluate_double_mutant,
    first_order_gradients,
    first_order_ism,
    first_order_ism_many,
    to_tf_mindi_arrays,
)


class InteractionPredictor:
  """Synthetic predictor with a focal-by-modifier interaction on track zero."""

  model_crop = 0
  model_resolution = 1

  def predict(self, sequences: np.ndarray) -> np.ndarray:
    batch = np.asarray(sequences, dtype=np.float32)
    predictions = np.zeros((len(batch), 2, 8), dtype=np.float32)
    focal_alt = batch[:, 1, 1]
    modifier_alt = batch[:, 2, 2]
    signal = 10.0 + 4.0 * focal_alt + 3.0 * modifier_alt
    signal += 8.0 * focal_alt * modifier_alt
    predictions[:, 0, :4] = signal[:, np.newaxis] / 4.0
    return predictions


class LinearLogPredictor:
  """Differentiable predictor whose selected log signal is locally linear."""

  model_crop = 0
  model_resolution = 1

  @staticmethod
  def _predictions(sequences, array_module):
    weights = array_module.asarray([0.0, 0.25, 0.5, 0.75])
    log_signal = 3.0 + sequences[:, 20, :] @ weights
    signal = array_module.power(2.0, log_signal) - 1.0
    predictions = array_module.zeros((len(sequences), 1, 40))
    if array_module is np:
      predictions[:, 0, :] = signal[:, None] / 4.0
      return predictions
    return predictions.at[:, 0, :].set(signal[:, None] / 4.0)

  def predict(self, sequences: np.ndarray) -> np.ndarray:
    return self._predictions(np.asarray(sequences), np)

  def predict_jax(self, sequences, *, rc: bool = False):
    assert not rc
    return self._predictions(sequences, jnp)


def _one_hot(indices: list[int]) -> np.ndarray:
  sequence = np.zeros((len(indices), 4), dtype=np.float32)
  sequence[np.arange(len(indices)), indices] = 1.0
  return sequence


def _target() -> AttributionTarget:
  return AttributionTarget(track_idx=0, seq_start=100, snp_pos=102)


def test_first_order_ism_scores_local_changes_in_log_signal() -> None:
  sequence = _one_hot([0, 0, 0, 0, 0, 0, 0, 0])
  result = first_order_ism(
      InteractionPredictor(),
      sequence,
      _target(),
      batch_size=2,
      rc=False,
  )

  expected_baseline = np.log2(11.0)
  expected_mutated = np.log2(14.0)
  np.testing.assert_allclose(
      result.baseline_log_signal, expected_baseline, atol=1e-6
  )
  np.testing.assert_allclose(result.mutated_log_signals[2, 2], expected_mutated)
  np.testing.assert_allclose(
      result.log_signal_changes[2, 2], expected_mutated - expected_baseline
  )
  np.testing.assert_array_equal(result.tested[2], [False, True, True, True])


def test_first_order_ism_many_shares_mutant_predictions_across_tracks() -> None:
  class CountingPredictor(InteractionPredictor):
    def __init__(self) -> None:
      self.calls = 0

    def predict(self, sequences: np.ndarray) -> np.ndarray:
      self.calls += 1
      return super().predict(sequences)

  predictor = CountingPredictor()
  sequence = _one_hot([0, 0, 0, 0, 0, 0, 0, 0])
  results = first_order_ism_many(
      predictor,
      sequence,
      (
          _target(),
          AttributionTarget(track_idx=1, seq_start=100, snp_pos=102),
      ),
      batch_size=4,
      rc=False,
  )

  assert predictor.calls == 7
  assert len(results) == 2
  np.testing.assert_allclose(results[0].baseline_log_signal, np.log2(11.0))
  np.testing.assert_allclose(results[1].baseline_log_signal, 0.0)
  np.testing.assert_array_equal(results[0].tested, results[1].tested)


def test_first_order_methods_default_to_32_bp_window() -> None:
  sequence = _one_hot([0] * 40)
  target = AttributionTarget(track_idx=0, seq_start=100, snp_pos=121)
  predictor = LinearLogPredictor()

  ism = first_order_ism(predictor, sequence, target, batch_size=16, rc=False)
  gradients = first_order_gradients(predictor, sequence, target, rc=False)

  assert (ism.local_start, ism.local_end) == (4, 36)
  assert (gradients.local_start, gradients.local_end) == (4, 36)
  assert ism.log_signal_changes.shape == (32, 4)
  assert gradients.hypothetical_effects.shape == (32, 4)


def test_categorical_gradients_match_linear_log_signal_ism() -> None:
  sequence = _one_hot([0] * 40)
  target = AttributionTarget(track_idx=0, seq_start=100, snp_pos=121)
  predictor = LinearLogPredictor()

  ism = first_order_ism(predictor, sequence, target, batch_size=32, rc=False)
  gradients = first_order_gradients(predictor, sequence, target, rc=False)

  np.testing.assert_allclose(gradients.baseline_log_signal, 3.0, atol=1e-6)
  np.testing.assert_allclose(
      gradients.hypothetical_effects[16], [0.0, 0.25, 0.5, 0.75], atol=1e-6
  )
  np.testing.assert_allclose(
      gradients.hypothetical_effects[16, 1:],
      ism.log_signal_changes[16, 1:],
      atol=1e-6,
  )


def test_evaluate_double_mutant_reports_conditional_lfcs_and_interaction() -> (
    None
):
  result = evaluate_double_mutant(
      InteractionPredictor(),
      _one_hot([0, 0, 0, 0, 0, 0, 0, 0]),
      _target(),
      focal_alt_index=1,
      modifier_offset=2,
      modifier_alt_index=2,
      rc=False,
  )

  expected_states = np.log2(np.array([11.0, 15.0, 14.0, 26.0]))
  np.testing.assert_allclose(
      result.state_log_signals, expected_states, atol=1e-6
  )
  np.testing.assert_allclose(
      result.focal_lfc_modifier_ref,
      expected_states[1] - expected_states[0],
      atol=1e-6,
  )
  np.testing.assert_allclose(
      result.focal_lfc_modifier_alt,
      expected_states[3] - expected_states[2],
      atol=1e-6,
  )
  np.testing.assert_allclose(
      result.interaction,
      expected_states[3]
      - expected_states[2]
      - expected_states[1]
      + expected_states[0],
      atol=1e-6,
  )


def test_evaluate_double_mutant_respects_batch_size() -> None:
  class CountingPredictor(InteractionPredictor):

    def __init__(self) -> None:
      self.batch_sizes = []

    def predict(self, sequences: np.ndarray) -> np.ndarray:
      self.batch_sizes.append(len(sequences))
      return super().predict(sequences)

  predictor = CountingPredictor()
  evaluate_double_mutant(
      predictor,
      _one_hot([0, 0, 0, 0, 0, 0, 0, 0]),
      _target(),
      focal_alt_index=1,
      modifier_offset=2,
      modifier_alt_index=2,
      batch_size=2,
      rc=False,
  )

  assert predictor.batch_sizes == [2, 2]


def test_to_tf_mindi_arrays_centres_first_order_effects() -> None:
  sequence = _one_hot([0, 0, 0, 0, 0, 0, 0, 0])
  result = first_order_ism(
      InteractionPredictor(), sequence, _target(), batch_size=3, rc=False
  )

  arrays = to_tf_mindi_arrays(sequence, result)

  assert arrays.one_hot.shape == (1, 4, 8)
  assert arrays.contributions.shape == (1, 4, 8)
  expected = np.nan_to_num(result.log_signal_changes[2])
  expected -= expected.sum() / 3.0
  np.testing.assert_allclose(arrays.contributions[0, :, 2], expected)
  np.testing.assert_allclose(
      arrays.contributions[0, 0, 2],
      -np.nansum(result.log_signal_changes[2]) / 3.0,
  )
