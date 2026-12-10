"""Local sequence attribution for fine-tuned AlphaGenome ChIP models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, Sequence

import numpy as np

from alphagenome_tf.vep.inference import DEFAULT_MODEL_CROP, DEFAULT_RESOLUTION
from alphagenome_tf.vep.scoring import (
    CENTRE_MASK_BINS,
    calculate_stitch_bin,
    predict_centre_lfc_batch,
    predict_centre_window_sums_batch,
)

DEFAULT_ATTRIBUTION_WINDOW = 32


@dataclass(frozen=True)
class AttributionTarget:
  """The output track and genomic position being explained."""

  track_idx: int
  seq_start: int
  snp_pos: int
  window_bins: int = CENTRE_MASK_BINS

  def focal_offset(self) -> int:
    """Return the 0-based focal-variant offset in the input sequence."""
    return self.snp_pos - 1 - self.seq_start


@dataclass(frozen=True)
class FirstOrderISMResult:
  """Exact effects of local substitutions on one track's log signal."""

  baseline_log_signal: float
  mutated_log_signals: np.ndarray
  log_signal_changes: np.ndarray
  tested: np.ndarray
  local_start: int
  local_end: int


@dataclass(frozen=True)
class FirstOrderGradientResult:
  """Input gradients and their local categorical substitution effects."""

  baseline_log_signal: float
  gradients: np.ndarray
  hypothetical_effects: np.ndarray
  local_start: int
  local_end: int


@dataclass(frozen=True)
class DoubleMutantResult:
  """Four-state responses and interaction for two substitutions."""

  state_log_signals: np.ndarray
  focal_lfc_modifier_ref: float
  focal_lfc_modifier_alt: float
  interaction: float


@dataclass(frozen=True)
class TfMindiArrays:
  """One TF-MINDI-compatible example and its local coordinate range."""

  one_hot: np.ndarray
  contributions: np.ndarray
  local_start: int
  local_end: int


@dataclass(frozen=True)
class _MutationBatch:
  sequences: np.ndarray
  offsets: np.ndarray
  alt_indices: np.ndarray


def _focal_offset(target: AttributionTarget, sequence_length: int) -> int:
  offset = target.focal_offset()
  if not 0 <= offset < sequence_length:
    raise ValueError("Focal variant does not fall within the input sequence")
  return offset


def _local_window(
    focal_offset: int, sequence_length: int, window_size: int
) -> tuple[int, int]:
  start = max(0, focal_offset - window_size // 2)
  end = min(sequence_length, start + window_size)
  start = max(0, end - window_size)
  return start, end


def _base_indices(sequence: np.ndarray) -> np.ndarray:
  valid = np.isclose(np.sum(sequence, axis=1), 1.0)
  return np.where(valid, np.argmax(sequence, axis=1), -1)


def _model_settings(predictor: Any) -> tuple[int, int]:
  return (
      int(getattr(predictor, "model_crop", DEFAULT_MODEL_CROP)),
      int(getattr(predictor, "model_resolution", DEFAULT_RESOLUTION)),
  )


def _track_log_signals(
    predictor: Any,
    sequences: np.ndarray,
    target: AttributionTarget,
    *,
    rc: bool,
) -> np.ndarray:
  model_crop, model_resolution = _model_settings(predictor)
  count = len(sequences)
  signals = predict_centre_window_sums_batch(
      predictor,
      sequences,
      np.full(count, target.seq_start, dtype=np.int64),
      np.full(count, target.snp_pos, dtype=np.int64),
      model_crop=model_crop,
      model_resolution=model_resolution,
      window_bins=target.window_bins,
      rc=rc,
  )
  return np.log2(signals[:, target.track_idx] + 1.0)


def _track_log_signals_many(
    predictor: Any,
    sequences: np.ndarray,
    targets: Sequence[AttributionTarget],
    *,
    rc: bool,
) -> np.ndarray:
  target = targets[0]
  model_crop, model_resolution = _model_settings(predictor)
  count = len(sequences)
  signals = predict_centre_window_sums_batch(
      predictor,
      sequences,
      np.full(count, target.seq_start, dtype=np.int64),
      np.full(count, target.snp_pos, dtype=np.int64),
      model_crop=model_crop,
      model_resolution=model_resolution,
      window_bins=target.window_bins,
      rc=rc,
  )
  track_indices = np.asarray(
      [item.track_idx for item in targets], dtype=np.intp
  )
  return np.log2(signals[:, track_indices] + 1.0)


def _focal_lfcs(
    predictor: Any,
    ref_sequences: np.ndarray,
    alt_sequences: np.ndarray,
    target: AttributionTarget,
    *,
    rc: bool,
) -> np.ndarray:
  model_crop, model_resolution = _model_settings(predictor)
  count = len(ref_sequences)
  _, _, lfcs = predict_centre_lfc_batch(
      predictor,
      ref_sequences,
      alt_sequences,
      np.full(count, target.seq_start, dtype=np.int64),
      np.full(count, target.snp_pos, dtype=np.int64),
      model_crop=model_crop,
      model_resolution=model_resolution,
      window_bins=target.window_bins,
      rc=rc,
  )
  return lfcs[:, target.track_idx]


def _mutation_specs(
    sequence: np.ndarray,
    start: int,
    end: int,
    excluded: Sequence[int] = (),
) -> tuple[np.ndarray, np.ndarray]:
  excluded = set(excluded)
  bases = _base_indices(sequence)
  offsets = []
  alternatives = []
  for offset in range(start, end):
    observed = int(bases[offset])
    if offset in excluded or observed < 0:
      continue
    for alternative in range(4):
      if alternative != observed:
        offsets.append(offset)
        alternatives.append(alternative)
  return np.asarray(offsets, dtype=np.intp), np.asarray(
      alternatives, dtype=np.intp
  )


def _mutation_batches(
    sequence: np.ndarray,
    offsets: np.ndarray,
    alternatives: np.ndarray,
    batch_size: int,
) -> Iterator[_MutationBatch]:
  for batch_start in range(0, len(offsets), batch_size):
    batch_end = min(batch_start + batch_size, len(offsets))
    batch_offsets = offsets[batch_start:batch_end]
    batch_alternatives = alternatives[batch_start:batch_end]
    sequences = np.broadcast_to(
        sequence, (len(batch_offsets), *sequence.shape)
    ).copy()
    rows = np.arange(len(batch_offsets))
    sequences[rows, batch_offsets, :] = 0.0
    sequences[rows, batch_offsets, batch_alternatives] = 1.0
    yield _MutationBatch(sequences, batch_offsets, batch_alternatives)


def first_order_ism(
    predictor: Any,
    sequence: np.ndarray,
    target: AttributionTarget,
    *,
    window_size: int = DEFAULT_ATTRIBUTION_WINDOW,
    batch_size: int,
    rc: bool = True,
) -> FirstOrderISMResult:
  """Measure exact local substitution effects on a track's log signal."""
  return first_order_ism_many(
      predictor,
      sequence,
      (target,),
      window_size=window_size,
      batch_size=batch_size,
      rc=rc,
  )[0]


def first_order_ism_many(
    predictor: Any,
    sequence: np.ndarray,
    targets: Sequence[AttributionTarget],
    *,
    window_size: int = DEFAULT_ATTRIBUTION_WINDOW,
    batch_size: int,
    rc: bool = True,
) -> tuple[FirstOrderISMResult, ...]:
  """Measure first-order ISM for tracks sharing one genomic target window."""
  targets = tuple(targets)
  if not targets:
    raise ValueError("At least one attribution target is required")
  target = targets[0]
  genomic_settings = (target.seq_start, target.snp_pos, target.window_bins)
  if any(
      (item.seq_start, item.snp_pos, item.window_bins) != genomic_settings
      for item in targets[1:]
  ):
    raise ValueError("All attribution targets must share genomic coordinates")

  sequence = np.asarray(sequence, dtype=np.float32)
  focal_offset = _focal_offset(target, len(sequence))
  start, end = _local_window(focal_offset, len(sequence), window_size)
  offsets, alternatives = _mutation_specs(sequence, start, end)

  shape = (len(targets), end - start, 4)
  mutated_log_signals = np.full(shape, np.nan, dtype=np.float32)
  log_signal_changes = np.full(shape, np.nan, dtype=np.float32)
  tested = np.zeros(shape, dtype=bool)
  baseline = _track_log_signals_many(predictor, sequence[None], targets, rc=rc)[
      0
  ]

  for batch in _mutation_batches(sequence, offsets, alternatives, batch_size):
    scores = _track_log_signals_many(predictor, batch.sequences, targets, rc=rc)
    local_offsets = batch.offsets - start
    mutated_log_signals[:, local_offsets, batch.alt_indices] = scores.T
    log_signal_changes[:, local_offsets, batch.alt_indices] = (
        scores - baseline
    ).T
    tested[:, local_offsets, batch.alt_indices] = True

  return tuple(
      FirstOrderISMResult(
          baseline_log_signal=float(baseline[index]),
          mutated_log_signals=mutated_log_signals[index],
          log_signal_changes=log_signal_changes[index],
          tested=tested[index],
          local_start=start,
          local_end=end,
      )
      for index in range(len(targets))
  )


def first_order_gradients(
    predictor: Any,
    sequence: np.ndarray,
    target: AttributionTarget,
    *,
    window_size: int = DEFAULT_ATTRIBUTION_WINDOW,
    rc: bool = True,
) -> FirstOrderGradientResult:
  """Approximate local substitution effects with categorical input gradients."""
  import jax
  import jax.numpy as jnp

  sequence = jnp.asarray(sequence, dtype=jnp.float32)
  focal_offset = _focal_offset(target, len(sequence))
  start, end = _local_window(focal_offset, len(sequence), window_size)
  model_crop, resolution = _model_settings(predictor)

  def log_signal(one_hot):
    predictions = predictor.predict_jax(one_hot[None], rc=rc)
    stitch_bin = calculate_stitch_bin(
        seq_start=target.seq_start,
        snp_pos=target.snp_pos,
        model_crop=model_crop,
        model_resolution=resolution,
    )
    bin_start = max(
        0,
        min(
            predictions.shape[2] - target.window_bins,
            stitch_bin - target.window_bins // 2,
        ),
    )
    signal = jnp.sum(
        predictions[
            0, target.track_idx, bin_start : bin_start + target.window_bins
        ]
    )
    return jnp.log2(signal + 1.0)

  baseline, gradients = jax.value_and_grad(log_signal)(sequence)
  local_sequence = sequence[start:end]
  local_gradients = gradients[start:end]
  observed_gradients = jnp.sum(
      local_gradients * local_sequence, axis=1, keepdims=True
  )
  hypothetical_effects = local_gradients - observed_gradients
  valid = jnp.sum(local_sequence, axis=1, keepdims=True) == 1
  hypothetical_effects = jnp.where(valid, hypothetical_effects, jnp.nan)

  return FirstOrderGradientResult(
      baseline_log_signal=float(baseline),
      gradients=np.asarray(local_gradients, dtype=np.float32),
      hypothetical_effects=np.asarray(hypothetical_effects, dtype=np.float32),
      local_start=start,
      local_end=end,
  )


def evaluate_double_mutant(
    predictor: Any,
    reference_sequence: np.ndarray,
    target: AttributionTarget,
    *,
    focal_alt_index: int,
    modifier_offset: int,
    modifier_alt_index: int,
    batch_size: int = 1,
    rc: bool = True,
) -> DoubleMutantResult:
  """Evaluate the four focal/reference and modifier/reference states."""
  if batch_size <= 0:
    raise ValueError("batch_size must be positive")
  reference = np.asarray(reference_sequence, dtype=np.float32)
  focal_offset = _focal_offset(target, len(reference))
  states = np.broadcast_to(reference, (4, *reference.shape)).copy()
  states[1, focal_offset, :] = 0.0
  states[1, focal_offset, focal_alt_index] = 1.0
  states[2, modifier_offset, :] = 0.0
  states[2, modifier_offset, modifier_alt_index] = 1.0
  states[3, focal_offset, :] = 0.0
  states[3, focal_offset, focal_alt_index] = 1.0
  states[3, modifier_offset, :] = 0.0
  states[3, modifier_offset, modifier_alt_index] = 1.0

  signals = np.concatenate([
      _track_log_signals(
          predictor, states[start : start + batch_size], target, rc=rc
      )
      for start in range(0, len(states), batch_size)
  ])
  focal_lfc_modifier_ref = float(signals[1] - signals[0])
  focal_lfc_modifier_alt = float(signals[3] - signals[2])
  return DoubleMutantResult(
      state_log_signals=signals.astype(np.float32, copy=False),
      focal_lfc_modifier_ref=focal_lfc_modifier_ref,
      focal_lfc_modifier_alt=focal_lfc_modifier_alt,
      interaction=float(focal_lfc_modifier_alt - focal_lfc_modifier_ref),
  )


def to_tf_mindi_arrays(
    sequence: np.ndarray,
    result: FirstOrderISMResult,
) -> TfMindiArrays:
  """Convert a first-order ISM result to TF-MINDI's channel-first array layout."""
  sequence = np.asarray(sequence, dtype=np.float32)
  local_sequence = sequence[result.local_start : result.local_end]
  effects = np.nan_to_num(result.log_signal_changes, nan=0.0)
  alternative_mean = np.sum(effects, axis=1, keepdims=True) / 3.0
  contributions = effects - alternative_mean
  return TfMindiArrays(
      one_hot=local_sequence.T[None],
      contributions=contributions.T[None].astype(np.float32, copy=False),
      local_start=result.local_start,
      local_end=result.local_end,
  )
