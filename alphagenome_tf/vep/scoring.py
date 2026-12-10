"""Scoring helpers for sparse peak outputs."""

from __future__ import annotations

from typing import Any

import h5py
import numpy as np


# Width of the centre window used by the variant scorer, in 128 bp output bins.
# This is set to 4 as standard following AlphaGenome's default TF-ChIP-seq scorer (501bp/512bp at 128bp resolution)
CENTRE_MASK_BINS = 4


def calculate_stitch_bin(
    seq_start: int,
    snp_pos: int,
    model_crop: int,
    model_resolution: int,
) -> int:
    """Calculate the output bin index corresponding to a variant position."""
    snp_pos_0based = snp_pos - 1
    pos_in_cropped = snp_pos_0based - seq_start - model_crop
    return pos_in_cropped // model_resolution


def compute_variant_window_sums(
    ref_pred: np.ndarray,
    alt_pred: np.ndarray,
    *,
    seq_start: int,
    snp_pos: int,
    model_crop: int,
    model_resolution: int,
    window_bins: int = CENTRE_MASK_BINS,
) -> tuple[np.ndarray, np.ndarray]:
    if ref_pred.shape != alt_pred.shape:
        raise ValueError(
            f"Shape mismatch: ref={tuple(ref_pred.shape)} alt={tuple(alt_pred.shape)}"
        )

    return (
        compute_variant_window_sum(
            ref_pred,
            seq_start=seq_start,
            snp_pos=snp_pos,
            model_crop=model_crop,
            model_resolution=model_resolution,
            window_bins=window_bins,
        ),
        compute_variant_window_sum(
            alt_pred,
            seq_start=seq_start,
            snp_pos=snp_pos,
            model_crop=model_crop,
            model_resolution=model_resolution,
            window_bins=window_bins,
        ),
    )


def compute_variant_window_sum(
    prediction: np.ndarray,
    *,
    seq_start: int,
    snp_pos: int,
    model_crop: int,
    model_resolution: int,
    window_bins: int = CENTRE_MASK_BINS,
) -> np.ndarray:
    """Sum each track's SNP-centred output window for one prediction."""
    if prediction.ndim != 2:
        raise ValueError(f"Expected [tracks, bins] prediction, got {prediction.shape}")

    n_bins = int(prediction.shape[1])
    stitch_bin = calculate_stitch_bin(
        seq_start=seq_start,
        snp_pos=snp_pos,
        model_crop=model_crop,
        model_resolution=model_resolution,
    )
    start_bin = max(0, min(n_bins - window_bins, stitch_bin - window_bins // 2))
    end_bin = start_bin + window_bins
    return np.sum(prediction[:, start_bin:end_bin], axis=1, dtype=np.float32)


def predict_centre_window_sums_batch(
    predictor: Any,
    sequences: np.ndarray,
    seq_starts: np.ndarray,
    snp_positions: np.ndarray,
    *,
    model_crop: int,
    model_resolution: int,
    window_bins: int = CENTRE_MASK_BINS,
    rc: bool = True,
) -> np.ndarray:
    """Predict centre-window signal sums for a sequence batch.

    Set ``rc=False`` for forward-only scoring, for example during ISM. The
    returned array has shape ``[batch, tracks]``.
    """
    predict = predictor.predict_with_rc if rc else predictor.predict
    predictions = np.asarray(predict(sequences), dtype=np.float32)
    if predictions.ndim != 3:
        raise ValueError(f"Expected batched predictions, got shape {predictions.shape}")
    if len(predictions) != len(seq_starts) or len(predictions) != len(snp_positions):
        raise ValueError("Prediction batch metadata does not match batch size")

    sums = np.empty((len(predictions), predictions.shape[1]), dtype=np.float32)
    for index, (prediction, seq_start, snp_pos) in enumerate(
        zip(predictions, seq_starts, snp_positions)
    ):
        sums[index] = compute_variant_window_sum(
            prediction,
            seq_start=int(seq_start),
            snp_pos=int(snp_pos),
            model_crop=model_crop,
            model_resolution=model_resolution,
            window_bins=window_bins,
        )
    return sums


def predict_centre_lfc_batch(
    predictor: Any,
    ref_batch: np.ndarray,
    alt_batch: np.ndarray,
    seq_starts: np.ndarray,
    snp_positions: np.ndarray,
    *,
    model_crop: int,
    model_resolution: int,
    window_bins: int = CENTRE_MASK_BINS,
    rc: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict a ref/alt batch and return centre-window LFCs per variant.

    The generic HDF5 scorer and compact benchmark scorer share this path so
    their centre-window score definition cannot drift. Set ``rc=False`` for
    forward-only prediction, for example during high-throughput ISM.
    """
    predict = predictor.predict_with_rc if rc else predictor.predict
    ref_preds = np.asarray(predict(ref_batch), dtype=np.float32)
    alt_preds = np.asarray(predict(alt_batch), dtype=np.float32)
    if ref_preds.shape != alt_preds.shape:
        raise ValueError(
            f"Prediction shape mismatch: ref={ref_preds.shape} alt={alt_preds.shape}"
        )
    if ref_preds.ndim != 3:
        raise ValueError(f"Expected batched predictions, got shape {ref_preds.shape}")
    if len(ref_preds) != len(seq_starts) or len(ref_preds) != len(snp_positions):
        raise ValueError("Prediction batch metadata does not match batch size")

    lfc = np.empty((len(ref_preds), ref_preds.shape[1]), dtype=np.float32)
    for index, (ref_pred, alt_pred, seq_start, snp_pos) in enumerate(
        zip(ref_preds, alt_preds, seq_starts, snp_positions)
    ):
        ref_sum, alt_sum = compute_variant_window_sums(
            ref_pred,
            alt_pred,
            seq_start=int(seq_start),
            snp_pos=int(snp_pos),
            model_crop=model_crop,
            model_resolution=model_resolution,
            window_bins=window_bins,
        )
        lfc[index] = np.log2(alt_sum + 1.0) - np.log2(ref_sum + 1.0)
    return ref_preds, alt_preds, lfc


def compute_variant_window_diff(
    ref_pred: np.ndarray,
    alt_pred: np.ndarray,
    *,
    seq_start: int,
    snp_pos: int,
    model_crop: int,
    model_resolution: int,
    window_bins: int = CENTRE_MASK_BINS,
) -> np.ndarray:
    ref_sum, alt_sum = compute_variant_window_sums(
        ref_pred,
        alt_pred,
        seq_start=seq_start,
        snp_pos=snp_pos,
        model_crop=model_crop,
        model_resolution=model_resolution,
        window_bins=window_bins,
    )
    return (alt_sum - ref_sum).astype(np.float32)


def find_contiguous_regions(above_threshold: np.ndarray) -> list[tuple[int, int]]:
    """Find contiguous True regions in a 1D boolean array."""
    if above_threshold.ndim != 1:
        raise ValueError(
            f"Expected 1D boolean array, got shape {above_threshold.shape}"
        )
    if above_threshold.size == 0:
        return []

    diff = np.diff(above_threshold.astype(np.int8))
    starts = np.where(diff == 1)[0] + 1
    ends = np.where(diff == -1)[0] + 1

    if above_threshold[0]:
        starts = np.insert(starts, 0, 0)
    if above_threshold[-1]:
        ends = np.append(ends, above_threshold.size)

    return [(int(start), int(end)) for start, end in zip(starts, ends)]


def _find_local_maxima(values: np.ndarray, min_distance: int) -> np.ndarray:
    """Find simple local maxima without scipy."""
    if values.size < 3:
        return np.array([], dtype=np.int64)

    maxima: list[int] = []
    last_kept = -min_distance
    for idx in range(1, values.size - 1):
        if values[idx] < values[idx - 1] or values[idx] < values[idx + 1]:
            continue
        if idx - last_kept < min_distance:
            if maxima and values[idx] > values[maxima[-1]]:
                maxima[-1] = idx
                last_kept = idx
            continue
        maxima.append(idx)
        last_kept = idx
    return np.asarray(maxima, dtype=np.int64)


def split_region_by_valleys(
    region_values: np.ndarray,
    min_prominence: float,
    min_sub_peak_bins: int,
) -> list[tuple[int, int]]:
    """Split a broad region using valley prominence between local maxima."""
    region_len = len(region_values)
    if region_len < min_sub_peak_bins * 2:
        return [(0, region_len)]

    maxima_indices = _find_local_maxima(region_values, min_distance=min_sub_peak_bins)
    if len(maxima_indices) < 2:
        return [(0, region_len)]

    splits: list[tuple[int, int]] = []
    prev_split_idx = 0
    for i in range(len(maxima_indices) - 1):
        curr_max_idx = int(maxima_indices[i])
        next_max_idx = int(maxima_indices[i + 1])
        valley_region = region_values[curr_max_idx:next_max_idx]
        if valley_region.size == 0:
            continue

        valley_rel_idx = int(np.argmin(valley_region))
        valley_idx = curr_max_idx + valley_rel_idx
        valley_value = float(region_values[valley_idx])
        lower_max = min(
            float(region_values[curr_max_idx]), float(region_values[next_max_idx])
        )
        prominence = 0.0 if lower_max <= 0 else (lower_max - valley_value) / lower_max

        if (
            prominence >= min_prominence
            and valley_idx - prev_split_idx >= min_sub_peak_bins
        ):
            splits.append((prev_split_idx, valley_idx))
            prev_split_idx = valley_idx

    if region_len - prev_split_idx >= min_sub_peak_bins:
        splits.append((prev_split_idx, region_len))

    if len(splits) < 2:
        return [(0, region_len)]
    return splits


def call_peaks_and_scores(
    ref_pred: np.ndarray,
    alt_pred: np.ndarray,
    *,
    peak_threshold: float,
    min_peak_bins: int,
    split_prominence: float | None,
    min_sub_peak_bins: int,
    min_abs_peak_lfc: float = 0.01,
    max_peak_bins: int = 5,
) -> dict[str, np.ndarray]:
    """Call per-track peaks and compute sparse per-peak log fold-change scores."""
    ref_np = np.asarray(ref_pred, dtype=np.float32)
    alt_np = np.asarray(alt_pred, dtype=np.float32)
    if ref_np.shape != alt_np.shape:
        raise ValueError(f"Shape mismatch: ref={ref_np.shape}, alt={alt_np.shape}")
    if max_peak_bins <= 0:
        raise ValueError(f"max_peak_bins must be > 0, got {max_peak_bins}")

    n_tracks, n_bins = ref_np.shape
    if n_bins > np.iinfo(np.uint16).max:
        raise ValueError(f"n_bins={n_bins} exceeds uint16 capacity")

    union_signal = np.maximum(ref_np, alt_np)
    pair_track_idx: list[int] = []
    pair_peak_ptr: list[int] = [0]
    peak_scores: list[float] = []
    peak_start_bins: list[int] = []
    peak_end_bins: list[int] = []
    peak_summit_bins: list[int] = []

    for track_idx in range(n_tracks):
        regions = find_contiguous_regions(union_signal[track_idx] > peak_threshold)
        if not regions:
            continue

        track_peak_count = 0
        for region_start, region_end in regions:
            if region_end - region_start < min_peak_bins:
                continue

            candidate_intervals = [(region_start, region_end)]
            if split_prominence is not None:
                split_intervals = split_region_by_valleys(
                    union_signal[track_idx, region_start:region_end],
                    min_prominence=split_prominence,
                    min_sub_peak_bins=min_sub_peak_bins,
                )
                candidate_intervals = [
                    (region_start + split_start, region_start + split_end)
                    for split_start, split_end in split_intervals
                ]

            for peak_start, peak_end in candidate_intervals:
                if peak_end - peak_start < min_peak_bins:
                    continue

                summit_offset = int(
                    np.argmax(union_signal[track_idx, peak_start:peak_end])
                )
                summit_bin = peak_start + summit_offset

                if peak_end - peak_start > max_peak_bins:
                    half_width = max_peak_bins // 2
                    capped_start = summit_bin - half_width
                    capped_end = capped_start + max_peak_bins
                    if capped_start < 0:
                        capped_start = 0
                        capped_end = max_peak_bins
                    if capped_end > n_bins:
                        capped_end = n_bins
                        capped_start = n_bins - max_peak_bins
                    peak_start = int(capped_start)
                    peak_end = int(capped_end)

                ref_sum = float(
                    np.sum(ref_np[track_idx, peak_start:peak_end], dtype=np.float32)
                )
                alt_sum = float(
                    np.sum(alt_np[track_idx, peak_start:peak_end], dtype=np.float32)
                )
                score = float(np.log2(alt_sum + 1.0) - np.log2(ref_sum + 1.0))
                if abs(score) < min_abs_peak_lfc:
                    continue

                peak_scores.append(score)
                peak_start_bins.append(peak_start)
                peak_end_bins.append(peak_end)
                peak_summit_bins.append(summit_bin)
                track_peak_count += 1

        if track_peak_count > 0:
            pair_track_idx.append(track_idx)
            pair_peak_ptr.append(pair_peak_ptr[-1] + track_peak_count)

    return {
        "pair_track_idx": np.asarray(pair_track_idx, dtype=np.uint32),
        "pair_peak_ptr": np.asarray(pair_peak_ptr, dtype=np.uint64),
        "peak_score": np.asarray(peak_scores, dtype=np.float16),
        "peak_start_bin": np.asarray(peak_start_bins, dtype=np.uint16),
        "peak_end_bin": np.asarray(peak_end_bins, dtype=np.uint16),
        "peak_summit_bin": np.asarray(peak_summit_bins, dtype=np.uint16),
    }


def flush_sparse_buffers(h5f: h5py.File, buffers: dict[str, list[Any]]) -> None:
    """Flush in-memory sparse peak buffers to the HDF5 datasets."""
    pair_track_idx = buffers["pair_track_idx"]
    pair_peak_ptr_tail = buffers["pair_peak_ptr_tail"]
    peak_score = buffers["peak_score"]
    peak_start_bin = buffers["peak_start_bin"]
    peak_end_bin = buffers["peak_end_bin"]
    peak_summit_bin = buffers["peak_summit_bin"]

    if pair_track_idx:
        ds = h5f["pair_track_idx"]
        old_size = ds.shape[0]
        ds.resize((old_size + len(pair_track_idx),))
        ds[old_size:] = np.asarray(pair_track_idx, dtype=ds.dtype)

    if pair_peak_ptr_tail:
        ds = h5f["pair_peak_ptr"]
        old_size = ds.shape[0]
        ds.resize((old_size + len(pair_peak_ptr_tail),))
        ds[old_size:] = np.asarray(pair_peak_ptr_tail, dtype=np.uint64)

    if peak_score:
        ds = h5f["peak_score"]
        old_size = ds.shape[0]
        ds.resize((old_size + len(peak_score),))
        ds[old_size:] = np.asarray(peak_score, dtype=np.float16)

        ds = h5f["peak_start_bin"]
        old_size = ds.shape[0]
        ds.resize((old_size + len(peak_start_bin),))
        ds[old_size:] = np.asarray(peak_start_bin, dtype=np.uint16)

        ds = h5f["peak_end_bin"]
        old_size = ds.shape[0]
        ds.resize((old_size + len(peak_end_bin),))
        ds[old_size:] = np.asarray(peak_end_bin, dtype=np.uint16)

        ds = h5f["peak_summit_bin"]
        old_size = ds.shape[0]
        ds.resize((old_size + len(peak_summit_bin),))
        ds[old_size:] = np.asarray(peak_summit_bin, dtype=np.uint16)

    for values in buffers.values():
        values.clear()
