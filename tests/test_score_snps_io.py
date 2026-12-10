from pathlib import Path

import h5py
import numpy as np
import pytest

from alphagenome_tf.scripts import score_snps as score_mod
from alphagenome_tf.vep.variants import SNP

def _make_tagged_sequences(marker_ref: float, marker_alt: float):
    seq_len = 32
    ref_1hot = np.zeros((seq_len, 4), dtype=np.float32)
    alt_1hot = np.zeros((seq_len, 4), dtype=np.float32)
    ref_1hot[0, 0] = marker_ref
    alt_1hot[0, 0] = marker_alt
    return ref_1hot, alt_1hot, 100


def _fake_predict_with_rc(sequences):
    sequence_batch = np.asarray(sequences, dtype=np.float32)
    if sequence_batch.ndim == 2:
        sequence_batch = sequence_batch[np.newaxis, ...]
        squeeze = True
    else:
        squeeze = False

    out = np.zeros((sequence_batch.shape[0], 2, 6), dtype=np.float32)
    for idx in range(sequence_batch.shape[0]):
        marker = int(round(float(sequence_batch[idx, 0, 0])))
        if marker in (1, 11):
            out[idx, 0, 1:3] = 8.0 if marker == 11 else 4.0
        elif marker in (2, 12):
            out[idx, 0, 2:4] = 5.0 if marker == 2 else 1.0
    return out[0] if squeeze else out


def _fake_predict_with_rc_wide_peak(sequences):
    sequence_batch = np.asarray(sequences, dtype=np.float32)
    if sequence_batch.ndim == 2:
        sequence_batch = sequence_batch[np.newaxis, ...]
        squeeze = True
    else:
        squeeze = False

    out = np.zeros((sequence_batch.shape[0], 2, 40), dtype=np.float32)
    for idx in range(sequence_batch.shape[0]):
        marker = int(round(float(sequence_batch[idx, 0, 0])))
        if marker == 1:
            out[idx, 0, 5:35] = 4.0
            out[idx, 0, 20] = 5.0
        elif marker == 11:
            out[idx, 0, 5:35] = 8.0
            out[idx, 0, 20] = 10.0
    return out[0] if squeeze else out


def test_score_snps_writes_sparse_outputs_and_pointers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    score_h5_factory,
    dummy_predictor,
) -> None:
    output_file = tmp_path / "scores.h5"
    score_h5_factory(output_file, slice_size=2, n_targets=2)

    snps = [
        SNP("chr1", 1001, "rs1", "A", "G"),
        SNP("chr1", 2001, "rs2", "A", "C"),
    ]

    def fake_prepare_sequences(snp: SNP, _genome: object, *, seq_length: int):
        del seq_length
        if snp.snp_id == "rs1":
            return _make_tagged_sequences(1.0, 11.0)
        return _make_tagged_sequences(2.0, 12.0)

    monkeypatch.setattr(score_mod, "prepare_sequences", fake_prepare_sequences)
    monkeypatch.setattr(score_mod, "get_background_allele", lambda *_: ("A", 0))
    monkeypatch.setattr(dummy_predictor, "predict_with_rc", _fake_predict_with_rc)

    score_mod.score_snps(
        predictor=dummy_predictor,
        snps=snps,
        snp_indices=[0, 1],
        genome=object(),
        output_file=output_file,
        batch_size=2,
        peak_threshold=3.0,
        min_peak_bins=2,
        split_prominence=None,
        min_sub_peak_bins=2,
        flush_variant_interval=1,
    )

    with h5py.File(output_file, "r") as h5f:
        assert np.array_equal(
            h5f["variant_pair_ptr"][:], np.array([0, 1, 2], dtype=np.uint64)
        )
        assert np.array_equal(
            h5f["variant_output_start_bp"][:], np.array([100, 100], dtype=np.int64)
        )
        assert np.array_equal(
            h5f["pair_track_idx"][:],
            np.array([0, 0], dtype=h5f["pair_track_idx"].dtype),
        )
        assert np.array_equal(
            h5f["pair_peak_ptr"][:], np.array([0, 1, 2], dtype=np.uint64)
        )
        assert h5f["peak_score"].shape[0] == 2
        assert h5f["peak_start_bin"][0] == 1
        assert h5f["peak_end_bin"][0] == 3
        assert h5f["peak_summit_bin"][0] == 1
        assert h5f["peak_start_bin"][1] == 2
        assert h5f["peak_end_bin"][1] == 4
        assert h5f["peak_summit_bin"][1] == 2
        assert h5f["centre_mask_lfc"].shape == (2, 2)
        assert h5f["centre_mask_diff"].shape == (2, 2)


def test_score_snps_handles_no_peak_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    score_h5_factory,
    dummy_predictor,
) -> None:
    output_file = tmp_path / "scores_no_peak.h5"
    score_h5_factory(output_file, slice_size=1, n_targets=2)

    snps = [SNP("chr1", 1001, "rs_none", "A", "G")]

    def fake_prepare_sequences(_snp: SNP, _genome: object, *, seq_length: int):
        del seq_length
        return _make_tagged_sequences(2.0, 12.0)

    monkeypatch.setattr(score_mod, "prepare_sequences", fake_prepare_sequences)
    monkeypatch.setattr(score_mod, "get_background_allele", lambda *_: ("A", 0))
    monkeypatch.setattr(dummy_predictor, "predict_with_rc", _fake_predict_with_rc)

    score_mod.score_snps(
        predictor=dummy_predictor,
        snps=snps,
        snp_indices=[0],
        genome=object(),
        output_file=output_file,
        batch_size=1,
        peak_threshold=10.0,
        min_peak_bins=2,
        split_prominence=None,
        min_sub_peak_bins=2,
        flush_variant_interval=1,
    )

    with h5py.File(output_file, "r") as h5f:
        assert np.array_equal(
            h5f["variant_pair_ptr"][:], np.array([0, 0], dtype=np.uint64)
        )
        assert h5f["peak_score"].shape[0] == 0


def test_score_snps_caps_wide_peak_to_max_peak_bins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    score_h5_factory,
    dummy_predictor,
) -> None:
    output_file = tmp_path / "scores_capped_peak.h5"
    score_h5_factory(output_file, slice_size=1, n_targets=2)
    snps = [SNP("chr1", 1001, "rs1", "A", "G")]

    def fake_prepare_sequences(_snp: SNP, _genome: object, *, seq_length: int):
        del seq_length
        return _make_tagged_sequences(1.0, 11.0)

    monkeypatch.setattr(score_mod, "prepare_sequences", fake_prepare_sequences)
    monkeypatch.setattr(score_mod, "get_background_allele", lambda *_: ("A", 0))
    monkeypatch.setattr(
        dummy_predictor, "predict_with_rc", _fake_predict_with_rc_wide_peak
    )

    score_mod.score_snps(
        predictor=dummy_predictor,
        snps=snps,
        snp_indices=[0],
        genome=object(),
        output_file=output_file,
        batch_size=1,
        peak_threshold=1.0,
        min_peak_bins=2,
        split_prominence=None,
        min_sub_peak_bins=2,
        max_peak_bins=5,
        flush_variant_interval=1,
    )

    with h5py.File(output_file, "r") as h5f:
        assert np.array_equal(
            h5f["variant_pair_ptr"][:], np.array([0, 1], dtype=np.uint64)
        )
        assert int(h5f["peak_end_bin"][0] - h5f["peak_start_bin"][0]) == 5
