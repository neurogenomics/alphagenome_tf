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
            out[idx, 0, 1:3] = 4.0 if marker == 1 else 8.0
        elif marker in (2, 12):
            out[idx, 0, 2:4] = 5.0 if marker == 2 else 1.0
    return out[0] if squeeze else out


def _run_score(output_file, batch_size, monkeypatch, score_h5_factory, dummy_predictor):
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
        batch_size=batch_size,
        peak_threshold=1.0,
        min_peak_bins=2,
        split_prominence=None,
        min_sub_peak_bins=2,
        flush_variant_interval=10,
    )


def test_numeric_regression_peak_scores_and_bins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    score_h5_factory,
    dummy_predictor,
) -> None:
    output_file = tmp_path / "regression.h5"
    _run_score(output_file, 2, monkeypatch, score_h5_factory, dummy_predictor)

    expected_score = np.log2(16.0 + 1.0) - np.log2(8.0 + 1.0)
    expected_score_variant2 = np.log2(2.0 + 1.0) - np.log2(10.0 + 1.0)
    expected_centre_score = np.log2(8.0 + 1.0) - np.log2(4.0 + 1.0)
    expected_diff = 8.0 - 4.0
    expected_diff_variant2 = 2.0 - 10.0

    with h5py.File(output_file, "r") as h5f:
        np.testing.assert_array_equal(
            h5f["variant_pair_ptr"][:], np.array([0, 1, 2], dtype=np.uint64)
        )
        np.testing.assert_array_equal(
            h5f["pair_track_idx"][:],
            np.array([0, 0], dtype=h5f["pair_track_idx"].dtype),
        )
        np.testing.assert_array_equal(
            h5f["pair_peak_ptr"][:], np.array([0, 1, 2], dtype=np.uint64)
        )
        np.testing.assert_array_equal(
            h5f["peak_start_bin"][:], np.array([1, 2], dtype=np.uint16)
        )
        np.testing.assert_array_equal(
            h5f["peak_end_bin"][:], np.array([3, 4], dtype=np.uint16)
        )
        np.testing.assert_array_equal(
            h5f["peak_summit_bin"][:], np.array([1, 2], dtype=np.uint16)
        )
        np.testing.assert_allclose(
            h5f["peak_score"][:].astype(np.float32),
            np.array([expected_score, expected_score_variant2], dtype=np.float32),
            rtol=1e-3,
            atol=1e-3,
        )
        np.testing.assert_allclose(
            h5f["centre_mask_lfc"][:].astype(np.float32),
            np.array(
                [[expected_centre_score, 0.0], [expected_score_variant2, 0.0]],
                dtype=np.float32,
            ),
            rtol=1e-3,
            atol=1e-3,
        )
        np.testing.assert_allclose(
            h5f["centre_mask_diff"][:].astype(np.float32),
            np.array(
                [[expected_diff, 0.0], [expected_diff_variant2, 0.0]],
                dtype=np.float32,
            ),
            rtol=1e-3,
            atol=1e-3,
        )


def test_regression_is_stable_across_batch_sizes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    score_h5_factory,
    dummy_predictor,
) -> None:
    out_bs1 = tmp_path / "batch1.h5"
    out_bs2 = tmp_path / "batch2.h5"
    _run_score(out_bs1, 1, monkeypatch, score_h5_factory, dummy_predictor)
    _run_score(out_bs2, 2, monkeypatch, score_h5_factory, dummy_predictor)

    with h5py.File(out_bs1, "r") as h5_a, h5py.File(out_bs2, "r") as h5_b:
        for dataset_name in [
            "variant_pair_ptr",
            "pair_track_idx",
            "pair_peak_ptr",
            "peak_start_bin",
            "peak_end_bin",
            "peak_summit_bin",
        ]:
            np.testing.assert_array_equal(h5_a[dataset_name][:], h5_b[dataset_name][:])
        np.testing.assert_allclose(
            h5_a["peak_score"][:], h5_b["peak_score"][:], rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            h5_a["centre_mask_lfc"][:], h5_b["centre_mask_lfc"][:], rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            h5_a["centre_mask_diff"][:],
            h5_b["centre_mask_diff"][:],
            rtol=1e-5,
            atol=1e-5,
        )
