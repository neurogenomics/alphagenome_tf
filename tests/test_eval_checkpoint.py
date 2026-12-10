"""Tests for checkpoint evaluation window and input helpers."""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from alphagenome_tf.finetune import H5DataModule
from alphagenome_tf.scripts import eval_checkpoint


def test_crop_to_base_model_window_selects_central_196608_bp():
    values = np.arange(8192, dtype=np.float32).reshape(1, 8192, 1)

    predictions, targets = eval_checkpoint.crop_to_base_model_window(
        values, values, target_bin_size=128
    )

    assert predictions.shape == (1, 1536, 1)
    assert predictions[0, 0, 0] == 3328
    assert predictions[0, -1, 0] == 4863
    np.testing.assert_array_equal(targets, predictions)


def test_crop_to_base_model_window_requires_aligned_bin_size():
    values = np.zeros((1, 8192, 1), dtype=np.float32)

    with pytest.raises(ValueError, match="not divisible"):
        eval_checkpoint.crop_to_base_model_window(
            values, values, target_bin_size=100
        )


def test_center_crop_bins_rejects_odd_bin_difference():
    values = np.zeros((1, 10, 1), dtype=np.float32)

    with pytest.raises(ValueError, match="odd bin difference"):
        eval_checkpoint.center_crop_bins(values, 3)


def test_resolve_split_paths_accepts_explicit_test_h5(tmp_path):
    test_path = tmp_path / "samples.h5"
    with h5py.File(test_path, "w") as handle:
        handle.attrs["split"] = "test"

    split_paths = H5DataModule._resolve_split_paths(test_path, ("test",))

    assert split_paths == {"test": test_path}


def test_resolve_split_paths_preserves_train_default_requirement(tmp_path):
    test_path = tmp_path / "test.h5"
    with h5py.File(test_path, "w") as handle:
        handle.attrs["split"] = "test"

    with pytest.raises(FileNotFoundError, match="train.h5"):
        H5DataModule._resolve_split_paths(test_path, ("train",))
