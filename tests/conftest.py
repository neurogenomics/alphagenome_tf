from pathlib import Path
from typing import Callable

import h5py
import numpy as np
import pytest


class DummyPredictor:
    def __init__(self) -> None:
        self.model_crop = 0

    def predict_with_rc(self, sequences):
        sequences = np.asarray(sequences, dtype=np.float32)
        if sequences.ndim == 2:
            sequences = sequences[np.newaxis, ...]
            squeeze = True
        else:
            squeeze = False
        output = np.zeros((sequences.shape[0], 2, 6), dtype=np.float32)
        return output[0] if squeeze else output


def _create_score_h5(output_file: Path, slice_size: int, n_targets: int) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_file, "w") as h5f:
        h5f.create_dataset("snp", shape=(slice_size,), dtype="S50")
        h5f.create_dataset("chr", shape=(slice_size,), dtype="S10")
        h5f.create_dataset("pos", shape=(slice_size,), dtype="uint32")
        h5f.create_dataset("ref_allele", shape=(slice_size,), dtype="S100")
        h5f.create_dataset("alt_allele", shape=(slice_size,), dtype="S100")
        h5f.create_dataset("background_base", shape=(slice_size,), dtype="S1")
        h5f.create_dataset(
            "background_allele_class", shape=(slice_size,), dtype="uint8"
        )
        h5f.create_dataset("variant_pair_ptr", shape=(slice_size + 1,), dtype="uint64")
        h5f.create_dataset(
            "variant_output_start_bp", shape=(slice_size,), dtype="int64"
        )
        h5f["variant_pair_ptr"][0] = 0

        pair_track_dtype = "uint16" if n_targets < np.iinfo(np.uint16).max else "uint32"
        h5f.create_dataset(
            "pair_track_idx",
            shape=(0,),
            maxshape=(None,),
            dtype=pair_track_dtype,
            chunks=(1024,),
        )
        h5f.create_dataset(
            "pair_peak_ptr",
            data=np.array([0], dtype=np.uint64),
            maxshape=(None,),
            chunks=(1024,),
        )
        h5f.create_dataset(
            "peak_score",
            shape=(0,),
            maxshape=(None,),
            dtype="float16",
            chunks=(1024,),
        )
        h5f.create_dataset(
            "peak_start_bin",
            shape=(0,),
            maxshape=(None,),
            dtype="uint16",
            chunks=(1024,),
        )
        h5f.create_dataset(
            "peak_end_bin",
            shape=(0,),
            maxshape=(None,),
            dtype="uint16",
            chunks=(1024,),
        )
        h5f.create_dataset(
            "peak_summit_bin",
            shape=(0,),
            maxshape=(None,),
            dtype="uint16",
            chunks=(1024,),
        )
        h5f.create_dataset(
            "centre_mask_lfc", shape=(slice_size, n_targets), dtype="float16"
        )
        h5f.create_dataset(
            "centre_mask_diff", shape=(slice_size, n_targets), dtype="float16"
        )


@pytest.fixture
def dummy_predictor() -> DummyPredictor:
    return DummyPredictor()


@pytest.fixture
def score_h5_factory() -> Callable[[Path, int, int], None]:
    return _create_score_h5
