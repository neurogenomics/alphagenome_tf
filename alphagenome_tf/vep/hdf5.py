"""HDF5 output helpers for variant scoring."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd


def load_targets(targets_csv: Path) -> pd.DataFrame:
    """Load targets metadata and construct human-readable labels."""
    targets_df = pd.read_csv(targets_csv)
    missing = {"TF", "cell_type"} - set(targets_df.columns)
    if missing:
        missing_cols = ", ".join(sorted(missing))
        raise ValueError(f"Targets CSV missing required columns: {missing_cols}")
    targets_df = targets_df.copy()
    targets_df["description"] = (
        targets_df["TF"].astype(str) + " (" + targets_df["cell_type"].astype(str) + ")"
    )
    return targets_df


def create_score_h5(
    output_file: Path,
    *,
    slice_size: int,
    targets_df: pd.DataFrame,
    peak_threshold: float,
    min_peak_bins: int,
    split_prominence: float,
    min_sub_peak_bins: int,
    min_abs_peak_lfc: float,
    max_peak_bins: int,
    centre_mask_bins: int,
    model_resolution: int,
    model_crop: int,
) -> None:
    """Create a slice-local score HDF5 with Borzoi-compatible schema."""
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

        pair_track_dtype = (
            "uint16" if len(targets_df) < np.iinfo(np.uint16).max else "uint32"
        )
        h5f.create_dataset(
            "pair_track_idx",
            shape=(0,),
            maxshape=(None,),
            dtype=pair_track_dtype,
            chunks=(262144,),
        )
        h5f.create_dataset(
            "pair_peak_ptr",
            data=np.array([0], dtype=np.uint64),
            maxshape=(None,),
            chunks=(262144,),
        )
        h5f.create_dataset(
            "peak_score",
            shape=(0,),
            maxshape=(None,),
            dtype="float16",
            chunks=(262144,),
        )
        h5f.create_dataset(
            "peak_start_bin",
            shape=(0,),
            maxshape=(None,),
            dtype="uint16",
            chunks=(262144,),
        )
        h5f.create_dataset(
            "peak_end_bin",
            shape=(0,),
            maxshape=(None,),
            dtype="uint16",
            chunks=(262144,),
        )
        h5f.create_dataset(
            "peak_summit_bin",
            shape=(0,),
            maxshape=(None,),
            dtype="uint16",
            chunks=(262144,),
        )
        h5f.create_dataset(
            "centre_mask_lfc",
            shape=(slice_size, len(targets_df)),
            dtype="float16",
        )
        """ ignore for now as slows down.
        h5f.create_dataset(
            "centre_mask_diff",
            shape=(slice_size, len(targets_df)),
            dtype="float16",
        )
        """

        h5f.attrs["score_type"] = "logFC_peak_sum"
        h5f.attrs["score_definition"] = "log2(sum_alt+1)-log2(sum_ref+1)"
        h5f.attrs["peak_threshold"] = peak_threshold
        h5f.attrs["threshold_space"] = "linear_unscaled"
        h5f.attrs["peak_union"] = "max_ref_alt"
        h5f.attrs["split_prominence"] = split_prominence
        h5f.attrs["min_peak_bins"] = min_peak_bins
        h5f.attrs["min_sub_peak_bins"] = min_sub_peak_bins
        h5f.attrs["min_abs_peak_lfc"] = min_abs_peak_lfc
        h5f.attrs["max_peak_bins"] = max_peak_bins
        h5f.attrs["centre_mask_bins"] = centre_mask_bins
        h5f.attrs["model_resolution"] = model_resolution
        h5f.attrs["model_crop"] = model_crop

        h5f.create_dataset(
            "target_ids", data=np.asarray(targets_df.index.values, dtype="S")
        )
        h5f.create_dataset(
            "target_labels",
            data=np.asarray(targets_df["description"].values, dtype="S"),
        )
