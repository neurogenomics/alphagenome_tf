#!/usr/bin/env python
"""
Concatenate multiple scored SNP HDF5 files into a single file.

Auto-detects order from filenames (e.g., scored_0_1000000.h5 before scored_1000000_2000000.h5).
Supports both legacy dense `logD2` format and sparse per-peak format.
Uses streaming to handle large files with low memory usage.

Example:
    python -m borzoi_chip.scripts.concatenate_scores scored_*.h5 final_scored.h5
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import List, Tuple

import h5py
import numpy as np
from tqdm import tqdm


def parse_filename_indices(filename: str) -> Tuple[int, int]:
    """
    Extract start and stop indices from filename.

    Expected format: scored_<start>_<stop>.h5 or similar

    Args:
        filename: Filename to parse

    Returns:
        Tuple of (start_idx, stop_idx)
    """
    # Look for patterns like _0_1000000 or _start0_stop1000000
    patterns = [
        r"(?:^|[._])(\d+)[._](\d+)\.h5$",  # 0_1000000.h5 or scored_0_1000000.h5
        r"start(\d+)_stop(\d+)",  # scored_start0_stop1000000.h5
    ]

    for pattern in patterns:
        match = re.search(pattern, filename)
        if match:
            return int(match.group(1)), int(match.group(2))

    raise ValueError(f"Could not parse indices from filename: {filename}")


def sort_files_by_indices(files: List[Path]) -> List[Path]:
    """
    Sort files by their start indices extracted from filenames.

    Args:
        files: List of file paths

    Returns:
        Sorted list of files
    """
    file_indices = []
    for file_path in files:
        try:
            start_idx, stop_idx = parse_filename_indices(file_path.name)
            file_indices.append((start_idx, stop_idx, file_path))
        except ValueError as e:
            print(f"Warning: {e}", file=sys.stderr)
            # Fall back to alphabetical sorting
            file_indices.append((0, 0, file_path))

    # Sort by start, then stop index
    file_indices.sort(key=lambda x: (x[0], x[1]))

    return [f[2] for f in file_indices]


def concatenate_scores(
    input_files: List[Path], output_file: Path, chunk_size: int = 10000
):
    """
    Concatenate multiple scored H5 files into one.

    Args:
        input_files: List of input H5 files
        output_file: Output H5 file path
        chunk_size: Number of variants to process per chunk
    """
    if len(input_files) < 2:
        print("Error: Need at least 2 files to concatenate", file=sys.stderr)
        sys.exit(1)

    # Sort files by indices
    sorted_files = sort_files_by_indices(input_files)
    print(f"Concatenating {len(sorted_files)} files in order:")
    for f in sorted_files:
        print(f"  {f.name}")

    concatenate_sparse_peak_scores(sorted_files, output_file, chunk_size)


def concatenate_sparse_peak_scores(
    sorted_files: List[Path], output_file: Path, chunk_size: int
) -> None:
    """Concatenate sparse per-peak score files."""
    total_variants = 0
    total_pairs = 0
    total_peaks = 0
    expected_score_type = None
    has_centre_mask_lfc: bool | None = None
    centre_mask_n_targets = None

    for file_path in sorted_files:
        with h5py.File(file_path, "r") as h5f:
            total_variants += h5f["snp"].shape[0]
            total_pairs += h5f["pair_track_idx"].shape[0]
            total_peaks += h5f["peak_score"].shape[0]
            file_has_centre = "centre_mask_lfc" in h5f

            if has_centre_mask_lfc is None:
                has_centre_mask_lfc = file_has_centre
            elif has_centre_mask_lfc != file_has_centre:
                print(
                    f"Error: centre_mask_lfc presence mismatch in {file_path}",
                    file=sys.stderr,
                )
                sys.exit(1)

            if file_has_centre:
                file_centre_n_targets = int(h5f["centre_mask_lfc"].shape[1])
                if centre_mask_n_targets is None:
                    centre_mask_n_targets = file_centre_n_targets
                elif file_centre_n_targets != centre_mask_n_targets:
                    print(
                        f"Error: centre_mask_lfc target count mismatch in {file_path}. "
                        f"Expected {centre_mask_n_targets}, found {file_centre_n_targets}",
                        file=sys.stderr,
                    )
                    sys.exit(1)

            score_type = h5f.attrs.get("score_type")
            if expected_score_type is None:
                expected_score_type = score_type
            elif score_type != expected_score_type:
                print(
                    f"Error: score_type mismatch in {file_path}. "
                    f"Expected {expected_score_type}, found {score_type}",
                    file=sys.stderr,
                )
                sys.exit(1)

    print(f"\nDetected sparse peak format")
    print(f"Total variants: {total_variants:,}")
    print(f"Total nonzero pairs: {total_pairs:,}")
    print(f"Total peaks: {total_peaks:,}")

    with h5py.File(output_file, "w") as out_h5:
        out_h5.create_dataset("snp", shape=(total_variants,), dtype="S50")
        out_h5.create_dataset("chr", shape=(total_variants,), dtype="S10")
        out_h5.create_dataset("pos", shape=(total_variants,), dtype="uint32")
        out_h5.create_dataset("ref_allele", shape=(total_variants,), dtype="S100")
        out_h5.create_dataset("alt_allele", shape=(total_variants,), dtype="S100")
        out_h5.create_dataset(
            "variant_pair_ptr", shape=(total_variants + 1,), dtype="uint64"
        )
        out_h5.create_dataset(
            "variant_output_start_bp", shape=(total_variants,), dtype="int64"
        )

        with h5py.File(sorted_files[0], "r") as first_h5:
            pair_track_dtype = first_h5["pair_track_idx"].dtype

            out_h5.create_dataset(
                "pair_track_idx", shape=(total_pairs,), dtype=pair_track_dtype
            )
            out_h5.create_dataset(
                "pair_peak_ptr", shape=(total_pairs + 1,), dtype="uint64"
            )
            out_h5.create_dataset("peak_score", shape=(total_peaks,), dtype="float16")
            out_h5.create_dataset(
                "peak_start_bin", shape=(total_peaks,), dtype="uint16"
            )
            out_h5.create_dataset("peak_end_bin", shape=(total_peaks,), dtype="uint16")
            out_h5.create_dataset(
                "peak_summit_bin", shape=(total_peaks,), dtype="uint16"
            )
            if has_centre_mask_lfc:
                out_h5.create_dataset(
                    "centre_mask_lfc",
                    shape=(total_variants, centre_mask_n_targets),
                    dtype=first_h5["centre_mask_lfc"].dtype,
                )

            if "target_ids" in first_h5:
                out_h5.create_dataset("target_ids", data=first_h5["target_ids"][:])
            if "target_labels" in first_h5:
                out_h5.create_dataset(
                    "target_labels", data=first_h5["target_labels"][:]
                )

            for attr_key, attr_val in first_h5.attrs.items():
                out_h5.attrs[attr_key] = attr_val
            out_h5.attrs["merged_input_files_json"] = json.dumps(
                [str(path.resolve()) for path in sorted_files]
            )

        out_h5["variant_pair_ptr"][0] = 0
        out_h5["pair_peak_ptr"][0] = 0

        current_variant = 0
        current_pair = 0
        current_peak = 0

        for file_path in tqdm(sorted_files, desc="Concatenating sparse files"):
            with h5py.File(file_path, "r") as in_h5:
                n_variants = in_h5["snp"].shape[0]
                n_pairs = in_h5["pair_track_idx"].shape[0]
                n_peaks = in_h5["peak_score"].shape[0]

                for start in range(0, n_variants, chunk_size):
                    end = min(start + chunk_size, n_variants)
                    dst_start = current_variant + start
                    dst_end = current_variant + end

                    out_h5["snp"][dst_start:dst_end] = in_h5["snp"][start:end]
                    out_h5["chr"][dst_start:dst_end] = in_h5["chr"][start:end]
                    out_h5["pos"][dst_start:dst_end] = in_h5["pos"][start:end]
                    out_h5["ref_allele"][dst_start:dst_end] = in_h5["ref_allele"][
                        start:end
                    ]
                    out_h5["alt_allele"][dst_start:dst_end] = in_h5["alt_allele"][
                        start:end
                    ]
                    out_h5["variant_output_start_bp"][dst_start:dst_end] = in_h5[
                        "variant_output_start_bp"
                    ][start:end]
                    if has_centre_mask_lfc:
                        out_h5["centre_mask_lfc"][dst_start:dst_end, :] = in_h5[
                            "centre_mask_lfc"
                        ][start:end, :]

                in_variant_ptr = in_h5["variant_pair_ptr"][:]
                out_h5["variant_pair_ptr"][
                    current_variant + 1 : current_variant + n_variants + 1
                ] = in_variant_ptr[1:] + current_pair

                if n_pairs > 0:
                    out_h5["pair_track_idx"][current_pair : current_pair + n_pairs] = (
                        in_h5["pair_track_idx"][:]
                    )
                    in_pair_peak_ptr = in_h5["pair_peak_ptr"][:]
                    out_h5["pair_peak_ptr"][
                        current_pair + 1 : current_pair + n_pairs + 1
                    ] = in_pair_peak_ptr[1:] + current_peak

                if n_peaks > 0:
                    out_h5["peak_score"][current_peak : current_peak + n_peaks] = in_h5[
                        "peak_score"
                    ][:]
                    out_h5["peak_start_bin"][current_peak : current_peak + n_peaks] = (
                        in_h5["peak_start_bin"][:]
                    )
                    out_h5["peak_end_bin"][current_peak : current_peak + n_peaks] = (
                        in_h5["peak_end_bin"][:]
                    )
                    out_h5["peak_summit_bin"][current_peak : current_peak + n_peaks] = (
                        in_h5["peak_summit_bin"][:]
                    )

                current_variant += n_variants
                current_pair += n_pairs
                current_peak += n_peaks

        if int(out_h5["variant_pair_ptr"][-1]) != total_pairs:
            print(
                "Error: variant_pair_ptr tail does not match total pairs",
                file=sys.stderr,
            )
            sys.exit(1)

        if int(out_h5["pair_peak_ptr"][-1]) != total_peaks:
            print(
                "Error: pair_peak_ptr tail does not match total peaks", file=sys.stderr
            )
            sys.exit(1)

    print(f"\n✓ Concatenated to: {output_file}")
    print(f"  Total variants: {total_variants:,}")
    print(f"  Total nonzero pairs: {total_pairs:,}")
    print(f"  Total peaks: {total_peaks:,}")


def main():
    parser = argparse.ArgumentParser(description="Concatenate scored SNP HDF5 files")
    parser.add_argument(
        "input_files",
        type=str,
        nargs="+",
        help="Input H5 files to concatenate (e.g., scored_*.h5)",
    )
    parser.add_argument("output_file", type=str, help="Output H5 file")
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=10000,
        help="Number of variants to process per chunk (default: 10000)",
    )

    args = parser.parse_args()

    input_files = [Path(f) for f in args.input_files]
    output_file = Path(args.output_file)

    # Validate input files exist
    for file_path in input_files:
        if not file_path.exists():
            print(f"Error: File not found: {file_path}", file=sys.stderr)
            sys.exit(1)

    # Create output directory if needed
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Concatenate
    concatenate_scores(input_files, output_file, args.chunk_size)


if __name__ == "__main__":
    main()
