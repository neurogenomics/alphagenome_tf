"""Convert a BigWig file to a per-chromosome HDF5 file at 1bp resolution.

Output format: one dataset per canonical chromosome (chr1–chr22, chrX, chrY),
keyed by chromosome name, containing a float16 1D array at 1bp resolution with
gzip+shuffle compression. This is the input format consumed by build_training_splits.py
via handle[chrom][start:end].
"""

from __future__ import annotations

import argparse

import h5py
import numpy as np
import pyBigWig
import scipy.interpolate

from alphagenome_tf.constants import CHR_LIST


def _interp_nan(x: np.ndarray, kind: str = "linear") -> np.ndarray:
    """Replace NaN by linear interpolation, zero-padding at edges."""
    xp = np.zeros(len(x) + 2)
    xp[1:-1] = x
    nan_mask = np.isnan(xp)
    if not nan_mask.any():
        return x
    inds = np.arange(len(xp))
    interp = scipy.interpolate.interp1d(
        inds[~nan_mask], xp[~nan_mask], kind=kind, bounds_error=False
    )
    xp[nan_mask] = interp(np.where(nan_mask)[0])
    return xp[1:-1]


def bw_to_h5(
    bw_file: str,
    h5_file: str,
    *,
    interp_nan: bool = False,
    clip_zero: bool = False,
    verbose: bool = False,
) -> None:
    """Convert *bw_file* to a per-chromosome HDF5 written to *h5_file*."""
    bw = pyBigWig.open(bw_file)
    chrom_lengths = bw.chroms()
    chroms_by_length = sorted(
        ((length, chrom) for chrom, length in chrom_lengths.items()),
        reverse=True,
    )

    with h5py.File(h5_file, "w") as h5:
        for length, chrom in chroms_by_length:
            if chrom not in CHR_LIST:
                continue
            if verbose:
                print(chrom)

            x = bw.values(chrom, 0, length, numpy=True)
            x = _interp_nan(x) if interp_nan else np.nan_to_num(x)
            if clip_zero:
                x = np.clip(x, 0.0, np.inf)
            x = np.clip(x, np.finfo(np.float16).min, np.finfo(np.float16).max)
            h5.create_dataset(
                chrom,
                data=x.astype(np.float16),
                dtype=np.float16,
                compression="gzip",
                shuffle=True,
            )

    bw.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a BigWig to per-chromosome HDF5 at 1bp resolution."
    )
    parser.add_argument(
        "--bw-file",
        "--bw_file",
        dest="bw_file",
        required=True,
        help="Input BigWig file.",
    )
    parser.add_argument(
        "--h5-file",
        "--h5_file",
        dest="h5_file",
        required=True,
        help="Output HDF5 file.",
    )
    parser.add_argument(
        "-i",
        "--interp-nan",
        "--interp_nan",
        dest="interp_nan",
        action="store_true",
        default=False,
        help="Interpolate NaN values (default: replace with 0).",
    )
    parser.add_argument(
        "-z",
        "--clip-zero",
        "--clip_zero",
        dest="clip_zero",
        action="store_true",
        default=False,
        help="Clip negative values to 0.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", default=False)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    bw_to_h5(
        args.bw_file,
        args.h5_file,
        interp_nan=args.interp_nan,
        clip_zero=args.clip_zero,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
