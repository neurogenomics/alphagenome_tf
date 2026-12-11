"""Score a set of SNPs from a VCF file"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any
import pysam

import h5py
import numpy as np

from alphagenome_tf.vep import (
    CENTRE_MASK_BINS,
    DEFAULT_MODEL_CROP,
    DEFAULT_RESOLUTION,
    DEFAULT_SEQ_LENGTH,
    SNP,
    call_peaks_and_scores,
    compute_variant_window_sums,
    create_score_h5,
    flush_sparse_buffers,
    load_predictor_from_checkpoint,
    load_targets,
    parse_vcf,
    predict_centre_lfc_batch,
    prepare_sequences,
    get_background_allele,
)


def score_snps(
    predictor: Any,
    snps: list[SNP],
    snp_indices: list[int],
    genome: pysam.FastaFile,
    output_file: Path,
    *,
    batch_size: int = 4,
    seq_length: int = DEFAULT_SEQ_LENGTH,
    centre_mask_bins: int = CENTRE_MASK_BINS,
    centre_only: bool = False,
    peak_threshold: float = 3.0,
    min_peak_bins: int = 1,
    split_prominence: float | None = 0.5,
    min_sub_peak_bins: int = 1,
    min_abs_peak_lfc: float = 0.01,
    max_peak_bins: int = 5,
    flush_variant_interval: int = 5000,
) -> None:
    """Score variants and append Borzoi-compatible sparse outputs to an HDF5 file."""
    if len(snps) != len(snp_indices):
        raise ValueError(
            f"snps and snp_indices length mismatch: {len(snps)} vs {len(snp_indices)}"
        )

    expected_indices = list(range(len(snps)))
    if snp_indices != expected_indices:
        raise ValueError(
            "snp_indices must be contiguous and ordered from 0..len(snps)-1 for sparse output"
        )

    split_enabled = split_prominence is not None and split_prominence >= 0

    with h5py.File(output_file, "a") as h5f:
        if "centre_mask_lfc" not in h5f:
            raise KeyError("Missing required dataset 'centre_mask_lfc' in output HDF5")
        """ skipping for now as slows down running
        if "centre_mask_diff" not in h5f:
            raise KeyError("Missing required dataset 'centre_mask_diff' in output HDF5")
        """
        expected_variant_count = int(h5f["snp"].shape[0])
        centre_ds = h5f["centre_mask_lfc"]
        if centre_ds.shape[0] != expected_variant_count:
            raise ValueError(
                "centre_mask_lfc first dimension must match snp count: "
                f"{centre_ds.shape[0]} vs {expected_variant_count}"
            )
        diff_ds = h5f.get("centre_mask_diff")
        if diff_ds is not None and diff_ds.shape != centre_ds.shape:
            raise ValueError(
                "centre_mask_diff shape must match centre_mask_lfc: "
                f"{diff_ds.shape} vs {centre_ds.shape}"
            )
        buffers: dict[str, list[Any]] = {
            "pair_track_idx": [],
            "pair_peak_ptr_tail": [],
            "peak_score": [],
            "peak_start_bin": [],
            "peak_end_bin": [],
            "peak_summit_bin": [],
        }
        running_pair_count = int(h5f["pair_track_idx"].shape[0])
        running_peak_count = int(h5f["peak_score"].shape[0])
        batch_items: list[tuple[int, SNP, np.ndarray, np.ndarray, int, str, int]] = []

        def append_variant_sparse_result(
            orig_idx: int,
            seq_start: int,
            variant_sparse: dict[str, np.ndarray],
        ) -> None:
            nonlocal running_pair_count, running_peak_count

            pair_track_idx_arr = variant_sparse["pair_track_idx"]
            pair_peak_ptr_arr = variant_sparse["pair_peak_ptr"]
            peak_score_arr = variant_sparse["peak_score"]

            pair_count = int(pair_track_idx_arr.size)
            peak_count = int(peak_score_arr.size)

            if pair_count > 0:
                buffers["pair_track_idx"].extend(pair_track_idx_arr.tolist())
                offset_pair_ptr = (pair_peak_ptr_arr[1:] + running_peak_count).tolist()
                buffers["pair_peak_ptr_tail"].extend(offset_pair_ptr)
                buffers["peak_score"].extend(peak_score_arr.tolist())
                buffers["peak_start_bin"].extend(
                    variant_sparse["peak_start_bin"].tolist()
                )
                buffers["peak_end_bin"].extend(variant_sparse["peak_end_bin"].tolist())
                buffers["peak_summit_bin"].extend(
                    variant_sparse["peak_summit_bin"].tolist()
                )

            running_pair_count += pair_count
            running_peak_count += peak_count
            h5f["variant_output_start_bp"][orig_idx] = seq_start + predictor.model_crop
            h5f["variant_pair_ptr"][orig_idx + 1] = running_pair_count

        def process_snp_batch() -> None:
            if not batch_items:
                return

            batch_orig_indices = np.asarray(
                [item[0] for item in batch_items], dtype=np.int64
            )
            batch_background_bases = np.asarray(
                [item[5].encode("ascii") for item in batch_items],
                dtype="S1",
            )
            batch_background_codes = np.asarray(
                [item[6] for item in batch_items], dtype=np.uint8
            )
            h5f["background_base"][batch_orig_indices] = batch_background_bases
            h5f["background_allele_class"][batch_orig_indices] = batch_background_codes

            ref_batch = np.stack([item[2] for item in batch_items], axis=0)
            alt_batch = np.stack([item[3] for item in batch_items], axis=0)
            ref_preds, alt_preds, centre_lfcs = predict_centre_lfc_batch(
                predictor,
                ref_batch,
                alt_batch,
                np.asarray([item[4] for item in batch_items], dtype=np.int64),
                np.asarray([item[1].pos for item in batch_items], dtype=np.int64),
                model_crop=DEFAULT_MODEL_CROP,
                model_resolution=DEFAULT_RESOLUTION,
                window_bins=centre_mask_bins,
            )

            for batch_i, (
                orig_idx,
                _snp,
                _ref_seq,
                _alt_seq,
                seq_start,
                _background_allele,
                _background_code,
            ) in enumerate(batch_items):
                ref_pred = np.asarray(ref_preds[batch_i], dtype=np.float32)
                alt_pred = np.asarray(alt_preds[batch_i], dtype=np.float32)
                h5f["centre_mask_lfc"][orig_idx, :] = centre_lfcs[batch_i]
                if diff_ds is not None:
                    ref_sum, alt_sum = compute_variant_window_sums(
                        ref_pred,
                        alt_pred,
                        seq_start=seq_start,
                        snp_pos=_snp.pos,
                        model_crop=DEFAULT_MODEL_CROP,
                        model_resolution=DEFAULT_RESOLUTION,
                        window_bins=centre_mask_bins,
                    )
                    diff_ds[orig_idx, :] = (alt_sum - ref_sum).astype(np.float32)
                """ skipping for now as slows down running
                h5f["centre_mask_diff"][orig_idx, :] = (alt_sum - ref_sum).astype(
                    np.float32
                )
                """
                if centre_only:
                    h5f["variant_output_start_bp"][orig_idx] = (
                        seq_start + predictor.model_crop
                    )
                    h5f["variant_pair_ptr"][orig_idx + 1] = running_pair_count
                else:
                    variant_sparse = call_peaks_and_scores(
                        ref_pred=ref_pred,
                        alt_pred=alt_pred,
                        peak_threshold=peak_threshold,
                        min_peak_bins=min_peak_bins,
                        split_prominence=split_prominence if split_enabled else None,
                        min_sub_peak_bins=min_sub_peak_bins,
                        min_abs_peak_lfc=min_abs_peak_lfc,
                        max_peak_bins=max_peak_bins,
                    )
                    append_variant_sparse_result(orig_idx, seq_start, variant_sparse)

            batch_items.clear()

        processed_variants = 0
        for local_idx, snp in enumerate(snps):
            orig_idx = snp_indices[local_idx]
            background_allele, background_code = get_background_allele(snp, genome)
            ref_1hot, alt_1hot, seq_start = prepare_sequences(
                snp,
                genome,
                seq_length=seq_length,
            )

            batch_items.append(
                (
                    orig_idx,
                    snp,
                    ref_1hot,
                    alt_1hot,
                    seq_start,
                    background_allele,
                    background_code,
                )
            )
            if len(batch_items) >= batch_size:
                process_snp_batch()

            processed_variants += 1
            if processed_variants % flush_variant_interval == 0:
                flush_sparse_buffers(h5f, buffers)

        process_snp_batch()
        flush_sparse_buffers(h5f, buffers)

        if int(h5f["pair_peak_ptr"][-1]) != running_peak_count:
            raise ValueError(
                f"pair_peak_ptr tail mismatch: {int(h5f['pair_peak_ptr'][-1])} vs {running_peak_count}"
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score SNPs from a VCF file using a trained AlphaGenome ChIP model"
    )
    parser.add_argument("--checkpoint_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--targets_csv", type=Path, default=Path("data/targets.csv"))
    parser.add_argument("--vcf", type=Path, required=True)
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--head_name", type=str, default=None)
    parser.add_argument("--base_checkpoint_path", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--seq_length", type=int, default=DEFAULT_SEQ_LENGTH)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--stop_idx", type=int, default=None)
    parser.add_argument("--peak_threshold", type=float, default=3.0)
    parser.add_argument("--centre_mask_bins", type=int, default=CENTRE_MASK_BINS)
    parser.add_argument("--centre_only", action="store_true")
    parser.add_argument("--min_peak_bins", type=int, default=1)
    parser.add_argument("--split_prominence", type=float, default=0.5)
    parser.add_argument("--min_sub_peak_bins", type=int, default=1)
    parser.add_argument("--min_abs_peak_lfc", type=float, default=0.01)
    parser.add_argument("--max_peak_bins", type=int, default=5)
    parser.add_argument("--flush_variant_interval", type=int, default=5000)
    parser.add_argument("--base_model_version", type=str, default="all_folds")
    parser.add_argument("--force", action="store_true")
    return parser


def _file_identity(path: Path) -> dict[str, int | str]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _score_provenance(args: argparse.Namespace) -> str:
    """Return compact provenance for a score file without hashing large inputs."""
    return json.dumps(
        {
            "checkpoint_dir": _file_identity(args.checkpoint_dir),
            "targets_csv": _file_identity(args.targets_csv),
            "vcf": _file_identity(args.vcf),
            "fasta": _file_identity(args.fasta),
            "git_revision": _git_revision(),
            "base_model_version": args.base_model_version,
            "base_checkpoint_path": args.base_checkpoint_path,
            "head_name": args.head_name,
            "command": sys.argv,
        },
        sort_keys=True,
    )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.start_idx < 0:
        print(f"Error: start_idx must be >= 0, got {args.start_idx}", file=sys.stderr)
        raise SystemExit(1)
    if args.stop_idx is not None and args.stop_idx <= args.start_idx:
        print(
            f"Error: stop_idx must be > start_idx, got start={args.start_idx}, stop={args.stop_idx}",
            file=sys.stderr,
        )
        raise SystemExit(1)
    if args.seq_length <= 0:
        print(f"Error: seq_length must be > 0, got {args.seq_length}", file=sys.stderr)
        raise SystemExit(1)
    if args.seq_length % DEFAULT_RESOLUTION != 0:
        print(
            f"Error: seq_length must be divisible by {DEFAULT_RESOLUTION}, got {args.seq_length}",
            file=sys.stderr,
        )
        raise SystemExit(1)
    if args.centre_mask_bins <= 0:
        print(
            f"Error: centre_mask_bins must be > 0, got {args.centre_mask_bins}",
            file=sys.stderr,
        )
        raise SystemExit(1)

    if not args.checkpoint_dir.exists():
        print(
            f"Error: Checkpoint directory not found: {args.checkpoint_dir}",
            file=sys.stderr,
        )
        raise SystemExit(1)
    if not args.targets_csv.exists():
        print(f"Error: Targets CSV not found: {args.targets_csv}", file=sys.stderr)
        raise SystemExit(1)
    if not args.vcf.exists():
        print(f"Error: VCF file not found: {args.vcf}", file=sys.stderr)
        raise SystemExit(1)
    if not args.fasta.exists():
        print(f"Error: FASTA file not found: {args.fasta}", file=sys.stderr)
        raise SystemExit(1)

    snps_to_process = parse_vcf(
        args.vcf, start_idx=args.start_idx, stop_idx=args.stop_idx
    )
    slice_size = len(snps_to_process)
    if slice_size == 0:
        print("No variants to process.")
        return

    stop_idx = args.start_idx + slice_size
    output_file = args.output_dir / f"{args.start_idx}_{stop_idx}.h5"
    if output_file.exists() and not args.force:
        print(f"Error: Output file already exists: {output_file}", file=sys.stderr)
        raise SystemExit(1)

    targets_df = load_targets(args.targets_csv)
    create_score_h5(
        output_file,
        slice_size=slice_size,
        targets_df=targets_df,
        peak_threshold=args.peak_threshold,
        min_peak_bins=args.min_peak_bins,
        split_prominence=args.split_prominence,
        min_sub_peak_bins=args.min_sub_peak_bins,
        min_abs_peak_lfc=args.min_abs_peak_lfc,
        max_peak_bins=args.max_peak_bins,
        centre_mask_bins=args.centre_mask_bins,
        model_resolution=DEFAULT_RESOLUTION,
        model_crop=DEFAULT_MODEL_CROP,
    )

    with h5py.File(output_file, "a") as h5f:
        for i, snp in enumerate(snps_to_process):
            h5f["snp"][i] = snp.snp_id.encode()
            h5f["chr"][i] = snp.chrom.encode()
            h5f["pos"][i] = snp.pos
            h5f["ref_allele"][i] = snp.ref_allele.encode()
            h5f["alt_allele"][i] = snp.alt_allele.encode()
        h5f.attrs["provenance_json"] = _score_provenance(args)

    predictor = load_predictor_from_checkpoint(
        args.checkpoint_dir,
        targets_csv=args.targets_csv,
        head_name=args.head_name,
        seq_length=args.seq_length,
        base_model_version=args.base_model_version,
        base_checkpoint_path=args.base_checkpoint_path,
    )

    genome = pysam.FastaFile(str(args.fasta))
    try:
        score_snps(
            predictor,
            snps_to_process,
            list(range(slice_size)),
            genome,
            output_file,
            batch_size=args.batch_size,
            seq_length=args.seq_length,
            centre_mask_bins=args.centre_mask_bins,
            centre_only=args.centre_only,
            peak_threshold=args.peak_threshold,
            min_peak_bins=args.min_peak_bins,
            split_prominence=args.split_prominence
            if args.split_prominence >= 0
            else None,
            min_sub_peak_bins=args.min_sub_peak_bins,
            min_abs_peak_lfc=args.min_abs_peak_lfc,
            max_peak_bins=args.max_peak_bins,
            flush_variant_interval=args.flush_variant_interval,
        )
    finally:
        genome.close()

    print(f"Wrote scores to {output_file}")


if __name__ == "__main__":
    main()
