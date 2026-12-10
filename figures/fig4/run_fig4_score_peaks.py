"""Score specified caQTL peaks with fine-tuned TF or local base HepG2 ATAC output.

This scores experimental peak intervals directly; it does not call model peaks.
Output is one wide CSV row per variant-peak pair, with one column per track.
The same REF/ALT prediction is reused for every requested peak of a variant.
Base ATAC mode scores proximal/distal targets at 1 bp without centre scores.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np


RESOLUTION = 128
SEQ_LENGTH = 1_048_576


def score_peak_lfc(
    ref_prediction: np.ndarray,
    alt_prediction: np.ndarray,
    *,
    output_start: int,
    peak_start: int,
    peak_end: int,
    resolution: int = RESOLUTION,
) -> np.ndarray:
    """Return per-track log2 fold changes for one genomic peak interval.

    Boundary bins contribute in proportion to their overlap with the peak.
    The pseudocount and ALT/REF orientation match the native peak scorer.
    """
    ref = np.asarray(ref_prediction, dtype=np.float32)
    alt = np.asarray(alt_prediction, dtype=np.float32)
    if ref.shape != alt.shape or ref.ndim != 2:
        raise ValueError("REF and ALT predictions must have identical [tracks, bins] shapes")
    if resolution <= 0 or peak_end <= peak_start:
        raise ValueError("Resolution must be positive and peak interval nonempty")
    output_end = output_start + ref.shape[1] * resolution
    if peak_start < output_start or peak_end > output_end:
        raise ValueError(
            f"Peak [{peak_start}, {peak_end}) lies outside output "
            f"[{output_start}, {output_end})"
        )
    first = (peak_start - output_start) // resolution
    last = (peak_end - output_start + resolution - 1) // resolution
    bin_starts = output_start + resolution * np.arange(first, last, dtype=np.int64)
    overlap = np.minimum(bin_starts + resolution, peak_end) - np.maximum(bin_starts, peak_start)
    weights = overlap.astype(np.float32) / resolution
    ref_sum = np.sum(ref[:, first:last] * weights[None, :], axis=1, dtype=np.float32)
    alt_sum = np.sum(alt[:, first:last] * weights[None, :], axis=1, dtype=np.float32)
    return (np.log2(alt_sum + 1.0) - np.log2(ref_sum + 1.0)).astype(np.float32)


def variant_key(snp) -> str:
    return f"{snp.chrom}:{snp.pos}:{snp.ref_allele}:{snp.alt_allele}"


def read_pairs(path: Path, *, peak_id: str | None, variant_id: str | None,
               proximity_class: str | None, target_only: bool = False):
    pairs = defaultdict(list)
    seen = set()
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"variant_id", "peak_id", "peak_chr", "peak_start", "peak_end"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} needs columns: {sorted(required)}")
        if (proximity_class or target_only) and "proximity_class" not in reader.fieldnames:
            raise ValueError("proximity_class filter needs that CSV column")
        for row in reader:
            if target_only and row["proximity_class"] not in {"proximal", "distal"}:
                continue
            if peak_id and row["peak_id"] != peak_id:
                continue
            if variant_id and row["variant_id"] != variant_id:
                continue
            if proximity_class and row["proximity_class"] != proximity_class:
                continue
            key = row["variant_id"], row["peak_id"]
            if key in seen:
                raise ValueError(f"Duplicate target pair: {key}")
            seen.add(key)
            row["peak_start"] = int(row["peak_start"])
            row["peak_end"] = int(row["peak_end"])
            pairs[row["variant_id"]].append(row)
    if not pairs:
        raise ValueError("No variant-peak pairs match the requested filters")
    return pairs


def write_score_row(writer, identifiers, scores: np.ndarray):
    writer.writerow([*identifiers, *(format(float(x), ".9g") for x in scores)])


def run(args):
    # Keep model dependencies here so score_peak_lfc can be checked independently.
    import pysam

    from alphagenome_tf.vep import (
        load_predictor_from_checkpoint,
        load_targets,
        parse_vcf,
        predict_centre_lfc_batch,
        prepare_sequences,
    )

    base_atac = args.model_source == "base-atac"
    if not base_atac and args.checkpoint_dir is None:
        raise ValueError("--checkpoint-dir is required for finetuned scoring")
    if base_atac and args.proximity_class == "local_overlap":
        raise ValueError("base-atac scoring only supports proximal/distal peaks")
    if args.seq_length <= 0 or args.seq_length % RESOLUTION:
        raise ValueError("Sequence length must be positive and divisible by 128")
    if args.batch_size <= 0:
        raise ValueError("Batch size must be positive")
    if not base_atac and args.centre_mask_bins <= 0:
        raise ValueError("Centre mask bins must be positive")
    if args.start_idx < 0 or (args.stop_idx is not None and args.stop_idx <= args.start_idx):
        raise ValueError("Invalid VCF slice")
    pairs = read_pairs(args.pairs_csv, peak_id=args.peak_id,
                       variant_id=args.variant_id,
                       proximity_class=args.proximity_class, target_only=base_atac)
    snps = parse_vcf(args.vcf, start_idx=args.start_idx, stop_idx=args.stop_idx)
    snps = [snp for snp in snps if variant_key(snp) in pairs]
    if not snps:
        raise ValueError("No selected VCF variants have requested target peaks")
    selected_ids = {variant_key(snp) for snp in snps}
    if args.start_idx == 0 and args.stop_idx is None:
        missing = set(pairs) - selected_ids
        if missing:
            raise ValueError(f"{len(missing)} requested variants are absent from the VCF")
    if base_atac:
        from alphagenome_tf.vep.base_atac import load_base_atac_predictor

        predictor = load_base_atac_predictor(
            args.base_checkpoint_path, args.base_model_version
        )
        targets = predictor.targets
    else:
        targets = load_targets(args.targets_csv)
        predictor = load_predictor_from_checkpoint(
            args.checkpoint_dir,
            targets_csv=args.targets_csv,
            head_name=args.head_name,
            seq_length=args.seq_length,
            base_model_version=args.base_model_version,
            base_checkpoint_path=args.base_checkpoint_path,
        )
    track_columns = [f"track_{index}" for index in range(len(targets))]
    resolution = int(predictor.model_resolution)
    crop = int(predictor.model_crop)
    expected_resolution = 1 if base_atac else RESOLUTION
    if resolution != expected_resolution:
        raise ValueError(f"Expected {expected_resolution} bp bins, model reports {resolution}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_".join(filter(None, (args.variant_id, args.peak_id,
                                    args.proximity_class)))
    suffix = re.sub(r"[^A-Za-z0-9._-]+", "_", suffix)
    prefix = f"{args.start_idx}_{args.stop_idx or 'end'}"
    if suffix:
        prefix += f"_{suffix}"
    if base_atac:
        prefix += "_base_atac_hepg2"
    peak_path = args.output_dir / f"{prefix}_target_peak_lfc.csv"
    centre_path = args.output_dir / f"{prefix}_variant_centre_lfc.csv"
    metadata_path = args.output_dir / (
        "base_atac_hepg2_track_metadata.csv" if base_atac else "track_metadata.csv"
    )
    score_metadata_path = args.output_dir / f"{prefix}_score_metadata.json"
    output_paths = [peak_path, score_metadata_path]
    if not base_atac:
        output_paths.append(centre_path)
    existing = [path for path in output_paths
                if path.exists()]
    if existing and not args.force:
        raise FileExistsError(f"Output exists; pass --force to replace: {existing}")
    targets.assign(track_column=track_columns).to_csv(metadata_path, index=False)
    pair_count = 0
    with ExitStack() as stack:
        genome = stack.enter_context(pysam.FastaFile(str(args.fasta)))
        peak_handle = stack.enter_context(peak_path.open("w", newline=""))
        peak_writer = csv.writer(peak_handle)
        centre_writer = None
        if not base_atac:
            centre_handle = stack.enter_context(centre_path.open("w", newline=""))
            centre_writer = csv.writer(centre_handle)
            centre_writer.writerow(["variant_id", *track_columns])
        peak_writer.writerow(["variant_id", "peak_id", "peak_chr", "peak_start",
                              "peak_end", "proximity_class", *track_columns])
        for batch_start in range(0, len(snps), args.batch_size):
            batch = snps[batch_start:batch_start + args.batch_size]
            prepared = [prepare_sequences(snp, genome, seq_length=args.seq_length)
                        for snp in batch]
            ref_batch = np.stack([item[0] for item in prepared])
            alt_batch = np.stack([item[1] for item in prepared])
            if base_atac:
                ref_preds = predictor.predict_with_rc(ref_batch)
                alt_preds = predictor.predict_with_rc(alt_batch)
                if ref_preds.shape != alt_preds.shape or ref_preds.shape != (
                    len(batch), 1, args.seq_length
                ):
                    raise ValueError("Expected matching 1-bp HepG2 REF/ALT predictions")
            else:
                ref_preds, alt_preds, centre_lfcs = predict_centre_lfc_batch(
                    predictor, ref_batch, alt_batch,
                    np.asarray([item[2] for item in prepared], dtype=np.int64),
                    np.asarray([snp.pos for snp in batch], dtype=np.int64),
                    model_crop=crop,
                    model_resolution=resolution,
                    window_bins=args.centre_mask_bins,
                )
            if ref_preds.shape[1] != len(track_columns):
                raise ValueError("Prediction track count does not match targets CSV")
            for index, snp in enumerate(batch):
                key = variant_key(snp)
                seq_start = prepared[index][2]
                if centre_writer is not None:
                    write_score_row(centre_writer, (key,), centre_lfcs[index])
                for row in pairs[key]:
                    if row["peak_chr"] != snp.chrom:
                        raise ValueError(f"Peak chromosome disagrees with variant: {key}, {row['peak_id']}")
                    scores = score_peak_lfc(
                        ref_preds[index], alt_preds[index],
                        output_start=seq_start + crop,
                        peak_start=row["peak_start"],
                        peak_end=row["peak_end"],
                        resolution=resolution,
                    )
                    write_score_row(
                        peak_writer,
                        (key, row["peak_id"], row["peak_chr"],
                         row["peak_start"], row["peak_end"],
                         row.get("proximity_class", "")),
                        scores,
                    )
                    pair_count += 1
    metadata = {
        "variant_count": len(snps),
        "pair_count": pair_count,
        "track_count": len(track_columns),
        "resolution_bp": resolution,
        "model_crop_bp": crop,
        "seq_length_bp": args.seq_length,
        "centre_mask_bins": None if base_atac else args.centre_mask_bins,
        "target_peak_score": "log2(weighted_ALT_sum+1)-log2(weighted_REF_sum+1)",
        "boundary_bins": "fractional overlap with supplied half-open peak interval",
        "checkpoint_dir": None if base_atac else str(args.checkpoint_dir.resolve()),
        "vcf": str(args.vcf.resolve()),
        "pairs_csv": str(args.pairs_csv.resolve()),
    }
    if base_atac:
        metadata.update({
            "model_source": "base-atac",
            "base_model_version": args.base_model_version,
            "base_checkpoint_path": args.base_checkpoint_path,
            "ontology_curie": "EFO:0001187",
            "output_type": "ATAC",
            "reverse_complement_averaging": True,
            "proximity_classes": ["proximal", "distal"],
        })
    score_metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    print(f"Wrote {pair_count} pair scores to {peak_path}")
    if not base_atac:
        print(f"Wrote {len(snps)} variant-centred scores to {centre_path}")


def build_parser():
    repo = Path(__file__).resolve().parents[2]
    default_input = repo / "data/currin_caqtl/benchmark_set"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-source", choices=("finetuned", "base-atac"),
                        default="finetuned", help="base-atac scores only proximal/distal HepG2 peaks at 1 bp")
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--base-checkpoint-path", type=str)
    parser.add_argument("--base-model-version", default="all_folds")
    parser.add_argument("--head-name")
    parser.add_argument("--vcf", type=Path, default=default_input / "variants-to-predict.vcf")
    parser.add_argument("--pairs-csv", type=Path, default=default_input / "variant-peak-targets.csv")
    parser.add_argument("--targets-csv", type=Path, default=repo / "data/targets.csv")
    parser.add_argument("--fasta", type=Path, default=repo / "data/hg38.fa")
    parser.add_argument("--output-dir", type=Path, default=default_input / "scores")
    parser.add_argument("--seq-length", type=int, default=SEQ_LENGTH)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--centre-mask-bins", type=int, default=4)
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--stop-idx", type=int)
    parser.add_argument("--peak-id", help="Score only this experimental peak ID")
    parser.add_argument("--variant-id", help="Score only this REF/ALT variant ID")
    parser.add_argument("--proximity-class", choices=("local_overlap", "proximal", "distal"))
    parser.add_argument("--force", action="store_true", help="Replace existing output files")
    return parser


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
