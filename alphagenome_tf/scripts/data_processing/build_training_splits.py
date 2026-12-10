"""Build AlphaGenome train/valid/test H5 files from per-target signal H5s."""

from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np
import pandas as pd
from alphagenome.data import genome
from alphagenome_research.io import fasta as fasta_lib

from alphagenome_ft.finetune.data import prepare_intervals_from_fold


_BASE_LOOKUP = np.full(256, 4, dtype=np.uint8)
_BASE_LOOKUP[ord("A")] = 0
_BASE_LOOKUP[ord("a")] = 0
_BASE_LOOKUP[ord("C")] = 1
_BASE_LOOKUP[ord("c")] = 1
_BASE_LOOKUP[ord("G")] = 2
_BASE_LOOKUP[ord("g")] = 2
_BASE_LOOKUP[ord("T")] = 3
_BASE_LOOKUP[ord("t")] = 3


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Write AlphaGenome sample-indexed train/valid/test H5 files from "
            "per-target chromosome H5s."
        )
    )
    parser.add_argument(
        "--targets-csv",
        type=Path,
        required=True,
        help="Path to targets.csv with index,TF,cell_type,file_path columns.",
    )
    parser.add_argument(
        "--fasta-path",
        type=Path,
        required=True,
        help="Reference FASTA used to extract fixed training windows.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where train.h5, valid.h5, and test.h5 will be written.",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=3,
        help="Fold split to materialize via prepare_intervals_from_fold.",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=1_048_576,
        help="Input sequence window size in bp.",
    )
    parser.add_argument(
        "--target-bin-size",
        type=int,
        default=128,
        help="Bin targets to this resolution during preprocessing.",
    )
    parser.add_argument(
        "--target-pooling",
        type=str,
        default="mean",
        choices=("mean", "sum", "max"),
        help="Pooling reduction applied within each output target bin.",
    )
    parser.add_argument(
        "--compression",
        type=str,
        default="lzf",
        choices=("lzf", "gzip", "none"),
        help="HDF5 compression mode for output datasets.",
    )
    parser.add_argument(
        "--organism",
        type=str,
        default="HOMO_SAPIENS",
        help="Organism key passed to prepare_intervals_from_fold.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=os.cpu_count() or 1,
        help="Number of worker processes used for shard materialization.",
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=256,
        help="Maximum number of intervals per preprocessing shard.",
    )
    parser.add_argument(
        "--keep-shards",
        action="store_true",
        help="Keep intermediate shard files instead of deleting them after merge.",
    )
    return parser.parse_args()


def _load_targets(targets_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(targets_csv)
    required = {"index", "TF", "cell_type", "file_path"}
    missing = required - set(df.columns)
    if missing:
        missing_cols = ", ".join(sorted(missing))
        raise ValueError(f"targets.csv missing required columns: {missing_cols}")

    ordered = df.sort_values("index", kind="stable").reset_index(drop=True)
    if ordered["index"].duplicated().any():
        dupes = ordered.loc[ordered["index"].duplicated(), "index"].tolist()
        raise ValueError(f"Duplicate target index values found: {dupes[:10]}")

    ordered["label"] = (
        ordered["TF"].astype(str) + "_" + ordered["cell_type"].astype(str)
    )
    return ordered


def _compression_kwargs(mode: str) -> dict[str, object]:
    if mode == "none":
        return {}
    if mode == "gzip":
        return {"compression": "gzip", "shuffle": True}
    return {"compression": "lzf", "shuffle": True}


def _encode_sequence(seq: str) -> np.ndarray:
    seq_bytes = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    return _BASE_LOOKUP[seq_bytes]


def _prepare_track(
    values: np.ndarray,
    *,
    target_len: int,
    bin_size: int,
    pooling: str,
) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(values, dtype=np.float32))
    padded = np.zeros((target_len,), dtype=np.float32)
    limit = min(target_len, arr.shape[0])
    padded[:limit] = arr[:limit]
    if bin_size == 1:
        return padded

    remainder = padded.shape[0] % bin_size
    if remainder:
        extra = bin_size - remainder
        padded = np.pad(padded, (0, extra), mode="constant")

    reshaped = padded.reshape(padded.shape[0] // bin_size, bin_size)
    if pooling == "sum":
        return reshaped.sum(axis=1, dtype=np.float32)
    if pooling == "max":
        return reshaped.max(axis=1)
    return reshaped.mean(axis=1, dtype=np.float32)


def _validate_interval_lengths(
    splits: dict[str, Sequence[genome.Interval]],
    *,
    window_size: int,
) -> None:
    for split_name, intervals in splits.items():
        for interval in intervals:
            width = int(interval.end) - int(interval.start)
            if width != window_size:
                raise ValueError(
                    f"Interval in split {split_name!r} has width {width}, expected {window_size}."
                )


def _build_string_array(values: Sequence[str]) -> np.ndarray:
    return np.asarray(list(values), dtype=h5py.string_dtype(encoding="utf-8"))


def _sorted_interval_records(
    intervals: Sequence[genome.Interval],
) -> list[tuple[str, int, int]]:
    records = [
        (str(interval.chromosome), int(interval.start), int(interval.end))
        for interval in intervals
    ]
    records.sort(key=lambda item: (item[0], item[1], item[2]))
    return records


def _build_shards(
    interval_records: Sequence[tuple[str, int, int]],
    *,
    shard_size: int,
) -> list[list[tuple[str, int, int]]]:
    if shard_size <= 0:
        raise ValueError("--shard-size must be positive.")

    shards: list[list[tuple[str, int, int]]] = []
    current: list[tuple[str, int, int]] = []
    current_chrom: str | None = None

    for record in interval_records:
        chrom = record[0]
        if current and (len(current) >= shard_size or chrom != current_chrom):
            shards.append(current)
            current = []
        current.append(record)
        current_chrom = chrom

    if current:
        shards.append(current)
    return shards


def _write_shard_file(
    *,
    output_path: Path,
    split_name: str,
    interval_records: Sequence[tuple[str, int, int]],
    source_paths: Sequence[Path],
    track_labels: Sequence[str],
    channel_indices: Sequence[int],
    fasta_path: Path,
    target_bin_size: int,
    target_pooling: str,
    window_size: int,
    organism: str,
    targets_csv: Path,
    compression: str,
) -> None:
    num_samples = len(interval_records)
    num_targets = len(source_paths)
    target_len = (window_size + target_bin_size - 1) // target_bin_size
    comp_kwargs = _compression_kwargs(compression)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    extractor = fasta_lib.FastaExtractor(str(fasta_path))
    string_dtype = h5py.string_dtype(encoding="utf-8")

    with contextlib.ExitStack() as stack:
        handles = [stack.enter_context(h5py.File(path, "r")) for path in source_paths]
        out_handle = stack.enter_context(h5py.File(output_path, "w"))

        sequence_ds = out_handle.create_dataset(
            "sequence",
            shape=(num_samples, window_size),
            dtype=np.uint8,
            chunks=(1, window_size),
            **comp_kwargs,
        )
        targets_ds = out_handle.create_dataset(
            "targets",
            shape=(num_samples, target_len, num_targets),
            dtype=np.float16,
            chunks=(1, target_len, num_targets),
            **comp_kwargs,
        )
        chrom_ds = out_handle.create_dataset(
            "chrom",
            shape=(num_samples,),
            dtype=string_dtype,
        )
        start_ds = out_handle.create_dataset(
            "start", shape=(num_samples,), dtype=np.int64
        )
        end_ds = out_handle.create_dataset("end", shape=(num_samples,), dtype=np.int64)

        for sample_idx, (chrom, start, end) in enumerate(interval_records):
            interval = genome.Interval(chromosome=chrom, start=start, end=end)

            seq = extractor.extract(interval)
            sequence_ds[sample_idx] = _encode_sequence(seq)

            sample_targets = np.empty((target_len, num_targets), dtype=np.float16)
            for track_idx, handle in enumerate(handles):
                values = np.asarray(handle[chrom][start:end], dtype=np.float32)
                pooled = _prepare_track(
                    values,
                    target_len=window_size,
                    bin_size=target_bin_size,
                    pooling=target_pooling,
                )
                sample_targets[:, track_idx] = pooled.astype(np.float16)

            targets_ds[sample_idx] = sample_targets
            chrom_ds[sample_idx] = chrom
            start_ds[sample_idx] = start
            end_ds[sample_idx] = end

        out_handle.attrs["split"] = split_name
        out_handle.attrs["num_seqs"] = num_samples
        out_handle.attrs["seq_len"] = window_size
        out_handle.attrs["target_len"] = target_len
        out_handle.attrs["target_bin_size"] = int(target_bin_size)
        out_handle.attrs["target_pooling"] = str(target_pooling)
        out_handle.attrs["num_targets"] = num_targets
        out_handle.attrs["track_labels"] = _build_string_array(track_labels)
        out_handle.attrs["channel_indices"] = np.asarray(
            channel_indices, dtype=np.int64
        )
        out_handle.attrs["source_paths"] = _build_string_array(
            [str(path) for path in source_paths]
        )
        out_handle.attrs["fasta_path"] = str(fasta_path)
        out_handle.attrs["targets_csv"] = str(targets_csv)
        out_handle.attrs["window_size"] = int(window_size)
        out_handle.attrs["organism"] = str(organism)


def _materialize_shard(job: dict[str, Any]) -> dict[str, Any]:
    output_path = Path(job["output_path"])
    interval_records = [tuple(record) for record in job["interval_records"]]
    source_paths = [Path(path) for path in job["source_paths"]]
    _write_shard_file(
        output_path=output_path,
        split_name=str(job["split_name"]),
        interval_records=interval_records,
        source_paths=source_paths,
        track_labels=list(job["track_labels"]),
        channel_indices=list(job["channel_indices"]),
        fasta_path=Path(job["fasta_path"]),
        target_bin_size=int(job["target_bin_size"]),
        target_pooling=str(job["target_pooling"]),
        window_size=int(job["window_size"]),
        organism=str(job["organism"]),
        targets_csv=Path(job["targets_csv"]),
        compression=str(job["compression"]),
    )
    return {
        "split_name": job["split_name"],
        "shard_index": int(job["shard_index"]),
        "output_path": str(output_path),
        "num_samples": len(interval_records),
    }


def _merge_shard_files(
    *,
    output_path: Path,
    split_name: str,
    shard_paths: Sequence[Path],
    track_labels: Sequence[str],
    channel_indices: Sequence[int],
    source_paths: Sequence[Path],
    fasta_path: Path,
    target_bin_size: int,
    target_pooling: str,
    window_size: int,
    organism: str,
    targets_csv: Path,
    compression: str,
) -> None:
    if not shard_paths:
        return

    comp_kwargs = _compression_kwargs(compression)
    string_dtype = h5py.string_dtype(encoding="utf-8")
    total_samples = 0
    seq_len: int | None = None
    target_len: int | None = None
    num_targets: int | None = None

    for shard_path in shard_paths:
        with h5py.File(shard_path, "r") as handle:
            total_samples += int(handle.attrs["num_seqs"])
            if seq_len is None:
                seq_len = int(handle.attrs["seq_len"])
                target_len = int(handle.attrs["target_len"])
                num_targets = int(handle.attrs["num_targets"])

    if seq_len is None or target_len is None or num_targets is None:
        raise ValueError(f"No shard metadata found for split {split_name!r}.")

    with contextlib.ExitStack() as stack:
        out_handle = stack.enter_context(h5py.File(output_path, "w"))
        sequence_ds = out_handle.create_dataset(
            "sequence",
            shape=(total_samples, seq_len),
            dtype=np.uint8,
            chunks=(1, seq_len),
            **comp_kwargs,
        )
        targets_ds = out_handle.create_dataset(
            "targets",
            shape=(total_samples, target_len, num_targets),
            dtype=np.float16,
            chunks=(1, target_len, num_targets),
            **comp_kwargs,
        )
        chrom_ds = out_handle.create_dataset(
            "chrom", shape=(total_samples,), dtype=string_dtype
        )
        start_ds = out_handle.create_dataset(
            "start", shape=(total_samples,), dtype=np.int64
        )
        end_ds = out_handle.create_dataset(
            "end", shape=(total_samples,), dtype=np.int64
        )

        offset = 0
        for shard_idx, shard_path in enumerate(shard_paths, start=1):
            with h5py.File(shard_path, "r") as shard_handle:
                count = int(shard_handle.attrs["num_seqs"])
                next_offset = offset + count
                sequence_ds[offset:next_offset] = shard_handle["sequence"][:]
                targets_ds[offset:next_offset] = shard_handle["targets"][:]
                chrom_ds[offset:next_offset] = shard_handle["chrom"][:]
                start_ds[offset:next_offset] = shard_handle["start"][:]
                end_ds[offset:next_offset] = shard_handle["end"][:]
            offset = next_offset
            print(
                f"{split_name}: merged shard {shard_idx}/{len(shard_paths)} ({count} samples)",
                flush=True,
            )

        out_handle.attrs["split"] = split_name
        out_handle.attrs["num_seqs"] = total_samples
        out_handle.attrs["seq_len"] = seq_len
        out_handle.attrs["target_len"] = target_len
        out_handle.attrs["target_bin_size"] = int(target_bin_size)
        out_handle.attrs["target_pooling"] = str(target_pooling)
        out_handle.attrs["num_targets"] = int(num_targets)
        out_handle.attrs["track_labels"] = _build_string_array(track_labels)
        out_handle.attrs["channel_indices"] = np.asarray(
            channel_indices, dtype=np.int64
        )
        out_handle.attrs["source_paths"] = _build_string_array(
            [str(path) for path in source_paths]
        )
        out_handle.attrs["fasta_path"] = str(fasta_path)
        out_handle.attrs["targets_csv"] = str(targets_csv)
        out_handle.attrs["window_size"] = int(window_size)
        out_handle.attrs["organism"] = str(organism)


def write_preprocessed_splits(
    *,
    targets_csv: Path,
    fasta_path: Path,
    output_dir: Path,
    fold: int,
    window_size: int,
    target_bin_size: int,
    target_pooling: str,
    compression: str,
    organism: str,
    num_workers: int,
    shard_size: int,
    keep_shards: bool,
) -> None:
    if target_bin_size <= 0:
        raise ValueError("--target-bin-size must be positive.")
    if window_size <= 0:
        raise ValueError("--window-size must be positive.")

    targets = _load_targets(targets_csv)
    source_paths = [Path(path).expanduser() for path in targets["file_path"].tolist()]
    for path in source_paths:
        if not path.exists():
            raise FileNotFoundError(f"Source H5 not found: {path}")
    if not fasta_path.exists():
        raise FileNotFoundError(f"FASTA not found: {fasta_path}")

    splits = dict(
        prepare_intervals_from_fold(
            fold=fold,
            window_size=window_size,
            organism=organism,
        )
    )
    _validate_interval_lengths(splits, window_size=window_size)

    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    shard_root = Path(tempfile.mkdtemp(prefix="preprocess_shards_", dir=output_dir))

    print(f"Preparing split files in {output_dir}")
    print(
        f"Using fold={fold}, window_size={window_size}, target_bin_size={target_bin_size}, "
        f"num_workers={num_workers}, shard_size={shard_size}"
    )

    try:
        split_to_shards: dict[str, list[Path]] = {}
        jobs: list[dict[str, Any]] = []
        for split_name in ("train", "valid", "test"):
            interval_records = _sorted_interval_records(
                list(splits.get(split_name, ()))
            )
            if not interval_records:
                continue
            shard_records = _build_shards(interval_records, shard_size=shard_size)
            shard_paths: list[Path] = []
            split_shard_dir = shard_root / split_name
            split_shard_dir.mkdir(parents=True, exist_ok=True)
            for shard_index, records in enumerate(shard_records):
                shard_path = split_shard_dir / f"{split_name}.part{shard_index:05d}.h5"
                shard_paths.append(shard_path)
                jobs.append(
                    {
                        "split_name": split_name,
                        "shard_index": shard_index,
                        "output_path": str(shard_path),
                        "interval_records": records,
                        "source_paths": [str(path) for path in source_paths],
                        "track_labels": targets["label"].tolist(),
                        "channel_indices": targets["index"].tolist(),
                        "fasta_path": str(fasta_path),
                        "target_bin_size": target_bin_size,
                        "target_pooling": target_pooling,
                        "window_size": window_size,
                        "organism": organism,
                        "targets_csv": str(targets_csv),
                        "compression": compression,
                    }
                )
            split_to_shards[split_name] = shard_paths
            print(
                f"Planned {len(shard_records)} shard(s) for {split_name} "
                f"covering {len(interval_records)} sorted intervals",
                flush=True,
            )

        if not jobs:
            print("No intervals found for any split.")
            return

        max_workers = max(1, int(num_workers))
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_to_job = {
                executor.submit(_materialize_shard, job): job for job in jobs
            }
            for future in as_completed(future_to_job):
                result = future.result()
                print(
                    f"{result['split_name']}: finished shard {result['shard_index']} "
                    f"({result['num_samples']} samples)",
                    flush=True,
                )

        for split_name in ("train", "valid", "test"):
            shard_paths = split_to_shards.get(split_name, [])
            if not shard_paths:
                continue
            output_path = output_dir / f"{split_name}.h5"
            print(f"Merging {len(shard_paths)} shard(s) into {output_path}", flush=True)
            _merge_shard_files(
                output_path=output_path,
                split_name=split_name,
                shard_paths=shard_paths,
                track_labels=targets["label"].tolist(),
                channel_indices=targets["index"].tolist(),
                source_paths=source_paths,
                fasta_path=fasta_path,
                target_bin_size=target_bin_size,
                target_pooling=target_pooling,
                window_size=window_size,
                organism=organism,
                targets_csv=targets_csv,
                compression=compression,
            )
    finally:
        if keep_shards:
            print(f"Kept shard files in {shard_root}")
        else:
            shutil.rmtree(shard_root, ignore_errors=True)

    print("Done.")


def main() -> None:
    args = _parse_args()
    write_preprocessed_splits(
        targets_csv=args.targets_csv,
        fasta_path=args.fasta_path,
        output_dir=args.output_dir,
        fold=args.fold,
        window_size=args.window_size,
        target_bin_size=args.target_bin_size,
        target_pooling=args.target_pooling,
        compression=args.compression,
        organism=args.organism,
        num_workers=args.num_workers,
        shard_size=args.shard_size,
        keep_shards=args.keep_shards,
    )


if __name__ == "__main__":
    main()
