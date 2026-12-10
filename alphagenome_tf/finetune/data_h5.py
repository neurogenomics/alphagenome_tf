"""Preprocessed sample-H5 data module for AlphaGenome fine-tuning."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
import multiprocessing
from typing import Any, Iterator, Mapping, Sequence

import h5py
import numpy as np
from alphagenome.data import genome

from alphagenome_ft.finetune.config import HeadSpec


_ONE_HOT_LOOKUP = np.zeros((5, 4), dtype=np.float32)
_ONE_HOT_LOOKUP[0, 0] = 1.0
_ONE_HOT_LOOKUP[1, 1] = 1.0
_ONE_HOT_LOOKUP[2, 2] = 1.0
_ONE_HOT_LOOKUP[3, 3] = 1.0

_WORKER_HANDLES: dict[str, h5py.File] | None = None


def _ensure_array(
    dataset: h5py.Dataset,
    sorted_indices: np.ndarray,
    restore_order: np.ndarray,
    *,
    dtype: np.dtype[Any] | type[Any] | None = None,
) -> np.ndarray:
    values = np.asarray(dataset[sorted_indices])
    values = values[restore_order]
    if dtype is not None:
        values = values.astype(dtype, copy=False)
    return values


def _prepare_index_order(batch_indices: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    indices = np.asarray(batch_indices, dtype=np.int64)
    sorted_order = np.argsort(indices, kind="stable")
    sorted_indices = indices[sorted_order]
    restore_order = np.argsort(sorted_order, kind="stable")
    return sorted_indices, restore_order


def _assemble_batch(
    handle: h5py.File,
    batch_indices: Sequence[int],
    *,
    head_channel_indices: Mapping[str, np.ndarray],
    target_bin_size: int,
) -> dict[str, np.ndarray]:
    sorted_indices, restore_order = _prepare_index_order(batch_indices)
    sequences_idx = _ensure_array(
        handle["sequence"], sorted_indices, restore_order, dtype=np.int64
    )
    targets = _ensure_array(
        handle["targets"], sorted_indices, restore_order, dtype=np.float32
    )
    chroms = _ensure_array(handle["chrom"], sorted_indices, restore_order)
    starts = _ensure_array(
        handle["start"], sorted_indices, restore_order, dtype=np.int64
    )
    ends = _ensure_array(handle["end"], sorted_indices, restore_order, dtype=np.int64)

    sequences = _ONE_HOT_LOOKUP[np.clip(sequences_idx, 0, 4)].astype(
        np.float32, copy=False
    )
    decoded_chroms = [
        chrom.decode("utf-8") if isinstance(chrom, bytes) else str(chrom)
        for chrom in chroms
    ]

    batch = {
        "sequences": sequences,
        "negative_strand_mask": np.zeros((len(batch_indices),), dtype=bool),
        "interval_chrom": np.asarray(decoded_chroms, dtype=object),
        "interval_start": starts,
        "interval_end": ends,
        "target_bin_size": np.full(
            (len(batch_indices),), target_bin_size, dtype=np.int32
        ),
        "target_num_bins": np.full(
            (len(batch_indices),), targets.shape[1], dtype=np.int32
        ),
    }
    for head_name, channel_indices in head_channel_indices.items():
        batch[f"targets_{head_name}"] = targets[:, :, channel_indices]
    return batch


def _init_batch_worker() -> None:
    global _WORKER_HANDLES
    _WORKER_HANDLES = {}


def _load_batch_worker(
    path_str: str,
    batch_indices: tuple[int, ...],
    head_channel_indices: Mapping[str, np.ndarray],
    target_bin_size: int,
) -> dict[str, np.ndarray]:
    global _WORKER_HANDLES
    if _WORKER_HANDLES is None:
        _WORKER_HANDLES = {}
    handle = _WORKER_HANDLES.get(path_str)
    if handle is None:
        handle = h5py.File(path_str, "r")
        _WORKER_HANDLES[path_str] = handle
    return _assemble_batch(
        handle,
        batch_indices,
        head_channel_indices=head_channel_indices,
        target_bin_size=target_bin_size,
    )


class H5DataModule:
    """Creates JAX-ready batches from precomputed train/valid/test sample H5 files."""

    def __init__(
        self,
        *,
        head_specs: Sequence[HeadSpec],
        h5_path: Path,
        batch_size: int,
        shuffle: bool,
        drop_last: bool = False,
        target_bin_size: int = 128,
        target_pooling: str = "sum",
        num_workers: int = 0,
        required_splits: Sequence[str] = ("train",),
    ) -> None:
        data_path = Path(h5_path)
        self._data_dir = data_path.parent if data_path.is_file() else data_path
        if not data_path.exists():
            raise FileNotFoundError(
                f"Preprocessed H5 path not found: {data_path}"
            )

        self._head_specs = head_specs
        self._batch_size = int(batch_size)
        self._shuffle = bool(shuffle)
        self._drop_last = bool(drop_last)
        self._target_bin_size = int(target_bin_size)
        self._target_pooling = str(target_pooling)
        self._num_workers = int(num_workers)

        if self._batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if self._target_bin_size <= 0:
            raise ValueError("target_bin_size must be positive.")
        if self._num_workers < 0:
            raise ValueError("num_workers must be non-negative.")

        self._head_channel_indices = self._build_head_channel_indices(head_specs)
        self._head_names = [spec.head_id for spec in head_specs]
        self._split_paths = self._resolve_split_paths(data_path, required_splits)
        self._split_metadata = self._read_split_metadata(self._split_paths)
        self._validate_schema()
        self._intervals = self._build_interval_index(self._split_metadata)

    @staticmethod
    def _build_head_channel_indices(
        head_specs: Sequence[HeadSpec],
    ) -> dict[str, np.ndarray]:
        mapping: dict[str, np.ndarray] = {}
        offset = 0
        for spec in head_specs:
            n_tracks = len(spec.tracks)
            mapping[spec.head_id] = np.arange(offset, offset + n_tracks, dtype=np.int64)
            offset += n_tracks
        return mapping

    @staticmethod
    def _resolve_split_paths(
        data_path: Path, required_splits: Sequence[str]
    ) -> dict[str, Path]:
        known_splits = ("train", "valid", "test")
        required = tuple(str(split) for split in required_splits)
        unknown = sorted(set(required).difference(known_splits))
        if unknown:
            raise ValueError(f"Unknown required splits: {', '.join(unknown)}")

        if data_path.is_file():
            with h5py.File(data_path, "r") as handle:
                split = handle.attrs.get("split", data_path.stem)
            if isinstance(split, bytes):
                split = split.decode("utf-8")
            split = str(split)
            if split not in known_splits:
                raise ValueError(
                    f"H5 file {data_path} has unsupported split {split!r}."
                )
            split_paths = {split: data_path}
        else:
            split_paths = {}
            for split in known_splits:
                split_path = data_path / f"{split}.h5"
                if split_path.exists():
                    split_paths[split] = split_path

        missing = [split for split in required if split not in split_paths]
        if missing:
            raise FileNotFoundError(
                "Missing required split file(s): "
                + ", ".join(f"{split}.h5" for split in missing)
            )
        if not split_paths:
            raise FileNotFoundError(f"No split H5 files found at: {data_path}")
        return split_paths

    @staticmethod
    def _read_split_metadata(
        split_paths: Mapping[str, Path],
    ) -> dict[str, dict[str, object]]:
        metadata: dict[str, dict[str, object]] = {}
        for split, path in split_paths.items():
            with h5py.File(path, "r") as handle:
                metadata[split] = {
                    "path": path,
                    "num_seqs": int(handle.attrs["num_seqs"]),
                    "seq_len": int(handle.attrs["seq_len"]),
                    "target_len": int(handle.attrs["target_len"]),
                    "target_bin_size": int(handle.attrs["target_bin_size"]),
                    "target_pooling": str(handle.attrs["target_pooling"]),
                    "num_targets": int(handle.attrs["num_targets"]),
                }
        return metadata

    def _validate_schema(self) -> None:
        reference_split = next(iter(self._split_metadata))
        reference = self._split_metadata[reference_split]
        required_channels = 0
        for indices in self._head_channel_indices.values():
            if len(indices) > 0:
                required_channels = max(required_channels, int(indices.max()) + 1)

        for split, meta in self._split_metadata.items():
            if int(meta["num_targets"]) < required_channels:
                raise ValueError(
                    f"Split {split!r} has only {meta['num_targets']} target channels, "
                    f"but head specs require {required_channels}."
                )
            if int(meta["seq_len"]) != int(reference["seq_len"]):
                raise ValueError(f"Split {split!r} seq_len does not match train split.")
            if int(meta["target_len"]) != int(reference["target_len"]):
                raise ValueError(
                    f"Split {split!r} target_len does not match train split."
                )
            if int(meta["target_bin_size"]) != self._target_bin_size:
                raise ValueError(
                    f"Split {split!r} target_bin_size={meta['target_bin_size']} does not "
                    f"match requested {self._target_bin_size}."
                )
            if str(meta["target_pooling"]) != self._target_pooling:
                raise ValueError(
                    f"Split {split!r} target_pooling={meta['target_pooling']!r} does not "
                    f"match requested {self._target_pooling!r}."
                )

    @staticmethod
    def _build_interval_index(
        split_metadata: Mapping[str, Mapping[str, object]],
    ) -> dict[str, list[genome.Interval]]:
        intervals: dict[str, list[genome.Interval]] = defaultdict(list)
        for split, meta in split_metadata.items():
            with h5py.File(meta["path"], "r") as handle:
                chroms = handle["chrom"][:]
                starts = handle["start"][:]
                ends = handle["end"][:]
            split_intervals: list[genome.Interval] = []
            for chrom, start, end in zip(chroms, starts, ends, strict=True):
                if isinstance(chrom, bytes):
                    chrom = chrom.decode("utf-8")
                split_intervals.append(
                    genome.Interval(
                        chromosome=str(chrom), start=int(start), end=int(end)
                    )
                )
            intervals[split] = split_intervals
        return intervals

    def iter_batches(
        self,
        split: str,
        *,
        seed: int | None = None,
    ) -> Iterator[dict[str, np.ndarray]]:
        path = self._split_paths.get(split)
        if path is None:
            return

        num_samples = int(self._split_metadata[split]["num_seqs"])
        if num_samples == 0:
            return

        order = np.arange(num_samples)
        if self._shuffle:
            rng = np.random.default_rng(seed)
            rng.shuffle(order)

        if self._num_workers > 0:
            yield from self._iter_batches_parallel(path, order)
            return
        yield from self._iter_batches_serial(path, order)

    def _iter_batch_index_lists(self, order: np.ndarray) -> Iterator[list[int]]:
        batch_indices: list[int] = []
        for idx in order:
            batch_indices.append(int(idx))
            if len(batch_indices) == self._batch_size:
                yield batch_indices
                batch_indices = []
        if batch_indices and not self._drop_last:
            yield batch_indices

    def _iter_batches_serial(
        self,
        path: Path,
        order: np.ndarray,
    ) -> Iterator[dict[str, np.ndarray]]:
        with h5py.File(path, "r") as handle:
            for batch_indices in self._iter_batch_index_lists(order):
                yield _assemble_batch(
                    handle,
                    batch_indices,
                    head_channel_indices=self._head_channel_indices,
                    target_bin_size=self._target_bin_size,
                )

    def _iter_batches_parallel(
        self,
        path: Path,
        order: np.ndarray,
    ) -> Iterator[dict[str, np.ndarray]]:
        batch_lists = [tuple(batch) for batch in self._iter_batch_index_lists(order)]
        if not batch_lists:
            return

        max_pending = max(1, self._num_workers * 2)
        next_submit = 0
        next_yield = 0
        pending: dict[Any, int] = {}
        completed: dict[int, dict[str, np.ndarray]] = {}
        mp_context = multiprocessing.get_context("spawn")

        with ProcessPoolExecutor(
            max_workers=self._num_workers,
            mp_context=mp_context,
            initializer=_init_batch_worker,
        ) as executor:
            while next_submit < len(batch_lists) and len(pending) < max_pending:
                future = executor.submit(
                    _load_batch_worker,
                    str(path),
                    batch_lists[next_submit],
                    self._head_channel_indices,
                    self._target_bin_size,
                )
                pending[future] = next_submit
                next_submit += 1

            while pending:
                done, _ = wait(tuple(pending), return_when=FIRST_COMPLETED)
                for future in done:
                    batch_idx = pending.pop(future)
                    completed[batch_idx] = future.result()

                while next_yield in completed:
                    yield completed.pop(next_yield)
                    next_yield += 1
                    while next_submit < len(batch_lists) and len(pending) < max_pending:
                        future = executor.submit(
                            _load_batch_worker,
                            str(path),
                            batch_lists[next_submit],
                            self._head_channel_indices,
                            self._target_bin_size,
                        )
                        pending[future] = next_submit
                        next_submit += 1


__all__ = ["H5DataModule"]
