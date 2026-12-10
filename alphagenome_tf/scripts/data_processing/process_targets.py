"""Prepare and execute per-target BigWig conversion and merging tasks."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import sys

from alphagenome_tf.scripts.data_processing.bw_to_h5 import bw_to_h5


CELL_TYPES = ("hepg2", "k562")


def prepare_manifest(metadata_dir: Path, output: Path) -> int:
  """Write a sorted TSV containing one cell-type/target pair per row."""
  tasks: set[tuple[str, str]] = set()
  for cell_type in CELL_TYPES:
    urls_path = metadata_dir / f"encode_{cell_type}_urls.csv"
    with urls_path.open(newline="") as handle:
      reader = csv.DictReader(handle)
      if "target" not in (reader.fieldnames or ()):
        raise ValueError(f"{urls_path} is missing the target column")
      for row in reader:
        target = row["target"].strip()
        _validate_path_component(target, "target")
        tasks.add((cell_type, target))

  output.parent.mkdir(parents=True, exist_ok=True)
  with output.open("w", newline="") as handle:
    writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
    writer.writerows(sorted(tasks))

  print(f"Wrote {len(tasks)} target tasks to {output}")
  return len(tasks)


def _validate_path_component(value: str, label: str) -> None:
  if not value or value in {".", ".."} or Path(value).name != value:
    raise ValueError(f"Unsafe {label}: {value!r}")


def _read_task(task_manifest: Path, task_index: int) -> tuple[str, str]:
  if task_index < 1:
    raise ValueError("Task index must be at least 1")

  with task_manifest.open(newline="") as handle:
    rows = list(csv.reader(handle, delimiter="\t"))
  if task_index > len(rows):
    raise IndexError(
        f"Task index {task_index} is outside manifest range 1..{len(rows)}"
    )

  row = rows[task_index - 1]
  if len(row) != 2:
    raise ValueError(f"Invalid task manifest row {task_index}: {row}")
  cell_type, target = row
  _validate_path_component(cell_type, "cell type")
  _validate_path_component(target, "target")
  return cell_type, target


def _target_downloads(urls_path: Path, target: str) -> list[str]:
  with urls_path.open(newline="") as handle:
    reader = csv.DictReader(handle)
    required = {"target", "download_url"}
    missing = required - set(reader.fieldnames or ())
    if missing:
      raise ValueError(
          f"{urls_path} is missing columns: {', '.join(sorted(missing))}"
      )
    urls = [
        row["download_url"].strip()
        for row in reader
        if row["target"].strip() == target
    ]

  if not urls:
    raise ValueError(f"No BigWig rows found for target {target!r} in {urls_path}")
  return urls


def process_target(
    *,
    task_manifest: Path,
    task_index: int,
    workdir: Path,
    keep_bigwigs: bool = False,
) -> Path:
  """Convert and merge all BigWigs for one task-manifest target."""
  cell_type, target = _read_task(task_manifest, task_index)
  urls_path = workdir / "data" / "metadata" / f"encode_{cell_type}_urls.csv"
  target_dir = workdir / "data" / cell_type / target
  temp_dir = workdir / "converted_h5" / cell_type / target
  merged_path = target_dir / "merged.h5"
  partial_merged_path = target_dir / "merged.h5.partial"

  urls = _target_downloads(urls_path, target)
  target_dir.mkdir(parents=True, exist_ok=True)
  temp_dir.mkdir(parents=True, exist_ok=True)

  file_pairs: list[tuple[Path, Path]] = []
  for url in urls:
    basename = Path(url).name
    _validate_path_component(basename, "download filename")
    file_pairs.append(
        (target_dir / basename, temp_dir / f"{Path(basename).stem}.h5")
    )
  if len({h5_path for _, h5_path in file_pairs}) != len(file_pairs):
    raise ValueError(f"Duplicate downloaded filenames found for target {target!r}")

  if merged_path.is_file() and merged_path.stat().st_size > 0:
    print(f"Merged output already exists; skipping {cell_type}/{target}")
    _cleanup_inputs(file_pairs, temp_dir, keep_bigwigs)
    return merged_path

  print(f"Processing {cell_type}/{target}: {len(file_pairs)} BigWig file(s)")
  for bw_path, h5_path in file_pairs:
    if not bw_path.is_file():
      raise FileNotFoundError(f"Downloaded BigWig does not exist: {bw_path}")
    bw_to_h5(str(bw_path), str(h5_path), clip_zero=True)

  h5_paths = [h5_path for _, h5_path in file_pairs]
  partial_merged_path.unlink(missing_ok=True)
  if len(h5_paths) == 1:
    shutil.copyfile(h5_paths[0], partial_merged_path)
  else:
    subprocess.run(
        [
            sys.executable,
            "-u",
            "-m",
            "alphagenome_tf.scripts.data_processing.merge_h5",
            str(partial_merged_path),
            *(str(path) for path in h5_paths),
            "--gzip",
            "--overwrite",
        ],
        check=True,
    )

  if not partial_merged_path.is_file() or partial_merged_path.stat().st_size == 0:
    raise RuntimeError(f"Merged output is missing or empty: {partial_merged_path}")
  partial_merged_path.replace(merged_path)
  _cleanup_inputs(file_pairs, temp_dir, keep_bigwigs)
  print(f"Completed {cell_type}/{target}: {merged_path}")
  return merged_path


def _cleanup_inputs(
    file_pairs: list[tuple[Path, Path]],
    temp_dir: Path,
    keep_bigwigs: bool,
) -> None:
  if not keep_bigwigs:
    for bw_path, _ in file_pairs:
      bw_path.unlink(missing_ok=True)
  shutil.rmtree(temp_dir, ignore_errors=True)


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  subparsers = parser.add_subparsers(dest="command", required=True)

  prepare = subparsers.add_parser("prepare-manifest")
  prepare.add_argument("--metadata-dir", type=Path, required=True)
  prepare.add_argument("--output", type=Path, required=True)

  process = subparsers.add_parser("process-target")
  process.add_argument("--task-manifest", type=Path, required=True)
  process.add_argument("--task-index", type=int, required=True)
  process.add_argument("--workdir", type=Path, required=True)
  process.add_argument("--keep-bigwigs", action="store_true")
  return parser.parse_args()


def main() -> None:
  args = _parse_args()
  if args.command == "prepare-manifest":
    prepare_manifest(args.metadata_dir, args.output)
  else:
    process_target(
        task_manifest=args.task_manifest,
        task_index=args.task_index,
        workdir=args.workdir,
        keep_bigwigs=args.keep_bigwigs,
    )


if __name__ == "__main__":
  main()
