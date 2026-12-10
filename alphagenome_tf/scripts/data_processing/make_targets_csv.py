"""Generate a targets.csv file for use with build_training_splits.py.

The output schema is:
``index,cell_type,TF,file_path``.

Usage for datasets laid out as data/{cell_type}/{TF}/merged.h5:
    python -m alphagenome_tf.scripts.data_processing.make_targets_csv discover \\
        --data-dir data \\
        --out-file data/targets.csv \\
        --cell-types hepg2 k562
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import pandas as pd

from alphagenome_tf.constants import DATA_PATH, TARGETS_PATH


_DEFAULT_CELL_TYPES = ("hepg2", "k562")


def _write_targets_csv(rows: Iterable[dict[str, str]], output: str | Path) -> pd.DataFrame:
    """Write target rows with deterministic column order and zero-based indices."""
    df = pd.DataFrame(list(rows), columns=["cell_type", "TF", "file_path"])
    if df.empty:
        raise ValueError("No target HDF5 files found.")

    df.insert(0, "index", range(len(df)))
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def discover_targets_csv(
    *,
    data_dir: str | Path,
    output: str | Path,
    cell_types: Iterable[str] = _DEFAULT_CELL_TYPES,
    merged_name: str = "merged.h5",
) -> pd.DataFrame:
    """Discover data/{cell_type}/{TF}/merged.h5 files and write targets.csv."""
    base_dir = Path(data_dir).expanduser()
    rows: list[dict[str, str]] = []

    for cell_type in cell_types:
        cell_dir = base_dir / cell_type
        if not cell_dir.exists():
            print(f"Warning: {cell_dir} does not exist, skipping")
            continue

        for tf_dir in sorted(cell_dir.iterdir(), key=lambda path: path.name):
            if not tf_dir.is_dir():
                continue
            merged_file = tf_dir / merged_name
            if merged_file.exists():
                rows.append(
                    {
                        "cell_type": cell_type,
                        "TF": tf_dir.name,
                        "file_path": str(merged_file.resolve()),
                    }
                )
            else:
                print(f"Warning: No {merged_name} found in {tf_dir}")

    return _write_targets_csv(rows, output)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate targets.csv for build_training_splits.py."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    discover = subparsers.add_parser(
        "discover",
        help="Discover data/{cell_type}/{TF}/merged.h5 files.",
    )
    discover.add_argument(
        "--data-dir",
        default=str(DATA_PATH),
        help="Base data directory containing cell-type folders.",
    )
    discover.add_argument(
        "--out-file",
        "--output",
        dest="output",
        default=str(TARGETS_PATH),
        help="Output CSV path.",
    )
    discover.add_argument(
        "--cell-types",
        nargs="+",
        default=list(_DEFAULT_CELL_TYPES),
        help="Cell-type folders to include, in output order.",
    )
    discover.add_argument(
        "--merged-name",
        default="merged.h5",
        help="Merged HDF5 filename expected in each TF directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    df = discover_targets_csv(
        data_dir=args.data_dir,
        output=args.output,
        cell_types=args.cell_types,
        merged_name=args.merged_name,
    )

    print(f"Wrote {len(df)} targets to {args.output}")
    for _, row in df.iterrows():
        print(f"  {row['index']}: {row['TF']}_{row['cell_type']} -> {row['file_path']}")


if __name__ == "__main__":
    main()
