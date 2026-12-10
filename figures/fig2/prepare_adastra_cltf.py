"""Prepare filtered, overlapping ADASTRA CLTF tables for HepG2 and K562.

Pure-Python replacement for the preparation cells of the legacy
``adastra_exp.ipynb`` notebook. Keeps TFs present in both AG-TF and base
AlphaGenome with at least 20 ASB sites and computes ``delta_es = es_mean_alt - es_mean_ref``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from alphagenome_tf.constants import DATA_PATH, TARGETS_PATH


def parse_args(cli_args: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--input-dir",
      type=Path,
      default=DATA_PATH / "benchmarking" / "ADASTRA" / "CLTF" / "data",
      help="Directory of raw ADASTRA CLTF TSV files.",
  )
  parser.add_argument(
      "--output-dir",
      type=Path,
      default=DATA_PATH / "benchmarking" / "ADASTRA" / "CLTF_updated",
  )
  parser.add_argument("--targets", type=Path, default=TARGETS_PATH)
  parser.add_argument(
      "--base-targets",
      type=Path,
      default=DATA_PATH / "base_alphagenome_targets.csv",
  )
  parser.add_argument("--min-variants", type=int, default=20)
  return parser.parse_args(cli_args)


def main(cli_args: list[str] | None = None) -> int:
  args = parse_args(cli_args)
  ft_targets = pd.read_csv(args.targets)
  ft_targets["cell_type"] = ft_targets["cell_type"].replace(
      {"hepg2": "HepG2", "k562": "K562"}
  )
  base_data = pd.read_csv(args.base_targets, index_col=0)
  overlap_pairs = set(
      zip(base_data["biosample_name"], base_data["transcription_factor"])
  )

  args.output_dir.mkdir(parents=True, exist_ok=True)
  written = 0
  for cell_type in ("HepG2", "K562"):
    eligible_tfs = set(
        ft_targets.loc[ft_targets["cell_type"] == cell_type, "TF"]
    )
    for path in sorted(args.input_dir.glob(f"*{cell_type}*.tsv")):
      tf_name = path.name.split("_")[0]
      if tf_name not in eligible_tfs or (cell_type, tf_name) not in overlap_pairs:
        continue
      frame = pd.read_csv(path, sep="\t")
      if len(frame) < args.min_variants:
        continue
      frame["delta_es"] = frame["es_mean_alt"] - frame["es_mean_ref"]
      out_path = args.output_dir / f"{tf_name}_{cell_type}.tsv"
      frame.to_csv(out_path, sep="\t", index=False)
      written += 1

  print(f"Wrote {written} filtered ADASTRA CLTF files to {args.output_dir}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
