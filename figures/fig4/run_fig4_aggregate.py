"""Aggregate raw liver caQTL TF/ATAC scores into compact Figure 4 tables.

Runs ``plot_benchmark`` (which also triggers ``retained_fraction`` and
``nonlocal_atac``) and exports a compact ``nfia_overlap_scores.csv.gz`` table
for Supplementary Figure S7 so plotting never needs the full 237 MB
``0_end_target_peak_lfc.csv`` matrix.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import pandas as pd


def export_nfia_overlap_scores(
    scores_dir: Path,
    pair_summary_path: Path,
    output_path: Path,
    *,
    score_prefix: str = "0_end",
) -> Path:
  """Extract only the HepG2 NFIA target-peak scores for overlapping pairs."""
  metadata = pd.read_csv(scores_dir / "track_metadata.csv")
  track = metadata.loc[
      metadata["cell_type"].eq("hepg2") & metadata["TF"].eq("NFIA"),
      "track_column",
  ].item()
  pairs = pd.read_csv(pair_summary_path)
  pairs = pairs.loc[
      pairs["proximity_class"].eq("local_overlap"),
      ["variant_id", "peak_id", "beta"],
  ]
  scores = pd.read_csv(
      scores_dir / f"{score_prefix}_target_peak_lfc.csv",
      usecols=["variant_id", "peak_id", track],
  ).rename(columns={track: "predicted_lfc"})
  nfia = pairs.merge(
      scores, on=["variant_id", "peak_id"], how="left", validate="one_to_one"
  ).dropna(subset=["beta", "predicted_lfc"])
  output_path.parent.mkdir(parents=True, exist_ok=True)
  nfia.to_csv(output_path, index=False)
  print(f"Wrote {len(nfia):,} HepG2 NFIA overlapping pairs to {output_path}")
  return output_path


def parse_args(cli_args: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--scores-dir", type=Path, default=Path("results/distal_caqtl_benchmark")
  )
  parser.add_argument(
      "--benchmark-dir",
      type=Path,
      default=Path("data/currin_caqtl/benchmark_full"),
  )
  parser.add_argument(
      "--output-dir",
      type=Path,
      default=Path("results/distal_caqtl_benchmark/plotting"),
  )
  parser.add_argument("--score-prefix", default="0_end")
  parser.add_argument("--skip-benchmark-summary", action="store_true")
  return parser.parse_args(cli_args)


def main(cli_args: list[str] | None = None) -> int:
  args = parse_args(cli_args)
  if not args.skip_benchmark_summary:
    cmd = [
        sys.executable,
        "-m",
        "figures.fig4.analysis_lib.plot_benchmark",
        "--benchmark-dir",
        str(args.benchmark_dir),
        "--scores-dir",
        str(args.scores_dir),
        "--score-prefix",
        args.score_prefix,
        "--output-dir",
        str(args.output_dir),
    ]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

  export_nfia_overlap_scores(
      args.scores_dir,
      args.output_dir / "pair_summary.csv",
      args.output_dir / "nfia_overlap_scores.csv.gz",
      score_prefix=args.score_prefix,
  )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
