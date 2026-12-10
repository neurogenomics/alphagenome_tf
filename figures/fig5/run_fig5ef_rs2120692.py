"""Run personal-background interpretation for rs2120692 (Fig. 5E–F).

Wraps ``alphagenome_tf.scripts.interpret_variant_background`` for
``chr16:86607416:G:A`` (rs2120692) on hg38 vs. HG02465 haplotype 1
(NFE2 in K562).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from figures.common import DEFAULT_CHECKPOINT_DIR, DEFAULT_OUTPUT_DIR


RS2120692 = "chr16:86607416:G:A"


def parse_args(cli_args: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
  parser.add_argument("--base-checkpoint-path", default=None)
  parser.add_argument(
      "--personal-fasta",
      type=Path,
      required=True,
      help="Coordinate-aligned HG02465 haplotype-1 FASTA.",
  )
  parser.add_argument("--background-label", default="HG02465")
  parser.add_argument("--variant", default=RS2120692)
  parser.add_argument("--tf", default="NFE2")
  parser.add_argument("--cell-type", default="K562")
  parser.add_argument("--skip-ism", action="store_true")
  parser.add_argument("--fig-width", type=float, default=8.0)
  parser.add_argument(
      "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "fig5" / "rs2120692"
  )
  parser.add_argument("--force", action="store_true")
  return parser.parse_args(cli_args)


def main(cli_args: list[str] | None = None) -> int:
  args = parse_args(cli_args)
  cmd = [
      sys.executable,
      "-m",
      "alphagenome_tf.scripts.interpret_variant_background",
      "--checkpoint_dir",
      str(args.checkpoint_dir),
      "--variant",
      args.variant,
      "--personal_fasta",
      str(args.personal_fasta),
      "--background_label",
      args.background_label,
      "--tf",
      args.tf,
      "--cell_type",
      args.cell_type,
      "--fig_width",
      str(args.fig_width),
      "--output_dir",
      str(args.output_dir),
  ]
  if args.base_checkpoint_path is not None:
    cmd.extend(["--base_checkpoint_path", str(args.base_checkpoint_path)])
  if args.skip_ism:
    cmd.append("--skip_ism")
  if args.force:
    cmd.append("--force")
  print("Running:", " ".join(cmd), flush=True)
  subprocess.run(cmd, check=True)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
