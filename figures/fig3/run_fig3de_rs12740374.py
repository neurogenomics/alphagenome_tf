"""Run variant interpretation for rs12740374 in HepG2 (Fig. 3D–E and Fig. S6).

Wraps ``alphagenome_tf.scripts.interpret_variant`` for ``chr1:109274968:G:T``
in HepG2, producing VEP and comparative ISM + motif outputs for CEBPB
(Fig. 3D–E) and CEBPA, CEBPG, CEBPD (Fig. S6).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from figures.common import DEFAULT_CHECKPOINT_DIR, DEFAULT_OUTPUT_DIR


RS12740374 = "chr1:109274968:G:T"


def parse_args(cli_args: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
  parser.add_argument("--base-checkpoint-path", default=None)
  parser.add_argument("--variant", default=RS12740374)
  parser.add_argument("--cell-type", default="hepg2")
  parser.add_argument("--top-n", type=int, default=5)
  parser.add_argument(
      "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "fig3" / "rs12740374"
  )
  parser.add_argument("--force", action="store_true")
  return parser.parse_args(cli_args)


def main(cli_args: list[str] | None = None) -> int:
  args = parse_args(cli_args)
  cmd = [
      sys.executable,
      "-m",
      "alphagenome_tf.scripts.interpret_variant",
      "--checkpoint_dir",
      str(args.checkpoint_dir),
      "--variant",
      args.variant,
      "--cell_type",
      args.cell_type,
      "--top_n",
      str(args.top_n),
      "--output_dir",
      str(args.output_dir),
  ]
  if args.base_checkpoint_path is not None:
    cmd.extend(["--base_checkpoint_path", str(args.base_checkpoint_path)])
  if args.force:
    cmd.append("--force")
  print("Running:", " ".join(cmd), flush=True)
  subprocess.run(cmd, check=True)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
