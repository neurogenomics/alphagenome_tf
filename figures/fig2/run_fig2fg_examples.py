"""Run AG-TF profile prediction and comparative ISM for Fig. 2F–G FOXA2 examples.

Writes compact REF/ALT variant profile NPZ files (for Panel F) and REF/ALT
first-order ISM NPZ files (for Panel G) so ``plot_fig2_panels.py`` can render
both panels on CPU without a checkpoint or hg38 FASTA.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import pysam

from alphagenome_tf.constants import HG38_PATH, TARGETS_PATH
from alphagenome_tf.vep import (
    DEFAULT_RESOLUTION,
    DEFAULT_SEQ_LENGTH,
    load_predictor_from_checkpoint,
)
from alphagenome_tf.visualisation import (
    predict_variant_tracks,
    save_variant_tracks,
)
from figures.common import DEFAULT_CHECKPOINT_DIR, DEFAULT_FIGURE_DATA_DIR


FOXA2_VARIANTS = (
    ("chr2:193792041:A:C", "chr2_193792041_A_C"),
    ("chr2:179333145:T:C", "chr2_179333145_T_C"),
)


def parse_args(cli_args: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
  parser.add_argument("--base-checkpoint-path", default=None)
  parser.add_argument("--base-model-version", default="all_folds")
  parser.add_argument("--head-name", default=None)
  parser.add_argument("--genome", type=Path, default=HG38_PATH)
  parser.add_argument("--targets", type=Path, default=TARGETS_PATH)
  parser.add_argument("--seq-length", type=int, default=DEFAULT_SEQ_LENGTH)
  parser.add_argument("--target-bin-size", type=int, default=DEFAULT_RESOLUTION)
  parser.add_argument("--plot-width", type=int, default=1_024)
  parser.add_argument("--no-rc", action="store_true")
  parser.add_argument("--skip-ism", action="store_true")
  parser.add_argument(
      "--output-dir", type=Path, default=DEFAULT_FIGURE_DATA_DIR / "fig2"
  )
  return parser.parse_args(cli_args)


def main(cli_args: list[str] | None = None) -> int:
  args = parse_args(cli_args)
  args.output_dir.mkdir(parents=True, exist_ok=True)

  predictor = load_predictor_from_checkpoint(
      args.checkpoint_dir,
      targets_csv=args.targets,
      head_name=args.head_name,
      seq_length=args.seq_length,
      base_model_version=args.base_model_version,
      base_checkpoint_path=args.base_checkpoint_path,
  )
  with pysam.FastaFile(str(args.genome)) as genome:
    for variant, stem in FOXA2_VARIANTS:
      tracks = predict_variant_tracks(
          predictor,
          genome,
          variant,
          tf=["FOXA2"],
          cell_type=["hepg2"],
          targets=args.targets,
          plot_width=args.plot_width,
          use_rc=not args.no_rc,
          resolution=args.target_bin_size,
      )
      out_npz = args.output_dir / f"{stem}_vep.npz"
      save_variant_tracks(tracks, out_npz)
      print(f"Wrote {out_npz}")

  if not args.skip_ism:
    ism_dir = args.output_dir / "ism"
    ism_dir.mkdir(parents=True, exist_ok=True)
    for variant, _ in FOXA2_VARIANTS:
      cmd = [
          sys.executable,
          "-m",
          "alphagenome_tf.scripts.first_order_ism",
          "--checkpoint_dir",
          str(args.checkpoint_dir),
          "--variant",
          variant,
          "--cell_type",
          "hepg2",
          "--tf",
          "FOXA2",
          "--allele",
          "both",
          "--output_dir",
          str(ism_dir),
          "--force",
      ]
      if args.base_checkpoint_path is not None:
        cmd.extend(["--base_checkpoint_path", str(args.base_checkpoint_path)])
      subprocess.run(cmd, check=True)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
