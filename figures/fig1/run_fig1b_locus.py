"""Run AG-TF locus inference for Figure 1B (APOC3/APOA1 in HepG2).

Saves a compact NPZ containing the predicted and measured tracks over
``chr11:116810000-116849936`` so ``plot_fig1_panels.py`` can render Panel B
without a GPU or raw signal HDF5 files.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pysam

from alphagenome_tf.constants import DATA_PATH, HG38_PATH, TARGETS_PATH
from alphagenome_tf.vep import (
    DEFAULT_RESOLUTION,
    DEFAULT_SEQ_LENGTH,
    load_predictor_from_checkpoint,
)
from alphagenome_tf.visualisation import (
    parse_interval,
    predict_locus_tracks,
    save_locus_tracks,
)
from figures.common import DEFAULT_CHECKPOINT_DIR, DEFAULT_FIGURE_DATA_DIR


DEFAULT_LOCUS = "chr11:116810000-116850000"
DEFAULT_TFS = ("CEBPA", "CEBPB", "FOXA2", "HNF4A")
DEFAULT_CELL_TYPES = ("hepg2",)
DEFAULT_OUTPUT = DEFAULT_FIGURE_DATA_DIR / "fig1" / "apoc3_apoa1_profiles.npz"


def parse_args(cli_args: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
  parser.add_argument("--base-checkpoint-path", default=None)
  parser.add_argument("--base-model-version", default="all_folds")
  parser.add_argument("--head-name", default=None)
  parser.add_argument("--genome", type=Path, default=HG38_PATH)
  parser.add_argument("--targets", type=Path, default=TARGETS_PATH)
  parser.add_argument("--data-root", type=Path, default=DATA_PATH)
  parser.add_argument("--locus", default=DEFAULT_LOCUS)
  parser.add_argument("--tf", nargs="+", default=list(DEFAULT_TFS))
  parser.add_argument("--cell-type", nargs="+", default=list(DEFAULT_CELL_TYPES))
  parser.add_argument("--seq-length", type=int, default=DEFAULT_SEQ_LENGTH)
  parser.add_argument("--target-bin-size", type=int, default=DEFAULT_RESOLUTION)
  parser.add_argument("--no-rc", action="store_true")
  parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
  return parser.parse_args(cli_args)


def main(cli_args: list[str] | None = None) -> int:
  args = parse_args(cli_args)
  locus = parse_interval(args.locus)
  snapped_len = locus.width - (locus.width % args.target_bin_size)
  snapped_locus = f"{locus.chromosome}:{locus.start}-{locus.start + snapped_len}"

  predictor = load_predictor_from_checkpoint(
      args.checkpoint_dir,
      targets_csv=args.targets,
      head_name=args.head_name,
      seq_length=args.seq_length,
      base_model_version=args.base_model_version,
      base_checkpoint_path=args.base_checkpoint_path,
  )
  with pysam.FastaFile(str(args.genome)) as genome:
    tracks = predict_locus_tracks(
        predictor,
        genome,
        snapped_locus,
        tf=args.tf,
        cell_type=args.cell_type,
        targets=args.targets,
        data_root=args.data_root,
        use_rc=not args.no_rc,
        resolution=args.target_bin_size,
    )
  save_locus_tracks(tracks, args.output)
  print(f"Wrote locus tracks to {args.output}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
