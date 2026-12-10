"""Plot fine-tuned ChIP predictions against measured signal at one locus."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import pysam

from alphagenome_tf.constants import DATA_PATH, HG38_PATH, TARGETS_PATH
from alphagenome_tf.vep import (
    DEFAULT_RESOLUTION,
    DEFAULT_SEQ_LENGTH,
    load_predictor_from_checkpoint,
)
from alphagenome_tf.visualisation import parse_interval, plot_prediction_vs_actual


def _parse_args(cli_args: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--genome", type=Path, default=HG38_PATH)
  parser.add_argument("--targets", type=Path, default=TARGETS_PATH)
  parser.add_argument("--data_root", type=Path, default=DATA_PATH)
  parser.add_argument("--checkpoint_dir", type=Path, required=True)
  parser.add_argument("--head_name", default=None)
  parser.add_argument("--base_model_version", default="all_folds")
  parser.add_argument("--base_checkpoint_path", default=None)
  parser.add_argument("--seq_length", type=int, default=DEFAULT_SEQ_LENGTH)
  parser.add_argument("--target_bin_size", type=int, default=DEFAULT_RESOLUTION)
  parser.add_argument("--locus", required=True, help="chr:start-end")
  parser.add_argument("--tf", nargs="+", required=True)
  parser.add_argument("--cell_type", nargs="+", default=None)
  parser.add_argument("--no_rc", action="store_true")
  parser.add_argument(
      "--sharey",
      action="store_true",
      help="Use the same y-axis scale for all tracks.",
  )
  parser.add_argument("--fig_width", type=int, default=20)
  parser.add_argument("--title", default=None)
  parser.add_argument("--dpi", type=int, default=150)
  parser.add_argument("--output", type=Path, required=True)
  return parser.parse_args(cli_args)


def main(cli_args: list[str] | None = None) -> int:
  args = _parse_args(cli_args)
  if args.target_bin_size <= 0:
    raise ValueError("target_bin_size must be positive")
  locus = parse_interval(args.locus)
  locus_width = locus.width - locus.width % args.target_bin_size
  if locus_width == 0:
    raise ValueError("Locus must span at least one target bin")
  locus = f"{locus.chromosome}:{locus.start}-{locus.start + locus_width}"
  predictor = load_predictor_from_checkpoint(
      args.checkpoint_dir,
      targets_csv=args.targets,
      head_name=args.head_name,
      seq_length=args.seq_length,
      base_model_version=args.base_model_version,
      base_checkpoint_path=args.base_checkpoint_path,
  )
  with pysam.FastaFile(str(args.genome)) as genome:
    figure = plot_prediction_vs_actual(
        predictor,
        genome,
        locus,
        tf=args.tf,
        cell_type=args.cell_type,
        targets=args.targets,
        data_root=args.data_root,
        use_rc=not args.no_rc,
        resolution=args.target_bin_size,
        title=args.title,
        fig_width=args.fig_width,
        sharey=args.sharey,
    )
  chromosome_formatter = ScalarFormatter(useMathText=True, useOffset=False)
  chromosome_formatter.set_scientific(True)
  chromosome_formatter.set_powerlimits((0, 0))
  figure.axes[-1].xaxis.set_major_formatter(chromosome_formatter)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  figure.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
  plt.close(figure)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
