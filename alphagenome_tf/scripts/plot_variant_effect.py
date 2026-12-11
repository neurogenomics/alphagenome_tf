"""Plot reference and alternate ChIP-seq predictions around a variant."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pysam

from alphagenome_tf.constants import HG38_PATH, TARGETS_PATH
from alphagenome_tf.vep import (
    DEFAULT_RESOLUTION,
    DEFAULT_SEQ_LENGTH,
    load_predictor_from_checkpoint,
)
from alphagenome_tf.visualisation import plot_variant
from alphagenome_tf.visualisation.adapters import (
    centred_interval,
    parse_variant,
    snapped_width,
)
from alphagenome_tf.visualisation.plotting import (
    COLOR_ALT,
    COLOR_REF,
    DEFAULT_PLOT_WIDTH,
)


def _parse_args(cli_args: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--variant", required=True, help="chr:pos:ref:alt")
  parser.add_argument("--tf", nargs="+", required=True)
  parser.add_argument("--cell_type", nargs="+", default=None)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--genome", type=Path, default=HG38_PATH)
  parser.add_argument("--targets", type=Path, default=TARGETS_PATH)
  parser.add_argument("--checkpoint_dir", type=Path, required=True)
  parser.add_argument("--head_name", default=None)
  parser.add_argument("--base_model_version", default="all_folds")
  parser.add_argument("--base_checkpoint_path", default=None)
  parser.add_argument("--seq_length", type=int, default=DEFAULT_SEQ_LENGTH)
  parser.add_argument("--target_bin_size", type=int, default=DEFAULT_RESOLUTION)
  parser.add_argument("--plot_width", type=int, default=DEFAULT_PLOT_WIDTH)
  parser.add_argument("--no_rc", action="store_true")
  parser.add_argument("--fig_width", type=int, default=20)
  parser.add_argument("--title", default=None)
  parser.add_argument("--dpi", type=int, default=300)
  return parser.parse_args(cli_args)


def _format_locus_figure(
    figure: plt.Figure,
    variant: str,
    *,
    plot_width: int,
    resolution: int,
) -> None:
  for ax in figure.axes:
    legend = ax.get_legend()
    if legend is not None:
      legend.remove()

  snp = parse_variant(variant)
  display_width = snapped_width(plot_width, resolution)
  interval = centred_interval(snp.chrom, snp.pos - 1, display_width)
  signal_ax = figure.axes[-1]
  signal_ax.set_xticks([])
  signal_ax.tick_params(axis="x", which="both", bottom=False)
  signal_ax.set_xlabel(
      f"{snp.chrom}:{interval.start:,}-{interval.end:,} "
      f"({display_width:,} bp)"
  )
  signal_ax.legend(
      handles=[
          Line2D([], [], color=COLOR_REF, linewidth=2, label="REF"),
          Line2D([], [], color=COLOR_ALT, linewidth=2, label="ALT"),
      ],
      loc="upper right",
      frameon=False,
      borderaxespad=0.5,
  )


def main(cli_args: list[str] | None = None) -> int:
  args = _parse_args(cli_args)
  predictor = load_predictor_from_checkpoint(
      args.checkpoint_dir,
      targets_csv=args.targets,
      head_name=args.head_name,
      seq_length=args.seq_length,
      base_model_version=args.base_model_version,
      base_checkpoint_path=args.base_checkpoint_path,
  )
  with pysam.FastaFile(str(args.genome)) as genome:
    figure = plot_variant(
        predictor,
        genome,
        args.variant,
        tf=args.tf,
        cell_type=args.cell_type,
        targets=args.targets,
        plot_width=args.plot_width,
        use_rc=not args.no_rc,
        resolution=args.target_bin_size,
        title=args.title,
        fig_width=args.fig_width,
    )
  _format_locus_figure(
      figure,
      args.variant,
      plot_width=args.plot_width,
      resolution=args.target_bin_size,
  )
  args.output.parent.mkdir(parents=True, exist_ok=True)
  figure.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
  plt.close(figure)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
