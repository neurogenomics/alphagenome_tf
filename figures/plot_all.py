"""Regenerate all quantitative manuscript & supplementary figure panels on CPU.

Reads the compact gzipped source tables in ``figure_data/`` and writes rendered
panels into ``outputs/figures/fig1`` through ``outputs/figures/fig5`` without
requiring a GPU, checkpoints, or API keys.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from figures.common import DEFAULT_FIGURE_DATA_DIR, DEFAULT_OUTPUT_DIR
from figures.fig1 import plot_fig1_panels
from figures.fig2 import plot_fig2_panels
from figures.fig3 import plot_fig3_panels
from figures.fig4 import plot_fig4_panels
from figures.fig5 import plot_fig5_panels


ALL_FIGURES = ("fig1", "fig2", "fig3", "fig4", "fig5")


def parse_args(cli_args: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--data-dir", type=Path, default=DEFAULT_FIGURE_DATA_DIR
  )
  parser.add_argument(
      "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR
  )
  parser.add_argument(
      "--figures",
      nargs="+",
      choices=ALL_FIGURES,
      default=list(ALL_FIGURES),
      help="Subset of figure groups to render.",
  )
  parser.add_argument("--dpi", type=int, default=300)
  return parser.parse_args(cli_args)


def main(cli_args: list[str] | None = None) -> int:
  args = parse_args(cli_args)
  runners = {
      "fig1": lambda: plot_fig1_panels.main([
          "--data-dir",
          str(args.data_dir / "fig1"),
          "--output-dir",
          str(args.output_dir / "fig1"),
          "--dpi",
          str(args.dpi),
      ]),
      "fig2": lambda: plot_fig2_panels.main([
          "--data-dir",
          str(args.data_dir / "fig2"),
          "--output-dir",
          str(args.output_dir / "fig2"),
          "--dpi",
          str(args.dpi),
      ]),
      "fig3": lambda: plot_fig3_panels.main([
          "--data-dir",
          str(args.data_dir / "fig3"),
          "--output-dir",
          str(args.output_dir / "fig3"),
          "--dpi",
          str(args.dpi),
      ]),
      "fig4": lambda: plot_fig4_panels.main([
          "--data-dir",
          str(args.data_dir / "fig4"),
          "--output-dir",
          str(args.output_dir / "fig4"),
          "--dpi",
          str(args.dpi),
      ]),
      "fig5": lambda: plot_fig5_panels.main([
          "--data-dir",
          str(args.data_dir / "fig5"),
          "--output-dir",
          str(args.output_dir / "fig5"),
          "--dpi",
          str(args.dpi),
      ]),
  }
  for name in args.figures:
    print(f"=== Rendering {name} ===", flush=True)
    runners[name]()
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
