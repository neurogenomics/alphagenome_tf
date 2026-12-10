"""Plot distributions of background SNP counts in model input windows."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from alphagenome_tf.visualisation.style import apply_plot_style, palette

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "results" / "fig5" / "modifier_snp_count_histogram.csv"
DEFAULT_OUTPUT = ROOT / "analysis" / "fig5" / "modifier_snp_count_histogram"

POPULATION_COLORS = {
    "AFR": palette["orange"],
    "AMR": palette["bluish_green"],
    "EAS": palette["blue"],
    "EUR": palette["vermillion"],
    "SAS": palette["purple"],
}


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
  parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
  parser.add_argument(
      "--bin-width",
      type=int,
      default=25,
      help="Number of exact SNP counts combined into each plotted bin.",
  )
  return parser.parse_args()


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
  """Calculate the weighted median."""
  order = np.argsort(values)
  values = values[order]
  weights = weights[order]

  cumulative_weight = np.cumsum(weights)
  cutoff = weights.sum() / 2

  return float(values[np.searchsorted(cumulative_weight, cutoff)])


def binned_histogram(data: pd.DataFrame, bin_width: int) -> pd.DataFrame:
  """Aggregate exact count frequencies into fixed-width plotting bins."""
  if bin_width <= 0:
    raise ValueError("bin width must be positive")

  required = {
      "superpopulation",
      "modifier_snp_count",
      "n_variant_haplotypes",
  }

  missing = required - set(data.columns)
  if missing:
    raise ValueError(
        "Summary is missing columns: " + ", ".join(sorted(missing))
    )

  binned = data.loc[:, list(required)].copy()

  binned["bin_start"] = (
      binned["modifier_snp_count"] // bin_width * bin_width
  )

  binned = (
      binned.groupby(
          ["superpopulation", "bin_start"],
          as_index=False,
      )["n_variant_haplotypes"]
      .sum()
      .sort_values(["superpopulation", "bin_start"])
  )

  totals = binned.groupby(
      "superpopulation"
  )["n_variant_haplotypes"].transform("sum")

  binned["percentage"] = (
      100 * binned["n_variant_haplotypes"] / totals
  )

  binned["bin_midpoint"] = (
      binned["bin_start"] + bin_width / 2
  )

  return binned


def plot_histograms(
    data: pd.DataFrame,
    output: Path,
    bin_width: int,
) -> None:
  """Plot ancestry-stratified distributions of background SNP counts."""

  binned = binned_histogram(data, bin_width)

  # Exclude the pre-computed ALL rows from summary statistics
  # so that haplotypes are not counted twice.
  summary_data = data[
      data["superpopulation"] != "ALL"
  ].copy()

  # Overall median
  overall_median = weighted_median(
      summary_data["modifier_snp_count"].to_numpy(),
      summary_data["n_variant_haplotypes"].to_numpy(),
  )

  # African median
  afr_data = summary_data[
      summary_data["superpopulation"] == "AFR"
  ]

  afr_median = weighted_median(
      afr_data["modifier_snp_count"].to_numpy(),
      afr_data["n_variant_haplotypes"].to_numpy(),
  )

  # Non-African median
  non_afr_data = summary_data[
      summary_data["superpopulation"] != "AFR"
  ]

  non_afr_median = weighted_median(
      non_afr_data["modifier_snp_count"].to_numpy(),
      non_afr_data["n_variant_haplotypes"].to_numpy(),
  )

  print(f"Overall median: {overall_median:.0f}")
  print(f"AFR median: {afr_median:.0f}")
  print(f"Non-AFR median: {non_afr_median:.0f}")

  fig, ax = plt.subplots(figsize=(4.5, 3.2))

  groups = [
      group
      for group in POPULATION_COLORS
      if group in set(binned["superpopulation"])
  ]

  # Ancestry-specific distributions
  for group in groups:
    group_data = (
        binned[
            binned["superpopulation"] == group
        ]
        .sort_values("bin_midpoint")
    )

    ax.plot(
        group_data["bin_midpoint"],
        group_data["percentage"],
        label=group,
        color=POPULATION_COLORS[group],
        linewidth=1,
        alpha=0.85,
    )

  # Overall distribution, plotted last so it remains visible
  overall = (
      binned[
          binned["superpopulation"] == "ALL"
      ]
      .sort_values("bin_midpoint")
  )

  if not overall.empty:
    ax.plot(
        overall["bin_midpoint"],
        overall["percentage"],
        label="All",
        color=palette["black"],
        linewidth=1.2,
        zorder=10,
    )

  # Median across all populations

  median_line = ax.axvline(
    overall_median,
    color=palette["black"],
    linestyle="--",
    linewidth=1,
    alpha=0.8,
    zorder=9,
    )

  # Population legend
  population_legend = ax.legend(
    frameon=False,
    fontsize=9,
    ncol=2,
    loc="center right",
    bbox_to_anchor=(1.0, 0.77),
    handlelength=1.8,
    columnspacing=1.0,
    handletextpad=0.5,
  )

  ax.add_artist(population_legend)

  # Median legend
  ax.legend(
    handles=[median_line],
    labels=[f"Global median = {overall_median:.0f}"],
    frameon=False,
    fontsize=9,
    loc="upper right",
    handlelength=1.8,
    handletextpad=0.5,
  )
  
  # Axis labels
  ax.set_xlabel("Background SNPs (1Mb window)")
  ax.set_ylabel("Haplotypes (%)")

  # Start y-axis at zero
  ax.set_ylim(bottom=0)

  # Clean manuscript styling
  ax.spines["top"].set_visible(False)
  ax.spines["right"].set_visible(False)

  ax.tick_params(
      axis="both",
      direction="out",
      length=3,
      width=0.8,
  )

  # No grid
  ax.grid(False)

  fig.tight_layout()

  output.parent.mkdir(
      parents=True,
      exist_ok=True,
  )

  for extension in ("pdf", "png"):
    fig.savefig(
        output.with_suffix(f".{extension}"),
        dpi=300,
        bbox_inches="tight",
    )

  plt.close(fig)


def main() -> None:
  args = parse_args()

  apply_plot_style()

  data = pd.read_csv(args.input)

  plot_histograms(
      data,
      args.output,
      args.bin_width,
  )

  print(
      f"Wrote {args.output.with_suffix('.pdf')} and .png"
  )


if __name__ == "__main__":
  main()