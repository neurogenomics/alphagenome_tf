"""Plot strong background-effect percentages by nearest-SNP distance."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from alphagenome_tf.visualisation.style import apply_plot_style, palette


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    ROOT / "results" / "fig5" / "background_effect_by_distance.h5"
)
DEFAULT_CONFIDENCE_INPUT = (
    ROOT / "results" / "fig5" / "background_effect_by_distance_confidence.h5"
)
DEFAULT_OUTPUT = ROOT / "analysis" / "fig5" / "background_effect_by_distance"
PRIMARY_TAIL_FRACTION = 0.01


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
  parser.add_argument(
      "--confidence-input", type=Path, default=DEFAULT_CONFIDENCE_INPUT
  )
  parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
  return parser.parse_args()


def load_histograms(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
  """Load and validate distance-stratified effect-size histograms."""
  with h5py.File(path, "r") as handle:
    if not bool(handle.attrs.get("complete", False)):
      raise ValueError(f"Calculation output is incomplete: {path}")
    required = {"difference_edges", "distance_labels", "histogram_counts"}
    missing = required - set(handle.keys())
    if missing:
      raise ValueError("Histogram file is missing: " + ", ".join(sorted(missing)))
    edges = handle["difference_edges"][:]
    histograms = handle["histogram_counts"][:]
    labels = handle["distance_labels"][:].astype(str).tolist()

  if edges.ndim != 1 or len(edges) < 2 or not np.all(np.diff(edges) > 0):
    raise ValueError("Difference edges must be a strictly increasing vector")
  if histograms.ndim != 2 or histograms.shape[1] != len(edges) - 1:
    raise ValueError("Histogram counts do not align with difference edges")
  if histograms.shape[0] != len(labels):
    raise ValueError("Distance labels do not align with histogram rows")
  if np.any(histograms < 0) or np.any(histograms.sum(axis=1) == 0):
    raise ValueError("Each distance bin must contain non-negative observations")
  return edges, histograms, labels


def load_confidence_summary(
    path: Path,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[str],
]:
  """Load percentage estimates and cluster-bootstrap confidence intervals."""
  if path.name.endswith(".csv") or path.name.endswith(".csv.gz"):
    df = pd.read_csv(path)
    required_cols = {
        "requested_top_fraction",
        "observed_global_percentage",
        "distance_bin",
        "distance_label",
        "percent_strongest_effects",
        "confidence_low",
        "confidence_high",
    }
    missing = required_cols - set(df.columns)
    if missing:
      raise ValueError(
          "Confidence CSV is missing: " + ", ".join(sorted(missing))
      )
    fractions = np.array(
        sorted(df["requested_top_fraction"].unique(), reverse=True),
        dtype=np.float64,
    )
    bin_table = (
        df[["distance_bin", "distance_label"]]
        .drop_duplicates()
        .sort_values("distance_bin")
    )
    bins = bin_table["distance_bin"].to_list()
    labels = bin_table["distance_label"].astype(str).to_list()
    percentages = (
        df.pivot(
            index="requested_top_fraction",
            columns="distance_bin",
            values="percent_strongest_effects",
        )
        .loc[fractions, bins]
        .to_numpy(dtype=np.float64)
    )
    confidence_low = (
        df.pivot(
            index="requested_top_fraction",
            columns="distance_bin",
            values="confidence_low",
        )
        .loc[fractions, bins]
        .to_numpy(dtype=np.float64)
    )
    confidence_high = (
        df.pivot(
            index="requested_top_fraction",
            columns="distance_bin",
            values="confidence_high",
        )
        .loc[fractions, bins]
        .to_numpy(dtype=np.float64)
    )
    global_percentages = (
        df.groupby("requested_top_fraction")["observed_global_percentage"]
        .first()
        .loc[fractions]
        .to_numpy(dtype=np.float64)
    )
    return (
        fractions,
        percentages,
        confidence_low,
        confidence_high,
        global_percentages,
        labels,
    )

  with h5py.File(path, "r") as handle:
    if not bool(handle.attrs.get("complete", False)):
      raise ValueError(f"Confidence output is incomplete: {path}")
    required = {
        "tail_fractions",
        "distance_labels",
        "percentages",
        "confidence_low",
        "confidence_high",
        "grouped_totals",
    }
    missing = required - set(handle.keys())
    if missing:
      raise ValueError("Confidence file is missing: " + ", ".join(sorted(missing)))
    fractions = handle["tail_fractions"][:]
    percentages = handle["percentages"][:]
    confidence_low = handle["confidence_low"][:]
    confidence_high = handle["confidence_high"][:]
    pooled_totals = handle["grouped_totals"][:].sum(axis=(0, 1))
    labels = handle["distance_labels"][:].astype(str).tolist()

  expected_shape = (len(fractions), len(labels))
  for name, values in (
      ("percentages", percentages),
      ("confidence_low", confidence_low),
      ("confidence_high", confidence_high),
  ):
    if values.shape != expected_shape:
      raise ValueError(f"{name} does not align with tails and distance bins")
  if pooled_totals.shape != (len(labels),) or np.any(pooled_totals <= 0):
    raise ValueError("Grouped totals do not align with non-empty distance bins")
  for name, values in (
      ("percentages", percentages),
      ("confidence_low", confidence_low),
      ("confidence_high", confidence_high),
  ):
    if not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 100)):
      raise ValueError(f"{name} must contain finite percentages from 0 to 100")
  if np.any(confidence_low > confidence_high):
    raise ValueError("Confidence interval lower bounds exceed upper bounds")
  global_percentages = np.average(
      percentages, axis=1, weights=pooled_totals
  )
  return (
      fractions,
      percentages,
      confidence_low,
      confidence_high,
      global_percentages,
      labels,
  )


def summarize_tail(
    histograms: np.ndarray,
    edges: np.ndarray,
    tail_fraction: float,
) -> dict[str, np.ndarray | float | int]:
  """Summarize one pooled upper tail within every distance bin."""
  if not 0 < tail_fraction < 1:
    raise ValueError("Tail fraction must be between zero and one")
  if histograms.ndim != 2 or histograms.shape[1] != len(edges) - 1:
    raise ValueError("Histogram counts do not align with difference edges")

  pooled = histograms.sum(axis=0)
  total = int(pooled.sum())
  if total == 0:
    raise ValueError("Histograms contain no observations")
  target = int(np.ceil(total * tail_fraction))
  pooled_tail_counts = np.cumsum(pooled[::-1], dtype=np.int64)[::-1]
  eligible = np.flatnonzero(pooled_tail_counts >= target)
  if not len(eligible):
    raise ValueError("Could not identify the requested histogram tail")
  tail_index = int(eligible[-1])

  totals = histograms.sum(axis=1)
  tail_counts = histograms[:, tail_index:].sum(axis=1)
  global_rate = pooled_tail_counts[tail_index] / total
  bin_rates = np.divide(
      tail_counts,
      totals,
      out=np.zeros(len(totals), dtype=float),
      where=totals > 0,
  )
  return {
      "requested_fraction": tail_fraction,
      "observed_fraction": float(global_rate),
      "threshold": float(edges[tail_index]),
      "tail_index": tail_index,
      "totals": totals,
      "tail_counts": tail_counts,
      "percentages": 100 * bin_rates,
      "fold_enrichment": bin_rates / global_rate,
  }


def compact_distance_label(label: str) -> str:
  """Split distance and unit over two lines for compact horizontal ticks."""
  distance, unit = label.rsplit(" ", maxsplit=1)
  return f"{distance.replace('-', '–')}\n{unit}"


def format_percentage(value: float) -> str:
  """Format heatmap percentages without hiding rare non-zero events."""
  if value == 0:
    return "0"
  if value >= 10:
    return f"{value:.1f}"
  if value >= 1:
    return f"{value:.2f}"
  if value >= 0.01:
    return f"{value:.3f}"
  return f"{value:.4f}"


def plot_figure(
    tail_fractions: np.ndarray,
    percentages: np.ndarray,
    confidence_low: np.ndarray,
    confidence_high: np.ndarray,
    global_percentages: np.ndarray,
    distance_labels: list[str],
    output: Path,
) -> None:
  """Plot the primary top-1% result and percentage-based sensitivity."""
  primary_matches = np.flatnonzero(
      np.isclose(tail_fractions, PRIMARY_TAIL_FRACTION)
  )
  if len(primary_matches) != 1:
    raise ValueError("Confidence summary must contain one top-1% tail")
  primary_index = int(primary_matches[0])
  primary_percentages = percentages[primary_index]
  primary_low = confidence_low[primary_index]
  primary_high = confidence_high[primary_index]
  primary_global_percentage = global_percentages[primary_index]
  x = np.arange(len(distance_labels))
  tick_labels = [label.replace("-", "–") for label in distance_labels]

  fig, ax = plt.subplots(figsize=(6.0, 4.0))
  ax.axhline(
      primary_global_percentage,
      color=palette["black"],
      linewidth=1,
      linestyle="--",
      zorder=1,
  )
  ax.vlines(
      x,
      primary_low,
      primary_high,
      linewidth=1,
      color=palette["black"],
      zorder=2,
  )
  ax.plot(
      x,
      primary_percentages,
      marker="o",
      markersize=6,
      linewidth=1.5,
      color=palette["black"],
      zorder=3,
  )
  ax.set_ylabel("Variants in global top 1% (%)")
  ax.set_xlabel("Distance to nearest background SNP")
  ax.set_xticks(x)
  ax.set_xticklabels(
      tick_labels,
      rotation=45,
      ha="right",
      rotation_mode="anchor",
  )
  ax.text(
      len(x) - 0.5,
      primary_global_percentage * 1.06,
      "Global expectation (1%)",
      ha="right",
      va="bottom",
      fontsize=9,
  )
  ax.spines["top"].set_visible(False)
  ax.spines["right"].set_visible(False)
  fig.tight_layout()

  output.parent.mkdir(parents=True, exist_ok=True)
  for extension in ("pdf", "png"):
    fig.savefig(
        output.with_suffix(f".{extension}"),
        dpi=300,
        bbox_inches="tight",
    )
  plt.close(fig)

  positive = percentages[percentages > 0]
  if not len(positive):
    raise ValueError("Sensitivity heatmap contains no positive percentages")
  masked_percentages = np.ma.masked_less_equal(percentages, 0)
  colour_map = plt.get_cmap("Blues").copy()
  colour_map.set_bad("white")
  norm = LogNorm(vmin=float(positive.min()), vmax=float(positive.max()))

  sensitivity_fig, heat_ax = plt.subplots(figsize=(7.4, 2.9))
  image = heat_ax.imshow(
      masked_percentages,
      aspect="auto",
      interpolation="nearest",
      cmap=colour_map,
      norm=norm,
  )
  heat_ax.add_patch(
      Rectangle(
          (-0.5, primary_index - 0.5),
          len(x),
          1,
          fill=False,
          edgecolor=palette["black"],
          linewidth=1,
      )
  )
  for row, column in np.ndindex(percentages.shape):
    value = percentages[row, column]
    text_colour = "white" if value > np.sqrt(norm.vmin * norm.vmax) else "black"
    heat_ax.text(
        column,
        row,
        format_percentage(float(value)),
        ha="center",
        va="center",
        fontsize=6.2,
        color=text_colour,
    )
  heat_ax.set_yticks(
      np.arange(len(tail_fractions)),
      [f"Global top {100 * fraction:g}%" for fraction in tail_fractions],
  )
  heat_ax.set_xticks(x, [compact_distance_label(label) for label in distance_labels])
  heat_ax.set_xlabel("Distance to nearest background SNP", fontsize=10)
  heat_ax.set_ylabel("Effect threshold", fontsize=9)
  heat_ax.tick_params(axis="x", labelsize=7.5, length=0)
  heat_ax.tick_params(axis="y", labelsize=7.5, length=0)
  heat_ax.spines[:].set_visible(False)

  colorbar = sensitivity_fig.colorbar(
      image,
      ax=heat_ax,
      location="right",
      fraction=0.025,
      pad=0.018,
  )
  colorbar.ax.tick_params(labelsize=7, length=2)
  colorbar.set_label("Variant–haplotype pairs in global tail (%)", fontsize=8)
  sensitivity_fig.subplots_adjust(
      left=0.13, right=0.89, top=0.94, bottom=0.29
  )

  sensitivity_output = output.with_name(output.name + "_sensitivity")
  for extension in ("pdf", "png"):
    sensitivity_fig.savefig(
        sensitivity_output.with_suffix(f".{extension}"), dpi=300
    )
  plt.close(sensitivity_fig)


def main() -> None:
  args = parse_args()
  apply_plot_style()
  _, _, histogram_labels = load_histograms(args.input)
  (
      fractions,
      percentages,
      confidence_low,
      confidence_high,
      global_percentages,
      labels,
  ) = load_confidence_summary(args.confidence_input)
  if labels != histogram_labels:
    raise ValueError("Histogram and confidence distance labels do not match")
  plot_figure(
      fractions,
      percentages,
      confidence_low,
      confidence_high,
      global_percentages,
      labels,
      args.output,
  )
  print(f"Wrote {args.output}.*")
  print(f"Wrote {args.output.with_name(args.output.name + '_sensitivity')}.*")


if __name__ == "__main__":
  main()
