"""Generate Figure 4 (C–H) and Supplementary Figures S7, S8, S9 on CPU.

Pure-Python replacement for the Marimo notebook ``analysis/plot_fig4.py``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import seaborn as sns

from alphagenome_tf.visualisation.style import apply_plot_style, palette
from figures.common import (
    DEFAULT_FIGURE_DATA_DIR,
    DEFAULT_OUTPUT_DIR,
    read_csv_table,
)


ALL_PANELS = ("4c", "4d", "4e", "4f", "4g", "4h", "s7", "s8_s9")


def plot_4c(overlap: pd.DataFrame, output_dir: Path, dpi: int) -> tuple[Path, float]:
  fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharex=True, sharey=True)
  sns.scatterplot(
      data=overlap,
      x="beta",
      y="centre_signed_max",
      s=8,
      alpha=0.8,
      ax=axes[0],
  )
  local_tf_r, _ = pearsonr(overlap["beta"], overlap["centre_signed_max"])
  local_n = len(overlap)
  axes[0].text(
      0.05, 0.95, f"Pearson $r = ${local_tf_r:.2f}", transform=axes[0].transAxes, va="top"
  )
  axes[0].text(
      0.05, 0.90, f"$n = ${local_n}", transform=axes[0].transAxes, va="top"
  )
  axes[0].set_xlabel("caQTL effect size")
  axes[0].set_ylabel("Variant effect score")
  axes[0].set_title("Overlapping: TF-based")

  sns.scatterplot(
      data=overlap,
      x="beta",
      y="atac_raw",
      s=8,
      alpha=0.8,
      ax=axes[1],
      color=palette["blue"],
  )
  local_atac_r, _ = pearsonr(overlap["beta"], overlap["atac_raw"])
  axes[1].text(
      0.05, 0.95, f"Pearson $r = ${local_atac_r:.2f}", transform=axes[1].transAxes, va="top"
  )
  axes[1].text(
      0.05, 0.90, f"$n = ${local_n}", transform=axes[1].transAxes, va="top"
  )
  axes[1].set_xlabel("caQTL effect size")
  axes[1].set_title("Overlapping: ATAC-based")
  for ax in axes:
    ax.set_xlim(-2.5, 2.5)

  out = output_dir / "overlap_tf_vs_atac.png"
  fig.savefig(out, dpi=dpi, bbox_inches="tight")
  plt.close(fig)
  return out, float(local_atac_r)


def plot_4d(
    per_tf: pd.DataFrame, local_atac_r: float, output_dir: Path, dpi: int
) -> Path:
  fig, ax = plt.subplots(figsize=(4, 4))
  sns.histplot(
      data=per_tf.query('proximity_class == "local_overlap"'),
      x="signed_pearson",
      ax=ax,
  )
  ax.axvline(
      x=local_atac_r, color="red", linestyle="--", label="ATAC-seq Pearson"
  )
  ax.set_xlabel("Pearson correlation")
  ax.legend(frameon=False)
  ax.set_title("Variant-overlapping: Per-TF scores")
  out = output_dir / "overlapping_pearson_histogram.png"
  fig.savefig(out, dpi=dpi, bbox_inches="tight")
  plt.close(fig)
  return out


def plot_4e(
    nonlocal_thres: pd.DataFrame, output_dir: Path, dpi: int
) -> Path:
  pearsons = nonlocal_thres.loc[
      nonlocal_thres["requested_retained_fraction"].eq(1)
      & nonlocal_thres["selector"].eq(nonlocal_thres["predictor"])
      & nonlocal_thres["predictor"].isin(["target_signed_max", "target_atac"])
  ].copy()
  pearsons["method"] = pearsons["predictor"].map(
      {"target_signed_max": "TF", "target_atac": "ATAC"}
  )
  fig, ax = plt.subplots(figsize=(4, 4))
  classes = ["proximal", "distal"]
  x = np.arange(len(classes))
  width = 0.35
  for method, offset, color in [
      ("TF", -width / 2, palette["blue"]),
      ("ATAC", width / 2, palette["vermillion"]),
  ]:
    subset = (
        pearsons.loc[pearsons["method"].eq(method)]
        .set_index("proximity_class")
        .reindex(classes)
    )
    ax.bar(x + offset, subset["pearson"], width=width, color=color, label=method)
    ax.vlines(
        x + offset,
        subset["pearson_ci_low"],
        subset["pearson_ci_high"],
        color="black",
        linewidth=1,
    )
  ax.set_xticks(x, ["Proximal", "Distal"])
  ax.set_ylabel("Pearson R")
  ax.axhline(0, color="grey", linewidth=0.7)
  ax.legend(frameon=False)
  ax.spines[["top", "right"]].set_visible(False)
  ax.set_title("TF vs ATAC Proximal/Distal")
  fig.tight_layout()
  out = output_dir / "proximal_distal_pearson.png"
  fig.savefig(out, dpi=dpi, bbox_inches="tight")
  plt.close(fig)
  return out


def plot_4f(
    data_dir: Path, nonlocal_thres: pd.DataFrame, output_dir: Path, dpi: int
) -> Path:
  local_table = read_csv_table(data_dir, "signed_max_retained_fraction.csv")
  local_table = local_table.loc[
      local_table["proximity_class"].eq("local_overlap")
      & local_table["predictor"].isin(["centre_signed_max", "atac_raw"])
  ].copy()
  nonlocal_table = nonlocal_thres.loc[
      nonlocal_thres["selector"].eq(nonlocal_thres["predictor"])
      & nonlocal_thres["predictor"].isin(["target_signed_max", "target_atac"])
  ].copy()
  local_table["predictor"] = local_table["predictor"].replace(
      {"centre_signed_max": "tf", "atac_raw": "atac"}
  )
  nonlocal_table["predictor"] = nonlocal_table["predictor"].replace(
      {"target_signed_max": "tf", "target_atac": "atac"}
  )
  table = pd.concat([local_table, nonlocal_table], ignore_index=True)

  groups = ["local_overlap", "proximal", "distal"]
  group_labels = ["Overlapping", "Proximal", "Distal"]
  methods = {
      "tf": ("TF-based", palette["blue"], -0.13),
      "atac": ("ATAC-based", palette["vermillion"], 0.13),
  }
  fig, ax = plt.subplots(figsize=(4, 4), layout="constrained")
  for predictor, (_, color_group, offset_group) in methods.items():
    for i, proximity_class in enumerate(groups):
      filtered = table.loc[
          table["predictor"].eq(predictor)
          & table["proximity_class"].eq(proximity_class)
      ]
      points = []
      for fraction, filled in [(1.0, False), (0.1, True)]:
        row = filtered.loc[
            np.isclose(filtered["requested_retained_fraction"], fraction)
        ].squeeze()
        points.append((float(row["pearson"]), filled))
      x1 = i + offset_group
      ax.plot(
          [x1, x1],
          [points[0][0], points[1][0]],
          color=color_group,
          linewidth=3,
          zorder=2,
      )
      for y, filled in points:
        ax.plot(
            x1,
            y,
            marker="o",
            markersize=10,
            markerfacecolor=color_group if filled else "white",
            markeredgecolor=color_group,
            markeredgewidth=2,
            linestyle="none",
            zorder=3,
        )
        ax.hlines(
            y,
            x1 - 0.12,
            x1 + 0.12,
            color=color_group,
            linewidth=1.5,
            zorder=4,
        )
  ax.set(
      xticks=range(len(groups)),
      xticklabels=group_labels,
      ylabel=r"Pearson $R$",
      xlim=(-0.5, 2.5),
      ylim=(0, 1.0),
  )
  ax.spines[["top", "right"]].set_visible(False)

  handles = [
      Line2D([0], [0], color=color, linewidth=3)
      for _, color, _ in methods.values()
  ]
  labels = [label for label, _, _ in methods.values()]
  for filled, label in [(False, "All pairs"), (True, "Top 10%")]:
    dot = Line2D(
        [0],
        [0],
        marker="o",
        markersize=10,
        markeredgewidth=2,
        linestyle="none",
        markerfacecolor="0.25" if filled else "white",
        markeredgecolor="0.25",
    )
    tick = Line2D([0], [0], color="0.25", linewidth=1.5)
    handles.append((dot, tick))
    labels.append(label)
  ax.legend(
      handles=handles,
      labels=labels,
      handler_map={tuple: HandlerTuple(ndivide=1)},
      handlelength=2,
      frameon=False,
      fontsize=10,
      loc="upper right",
  )
  ax.set_title("Top 10% performance vs full set")
  out = output_dir / "concordance_top10.png"
  fig.savefig(out, dpi=dpi, bbox_inches="tight")
  plt.close(fig)
  return out


def plot_4g(data_dir: Path, output_dir: Path, dpi: int) -> Path:
  exceedance = read_csv_table(data_dir, "score_exceedance.csv")
  exceedance = exceedance.loc[
      exceedance["endpoint"].eq("target")
      & exceedance["composite"].eq("max_abs")
      & exceedance["threshold"].gt(0)
  ]
  fig, ax = plt.subplots(figsize=(5, 4))
  for group, label, colour in [
      ("local_overlap", "Overlapping", palette["bluish_green"]),
      ("proximal", "Proximal", palette["orange"]),
      ("distal", "Distal", palette["purple"]),
  ]:
    subset = exceedance.loc[exceedance["proximity_class"].eq(group)].sort_values(
        "threshold"
    )
    ax.plot(
        subset["threshold"],
        subset["fraction_above"],
        label=label,
        color=colour,
        linewidth=2,
    )
  sns.despine(ax=ax)
  ax.set_xscale("log")
  ax.set_xlabel("Predicted TF variant effect size")
  ax.set_ylabel("Fraction of pairs above threshold")
  ax.legend(frameon=False)
  ax.set_title("Predicted variant effect distributions")
  fig.tight_layout()
  out = output_dir / "target_effect_exceedance.png"
  fig.savefig(out, dpi=dpi, bbox_inches="tight")
  plt.close(fig)
  return out


def plot_4h(data_dir: Path, output_dir: Path, dpi: int) -> Path:
  thresholds = read_csv_table(data_dir, "centre_target_thresholds.csv")
  thresholds = thresholds.loc[
      thresholds["composite"].eq("max_abs")
      & np.isclose(thresholds["threshold"], 0.05)
  ]
  groups = ["local_overlap", "proximal", "distal"]
  fractions = thresholds.pivot(
      index="proximity_class", columns="category", values="fraction"
  ).reindex(groups)
  x = np.arange(3)
  width = 0.35
  fig, ax = plt.subplots(figsize=(5, 4))
  ax.bar(
      x - width / 2,
      100 * (fractions["both"] + fractions["centre_only"]),
      width=width,
      color=palette["orange"],
      label="Variant-centred",
  )
  ax.bar(
      x + width / 2,
      100 * (fractions["both"] + fractions["target_only"]),
      width=width,
      color=palette["purple"],
      label="Peak-centred",
  )
  sns.despine(ax=ax)
  ax.set_xticks(x, ["Overlapping", "Proximal", "Distal"])
  ax.set_ylabel("Pairs with predicted TF effect > 0.05 (%)")
  ax.set_ylim(0, 105)
  ax.legend(frameon=False)
  ax.set_title("Variant-centred vs peak-centred effects")
  fig.tight_layout()
  out = output_dir / "centre_target_exceedance.png"
  fig.savefig(out, dpi=dpi, bbox_inches="tight")
  plt.close(fig)
  return out


def plot_s7(data_dir: Path, output_dir: Path, dpi: int) -> Path:
  nfia = read_csv_table(data_dir, "nfia_overlap_scores.csv")
  pearson_r = nfia["beta"].corr(nfia["predicted_lfc"])
  spearman_rho = nfia["beta"].corr(nfia["predicted_lfc"], method="spearman")
  fig, ax = plt.subplots(figsize=(4, 4))
  sns.regplot(
      data=nfia,
      x="beta",
      y="predicted_lfc",
      scatter_kws={"s": 2, "color": "black"},
      line_kws={"color": "black"},
      ci=False,
      ax=ax,
  )
  ax.text(
      0.05, 0.95, f"Pearson $r = ${pearson_r:.3f}", transform=ax.transAxes, va="top"
  )
  ax.text(
      0.05,
      0.90,
      f"Spearman $\\rho = ${spearman_rho:.3f}",
      transform=ax.transAxes,
      va="top",
  )
  ax.set_xlabel("caQTL effect size")
  ax.set_ylabel("NFIA peak-interval predicted effect")
  out = output_dir / "S7_NFIA_tf_vs_caqtl.png"
  fig.savefig(out, dpi=dpi, bbox_inches="tight")
  plt.close(fig)
  return out


def plot_s8_s9(
    data_dir: Path, nonlocal_thres: pd.DataFrame, output_dir: Path, dpi: int
) -> list[Path]:
  centre_summary = read_csv_table(data_dir, "tf_atac_comparison.csv")
  centre_pearsons = centre_summary.loc[
      centre_summary["mode"].eq("signed")
      & centre_summary["proximity_class"].isin(["proximal", "distal"])
      & centre_summary["predictor"].isin(["centre_signed_max", "atac_raw"])
  ].copy()
  centre_pearsons["method"] = centre_pearsons["predictor"].map(
      {"centre_signed_max": "TF", "atac_raw": "ATAC"}
  )
  peak_pearsons = nonlocal_thres.loc[
      nonlocal_thres["requested_retained_fraction"].eq(1)
      & nonlocal_thres["selector"].eq(nonlocal_thres["predictor"])
      & nonlocal_thres["predictor"].isin(["target_signed_max", "target_atac"])
  ].copy()
  peak_pearsons["method"] = peak_pearsons["predictor"].map(
      {"target_signed_max": "TF", "target_atac": "ATAC"}
  )

  classes = ["proximal", "distal"]
  x = np.arange(len(classes))
  width = 0.35
  outputs: list[Path] = []
  for method, filename in [
      ("TF", "S8_proximal_distal_pearson_tf_centre_vs_peak.png"),
      ("ATAC", "S9_proximal_distal_pearson_atac_centre_vs_peak.png"),
  ]:
    fig, ax = plt.subplots(figsize=(4, 4))
    for pearsons, scorer, offset, color in [
        (centre_pearsons, "Centre-mask", -width / 2, palette["blue"]),
        (peak_pearsons, "Peak-centred", width / 2, palette["vermillion"]),
    ]:
      subset = (
          pearsons.loc[pearsons["method"].eq(method)]
          .set_index("proximity_class")
          .reindex(classes)
      )
      ax.bar(
          x + offset,
          subset["pearson"],
          width=width,
          color=color,
          label=scorer,
      )
    ax.set_xticks(x, ["Proximal", "Distal"])
    ax.set_ylabel("Pearson R")
    ax.axhline(0, color="grey", linewidth=0.7)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"{method}: Centre vs Peak Proximal/Distal")
    fig.tight_layout()
    out = output_dir / filename
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    outputs.append(out)
  return outputs


def parse_args(cli_args: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--data-dir", type=Path, default=DEFAULT_FIGURE_DATA_DIR / "fig4"
  )
  parser.add_argument(
      "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "fig4"
  )
  parser.add_argument(
      "--panels", nargs="+", choices=ALL_PANELS, default=list(ALL_PANELS)
  )
  parser.add_argument("--dpi", type=int, default=300)
  return parser.parse_args(cli_args)


def main(cli_args: list[str] | None = None) -> int:
  args = parse_args(cli_args)
  args.output_dir.mkdir(parents=True, exist_ok=True)
  apply_plot_style()

  pair_summary = read_csv_table(args.data_dir, "pair_summary.csv")
  overlap = pair_summary.loc[pair_summary["proximity_class"].eq("local_overlap")]
  per_tf = read_csv_table(args.data_dir, "per_tf_correlations.csv")
  nonlocal_thres = read_csv_table(args.data_dir, "nonlocal_atac_thresholds.csv")

  written: list[Path] = []
  local_atac_r = float(pearsonr(overlap["beta"], overlap["atac_raw"])[0])
  if "4c" in args.panels:
    out, local_atac_r = plot_4c(overlap, args.output_dir, args.dpi)
    written.append(out)
  if "4d" in args.panels:
    written.append(plot_4d(per_tf, local_atac_r, args.output_dir, args.dpi))
  if "4e" in args.panels:
    written.append(plot_4e(nonlocal_thres, args.output_dir, args.dpi))
  if "4f" in args.panels:
    written.append(plot_4f(args.data_dir, nonlocal_thres, args.output_dir, args.dpi))
  if "4g" in args.panels:
    written.append(plot_4g(args.data_dir, args.output_dir, max(args.dpi, 600)))
  if "4h" in args.panels:
    written.append(plot_4h(args.data_dir, args.output_dir, max(args.dpi, 600)))
  if "s7" in args.panels:
    written.append(plot_s7(args.data_dir, args.output_dir, args.dpi))
  if "s8_s9" in args.panels:
    written.extend(
        plot_s8_s9(args.data_dir, nonlocal_thres, args.output_dir, args.dpi)
    )

  for path in written:
    print(f"Wrote {path}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
