"""Generate Figure 2 (B, C, D, E, F, G) and Supplementary Figure S4 on CPU."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from alphagenome_tf.visualisation.adapters import centred_interval, snapped_width
from alphagenome_tf.visualisation.interpretation import (
    apply_figure2_style,
    plot_ism_logo,
    plot_motif_logo,
    read_meme_matrix,
)
from alphagenome_tf.visualisation.plotting import (
    COLOR_ALT,
    COLOR_REF,
    load_variant_tracks,
    plot_variant_tracks,
)
from alphagenome_tf.visualisation.style import (
    CELL_TYPE_COLOURS,
    apply_plot_style,
    palette,
)
from figures.common import (
    DEFAULT_FIGURE_DATA_DIR,
    DEFAULT_OUTPUT_DIR,
    read_csv_table,
)


ALL_PANELS = ("2b", "2cd", "2e", "2f", "2g", "s4")


@dataclass(frozen=True)
class VariantSpec:
  variant: str
  stem: str
  output_name: str
  jaspar_motif_id: str
  jaspar_motif_name: str
  jaspar_reverse_complement: bool


FOXA2_VARIANTS = (
    VariantSpec(
        variant="chr2:193792041:A:C",
        stem="chr2_193792041_A_C",
        output_name="G_positive_variant.png",
        jaspar_motif_id="MA0846.2",
        jaspar_motif_name="FOXC2",
        jaspar_reverse_complement=False,
    ),
    VariantSpec(
        variant="chr2:179333145:T:C",
        stem="chr2_179333145_T_C",
        output_name="G_negative_variant.png",
        jaspar_motif_id="MA0032.2",
        jaspar_motif_name="FOXC1",
        jaspar_reverse_complement=True,
    ),
)


@plt.style.context("default")
def plot_2b(data_dir: Path, output_dir: Path, dpi: int) -> Path:
  data = read_csv_table(data_dir, "adastra_cltf_per_tf.csv")
  fig, ax = plt.subplots(figsize=(4, 4))
  sns.scatterplot(
      data=data,
      x="pearson_base",
      y="pearson_ft",
      hue="Cell Type",
      palette=CELL_TYPE_COLOURS,
      hue_order=["HepG2", "K562"],
      alpha=0.7,
      ax=ax,
  )
  lims = [
      min(ax.get_xlim()[0], ax.get_ylim()[0]),
      max(ax.get_xlim()[1], ax.get_ylim()[1]),
  ]
  ax.text(
      0.05,
      0.95,
      f"Mean Pearson $r = ${data['pearson_ft'].mean():.3f}\n(AlphaGenome-TF)",
      transform=ax.transAxes,
      verticalalignment="top",
  )
  ax.text(
      0.45,
      0.12,
      f"(Base AlphaGenome)\nMean Pearson $r = ${data['pearson_base'].mean():.3f}",
      transform=ax.transAxes,
      verticalalignment="top",
  )
  ax.legend(
      title=None, loc="upper left", bbox_to_anchor=(1.02, 0.6), frameon=False
  )
  highlight = data[data["TF"] == "FOXA2"]
  ax.scatter(
      highlight["pearson_base"],
      highlight["pearson_ft"],
      s=60,
      facecolors="none",
      edgecolors="black",
      linewidths=1.5,
      zorder=5,
  )
  for row in highlight.itertuples(index=False):
    ax.annotate(
        "FOXA2",
        xy=(row.pearson_base + 0.005, row.pearson_ft + 0.005),
        xytext=(20, -20),
        textcoords="offset points",
        fontsize=9,
        arrowprops={"arrowstyle": "-", "linewidth": 0.8, "color": "black"},
    )
  ax.plot(lims, lims, "--", color="black", alpha=0.7)
  ax.set_title("ADASTRA ASB TF-specific")
  ax.set_xlim(lims)
  ax.set_ylim(lims)
  ax.set_xlabel("Base AlphaGenome")
  ax.set_ylabel("AlphaGenome-TF")
  out = output_dir / "adastra_cltf.png"
  fig.savefig(out, dpi=dpi, bbox_inches="tight")
  plt.close(fig)
  return out


def plot_2cd(data_dir: Path, output_dir: Path, dpi: int) -> list[Path]:
  benchmarks = {
      "adastra": ("ADASTRA ASB", "coverage_matched"),
      "raqtl": ("SuRE raQTL", "source"),
      "encode_mpra": ("Siraj et al. emVars", "active_only"),
  }
  cell_order = ["HepG2", "K562"]
  model_order = ["AlphaGenome-TF", "AlphaGenome"]
  model_palette = {
      "AlphaGenome-TF": palette["bluish_green"],
      "AlphaGenome": palette["orange"],
  }
  frames = []
  for model, filename in (
      ("AlphaGenome", "base_metrics.csv"),
      ("AlphaGenome-TF", "agtf_metrics.csv"),
  ):
    df = read_csv_table(data_dir, filename)
    expected_neg = df["benchmark"].map(
        {name: cfg[1] for name, cfg in benchmarks.items()}
    )
    df = df[
        df["benchmark"].isin(benchmarks)
        & (df["metric"] == "auroc")
        & (df["subset"] == "all")
        & (df["negatives"] == expected_neg)
        & (df["score_cell"] == "overlap-" + df["label_cell"])
        & (df["summary"] == "max_abs_lfc_overlap_cell_" + df["label_cell"])
    ].copy()
    df["Model"] = model
    frames.append(df)
  auroc_results = pd.concat(frames, ignore_index=True)

  def _render(
      benchmark_names: list[str],
      figsize: tuple[float, float],
      output: Path,
      show_legend: bool = False,
  ) -> Path:
    fig, axes = plt.subplots(
        nrows=1,
        ncols=len(benchmark_names),
        figsize=figsize,
        sharey=True,
        squeeze=False,
    )
    axes_row = axes[0]
    x = np.arange(len(cell_order))
    bar_width = 0.34
    for ax, benchmark in zip(axes_row, benchmark_names):
      title = benchmarks[benchmark][0]
      panel = auroc_results[auroc_results["benchmark"] == benchmark]
      for model_idx, model in enumerate(model_order):
        model_data = (
            panel[panel["Model"] == model]
            .set_index("label_cell")
            .reindex(cell_order)
        )
        values = model_data["value"].to_numpy()
        ci_low = model_data["ci_lo"].to_numpy()
        ci_high = model_data["ci_hi"].to_numpy()
        positions = x + (model_idx - (len(model_order) - 1) / 2) * bar_width
        bars = ax.bar(
            positions,
            values,
            width=bar_width,
            color=model_palette[model],
            label=model,
            yerr=np.vstack([values - ci_low, ci_high - values]),
            capsize=4,
            error_kw={"color": "black", "linewidth": 1, "capthick": 1},
        )
        for bar, value, upper_ci in zip(bars, values, ci_high):
          ax.text(
              bar.get_x() + bar.get_width() / 2,
              upper_ci + 0.025,
              f"{value:.3f}",
              ha="center",
              va="bottom",
              rotation=90,
              fontsize=9,
          )
      ax.axhline(0.5, color="black", linestyle="--", linewidth=1, zorder=3)
      ax.set_xticks(x, cell_order)
      ax.set_xlabel("")
      ax.set_title(title, pad=12)

    axes_row[0].set_ylabel("AUROC")
    axes_row[0].set_ylim(0, 1)
    if show_legend:
      handles, labels = axes_row[0].get_legend_handles_labels()
      fig.legend(
          handles,
          labels,
          loc="center left",
          bbox_to_anchor=(0.82, 0.5),
          frameon=False,
      )
      fig.tight_layout(rect=(0, 0, 0.82, 1))
    else:
      fig.tight_layout()
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output

  return [
      _render(["adastra"], (3.4, 3.8), output_dir / "adastra_auroc.png"),
      _render(
          ["raqtl", "encode_mpra"],
          (7.2, 3.8),
          output_dir / "mpra_auroc.png",
          show_legend=True,
      ),
  ]


@plt.style.context("default")
def plot_2e(data_dir: Path, output_dir: Path, dpi: int) -> Path:
  data = read_csv_table(data_dir, "FOXA2_cltf.csv")
  r_val = data["delta_es"].corr(data["prediction_ft"])
  n_val = len(data)
  fig, ax = plt.subplots(figsize=(4, 4))
  sns.regplot(
      data=data,
      x="delta_es",
      y="prediction_ft",
      scatter_kws={"s": 2, "color": "black"},
      line_kws={"color": "black"},
      ci=False,
      ax=ax,
  )
  ax.text(0.05, 0.95, f"$r = ${r_val:.3f}", transform=ax.transAxes, va="top")
  ax.text(0.79, 0.07, f"$n = ${n_val}", transform=ax.transAxes, va="top")
  ax.set_xticks(np.arange(-8, 9, 4))
  ax.set_xlim(-8, 8)
  ax.set_title("FOXA2 HepG2 ASB")
  ax.set_xlabel("Observed effect size")
  ax.set_ylabel("Predicted effect size")
  out = output_dir / "FOXA2_cltf.png"
  fig.savefig(out, dpi=dpi, bbox_inches="tight")
  plt.close(fig)
  return out


def _figure_to_image(figure: plt.Figure, dpi: int) -> np.ndarray:
  stream = BytesIO()
  figure.savefig(
      stream, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.02
  )
  plt.close(figure)
  stream.seek(0)
  return mpimg.imread(stream, format="png")


def plot_2f(data_dir: Path, output_dir: Path, dpi: int) -> Path | None:
  npz_paths = [data_dir / f"{spec.stem}_vep.npz" for spec in FOXA2_VARIANTS]
  if not all(p.exists() for p in npz_paths):
    print(
        "Skipping Fig. 2F (cached variant profile NPZs not found; run "
        "run_fig2fg_examples.py to generate them)"
    )
    return None
  apply_figure2_style()
  images = []
  for index, (spec, npz_path) in enumerate(zip(FOXA2_VARIANTS, npz_paths)):
    tracks = load_variant_tracks(npz_path)
    display_width = snapped_width(
        tracks.plot_interval.width, tracks.ref.resolution
    )
    figure = plot_variant_tracks(tracks, fig_width=9)
    for ax in figure.axes:
      legend = ax.get_legend()
      if legend is not None:
        legend.remove()
    chrom, position, _, _ = spec.variant.split(":")
    interval = centred_interval(chrom, int(position), display_width)
    signal_ax = figure.axes[-1]
    signal_ax.set_xticks([])
    signal_ax.tick_params(axis="x", which="both", bottom=False)
    signal_ax.set_xlabel(
        f"{chrom}:{interval.start:,}-{interval.end:,} ({display_width:,} bp)"
    )
    signal_ax.set_ylabel("")
    if index == 0:
      handles = [
          Line2D([], [], color=COLOR_REF, linewidth=2, label="REF"),
          Line2D([], [], color=COLOR_ALT, linewidth=2, label="ALT"),
      ]
      signal_ax.legend(
          handles=handles,
          loc="upper right",
          ncol=1,
          frameon=False,
          borderaxespad=0.5,
      )
    images.append(_figure_to_image(figure, dpi))

  figure, axes = plt.subplots(2, 1, figsize=(8.2, 3.7))
  for ax, image in zip(axes, images, strict=True):
    ax.imshow(image)
    ax.axis("off")
  figure.supylabel("Fold change over control", x=0.015)
  figure.supxlabel("FOXA2 // HepG2", y=0.01)
  figure.subplots_adjust(
      left=0.04, right=0.995, top=0.98, bottom=0.07, hspace=0.015
  )
  out = output_dir / "F.png"
  figure.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="white")
  plt.close(figure)
  return out


def _load_ism_scores(path: Path, variant_pos: int) -> np.ndarray:
  with np.load(path, allow_pickle=False) as data:
    matches = np.flatnonzero(
        (data["tf"].astype(str) == "FOXA2")
        & (data["cell_type"].astype(str) == "hepg2")
    )
    if len(matches) != 1:
      raise ValueError(
          f"Expected one FOXA2/hepg2 track in {path}, found {len(matches)}"
      )
    keep = np.abs(data["positions"] - variant_pos) <= 10
    if np.count_nonzero(keep) != 21:
      raise ValueError(f"Expected a 21 bp central window in {path}")
    track = int(matches[0])
    return (data["contributions"][track] * data["one_hot"][track]).T[keep]


def plot_2g(data_dir: Path, output_dir: Path, dpi: int) -> list[Path]:
  apply_figure2_style()
  ism_dir = data_dir / "ism"
  meme_path = data_dir / "fox_motifs.meme"
  outputs = []
  for spec in FOXA2_VARIANTS:
    variant_pos = int(spec.variant.split(":")[1])
    ref_scores = _load_ism_scores(ism_dir / f"{spec.stem}.npz", variant_pos)
    alt_scores = _load_ism_scores(ism_dir / f"{spec.stem}_alt.npz", variant_pos)
    limit = max(
        float(np.max(np.abs(ref_scores))),
        float(np.max(np.abs(alt_scores))),
    )
    limit = max(limit * 1.1, 1e-6)
    pfm = read_meme_matrix(meme_path, spec.jaspar_motif_id)

    figure = plt.figure(figsize=(7.0, 2.6))
    grid = figure.add_gridspec(1, 2, width_ratios=(4.5, 2.0), wspace=0.18)
    ism_grid = grid[0, 0].subgridspec(2, 1, hspace=0.12)
    motif_grid = grid[0, 1].subgridspec(4, 1)
    ref_ax = figure.add_subplot(ism_grid[0])
    alt_ax = figure.add_subplot(ism_grid[1], sharex=ref_ax, sharey=ref_ax)
    jaspar_ax = figure.add_subplot(motif_grid[1:3])
    motif_position = jaspar_ax.get_position()
    panel_height = grid[0, 1].get_position(figure).height
    jaspar_ax.set_position((
        motif_position.x0 - 0.10 * motif_position.width,
        motif_position.y0 + 0.05 * panel_height,
        motif_position.width,
        motif_position.height,
    ))
    plot_ism_logo(ref_ax, ref_scores, allele="REF", limit=limit, focal_index=10)
    plot_ism_logo(alt_ax, alt_scores, allele="ALT", limit=limit, focal_index=10)
    plot_motif_logo(
        jaspar_ax,
        pfm,
        motif_name=spec.jaspar_motif_name,
        reverse_complement=spec.jaspar_reverse_complement,
    )
    out = output_dir / spec.output_name
    figure.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    outputs.append(out)
  return outputs


# Match the paper's typography so the AG1 annotation fits the square axes.
@plt.style.context("default")
def plot_s4(data_dir: Path, output_dir: Path, dpi: int) -> Path:
  plot_data = read_csv_table(data_dir, "adastra_cltf_ag2_vs_ag1.csv")
  fig, ax = plt.subplots(figsize=(4, 4))
  sns.scatterplot(
      data=plot_data,
      x="pearson_ag1",
      y="pearson_ag2",
      hue="cell_line",
      hue_order=["HepG2", "K562"],
      palette=CELL_TYPE_COLOURS,
      alpha=0.7,
      ax=ax,
  )
  lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
  hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
  ax.plot([lo, hi], [lo, hi], "--", color="black", alpha=0.7, zorder=0)
  ax.set(
      xlim=(lo, hi),
      ylim=(lo, hi),
      aspect="equal",
      xlabel="AG1",
      ylabel="AG2",
      title="ADASTRA ASB TF-specific",
  )
  ax.text(
      0.05,
      0.95,
      f"Mean Pearson $r = {plot_data['pearson_ag2'].mean():.3f}$\n(AG2)",
      transform=ax.transAxes,
      va="top",
  )
  ax.text(
      0.45,
      0.12,
      f"(AG1)\nMean Pearson $r = {plot_data['pearson_ag1'].mean():.3f}$",
      transform=ax.transAxes,
      va="top",
  )
  ax.legend(
      title=None, loc="upper left", bbox_to_anchor=(1.02, 0.6), frameon=False
  )
  highlight = plot_data.loc[
      plot_data["target_tf"].eq("FOXA2") & plot_data["cell_line"].eq("K562")
  ]
  for row in highlight.itertuples(index=False):
    xy = (row.pearson_ag1, row.pearson_ag2)
    ax.scatter(
        *xy,
        s=60,
        facecolors="none",
        edgecolors="black",
        linewidths=1.5,
        zorder=5,
    )
    ax.annotate(
        "FOXA2",
        xy,
        xytext=(20, -20),
        textcoords="offset points",
        fontsize=9,
        arrowprops={"arrowstyle": "-", "linewidth": 0.8},
    )
  out = output_dir / "S4_adastra_cltf_ag2_vs_ag1.png"
  fig.savefig(out, dpi=dpi, bbox_inches="tight")
  plt.close(fig)
  return out


def parse_args(cli_args: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--data-dir", type=Path, default=DEFAULT_FIGURE_DATA_DIR / "fig2"
  )
  parser.add_argument(
      "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "fig2"
  )
  parser.add_argument(
      "--panels", nargs="+", choices=ALL_PANELS, default=list(ALL_PANELS)
  )
  parser.add_argument("--dpi", type=int, default=300)
  return parser.parse_args(cli_args)


def main(cli_args: list[str] | None = None) -> int:
  args = parse_args(cli_args)
  args.output_dir.mkdir(parents=True, exist_ok=True)
  written: list[Path] = []
  apply_plot_style()
  if "2b" in args.panels:
    written.append(plot_2b(args.data_dir, args.output_dir, args.dpi))
  if "2cd" in args.panels:
    written.extend(plot_2cd(args.data_dir, args.output_dir, args.dpi))
  if "2e" in args.panels:
    written.append(plot_2e(args.data_dir, args.output_dir, args.dpi))
  if "s4" in args.panels:
    written.append(plot_s4(args.data_dir, args.output_dir, args.dpi))
  if "2f" in args.panels:
    out = plot_2f(args.data_dir, args.output_dir, args.dpi)
    if out is not None:
      written.append(out)
  if "2g" in args.panels:
    written.extend(plot_2g(args.data_dir, args.output_dir, args.dpi))
  for path in written:
    print(f"Wrote {path}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
