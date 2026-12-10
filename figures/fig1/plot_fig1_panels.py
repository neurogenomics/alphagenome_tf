"""Generate Figure 1 (B, C, D, E) and Supplementary Figures S1, S2, S3 on CPU."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import pandas as pd
import seaborn as sns

from alphagenome_tf.constants import DATA_PATH
from alphagenome_tf.visualisation.plotting import (
    load_locus_tracks,
    plot_locus_tracks,
)
from alphagenome_tf.visualisation.style import (
    CELL_TYPE_COLOURS,
    DEFAULT_PALETTE,
    apply_plot_style,
    palette,
)
from figures.common import (
    DEFAULT_FIGURE_DATA_DIR,
    DEFAULT_OUTPUT_DIR,
    read_csv_table,
)
from figures.fig1.boris_vs_ctcf import evaluate as boris_evaluate


ALL_PANELS = ("1b", "1c", "1d", "1e_s3", "s1", "s2")


def _load_agtf_eval(data_dir: Path) -> pd.DataFrame:
  df = read_csv_table(data_dir, "shuffled_per_track_eval_test.csv")
  if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])
  df["cell_type"] = (
      df["track_name"]
      .str.split("/")
      .str[0]
      .replace({"hepg2": "HepG2", "k562": "K562"})
  )
  df["TF"] = df["track_name"].str.split("/").str[1]
  return df


def plot_1b(data_dir: Path, output_dir: Path, dpi: int) -> Path | None:
  npz_path = data_dir / "apoc3_apoa1_profiles.npz"
  if not npz_path.exists():
    print(f"Skipping Fig. 1B (cached locus NPZ not found at {npz_path})")
    return None
  tracks = load_locus_tracks(npz_path)
  fig = plot_locus_tracks(tracks, fig_width=10, sharey=False)
  formatter = ScalarFormatter(useMathText=True, useOffset=False)
  formatter.set_scientific(True)
  formatter.set_powerlimits((0, 0))
  fig.axes[-1].xaxis.set_major_formatter(formatter)
  out = output_dir / "locus_browser_apoc3_apoa1.png"
  fig.savefig(out, dpi=dpi, bbox_inches="tight")
  plt.close(fig)
  return out


def _plot_pearson_histogram(
    data: pd.DataFrame,
    *,
    group: str,
    legend_title: str,
    legend_order: tuple[str, str],
    mean_order: tuple[str, str],
    colours: dict[str, str],
    out: Path,
    dpi: int,
) -> Path:
  means = data.groupby(group)["test_pearson"].mean()
  annotation = ["Mean Pearson $r$:"]
  annotation.extend(f"{name}: {means.get(name, float('nan')):.3f}" for name in mean_order)
  annotation.append(f"Overall: {data['test_pearson'].mean():.3f}")

  # The manuscript notebook used Matplotlib defaults for these two panels.
  with plt.style.context("default"):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(
        data=data,
        x="test_pearson",
        hue=group,
        hue_order=legend_order,
        bins=30,
        palette=colours,
        alpha=0.5,
        edgecolor="black",
        ax=ax,
    )
    ax.get_legend().set_title(legend_title)
    ax.set_xlabel(r"Pearson $r$")
    ax.text(
        0.05, 0.95, "\n".join(annotation),
        transform=ax.transAxes, verticalalignment="top",
    )
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
  return out


def plot_1c(data_dir: Path, output_dir: Path, dpi: int) -> Path:
  return _plot_pearson_histogram(
      _load_agtf_eval(data_dir),
      group="cell_type",
      legend_title="Cell Type",
      legend_order=("HepG2", "K562"),
      mean_order=("HepG2", "K562"),
      colours=CELL_TYPE_COLOURS,
      out=output_dir / "per_track_correlations.png",
      dpi=dpi,
  )


def plot_1d(
    data_dir: Path, output_dir: Path, base_targets_path: Path, dpi: int
) -> Path:
  data = _load_agtf_eval(data_dir)
  base_data = pd.read_csv(base_targets_path, index_col=0)
  seen_pairs = set(
      zip(base_data["biosample_name"], base_data["transcription_factor"])
  )
  data["Overlap Status"] = [
      "Seen" if (ct, tf) in seen_pairs else "Unseen"
      for ct, tf in zip(data["cell_type"], data["TF"])
  ]
  return _plot_pearson_histogram(
      data,
      group="Overlap Status",
      legend_title="Training overlap",
      legend_order=("Unseen", "Seen"),
      mean_order=("Seen", "Unseen"),
      colours={"Seen": palette["bluish_green"], "Unseen": palette["purple"]},
      out=output_dir / "per_track_correlations_overlap.png",
      dpi=dpi,
  )


def plot_1e_and_s3(data_dir: Path, output_dir: Path) -> list[Path]:
  sites_path = data_dir / "scored_sites_ag2.parquet"
  boris_out = output_dir / "boris_vs_ctcf"
  boris_evaluate.main(
      ["--sites", str(sites_path), "--out-dir", str(boris_out)]
  )
  return [boris_out / "roc_curves.svg", boris_out / "auroc_adjusted.svg"]


def plot_s1(data_dir: Path, output_dir: Path, dpi: int) -> Path:
  data = read_csv_table(data_dir, "decoder_inference_benchmark.csv")
  data = data.rename(columns={"decoder_active": "Decoder Active"})
  fig, ax = plt.subplots(figsize=(6, 4))
  sns.pointplot(
      data=data,
      x="batch_size",
      y="inference_time_per_sequence_ms",
      hue="Decoder Active",
      palette=DEFAULT_PALETTE[2:4],
      errorbar="se",
      ax=ax,
  )
  ax.set_xlabel("Batch Size")
  ax.set_ylabel("Per Sequence Inference Latency (ms)")
  out = output_dir / "S1_decoder_inference_latency.png"
  fig.savefig(out, dpi=dpi, bbox_inches="tight")
  plt.close(fig)
  return out


def plot_s2(data_dir: Path, output_dir: Path, dpi: int) -> Path:
  ag_results = read_csv_table(data_dir, "base_per_track_test.csv")
  ft_results = read_csv_table(data_dir, "shuffled_per_track_eval_test.csv")
  grouped_df = (
      ag_results.groupby(["transcription_factor", "biosample_name"])[
          "test_pearson_r"
      ]
      .mean()
      .reset_index(name="test_pearson_base")
  )
  grouped_df["biosample_name"] = grouped_df["biosample_name"].str.lower()
  ft_results["biosample_name"] = ft_results["track_name"].str.split("/").str[0]
  ft_results["transcription_factor"] = (
      ft_results["track_name"].str.split("/").str[1]
  )
  merged_df = ft_results.merge(
      grouped_df, on=["transcription_factor", "biosample_name"], how="outer"
  )
  fig, ax = plt.subplots(figsize=(5, 5))
  sns.scatterplot(
      data=merged_df,
      x="test_pearson_base",
      y="test_pearson",
      s=10,
      alpha=0.8,
      ax=ax,
  )
  limits = [
      min(ax.get_xlim()[0], ax.get_ylim()[0]),
      max(ax.get_xlim()[1], ax.get_ylim()[1]),
  ]
  ax.plot(limits, limits, "--", color="gray", linewidth=1)
  ax.set_xlim(limits)
  ax.set_ylim(limits)
  ax.set_ylabel("AlphaGenome-TF")
  ax.set_xlabel("AlphaGenome")
  ax.set_aspect("equal", adjustable="box")
  out = output_dir / "S2_scatter_base_vs_chip.png"
  fig.savefig(out, dpi=dpi, bbox_inches="tight")
  plt.close(fig)
  return out


def parse_args(cli_args: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--data-dir", type=Path, default=DEFAULT_FIGURE_DATA_DIR / "fig1"
  )
  parser.add_argument(
      "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "fig1"
  )
  parser.add_argument(
      "--base-targets",
      type=Path,
      default=DATA_PATH / "base_alphagenome_targets.csv",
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
  written: list[Path] = []
  if "1b" in args.panels:
    out = plot_1b(args.data_dir, args.output_dir, args.dpi)
    if out is not None:
      written.append(out)
  if "1c" in args.panels:
    written.append(plot_1c(args.data_dir, args.output_dir, args.dpi))
  if "1d" in args.panels:
    written.append(
        plot_1d(args.data_dir, args.output_dir, args.base_targets, args.dpi)
    )
  if "1e_s3" in args.panels:
    written.extend(plot_1e_and_s3(args.data_dir, args.output_dir))
  if "s1" in args.panels:
    written.append(plot_s1(args.data_dir, args.output_dir, args.dpi))
  if "s2" in args.panels:
    written.append(plot_s2(args.data_dir, args.output_dir, args.dpi))
  for path in written:
    print(f"Wrote {path}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
