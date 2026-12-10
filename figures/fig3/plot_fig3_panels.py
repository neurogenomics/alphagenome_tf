"""Generate Figure 3 (A, B, C, D, E) and Supplementary Figure S5 and S6 on CPU."""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns

from alphagenome.visualization import plot_components
from alphagenome_tf.vep.motif_matching import load_ism
from alphagenome_tf.vep.variants import SNP
from alphagenome_tf.scripts.interpret_variant import _plot_ism
from alphagenome_tf.visualisation.adapters import variant_annotation
from alphagenome_tf.visualisation.interpretation import (
    apply_figure2_style,
    format_variant_locus_figure,
)
from alphagenome_tf.visualisation.plotting import (
    COLOR_ALT,
    COLOR_REF,
    VariantTracks,
    load_locus_tracks,
    load_variant_tracks,
    plot_locus_tracks,
    plot_variant_tracks,
)
from alphagenome_tf.visualisation.style import (
    CELL_TYPE_COLOURS,
    apply_plot_style,
)
from figures.common import (
    DEFAULT_FIGURE_DATA_DIR,
    DEFAULT_OUTPUT_DIR,
    read_csv_table,
)
from figures.fig3.run_fig3b_cross_cell import paired_delta_tests


ALL_PANELS = ("3a", "3b_s5", "3c", "3de_s6")

CROSS_CELL_METRICS = {
    "pearson": ("r_mismatched", "r_matched", "delta_r", "Pearson r"),
    "spearman": ("rho_mismatched", "rho_matched", "delta_rho", "Spearman rho"),
}


def _format_p_value(p_value: float) -> str:
  if not np.isfinite(p_value):
    return "P = n/a"
  return f"P = {p_value:.2e}"


def _p_to_stars(p_value: float) -> str:
  if p_value <= 1e-4:
    return "****"
  if p_value <= 1e-3:
    return "***"
  if p_value <= 1e-2:
    return "**"
  if p_value <= 5e-2:
    return "*"
  return "ns"


def plot_3a(data_dir: Path, output_dir: Path, dpi: int) -> Path | None:
  npz_path = data_dir / "cebpb_alb_profiles.npz"
  if not npz_path.exists():
    print(f"Skipping Fig. 3A (cached locus NPZ not found at {npz_path})")
    return None
  tracks = load_locus_tracks(npz_path)
  fig = plot_locus_tracks(tracks, fig_width=10, sharey=True)
  formatter = ScalarFormatter(useMathText=True, useOffset=False)
  formatter.set_scientific(True)
  formatter.set_powerlimits((0, 0))
  fig.axes[-1].xaxis.set_major_formatter(formatter)
  out = output_dir / "cebpb_alb.png"
  fig.savefig(out, dpi=dpi, bbox_inches="tight")
  plt.close(fig)
  return out


def plot_3b_and_s5(data_dir: Path, output_dir: Path, dpi: int) -> list[Path]:
  per_tf_cell = read_csv_table(
      data_dir, "cross_cell_line_adastra_per_tf_cell.csv"
  )
  outputs: list[Path] = []
  for metric, (x_col, y_col, _, axis_label) in CROSS_CELL_METRICS.items():
    tests = paired_delta_tests(per_tf_cell, test_metrics=(metric,)).set_index(
        "scope"
    )
    values = per_tf_cell[[x_col, y_col]].to_numpy(dtype=np.float64)
    finite_values = values[np.isfinite(values).all(axis=1)]
    if not len(finite_values):
      raise ValueError(f"No finite {metric} correlations to plot")
    lower = max(-1.0, float(finite_values.min()) - 0.06)
    upper = min(1.0, float(finite_values.max()) + 0.06)
    if upper - lower < 0.2:
      midpoint = (upper + lower) / 2
      lower, upper = max(-1.0, midpoint - 0.1), min(1.0, midpoint + 0.1)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(8, 4),
        sharex=True,
        sharey=True,
        gridspec_kw={"wspace": 0},
    )
    for ax, cell_line in zip(axes, ("HepG2", "K562")):
      data = per_tf_cell.loc[per_tf_cell["cell_line"] == cell_line].dropna(
          subset=[x_col, y_col]
      )
      ax.plot(
          [lower, upper], [lower, upper], color="0.65", linewidth=0.8, zorder=0
      )
      ax.scatter(
          data[x_col],
          data[y_col],
          s=24,
          color=CELL_TYPE_COLOURS[cell_line],
          edgecolor="white",
          linewidth=0.35,
          alpha=0.9,
      )
      ax.set_title(f"ADASTRA {cell_line}", fontsize=12)
      ax.text(
          0.65,
          0,
          _format_p_value(tests.loc[cell_line, "p_value"]),
          fontsize=10,
          ha="center",
          va="top",
      )
      ax.set_xlim(lower, upper)
      ax.set_ylim(lower, upper)
      ax.set_aspect("equal", adjustable="box")
      ax.grid(False)

    pretty_label = r"Pearson $r$" if metric == "pearson" else r"Spearman $\rho$"
    axes[0].set_ylabel(f"Matched cell type {pretty_label}")
    fig.supxlabel(f"Mismatched cell type {pretty_label}", fontsize=12, y=0.03)
    axes[1].tick_params(axis="y", labelleft=True)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.82, bottom=0.17)

    filename = (
        "cross_cell_line_adastra_pearson.png"
        if metric == "pearson"
        else "S5_cross_cell_line_adastra_spearman.png"
    )
    out = output_dir / filename
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    outputs.append(out)
  return outputs


def plot_3c(data_dir: Path, output_dir: Path, dpi: int) -> Path:
  overlapping = read_csv_table(data_dir, "eqtl_results_overlapping_tfs.csv")
  data = read_csv_table(data_dir, "eqtl_results_hepg2_k562_resid.csv")
  data["overlapping"] = data["TF"].isin(overlapping["TF"])

  data_proc = data[data["tissue"].isin(["Liver", "Whole Blood"])].copy()
  data_proc["tissue_match"] = (
      ((data_proc["Cell type"] == "HepG2") & (data_proc["tissue"] == "Liver"))
      | (
          (data_proc["Cell type"] == "K562")
          & (data_proc["tissue"] == "Whole Blood")
      )
  ).map({True: "Matched", False: "Mismatched"})
  data_proc["overlap_status"] = data_proc["overlapping"].map(
      {True: "Overlapping TFs", False: "Non-overlapping TFs"}
  )

  order = ["Non-overlapping TFs", "Overlapping TFs"]
  hue_order = ["Mismatched", "Matched"]

  fig, ax = plt.subplots(figsize=(6, 4))
  sns.boxplot(
      data=data_proc,
      x="overlap_status",
      y="z",
      hue="tissue_match",
      order=order,
      hue_order=hue_order,
      showfliers=False,
      ax=ax,
  )
  sns.stripplot(
      data=data_proc,
      x="overlap_status",
      y="z",
      hue="tissue_match",
      order=order,
      hue_order=hue_order,
      palette={"Mismatched": "black", "Matched": "black"},
      size=2,
      alpha=0.15,
      dodge=True,
      jitter=0.18,
      ax=ax,
      legend=False,
  )

  rng_boot = np.random.default_rng(42)
  delta_by_group: dict[str, np.ndarray] = {}
  for idx, overlap_status in enumerate(order):
    subset = data_proc.loc[data_proc["overlap_status"] == overlap_status]
    z_by_tf_cell = (
        subset.pivot_table(
            index=["TF", "Cell type"],
            columns="tissue",
            values="z",
            aggfunc="first",
        )
        .dropna(subset=["Liver", "Whole Blood"])
        .reset_index()
    )
    z_by_tf_cell["delta_z"] = np.where(
        z_by_tf_cell["Cell type"].eq("HepG2"),
        z_by_tf_cell["Liver"] - z_by_tf_cell["Whole Blood"],
        z_by_tf_cell["Whole Blood"] - z_by_tf_cell["Liver"],
    )
    delta_by_tf = z_by_tf_cell.groupby("TF", as_index=False)["delta_z"].mean()
    delta_values = delta_by_tf["delta_z"].dropna().to_numpy()
    if len(delta_values) > 1:
      delta_by_group[overlap_status] = delta_values
      signed_rank = stats.wilcoxon(delta_values, alternative="two-sided")
      boot_means = rng_boot.choice(
          delta_values, size=(10_000, len(delta_values))
      ).mean(axis=1)
      ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
      print(
          f"{overlap_status}: n={len(delta_values)}, "
          f"mean ΔZ={delta_values.mean():.3f} (95% CI {ci_low:.3f} to {ci_high:.3f}), "
          f"Wilcoxon p={signed_rank.pvalue:.3g}"
      )
      # Draw significance bracket directly in matplotlib
      x1, x2 = idx - 0.2, idx + 0.2
      y_bar = 5.35
      h = 0.16
      ax.plot(
          [x1, x1, x2, x2],
          [y_bar, y_bar + h, y_bar + h, y_bar],
          color="#222222",
          linewidth=1.1,
      )
      ax.text(
          idx,
          y_bar + h + 0.08,
          _p_to_stars(signed_rank.pvalue),
          ha="center",
          va="bottom",
          fontsize=11,
      )

  if len(delta_by_group) == 2:
    between = stats.mannwhitneyu(
        delta_by_group["Overlapping TFs"],
        delta_by_group["Non-overlapping TFs"],
        alternative="two-sided",
    )
    print(
        "Overlapping vs non-overlapping ΔZ: "
        f"U={between.statistic:.0f}, p={between.pvalue:.3g}"
    )

  for spine in ("top", "right"):
    ax.spines[spine].set_visible(True)
  ax.set_xlabel("")
  ax.set_ylabel("SLDP Z-score")
  ax.set_title("SLDP eQTL specificity")
  ax.set_ylim(-2.5, 6.5)
  ax.legend(
      title="eQTL tissue match",
      frameon=False,
      loc="center left",
      bbox_to_anchor=(1.02, 0.5),
  )
  fig.tight_layout()
  out = output_dir / "eqtl_specificity.png"
  fig.savefig(out, bbox_inches="tight", dpi=dpi)
  plt.close(fig)
  return out


def plot_3de_and_s6(data_dir: Path, output_dir: Path, dpi: int) -> list[Path]:
  """Plot rs12740374 VEP and comparative ISM panels for 3D–E (CEBPB) and S6."""
  case_dir = data_dir / "rs12740374"
  if not (case_dir / "track_scores.csv").exists():
    print(f"Skipping Fig. 3D–E/S6 (cached inputs not found under {case_dir})")
    return []

  apply_figure2_style()
  variant = SNP(
      chrom="chr1", pos=109274968, snp_id="rs12740374", ref_allele="G", alt_allele="T"
  )
  tracks_df = pd.read_csv(case_dir / "track_scores.csv").iloc[:4]
  motif_matches = pd.read_csv(case_dir / "motif_matches.csv")
  ref_ism = load_ism(case_dir / "chr1_109274968_G_T.npz", "ref")
  alt_ism = load_ism(case_dir / "chr1_109274968_G_T_alt.npz", "alt")
  motifs_path = case_dir / "cebp_motifs.meme"

  outputs: list[Path] = []
  s6_rows: dict[int, tuple[str, VariantTracks, np.ndarray]] = {}
  for row in tracks_df.itertuples(index=False):
    rank = int(row.rank)
    stem = f"{rank:02d}_{row.TF}_{row.cell_type}"
    vep_npz = case_dir / f"{stem}_vep.npz"
    tracks = load_variant_tracks(vep_npz) if vep_npz.exists() else None
    if rank == 1 and tracks is not None:
      figure = plot_variant_tracks(tracks, fig_width=9, max_num_tracks=1)
      interval = tracks.plot_interval
      format_variant_locus_figure(
          figure,
          f"{interval.chromosome}:{interval.start:,}-{interval.end:,} "
          f"({interval.width:,} bp)",
      )
      vep_out = output_dir / f"{stem}_vep.png"
      figure.savefig(vep_out, dpi=dpi, bbox_inches="tight", facecolor="white")
      plt.close(figure)
      outputs.append(vep_out)

    if rank != 1 and tracks is None:
      continue
    ism_out = output_dir / f"{stem}_ism.png" if rank == 1 else BytesIO()
    _plot_ism(
        ism_out,
        row,
        variant,
        ref_ism,
        alt_ism,
        motif_matches,
        motifs_path,
        dpi=dpi,
    )
    if isinstance(ism_out, Path):
      outputs.append(ism_out)
    elif tracks is not None:
      with ism_out:
        ism_out.seek(0)
        s6_rows[rank] = (row.TF, tracks, plt.imread(ism_out, format="png"))

  if s6_rows.keys() == {2, 3, 4}:
    fig, axes = plt.subplots(3, 2, figsize=(10.83, 6.25), width_ratios=(1.2, 1.4))
    fig.subplots_adjust(
        left=0.055, right=0.995, bottom=0.06, top=0.93, wspace=0.04, hspace=0.22
    )
    for (track_ax, ism_ax), rank in zip(axes, sorted(s6_rows)):
      tf, tracks, ism_image = s6_rows[rank]
      interval = tracks.plot_interval
      component = plot_components.OverlaidTracks(
          {"REF": tracks.ref, "ALT": tracks.alt},
          colors={"REF": COLOR_REF, "ALT": COLOR_ALT},
          order_tdata_by_mean=False,
          ylabel_template="",
          legend_loc=None,
          linewidth=1.5,
      )
      component.plot_ax(track_ax, axis_index=0, interval=interval)
      variant_annotation(tracks.variant, colors=COLOR_ALT, alpha=0.3).plot_ax(
          track_ax, interval
      )
      track_ax.set_xlim(interval.start, interval.end)
      track_ax.set_box_aspect(0.2)
      track_ax.set_xticks([])
      track_ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
      track_ax.tick_params(axis="y", labelsize=10)
      track_ax.spines[["top", "right", "bottom"]].set_visible(False)
      track_ax.set_title(tf, fontsize=13, fontweight="bold")
      track_ax.legend(
          track_ax.lines, ["REF", "ALT"], loc="upper right",
          frameon=False, fontsize=11, borderaxespad=0.5,
      )
      if rank == 4:
        track_ax.set_xlabel(
            f"{interval.chromosome}:{interval.start:,}-{interval.end:,} "
            f"({interval.width:,} bp)", fontsize=10,
        )
      ism_ax.imshow(ism_image, aspect="equal")
      ism_ax.set_axis_off()
    combined_out = output_dir / "S6_combined.png"
    fig.savefig(combined_out, dpi=dpi, facecolor="white")
    plt.close(fig)
    outputs.append(combined_out)
  else:
    print("Skipping S6 composite (not all three REF/ALT and ISM pairs were generated)")
  return outputs


def parse_args(cli_args: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--data-dir", type=Path, default=DEFAULT_FIGURE_DATA_DIR / "fig3"
  )
  parser.add_argument(
      "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "fig3"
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
  if "3a" in args.panels:
    out = plot_3a(args.data_dir, args.output_dir, args.dpi)
    if out is not None:
      written.append(out)
  if "3b_s5" in args.panels:
    written.extend(plot_3b_and_s5(args.data_dir, args.output_dir, args.dpi))
  if "3c" in args.panels:
    written.append(plot_3c(args.data_dir, args.output_dir, args.dpi))
  if "3de_s6" in args.panels:
    written.extend(plot_3de_and_s6(args.data_dir, args.output_dir, args.dpi))
  for path in written:
    print(f"Wrote {path}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
