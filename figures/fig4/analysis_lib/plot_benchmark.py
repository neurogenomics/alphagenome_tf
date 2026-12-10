"""Describe HepG2 TF effect magnitudes at significant liver caQTL pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from alphagenome_tf.visualisation.style import apply_plot_style, palette


ROOT = Path(__file__).resolve().parents[3]
CLASSES = ("local_overlap", "proximal", "distal")
COMPOSITES = ("rms", "max_abs", "mean_abs")
COLORS = (palette["blue"], palette["orange"], palette["vermillion"])
DISTANCES = ("Overlap", "<1 kb", "1-10 kb", "10-50 kb", "50-100 kb", "100-250 kb", ">=250 kb")


def composite_scores(values: np.ndarray) -> dict[str, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not values.shape[1] or not np.isfinite(values).all():
        raise ValueError("Expected finite [pairs, TFs] scores with at least one TF")
    return {
        "rms": np.sqrt(np.mean(values**2, axis=1)),
        "max_abs": np.max(np.abs(values), axis=1),
        "mean_abs": np.mean(np.abs(values), axis=1),
        "signed_mean": np.mean(values, axis=1),
        "signed_median": np.median(values, axis=1),
        "signed_max": values[np.arange(len(values)), np.abs(values).argmax(axis=1)],
    }


def correlation(x, y, *, rank=True):
    x, y = np.asarray(x), np.asarray(y)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    if rank:
        x, y = rankdata(x), rankdata(y)
    return float(np.corrcoef(x, y)[0, 1])


def load_data(pairs_path, scores_dir, prefix, cell_type):
    pairs = pd.read_csv(pairs_path)
    metadata = pd.read_csv(scores_dir / "track_metadata.csv")
    tracks = metadata.loc[metadata.cell_type.str.casefold() == cell_type.casefold()].copy()
    if tracks.empty or tracks.track_column.duplicated().any() or tracks.TF.duplicated().any():
        raise ValueError("Need unique TF tracks for the selected cell type")
    columns = tracks.track_column.tolist()
    keys = ["variant_id", "peak_id"]
    peak = pd.read_csv(scores_dir / f"{prefix}_target_peak_lfc.csv",
                       usecols=keys + ["peak_chr", "peak_start", "peak_end", "proximity_class"] + columns)
    centre = pd.read_csv(scores_dir / f"{prefix}_variant_centre_lfc.csv",
                         usecols=["variant_id"] + columns)
    if pairs.empty or pairs.duplicated(keys).any() or peak.duplicated(keys).any():
        raise ValueError("Pair annotations and scores must contain unique nonempty pairs")
    if centre.variant_id.duplicated().any():
        raise ValueError("Duplicate centre-score variants")
    aligned = pairs.merge(peak, on=keys, how="outer", validate="one_to_one",
                          suffixes=("", "_score"), indicator=True)
    if not aligned._merge.eq("both").all():
        raise ValueError("Annotations and peak scores must cover exactly the same pairs")
    for name in ("peak_chr", "peak_start", "peak_end", "proximity_class"):
        if not aligned[name].eq(aligned[f"{name}_score"]).all():
            raise ValueError(f"Score/annotation disagreement: {name}")
    if set(centre.variant_id) != set(pairs.variant_id):
        raise ValueError("Centre scores must cover exactly the benchmark variants")
    aligned = aligned.merge(centre, on="variant_id", how="left", validate="many_to_one",
                            suffixes=("", "_centre"))
    data = aligned[pairs.columns].copy()
    if not np.isfinite(data.beta).all() or not data.proximity_class.isin(CLASSES).all():
        raise ValueError("Invalid beta or proximity class")
    data["abs_beta"] = data.beta.abs()
    matrices = {}
    for endpoint in ("target", "centre"):
        names = columns if endpoint == "target" else [f"{c}_centre" for c in columns]
        values = aligned[names].to_numpy(dtype=float)
        matrices[endpoint] = values
        for name, score in composite_scores(values).items():
            data[f"{endpoint}_{name}"] = score
        strongest = np.abs(values).argmax(axis=1)
        data[f"{endpoint}_strongest_tf"] = tracks.TF.to_numpy()[strongest]
        data[f"{endpoint}_strongest_signed_lfc"] = values[np.arange(len(values)), strongest]
    variant_parts = data.variant_id.str.split(":", expand=True)
    if variant_parts.shape[1] != 4:
        raise ValueError("Expected chr:pos:ref:alt variant IDs")
    pos = variant_parts[1].astype(int) - 1
    if not variant_parts[0].eq(data.peak_chr).all() or (data.peak_end <= data.peak_start).any():
        raise ValueError("Invalid variant/peak coordinates")
    overlap = (pos >= data.peak_start) & (pos < data.peak_end)
    if not overlap.eq(data.proximity_class.eq("local_overlap")).all():
        raise ValueError("Overlap labels disagree with coordinates")
    data["edge_distance_bp"] = np.where(overlap, 0, np.maximum(data.peak_start - pos, pos - (data.peak_end - 1)))
    data["distance_bin"] = pd.cut(data.edge_distance_bp, [0, 1000, 10000, 50000, 100000, 250000, np.inf],
                                  right=False, labels=DISTANCES[1:]).astype(str)
    data.loc[overlap, "distance_bin"] = "Overlap"
    score_metadata = json.loads((scores_dir / f"{prefix}_score_metadata.json").read_text())
    resolution = score_metadata["resolution_bp"]
    output_start = pos - score_metadata["seq_length_bp"] // 2 + score_metadata["model_crop_bp"]
    variant_bin = (pos - output_start) // resolution
    first_bin = (data.peak_start - output_start) // resolution
    last_bin = (data.peak_end - 1 - output_start) // resolution
    data["nonoverlap_shared_bin"] = ~overlap & (first_bin <= variant_bin) & (last_bin >= variant_bin)
    data["block_id"] = variant_parts[0] + ":" + (pos // 5_000_000).astype(str)
    return data, matrices, tracks, score_metadata


def correlation_table(data, replicates, seed):
    rng = np.random.default_rng(seed)
    rows = []
    groups = [("all", data)] + [(c, data.loc[data.proximity_class.eq(c)]) for c in CLASSES]
    for label, group in groups:
        blocks = list(group.groupby("block_id", sort=False).indices.values())
        columns = [f"{e}_{c}" for e in ("target", "centre") for c in COMPOSITES]
        values = group[["abs_beta", *columns]].to_numpy()
        boot = np.full((replicates, len(columns)), np.nan)
        if len(blocks) >= 2:
            for b in range(replicates):
                selected = np.concatenate([blocks[j] for j in rng.integers(len(blocks), size=len(blocks))])
                sampled = values[selected]
                for k in range(len(columns)):
                    boot[b, k] = correlation(sampled[:, 0], sampled[:, k + 1])
        for k, column in enumerate(columns):
            valid = boot[:, k][np.isfinite(boot[:, k])]
            lo, hi = np.quantile(valid, [.025, .975]) if len(valid) else (np.nan, np.nan)
            endpoint, composite = column.split("_", 1)
            rows.append(dict(proximity_class=label, endpoint=endpoint, composite=composite,
                             n_pairs=len(group), n_variants=group.variant_id.nunique(), n_blocks=len(blocks),
                             spearman=correlation(values[:, 0], values[:, k + 1]),
                             ci_low=lo, ci_high=hi, bootstrap_valid=len(valid),
                             pearson=correlation(values[:, 0], values[:, k + 1], rank=False)))
    return pd.DataFrame(rows)


def tf_correlations(data, values, tracks):
    rows = []
    for label in CLASSES:
        mask = data.proximity_class.eq(label).to_numpy()
        beta = data.loc[mask, "beta"].to_numpy()
        for k, tf in enumerate(tracks.TF):
            rows.append(dict(proximity_class=label, TF=tf, n_pairs=int(mask.sum()),
                             absolute_spearman=correlation(np.abs(beta), np.abs(values[mask, k])),
                             signed_spearman=correlation(beta, values[mask, k]),
                             absolute_pearson=correlation(np.abs(beta), np.abs(values[mask, k]), rank=False),
                             signed_pearson=correlation(beta, values[mask, k], rank=False)))
    return pd.DataFrame(rows)


def save_figure(fig, output, name):
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{name}.{extension}", dpi=180)
    plt.close(fig)


def make_plots(data, correlations, tf_table, output):
    apply_plot_style()
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), constrained_layout=True)
    binned = []
    for row, label in enumerate(CLASSES):
        group = data.loc[data.proximity_class.eq(label)]
        for col, composite in enumerate(COMPOSITES):
            ax = axes[row, col]
            x = group[f"target_{composite}"]
            ax.scatter(x, group.abs_beta, s=3, alpha=.12, color=COLORS[row], rasterized=True)
            bins = pd.qcut(x, 10, duplicates="drop")
            for _, chunk in group.groupby(bins, observed=True):
                med = chunk[f"target_{composite}"].median()
                low, high = chunk.abs_beta.quantile([.25, .75])
                ax.plot([med, med], [low, high], color="black", lw=1)
                ax.scatter(med, chunk.abs_beta.median(), color="black", s=15)
                binned.append(dict(proximity_class=label, composite=composite, n_pairs=len(chunk),
                                   score_median=med, beta_abs_median=chunk.abs_beta.median(),
                                   beta_abs_q25=low, beta_abs_q75=high))
            result = correlations.loc[(correlations.proximity_class == label) &
                                      (correlations.endpoint == "target") & (correlations.composite == composite)].iloc[0]
            ax.set(xlabel=f"Target {composite} TF LFC", ylabel="Absolute caQTL beta",
                   title=f"{label}: n={len(group):,}; rho={result.spearman:.3f}")
            ax.set_xscale("symlog", linthresh=1e-5)
    save_figure(fig, output, "effect_size_concordance")
    pd.DataFrame(binned).to_csv(output / "effect_size_bins.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    exceedance = []
    for ax, composite in zip(axes, COMPOSITES):
        maximum = data[[f"target_{composite}", f"centre_{composite}"]].to_numpy().max()
        thresholds = np.r_[0., np.geomspace(max(maximum * 1e-7, 1e-12), max(maximum, 1e-11), 150)]
        for label, color in zip(CLASSES, COLORS):
            group = data.loc[data.proximity_class.eq(label)]
            if group.empty:
                continue
            for endpoint, style in (("target", "-"), ("centre", "--")):
                scores = np.sort(group[f"{endpoint}_{composite}"].to_numpy())
                fractions = (len(scores) - np.searchsorted(scores, thresholds, side="right")) / len(scores)
                ax.plot(thresholds, fractions, style, color=color, label=f"{label}: {endpoint}")
                exceedance.extend(dict(proximity_class=label, endpoint=endpoint, composite=composite,
                                       threshold=t, fraction_above=f, n_pairs=len(scores))
                                  for t, f in zip(thresholds, fractions))
        ax.set_xscale("symlog", linthresh=1e-5)
        ax.set(xlabel=f"{composite} TF LFC threshold", ylabel="Fraction strictly above threshold", ylim=(0, 1))
    axes[-1].legend(fontsize=7)
    save_figure(fig, output, "score_exceedance")
    pd.DataFrame(exceedance).to_csv(output / "score_exceedance.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for ax, label, color in zip(axes, CLASSES, COLORS):
        group = data.loc[data.proximity_class.eq(label)]
        ax.scatter(group.centre_rms, group.target_rms, s=4, alpha=.18, color=color, rasterized=True)
        maximum = max(data.centre_rms.max(), data.target_rms.max(), 1e-5)
        ax.plot([0, maximum], [0, maximum], color="grey", lw=.7)
        ax.set_xscale("symlog", linthresh=1e-5)
        ax.set_yscale("symlog", linthresh=1e-5)
        ax.set(xlabel="Variant-centred RMS TF LFC", ylabel="Target-peak RMS TF LFC", title=label)
    save_figure(fig, output, "centre_vs_target")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for ax, composite in zip(axes, COMPOSITES):
        for endpoint, offset, color in (("target", -.08, palette["blue"]),
                                        ("centre", .08, palette["orange"])):
            subset = correlations.loc[(correlations.composite == composite) &
                                      (correlations.endpoint == endpoint)].set_index("proximity_class").reindex(CLASSES)
            y = np.arange(3) + offset
            ax.hlines(y, subset.ci_low, subset.ci_high, color=color)
            ax.scatter(subset.spearman, y, color=color, label=endpoint)
        ax.set_yticks(range(3), CLASSES)
        ax.axvline(0, color="grey", lw=.7)
        ax.set(xlabel="Spearman with absolute beta (95% CI)", title=composite)
        ax.invert_yaxis()
    axes[-1].legend()
    save_figure(fig, output, "correlation_comparison")

    distance_rows = []
    for label in DISTANCES:
        group = data.loc[data.distance_bin.eq(label)]
        for composite in COMPOSITES:
            distance_rows.append(dict(distance_bin=label, composite=composite, n_pairs=len(group),
                                      median_score=group[f"target_{composite}"].median(),
                                      spearman=correlation(group.abs_beta, group[f"target_{composite}"])))
    distance = pd.DataFrame(distance_rows)
    distance.to_csv(output / "distance_summary.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for composite in COMPOSITES:
        subset = distance.loc[distance.composite.eq(composite)]
        axes[0].plot(subset.distance_bin, subset.median_score, "o-", label=composite)
        axes[1].plot(subset.distance_bin, subset.spearman, "o-", label=composite)
    for ax in axes:
        ax.tick_params(axis="x", rotation=35)
        ax.set_xlabel("Variant-to-peak edge distance")
    axes[0].set_yscale("symlog", linthresh=1e-5)
    axes[0].set_ylabel("Median target TF composite LFC")
    axes[1].set_ylabel("Spearman with absolute beta")
    axes[1].axhline(0, color="grey", lw=.7)
    axes[1].legend()
    save_figure(fig, output, "distance_dependence")

    heat = tf_table.pivot(index="TF", columns="proximity_class", values="absolute_spearman").reindex(columns=CLASSES)
    selected = heat.abs().max(axis=1).nlargest(30).index
    fig, ax = plt.subplots(figsize=(7, 9), constrained_layout=True)
    image = ax.imshow(heat.loc[selected], cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(3), CLASSES)
    ax.set_yticks(range(len(selected)), selected)
    ax.set_title("Top 30 TFs by strongest absolute magnitude correlation\nExploratory selection across distance classes")
    fig.colorbar(image, ax=ax, label="Spearman: |TF LFC| vs |beta|")
    save_figure(fig, output, "per_tf_correlations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores-dir", type=Path, default=ROOT / "results/distal_caqtl_benchmark")
    parser.add_argument("--pairs", type=Path, default=ROOT / "data/currin_caqtl/benchmark_full/variant-peak-targets.csv")
    parser.add_argument("--prefix", default="0_end")
    parser.add_argument("--cell-type", default="hepg2")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/distal_caqtl_benchmark/plotting")
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--atac-scores", type=Path,
                        default=ROOT / "data/currin_caqtl/benchmark_full/base-alphagenome-atac-scores.csv")
    args = parser.parse_args()
    if args.bootstrap_replicates < 0:
        parser.error("Bootstrap replicates must be nonnegative")
    data, matrices, tracks, metadata = load_data(args.pairs, args.scores_dir, args.prefix, args.cell_type)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    from figures.fig4.analysis_lib.signed_analysis import run_signed_analysis

    data = run_signed_analysis(data, args.atac_scores, output, args.bootstrap_replicates, args.seed)
    data.to_csv(output / "pair_summary.csv", index=False)
    tracks.to_csv(output / "selected_tracks.csv", index=False)
    correlations = correlation_table(data, args.bootstrap_replicates, args.seed)
    correlations.to_csv(output / "composite_correlations.csv", index=False)
    sensitivity = correlation_table(data.loc[~data.nonoverlap_shared_bin], 0, args.seed)
    sensitivity.to_csv(output / "correlations_excluding_shared_bins.csv", index=False)
    tf_table = tf_correlations(data, matrices["target"], tracks)
    tf_table.sort_values("absolute_spearman", ascending=False).to_csv(output / "per_tf_correlations.csv", index=False)
    driver_rows = []
    for (proximity, status), group in data.groupby(["proximity_class", "driver_status"]):
        driver_rows.append(dict(proximity_class=proximity, driver_status=status, n_pairs=len(group),
                                median_abs_beta=group.abs_beta.median(), median_target_rms=group.target_rms.median(),
                                spearman=correlation(group.abs_beta, group.target_rms)))
    pd.DataFrame(driver_rows).to_csv(output / "driver_response_summary.csv", index=False)
    joint_rows = []
    for label, group in data.groupby("proximity_class"):
        for composite in COMPOSITES:
            for threshold in (.001, .01, .05, .1):
                target = group[f"target_{composite}"] > threshold
                centre = group[f"centre_{composite}"] > threshold
                for category, mask in (("both", target & centre), ("target_only", target & ~centre),
                                       ("centre_only", ~target & centre), ("neither", ~target & ~centre)):
                    joint_rows.append(dict(proximity_class=label, composite=composite, threshold=threshold,
                                           category=category, n_pairs=int(mask.sum()), fraction=float(mask.mean())))
    pd.DataFrame(joint_rows).to_csv(output / "centre_target_thresholds.csv", index=False)
    make_plots(data, correlations, tf_table, output)
    run = dict(cell_type=args.cell_type, n_tracks=len(tracks), n_pairs=len(data),
               n_variants=data.variant_id.nunique(), n_nonoverlap_shared_bin=int(data.nonoverlap_shared_bin.sum()),
               bootstrap_replicates=args.bootstrap_replicates, seed=args.seed, block_size_bp=5_000_000,
               pairs=str(args.pairs.resolve()), scores_dir=str(args.scores_dir.resolve()), prefix=args.prefix,
               input_score_metadata=metadata,
               atac_scores=str(args.atac_scores.resolve()),
               primary_local_endpoint="standard variant-centred four-bin mask",
               secondary_local_endpoint="experimental-peak interval integration (not input recentering)",
               atac_configuration_and_orientation="confirmed matching by user",
               interpretation="Significant lead pairs only; descriptive concordance, not calibrated recovery. "
                              "Signed TF correlations assume ALT-oriented beta; no p-values reported.")
    (output / "analysis_metadata.json").write_text(json.dumps(run, indent=2) + "\n")
    print(f"Analysed {len(data):,} pairs across {len(tracks)} {args.cell_type} TF tracks. Outputs: {output}")
    print(correlations.loc[(correlations.endpoint == "target") & (correlations.composite == "rms")].to_string(index=False))


if __name__ == "__main__":
    main()
