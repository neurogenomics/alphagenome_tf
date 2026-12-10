"""Evaluate signed-maximum TF predictions in successively stronger-score subsets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figures.fig4.analysis_lib.plot_benchmark import (
    CLASSES, COLORS, ROOT, correlation, save_figure,
)
from figures.fig4.analysis_lib.signed_analysis import agreement
from alphagenome_tf.visualisation.style import apply_plot_style


PREDICTORS = ("centre_signed_max", "target_signed_max", "atac_raw")
FRACTIONS = (1., .9, .75, .5, .25, .1)
METRICS = ("pearson", "spearman", "direction_agreement", "balanced_direction_agreement",
           "positive_beta_agreement", "negative_beta_agreement")


def subset_statistics(beta, scores, fraction):
    beta, scores = np.asarray(beta), np.asarray(scores)
    threshold = np.quantile(np.abs(scores), 1 - fraction)
    selected = np.abs(scores) >= threshold
    x, y = beta[selected], scores[selected]
    positive, negative = x > 0, x < 0
    pos_agree = agreement(x[positive], y[positive])
    neg_agree = agreement(x[negative], y[negative])
    return dict(
        abs_score_threshold=threshold, n_retained=int(selected.sum()),
        actual_retained_fraction=float(selected.mean()),
        n_direction_scored=int(((x != 0) & (y != 0)).sum()),
        n_positive_beta=int(positive.sum()), n_negative_beta=int(negative.sum()),
        n_zero_predictions=int((y == 0).sum()), n_zero_beta=int((x == 0).sum()),
        pearson=correlation(x, y, rank=False), spearman=correlation(x, y),
        direction_agreement=agreement(x, y),
        positive_beta_agreement=pos_agree, negative_beta_agreement=neg_agree,
        balanced_direction_agreement=(pos_agree + neg_agree) / 2,
    )


def retained_fraction_table(data, replicates=500, seed=42):
    if replicates < 0:
        raise ValueError("Bootstrap replicates must be nonnegative")
    if data.empty or data.duplicated(["variant_id", "peak_id"]).any():
        raise ValueError("Expected nonempty unique variant-peak pairs")
    if not data.proximity_class.isin(CLASSES).all() or data.block_id.isna().any():
        raise ValueError("Invalid proximity class or genomic block")
    if not np.isfinite(data[["beta", *PREDICTORS]].to_numpy()).all():
        raise ValueError("Beta and predicted scores must be finite")
    if data.groupby("variant_id").block_id.nunique().gt(1).any():
        raise ValueError("All pairs for a variant must share a genomic block")
    rng = np.random.default_rng(seed)
    rows = []
    for label in CLASSES:
        group = data.loc[data.proximity_class.eq(label)]
        if group.empty:
            continue
        beta = group.beta.to_numpy()
        predictions = group[list(PREDICTORS)].to_numpy()
        blocks = list(group.groupby("block_id", sort=False).indices.values())
        boot = np.full((replicates, len(PREDICTORS), len(FRACTIONS), len(METRICS)), np.nan)
        for b in range(replicates):
            if len(blocks) < 2:
                break
            indices = np.concatenate([blocks[j] for j in rng.integers(len(blocks), size=len(blocks))])
            for p in range(len(PREDICTORS)):
                for f, fraction in enumerate(FRACTIONS):
                    # Repeat score-only subset selection inside each block resample.
                    result = subset_statistics(beta[indices], predictions[indices, p], fraction)
                    boot[b, p, f] = [result[metric] for metric in METRICS]
        for p, predictor in enumerate(PREDICTORS):
            for f, fraction in enumerate(FRACTIONS):
                result = subset_statistics(beta, predictions[:, p], fraction)
                selected = np.abs(predictions[:, p]) >= result["abs_score_threshold"]
                row = dict(proximity_class=label, predictor=predictor,
                           requested_retained_fraction=fraction, n_pairs=len(group),
                           n_variants=group.variant_id.nunique(), n_blocks=len(blocks),
                           n_retained_variants=group.loc[selected, "variant_id"].nunique(),
                           n_retained_blocks=group.loc[selected, "block_id"].nunique(), **result)
                row["direction_coverage"] = result["n_direction_scored"] / len(group)
                for m, metric in enumerate(METRICS):
                    valid = boot[:, p, f, m][np.isfinite(boot[:, p, f, m])]
                    row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = np.quantile(valid, [.025, .975]) if len(valid) else (np.nan, np.nan)
                    row[f"{metric}_bootstrap_valid"] = len(valid)
                rows.append(row)
    return pd.DataFrame(rows)


def run_retained_fraction(data, output, replicates=500, seed=42):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    table = retained_fraction_table(data, replicates, seed)
    table.to_csv(output / "signed_max_retained_fraction.csv", index=False)
    apply_plot_style()
    for metrics, name in ((("pearson", "direction_agreement"), "signed_max_retained_fraction"),
                          (("spearman", "balanced_direction_agreement"), "signed_max_retained_fraction_robustness")):
        fig, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
        for c, label in enumerate(CLASSES):
            for r, metric in enumerate(metrics):
                ax = axes[r, c]
                for predictor, color in zip(PREDICTORS, (COLORS[1], COLORS[0], COLORS[2])):
                    subset = table.loc[(table.proximity_class == label) & (table.predictor == predictor)].sort_values("actual_retained_fraction")
                    if subset.empty:
                        continue
                    x = subset.actual_retained_fraction.to_numpy()
                    ax.plot(x, subset[metric], "o-", color=color, label=predictor)
                    ax.fill_between(x, subset[f"{metric}_ci_low"].to_numpy(),
                                    subset[f"{metric}_ci_high"].to_numpy(), color=color, alpha=.13)
                direction = "agreement" in metric
                display = {"pearson": "Pearson R", "spearman": "Spearman rho",
                           "direction_agreement": "Direction agreement",
                           "balanced_direction_agreement": "Balanced direction agreement"}[metric]
                ax.axhline(.5 if direction else 0, color="grey", lw=.7)
                ax.set(title=label, xlabel="Fraction of associations retained", ylabel=display,
                       xlim=(0, 1.02), ylim=(0, 1) if direction else (-.2, 1))
        axes[0, -1].legend(fontsize=8)
        fig.suptitle("Signed-maximum TF composite; score-only selection; 95% cluster-bootstrap intervals\nATAC is the default variant-level baseline, not a target-peak prediction")
        save_figure(fig, output, name)
    return table


def main():
    from figures.fig4.analysis_lib.nonlocal_atac import DEFAULT_SCORES, run_nonlocal_atac

    default_output = ROOT / "results/distal_caqtl_benchmark/plotting"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-summary", type=Path, default=default_output / "pair_summary.csv")
    parser.add_argument("--output-dir", type=Path, default=default_output)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-atac-scores", type=Path, default=DEFAULT_SCORES)
    args = parser.parse_args()
    if args.bootstrap_replicates < 0:
        parser.error("Bootstrap replicates must be nonnegative")
    data = pd.read_csv(args.pair_summary)
    table = run_retained_fraction(data, args.output_dir, args.bootstrap_replicates, args.seed)
    metadata = dict(pair_summary=str(args.pair_summary.resolve()), n_pairs=len(data),
                    predictors=PREDICTORS, retained_fractions=FRACTIONS,
                    bootstrap_replicates=args.bootstrap_replicates, seed=args.seed,
                    cluster="5-Mb variant-position blocks from pair_summary.block_id",
                    selection="absolute score >= within-class predictor quantile; ties included; threshold recomputed per resample",
                    zero_handling="retained for correlations; zero scores and zero beta abstain from direction metrics",
                    intervals="pointwise 95% percentile cluster-bootstrap; not simultaneous bands",
                    interpretation="significant lead associations only; ATAC baseline is variant-level")
    (args.output_dir / "retained_fraction_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(table.loc[table.predictor.eq("target_signed_max") & table.requested_retained_fraction.isin([1., .1]),
                    ["proximity_class", "requested_retained_fraction", "n_retained", "pearson", "pearson_ci_low", "pearson_ci_high", "direction_agreement"]].to_string(index=False))
    print(f"Wrote subset analysis to {args.output_dir}")
    run_nonlocal_atac(data, args.target_atac_scores, args.output_dir, args.bootstrap_replicates, args.seed)


if __name__ == "__main__":
    main()
