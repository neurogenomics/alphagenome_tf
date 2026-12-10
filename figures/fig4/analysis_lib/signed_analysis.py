"""Signed TF composites and variant-level ATAC comparisons, without fitting."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from figures.fig4.analysis_lib.plot_benchmark import (
    CLASSES, COLORS, correlation, save_figure,
)
from alphagenome_tf.visualisation.style import apply_plot_style


SIGNED = ("signed_mean", "signed_median", "signed_max")
PREDICTORS = [f"{e}_{c}" for e in ("centre", "target") for c in SIGNED] + ["atac_raw", "atac_quantile"]


def join_atac(data, path):
    atac = pd.read_csv(path)
    if atac.variant_id.duplicated().any() or set(atac.variant_id) != set(data.variant_id):
        raise ValueError("ATAC scores must contain exactly one row per benchmark variant")
    for name in ("atac_score_raw", "atac_score_quantile"):
        if not np.isfinite(atac[name]).all():
            raise ValueError(f"Nonfinite ATAC score: {name}")
    for row in atac[["variant_id", "chrom", "pos", "ref", "alt"]].itertuples(index=False):
        if row.variant_id != f"{row.chrom}:{row.pos}:{row.ref}:{row.alt}":
            raise ValueError("ATAC variant identity disagrees with allele/coordinate columns")
    selected = atac[["variant_id", "atac_score_raw", "atac_score_quantile"]].rename(
        columns={"atac_score_raw": "atac_raw", "atac_score_quantile": "atac_quantile"})
    return data.merge(selected, on="variant_id", how="left", validate="many_to_one")


def agreement(beta, scores):
    """Zero predictions abstain; coverage records the excluded predictions."""
    eligible = (beta != 0) & (scores != 0)
    return float(np.mean(np.sign(beta[eligible]) == np.sign(scores[eligible]))) if eligible.any() else np.nan


def comparison_table(data, replicates, seed):
    rng = np.random.default_rng(seed)
    rows = []
    magnitude = [f"{e}_{c}" for e in ("centre", "target") for c in ("rms", "max_abs", "mean_abs")]
    for label in CLASSES:
        group = data.loc[data.proximity_class.eq(label)]
        beta = group.beta.to_numpy()
        blocks = list(group.groupby("block_id", sort=False).indices.values())
        specs = [(p, "signed") for p in PREDICTORS] + [(p, "magnitude") for p in magnitude + ["atac_raw", "atac_quantile"]]
        boot = np.full((replicates, len(specs), 3), np.nan)
        for b in range(replicates):
            if len(blocks) < 2:
                break
            indices = np.concatenate([blocks[j] for j in rng.integers(len(blocks), size=len(blocks))])
            sampled_beta = beta[indices]
            for k, (predictor, mode) in enumerate(specs):
                scores = group[predictor].to_numpy()[indices]
                x, y = (sampled_beta, scores) if mode == "signed" else (np.abs(sampled_beta), np.abs(scores))
                boot[b, k, 0] = correlation(x, y)
                boot[b, k, 2] = correlation(x, y, rank=False)
                if mode == "signed":
                    boot[b, k, 1] = agreement(sampled_beta, scores)
        for k, (predictor, mode) in enumerate(specs):
            scores = group[predictor].to_numpy()
            x, y = (beta, scores) if mode == "signed" else (np.abs(beta), np.abs(scores))
            row = dict(proximity_class=label, predictor=predictor, mode=mode, n_pairs=len(group),
                       n_variants=group.variant_id.nunique(), n_blocks=len(blocks),
                       spearman=correlation(x, y), pearson=correlation(x, y, rank=False))
            for metric, index in (("spearman", 0), ("direction_agreement", 1), ("pearson", 2)):
                valid = boot[:, k, index][np.isfinite(boot[:, k, index])]
                row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = np.quantile(valid, [.025, .975]) if len(valid) else (np.nan, np.nan)
                row[f"{metric}_bootstrap_valid"] = len(valid)
            # Paired differences reuse exactly the same resampled genomic blocks.
            references = [("minus_atac_raw", "atac_raw")]
            if predictor.startswith("target_"):
                references.append(("minus_centre", predictor.replace("target_", "centre_", 1)))
            for suffix, reference in references:
                ref_index = specs.index((reference, mode))
                ref_scores = group[reference].to_numpy()
                ref_y = ref_scores if mode == "signed" else np.abs(ref_scores)
                for metric, index in (("spearman", 0), ("pearson", 2)):
                    delta = boot[:, k, index] - boot[:, ref_index, index]
                    valid = delta[np.isfinite(delta)]
                    key = f"{metric}_{suffix}"
                    row[key] = row[metric] - correlation(x, ref_y, rank=metric == "spearman")
                    row[f"{key}_ci_low"], row[f"{key}_ci_high"] = np.quantile(valid, [.025, .975]) if len(valid) else (np.nan, np.nan)
            if mode == "signed":
                eligible = (beta != 0) & (scores != 0)
                positive, negative = beta > 0, beta < 0
                pos_agree, neg_agree = agreement(beta[positive], scores[positive]), agreement(beta[negative], scores[negative])
                row.update(direction_agreement=agreement(beta, scores), n_direction_scored=int(eligible.sum()),
                           n_zero_predictions=int((scores == 0).sum()), n_zero_beta=int((beta == 0).sum()),
                           positive_beta_agreement=pos_agree, negative_beta_agreement=neg_agree,
                           balanced_direction_agreement=(pos_agree + neg_agree) / 2)
            rows.append(row)
    return pd.DataFrame(rows)


def direction_tables(data):
    rows, disagreements = [], []
    for label in CLASSES:
        group = data.loc[data.proximity_class.eq(label)]
        for predictor in PREDICTORS:
            scores, beta = group[predictor].to_numpy(), group.beta.to_numpy()
            for retained in (1., .9, .75, .5, .25, .1):
                threshold = np.quantile(np.abs(scores), 1 - retained) if len(scores) else np.nan
                # Include threshold ties, but never interpret zero as a direction.
                eligible = (np.abs(scores) >= threshold) & (scores != 0) & (beta != 0)
                for sign_label, sign_mask in (("all", np.ones(len(beta), dtype=bool)),
                                              ("positive_beta", beta > 0), ("negative_beta", beta < 0)):
                    mask = eligible & sign_mask
                    denominator = int(sign_mask.sum())
                    rows.append(dict(proximity_class=label, predictor=predictor, beta_group=sign_label,
                                     requested_retained_fraction=retained, abs_score_threshold=threshold,
                                     n_pairs=denominator, n_scored=int(mask.sum()),
                                     coverage=mask.sum() / denominator if denominator else np.nan,
                                     direction_agreement=agreement(beta[mask], scores[mask])))
            if not predictor.startswith("atac_"):
                atac = group.atac_raw.to_numpy()
                for tf_sign in (-1, 0, 1):
                    for atac_sign in (-1, 0, 1):
                        mask = (np.sign(scores) == tf_sign) & (np.sign(atac) == atac_sign)
                        disagreements.append(dict(proximity_class=label, predictor=predictor,
                                                  tf_sign=tf_sign, atac_sign=atac_sign, n_pairs=int(mask.sum()),
                                                  tf_direction_agreement=agreement(beta[mask], scores[mask]),
                                                  atac_direction_agreement=agreement(beta[mask], atac[mask])))
    return pd.DataFrame(rows), pd.DataFrame(disagreements)


def run_signed_analysis(data, atac_path, output, replicates, seed):
    data = join_atac(data, atac_path)
    table = comparison_table(data, replicates, seed)
    table.to_csv(output / "tf_atac_comparison.csv", index=False)
    table.loc[table.proximity_class.eq("local_overlap")].to_csv(output / "local_primary_comparison.csv", index=False)
    directions, disagreements = direction_tables(data)
    directions.to_csv(output / "direction_agreement_by_coverage.csv", index=False)
    disagreements.to_csv(output / "tf_atac_direction_categories.csv", index=False)
    from figures.fig4.analysis_lib.retained_fraction import run_retained_fraction

    run_retained_fraction(data, output, replicates, seed)
    from figures.fig4.analysis_lib.nonlocal_atac import DEFAULT_SCORES, run_nonlocal_atac

    run_nonlocal_atac(data, DEFAULT_SCORES, output, replicates, seed)
    apply_plot_style()

    for endpoint in ("centre", "target"):
        fig, axes = plt.subplots(3, 4, figsize=(15, 10), constrained_layout=True)
        for r, (label, color) in enumerate(zip(CLASSES, COLORS)):
            group = data.loc[data.proximity_class.eq(label)]
            for ax, predictor in zip(axes[r], [f"{endpoint}_{c}" for c in SIGNED] + ["atac_raw"]):
                ax.scatter(group[predictor], group.beta, s=3, alpha=.12, color=color, rasterized=True)
                result = table.loc[(table.proximity_class == label) & (table.predictor == predictor) & (table["mode"] == "signed")].iloc[0]
                ax.set_xscale("symlog", linthresh=1e-4)
                ax.xaxis.get_major_locator().set_params(numticks=5)
                ax.tick_params(axis="x", labelsize=8)
                ax.axhline(0, color="grey", lw=.6)
                ax.axvline(0, color="grey", lw=.6)
                ax.set(xlabel=predictor, ylabel="Signed caQTL beta",
                       title=f"{label}\nR={result.pearson:.3f}; rho={result.spearman:.3f}")
        role = "Primary local endpoint: standard centre mask" if endpoint == "centre" else "Secondary local endpoint: experimental-peak integration"
        fig.suptitle(role)
        name = "signed_effect_concordance" if endpoint == "target" else "signed_effect_concordance_centre"
        save_figure(fig, output, name)

    for metric, display in (("spearman", "Spearman rho"), ("pearson", "Pearson R")):
        fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
        for r, mode in enumerate(("signed", "magnitude")):
            for ax, label in zip(axes[r], CLASSES):
                subset = table.loc[(table.proximity_class == label) & (table["mode"] == mode)].iloc[::-1]
                y = np.arange(len(subset))
                ax.hlines(y, subset[f"{metric}_ci_low"], subset[f"{metric}_ci_high"], color="grey")
                colors = [COLORS[2] if p.startswith("atac_") else COLORS[0] if p.startswith("target_") else COLORS[1] for p in subset.predictor]
                ax.scatter(subset[metric], y, c=colors)
                ax.set_yticks(y, subset.predictor, fontsize=8)
                ax.axvline(0, color="grey", lw=.6)
                ax.set(title=f"{label}: {mode}", xlabel=f"{display} (95% block-bootstrap CI)")
                ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        fig.suptitle("Primary local: TF centre (orange); secondary: TF target (blue); default variant ATAC (red)")
        name = "tf_atac_correlation_comparison" + ("_pearson" if metric == "pearson" else "")
        save_figure(fig, output, name)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    for ax, label in zip(axes, CLASSES):
        subset = table.loc[(table.proximity_class == label) & (table["mode"] == "signed")].iloc[::-1]
        y = np.arange(len(subset))
        ax.hlines(y, subset.direction_agreement_ci_low, subset.direction_agreement_ci_high, color="grey")
        ax.scatter(subset.direction_agreement, y, label="All nonzero predictions", s=22)
        ax.scatter(subset.positive_beta_agreement, y + .15, marker="+", label="Positive beta", s=28)
        ax.scatter(subset.negative_beta_agreement, y - .15, marker="x", label="Negative beta", s=20)
        ax.set_yticks(y, subset.predictor, fontsize=8)
        ax.axvline(.5, color="grey", lw=.6)
        ax.set(title=label, xlabel="Direction agreement", xlim=(0, 1))
    axes[-1].legend(fontsize=7, loc="lower right")
    save_figure(fig, output, "direction_agreement")

    fig, axes = plt.subplots(3, 3, figsize=(13, 10), constrained_layout=True)
    models = ("target_signed_mean", "centre_signed_mean", "atac_raw")
    for r, label in enumerate(CLASSES):
        for ax, predictor in zip(axes[r], models):
            for beta_group in ("all", "positive_beta", "negative_beta"):
                subset = directions.loc[(directions.proximity_class == label) & (directions.predictor == predictor) &
                                        (directions.beta_group == beta_group)]
                ax.plot(subset.coverage, subset.direction_agreement, "o-", label=beta_group)
            ax.axhline(.5, color="grey", lw=.6)
            ax.set(title=f"{label}: {predictor}", xlabel="Fraction with scored direction", ylabel="Direction agreement", ylim=(0, 1), xlim=(0, 1))
    axes[0, -1].legend(fontsize=7)
    save_figure(fig, output, "direction_agreement_vs_coverage")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for ax, label, color in zip(axes, CLASSES, COLORS):
        group = data.loc[data.proximity_class.eq(label)]
        rho = correlation(group.atac_raw, group.target_signed_mean)
        ax.scatter(group.atac_raw, group.target_signed_mean, s=4, alpha=.15, color=color, rasterized=True)
        ax.set_xscale("symlog", linthresh=1e-4)
        ax.set_yscale("symlog", linthresh=1e-4)
        ax.xaxis.get_major_locator().set_params(numticks=5)
        ax.yaxis.get_major_locator().set_params(numticks=5)
        ax.axhline(0, color="grey", lw=.6)
        ax.axvline(0, color="grey", lw=.6)
        ax.set(xlabel="Default variant ATAC raw score", ylabel="Target signed mean TF LFC", title=f"{label}: rho={rho:.3f}")
    save_figure(fig, output, "tf_vs_atac_signed_scores")
    print(table.loc[(table["mode"] == "signed") & table.predictor.isin(["target_signed_mean", "centre_signed_mean", "atac_raw"]),
                    ["proximity_class", "predictor", "pearson", "spearman", "direction_agreement"]].to_string(index=False))
    return data
