"""Compare nonlocal TF and ATAC target scores on own and matched subsets."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from figures.fig4.analysis_lib.plot_benchmark import ROOT, COLORS, save_figure
from figures.fig4.analysis_lib.retained_fraction import FRACTIONS, METRICS, subset_statistics
from alphagenome_tf.visualisation.style import apply_plot_style


DEFAULT_SCORES = ROOT / "results/distal_caqtl_benchmark/base_atac/0_end_base_atac_hepg2_target_peak_lfc.csv"
MODELS = ("target_signed_max", "target_atac", "atac_raw")
LABELS = ("Target TF (signed maximum)", "Target-peak ATAC", "Default variant ATAC")
SCENARIOS = [(selector, predictor) for selector in MODELS[:2] for predictor in MODELS] + [("atac_raw", "atac_raw")]


def join_target_atac(data, path):
    pairs = data.loc[data.proximity_class.isin(["proximal", "distal"])].copy()
    scores = pd.read_csv(path)
    keys = ["variant_id", "peak_id"]
    if pairs.empty or pairs.duplicated(keys).any() or scores.duplicated(keys).any():
        raise ValueError("Expected unique nonempty nonlocal variant-peak pairs")
    merged = pairs.merge(scores, on=keys, how="outer", validate="one_to_one",
                         suffixes=("", "_atac"), indicator=True)
    if not merged._merge.eq("both").all():
        raise ValueError("Target ATAC must cover exactly the nonlocal TF pairs")
    for column in ("peak_chr", "peak_start", "peak_end", "proximity_class"):
        if not merged[column].eq(merged[f"{column}_atac"]).all():
            raise ValueError(f"Target ATAC coordinate/class mismatch: {column}")
    merged["target_atac"] = merged.track_0
    if not np.isfinite(merged[["beta", *MODELS]].to_numpy()).all():
        raise ValueError("Nonfinite beta or prediction")
    if merged.block_id.isna().any() or merged.groupby("variant_id").block_id.nunique().gt(1).any():
        raise ValueError("Invalid variant genomic blocks")
    return merged[[*pairs.columns, "target_atac"]]


def selected_statistics(beta, selection_scores, prediction, fraction):
    threshold = np.quantile(np.abs(selection_scores), 1 - fraction)
    selected = np.abs(selection_scores) >= threshold
    result = subset_statistics(beta[selected], prediction[selected], 1.)
    result.update(abs_score_threshold=threshold, actual_retained_fraction=float(selected.mean()))
    return result, selected


def nonlocal_table(data, replicates=500, seed=42):
    if replicates < 0:
        raise ValueError("Bootstrap replicates must be nonnegative")
    rng = np.random.default_rng(seed)
    rows = []
    for label in ("proximal", "distal"):
        group = data.loc[data.proximity_class.eq(label)]
        if group.empty:
            continue
        beta = group.beta.to_numpy()
        predictions = {model: group[model].to_numpy() for model in MODELS}
        blocks = list(group.groupby("block_id", sort=False).indices.values())
        boot = np.full((replicates, len(SCENARIOS), len(FRACTIONS), len(METRICS)), np.nan)
        for b in range(replicates):
            if len(blocks) < 2:
                break
            indices = np.concatenate([blocks[j] for j in rng.integers(len(blocks), size=len(blocks))])
            for s, (selector, predictor) in enumerate(SCENARIOS):
                for f, fraction in enumerate(FRACTIONS):
                    result, _ = selected_statistics(beta[indices], predictions[selector][indices], predictions[predictor][indices], fraction)
                    boot[b, s, f] = [result[metric] for metric in METRICS]
        for s, (selector, predictor) in enumerate(SCENARIOS):
            reference = SCENARIOS.index((selector, "target_signed_max")) if selector != "atac_raw" else None
            for f, fraction in enumerate(FRACTIONS):
                result, selected = selected_statistics(beta, predictions[selector], predictions[predictor], fraction)
                row = dict(proximity_class=label, selector=selector, predictor=predictor,
                           requested_retained_fraction=fraction, n_pairs=len(group),
                           n_variants=group.variant_id.nunique(), n_blocks=len(blocks),
                           n_retained_variants=group.loc[selected, "variant_id"].nunique(),
                           n_retained_blocks=group.loc[selected, "block_id"].nunique(), **result)
                row["direction_coverage"] = result["n_direction_scored"] / len(group)
                for m, metric in enumerate(METRICS):
                    valid = boot[:, s, f, m][np.isfinite(boot[:, s, f, m])]
                    row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = np.quantile(valid, [.025, .975]) if len(valid) else (np.nan, np.nan)
                    row[f"{metric}_bootstrap_valid"] = len(valid)
                    if reference is not None:
                        ref_predictor = predictions["target_signed_max"]
                        ref_result, _ = selected_statistics(beta, predictions[selector], ref_predictor, fraction)
                        key = f"{metric}_minus_tf"
                        row[key] = result[metric] - ref_result[metric]
                        delta = boot[:, s, f, m] - boot[:, reference, f, m]
                        valid_delta = delta[np.isfinite(delta)]
                        row[f"{key}_ci_low"], row[f"{key}_ci_high"] = np.quantile(valid_delta, [.025, .975]) if len(valid_delta) else (np.nan, np.nan)
                rows.append(row)
    return pd.DataFrame(rows)


def run_nonlocal_atac(data, scores_path, output, replicates=500, seed=42):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    joined = join_target_atac(data, scores_path)
    table = nonlocal_table(joined, replicates, seed)
    table.to_csv(output / "nonlocal_atac_thresholds.csv", index=False)
    # This compact pair table is enough to recreate the comparisons later.
    joined[["variant_id", "peak_id", "proximity_class", "beta", "block_id", *MODELS]].to_csv(
        output / "nonlocal_atac_pairs.csv", index=False)
    apply_plot_style()
    for matched, name in ((False, "nonlocal_atac_own_subsets"), (True, "nonlocal_atac_matched_subsets")):
        fig, axes = plt.subplots(4 if matched else 2, 2, figsize=(12, 13 if matched else 7), constrained_layout=True)
        selectors = MODELS[:2] if matched else (None,)
        for s, selector in enumerate(selectors):
            for c, label in enumerate(("proximal", "distal")):
                for r, metric in enumerate(("pearson", "direction_agreement")):
                    ax = axes[s * 2 + r, c]
                    for predictor, display, color in zip(MODELS, LABELS, (COLORS[0], COLORS[2], COLORS[1])):
                        selected_by = selector or predictor
                        subset = table.loc[(table.proximity_class == label) & (table.predictor == predictor) &
                                           (table.selector == selected_by)].sort_values("actual_retained_fraction")
                        x = subset.actual_retained_fraction.to_numpy()
                        ax.plot(x, subset[metric], "o-", color=color, label=display)
                        ax.fill_between(x, subset[f"{metric}_ci_low"].to_numpy(), subset[f"{metric}_ci_high"].to_numpy(), color=color, alpha=.12)
                    title = f"{label}: " + (f"selected by {selector}" if matched else "each method selects its own pairs")
                    ax.set(title=title, xlabel="Fraction of associations retained", xlim=(0, 1.02),
                           ylabel="Pearson R" if metric == "pearson" else "Direction agreement",
                           ylim=(-.2, 1) if metric == "pearson" else (0, 1))
                    ax.axhline(0 if metric == "pearson" else .5, color="grey", lw=.7)
        axes[0, -1].legend(fontsize=8)
        fig.suptitle("Target TF versus target-peak ATAC; default variant ATAC is supplementary\n95% pointwise cluster-bootstrap intervals; selection repeated within resamples")
        save_figure(fig, output, name)
    metadata_path = Path(scores_path).with_name(Path(scores_path).name.replace("_target_peak_lfc.csv", "_score_metadata.json"))
    metadata = dict(target_atac_scores=str(Path(scores_path).resolve()), n_pairs=len(joined),
                    bootstrap_replicates=replicates, seed=seed, retained_fractions=FRACTIONS,
                    selection="within proximity class; absolute selector score quantile; ties included; reselected per resample",
                    intervals="pointwise 95% percentile 5-Mb cluster bootstrap; not simultaneous bands",
                    paired_differences="predictor minus target TF on the identical selector-defined pairs",
                    zero_handling="zeros retained for correlation; zero score/beta abstain from directional metrics")
    if metadata_path.is_file():
        metadata["target_atac_scoring_metadata"] = json.loads(metadata_path.read_text())
    (output / "nonlocal_atac_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    # Keep a short index rather than adding more overview figures or tables.
    (output / "NONLOCAL_ATAC_INDEX.md").write_text(
        "# Nonlocal TF versus ATAC comparisons\n\n"
        "Start with `nonlocal_atac_own_subsets.png` for independently prioritised pairs, "
        "then `nonlocal_atac_matched_subsets.png` for predictions on identical pairs. "
        "Both also have PDF versions.\n\n"
        "`nonlocal_atac_thresholds.csv` contains all estimates, pointwise confidence intervals, "
        "thresholds and counts. Rows with requested_retained_fraction = 1 give full-sample performance. "
        "`*_minus_tf` columns are predictor minus TF differences on matched pairs, not differences "
        "between independently selected subsets.\n\n"
        "`nonlocal_atac_pairs.csv` contains beta, block IDs, target TF, target ATAC and default ATAC scores "
        "for replotting. `nonlocal_atac_metadata.json` records provenance.\n\n"
        "Older `signed_max_retained_fraction*` outputs compare TF against DEFAULT VARIANT ATAC only; "
        "they do not include the new target-peak ATAC predictions. No older outputs were deleted.\n")
    print(table.loc[table.selector.eq(table.predictor) & table.requested_retained_fraction.isin([1., .1]),
                    ["proximity_class", "predictor", "requested_retained_fraction", "n_retained", "pearson", "pearson_ci_low", "pearson_ci_high", "direction_agreement"]].to_string(index=False))
    return table


def main():
    output = ROOT / "results/distal_caqtl_benchmark/plotting"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-summary", type=Path, default=output / "pair_summary.csv")
    parser.add_argument("--target-atac-scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--output-dir", type=Path, default=output)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap_replicates < 0:
        parser.error("Bootstrap replicates must be nonnegative")
    run_nonlocal_atac(pd.read_csv(args.pair_summary), args.target_atac_scores, args.output_dir, args.bootstrap_replicates, args.seed)


if __name__ == "__main__":
    main()
