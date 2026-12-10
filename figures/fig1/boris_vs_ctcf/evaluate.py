"""Can the AG-TF BORIS track tell BORIS-bound CTCF sites from CTCF-only sites?

Classification task: each K562 CTCF site in the AG-TF test windows is labelled 1
if it overlaps a measured BORIS peak. Two analyses, both scored by AUROC:

1. Raw tracks: each track's site value is used directly as the score (no fitting).
2. Adjusted: out-of-fold logistic regressions on measured controls (CTCF, ATAC,
   peak width, motif features), with and without the AG-TF predictions. Folds
   group whole chromosomes, so no site is scored by a model fitted on its own
   chromosome.

95% intervals resample whole chromosomes with replacement while holding the
scores fixed, because nearby sites are not independent.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from alphagenome_tf.visualisation.style import apply_plot_style, palette


OUT = Path('figures/fig1/boris_vs_ctcf/results')
PREDICTED = ('ag1_ctcf', 'agtf_ctcf', 'agtf_boris')

RAW = {  # label: column
    'AG-TF BORIS': 'agtf_boris',
    'Measured ATAC': 'atac_signal',
    'Measured CTCF': 'ctcf_signal',
    'AG-TF CTCF': 'agtf_ctcf',
    'AG1 CTCF': 'ag1_ctcf',
}
CONTROLS = 'Controls (measured CTCF, ATAC, width, motifs)'
ADJUSTED = {  # label: predicted tracks added to the controls
    'Controls + AG-TF CTCF and BORIS': ['agtf_ctcf', 'agtf_boris'],
    'Controls + AG-TF CTCF': ['agtf_ctcf'],
    'Controls + AG1 CTCF': ['ag1_ctcf'],
    CONTROLS: [],
}
WITHOUT_BORIS, WITH_BORIS = 'Controls + AG-TF CTCF', 'Controls + AG-TF CTCF and BORIS'
WITH_AG2 = 'Controls + AG-TF CTCF and AG2 BORIS'


def features(sites):
    signal = ['ctcf_signal', 'atac_signal', 'peak_width', *PREDICTED]
    return pd.concat([
        np.log1p(sites[signal].clip(lower=0)),
        sites[['motif_best', 'motif_second', 'motif_spacing']],
        pd.get_dummies(sites.motif_orientation, dtype=float),
    ], axis=1)


def out_of_fold(x, y, splits):
    pred = np.empty(len(y))
    for train, test in splits:
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(x[train], y[train])
        pred[test] = model.predict_proba(x[test])[:, 1]
    return pred


def chromosome_weights(group, n_chrom, y, replicates, seed=42):
    """Per-site weights for each chromosome-bootstrap replicate with both classes."""
    rng = np.random.default_rng(seed)
    weights = []
    for _ in range(replicates):
        w = np.bincount(rng.integers(n_chrom, size=n_chrom), minlength=n_chrom)[group]
        if len(set(y[w > 0])) == 2:
            weights.append(w)
    return weights


def interval(stat, weights):
    if not weights:
        return np.nan, np.nan
    return tuple(np.quantile([stat(w) for w in weights], [0.025, 0.975]))


def summarise(scores, y, weights):
    rows = []
    for name, score in scores.items():
        lo, hi = interval(lambda w: roc_auc_score(y, score, sample_weight=w), weights)
        rows.append({'score': name, 'auroc': roc_auc_score(y, score), 'lower_95': lo, 'upper_95': hi,
                     'auprc': average_precision_score(y, score)})
    return pd.DataFrame(rows)


def plot(raw, y, output_prefix):
    """ROC curves for the raw tracks."""
    apply_plot_style()
    colours = {
        'AG-TF BORIS': palette['blue'],
        'AG2 BORIS': palette['sky_blue'],
        'Measured ATAC': palette['purple'],
        'Measured CTCF': palette['orange'],
        'AG-TF CTCF': palette['vermillion'],
        'AG1 CTCF': palette['bluish_green'],
    }
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot([0, 1], [0, 1], color=palette['light_grey'], linewidth=0.8, zorder=0)
    for name, score in sorted(raw.items(), key=lambda item: -roc_auc_score(y, item[1])):
        fpr, tpr, _ = roc_curve(y, score)
        ax.plot(fpr, tpr, color=colours[name], linewidth=1.2,
                label=f'{name} ({roc_auc_score(y, score):.2f})')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel('False positive rate')
    ax.set_ylabel('True positive rate')
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title('BORIS binding classification')
    # Legend flush with the right edge, raised slightly off the x axis.
    ax.legend(loc='lower right', bbox_to_anchor=(1.15, -0.02),
              frameon=False, fontsize=10, title='AUROC', title_fontsize=10,
              handlelength=1.5)
    fig.tight_layout()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('.pdf', '.png', '.svg'):
        fig.savefig(output_prefix.with_suffix(suffix), dpi=300)
    plt.close(fig)


def plot_adjusted(adjusted_table, output_prefix):
    """Out-of-fold AUROCs with per-model chromosome-bootstrap intervals."""
    apply_plot_style()
    rows = [
        (CONTROLS, 'Baseline', 'grey'),
        ('Controls + AG1 CTCF', 'Baseline + AG1 CTCF', 'bluish_green'),
        (WITHOUT_BORIS, 'Baseline + AG-TF CTCF', 'vermillion'),
        (WITH_BORIS, 'Baseline + AG-TF CTCF + AG-TF BORIS', 'blue'),
    ]
    scores = adjusted_table.set_index('score')
    if WITH_AG2 in scores.index:
        rows.append((WITH_AG2, 'Baseline + AG-TF CTCF + AG2 BORIS', 'sky_blue'))
    fig, ax = plt.subplots(figsize=(6, 3))
    for row, (key, label, colour) in enumerate(rows):
        score = scores.loc[key]
        color = palette[colour]
        if np.isfinite([score.lower_95, score.upper_95]).all():
            ax.hlines(row, score.lower_95, score.upper_95, color=color, linewidth=1.4)
        ax.plot(score.auroc, row, marker='o', linestyle='none', color=color,
                markersize=5, label=label, zorder=3)

    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks([])
    ax.spines[['left', 'top', 'right']].set_visible(False)
    ax.margins(x=0.08)
    ax.set_xlabel('AUROC')
    ax.legend(loc='upper right', frameon=False, fontsize=11)
    fig.tight_layout()
    for suffix in ('.pdf', '.png', '.svg'):
        fig.savefig(output_prefix.with_suffix(suffix), dpi=300)
    plt.close(fig)


def evaluate(sites, out, bootstrap=1000):
    sites = sites.sort_values(['chrom', 'center', 'start_hg19', 'end_hg19']).reset_index(drop=True)
    y = sites.boris_peak.to_numpy()
    chrom, group = np.unique(sites.chrom, return_inverse=True)
    if len(chrom) < 3 or set(y) != {0, 1}:
        raise ValueError('Evaluation needs at least three chromosomes and both BORIS classes')
    x = features(sites)
    controls = [c for c in x if c not in PREDICTED]
    splits = list(GroupKFold(n_splits=min(5, len(chrom))).split(x, y, group))
    weights = chromosome_weights(group, len(chrom), y, bootstrap)

    raw = {name: sites[col].to_numpy() for name, col in RAW.items()}
    if 'ag2_boris' in sites:
        if not np.isfinite(sites['ag2_boris']).all():
            raise ValueError('AG2 BORIS comparison requires scores for all sites')
        raw['AG2 BORIS'] = sites['ag2_boris'].to_numpy()
    adjusted = {name: out_of_fold(x[controls + tracks].to_numpy(), y, splits)
                for name, tracks in ADJUSTED.items()}
    if 'ag2_boris' in sites:
        ag2_features = x[controls + ['agtf_ctcf']].assign(ag2_boris=np.log1p(sites.ag2_boris.clip(lower=0)))
        adjusted[WITH_AG2] = out_of_fold(ag2_features.to_numpy(), y, splits)

    raw_table, adjusted_table = summarise(raw, y, weights), summarise(adjusted, y, weights)
    base, both = adjusted[WITHOUT_BORIS], adjusted[WITH_BORIS]

    def gain(w=None):
        return roc_auc_score(y, both, sample_weight=w) - roc_auc_score(y, base, sample_weight=w)

    lo, hi = interval(gain, weights)
    added = pd.DataFrame([{'auroc_without_boris': roc_auc_score(y, base),
                           'auroc_with_boris': roc_auc_score(y, both),
                           'difference': gain(), 'lower_95': lo, 'upper_95': hi,
                           'bootstrap_replicates': len(weights)}])
    # Robustness: the gain with each chromosome left out in turn (scores held fixed).
    dropped = []
    for c in chrom:
        keep = sites.chrom.to_numpy() != c
        if len(set(y[keep])) == 2:
            dropped.append({'chromosome_left_out': c, 'sites_left_out': int((~keep).sum()),
                            'difference': roc_auc_score(y[keep], both[keep])
                            - roc_auc_score(y[keep], base[keep])})
    dropped = pd.DataFrame(dropped).sort_values('sites_left_out', ascending=False)

    out.mkdir(parents=True, exist_ok=True)
    raw_table.to_csv(out / 'auroc_raw.csv', index=False)
    adjusted_table.to_csv(out / 'auroc_adjusted.csv', index=False)
    added.to_csv(out / 'added_boris.csv', index=False)
    dropped.to_csv(out / 'added_boris_leave_one_chromosome_out.csv', index=False)
    plot(raw, y, out / 'roc_curves')
    plot_adjusted(adjusted_table, out / 'auroc_adjusted')

    fmt = {'auroc': '{:.3f}'.format, 'lower_95': '{:.3f}'.format,
           'upper_95': '{:.3f}'.format, 'auprc': '{:.3f}'.format}
    print(f'{len(y):,} CTCF sites, {y.sum():,} with a BORIS peak ({y.mean():.1%}; '
          f'AUPRC chance level); {len(chrom)} chromosomes')
    print('\nRaw tracks\n' + raw_table.to_string(index=False, formatters=fmt))
    print('\nAdjusted (out-of-fold)\n' + adjusted_table.to_string(index=False, formatters=fmt))
    print(f'\nAdding BORIS: AUROC {gain():+.3f} (95% chromosome-bootstrap interval {lo:+.3f} to {hi:+.3f}); '
          f'leaving out one chromosome gives {dropped.difference.min():+.3f} to {dropped.difference.max():+.3f}')


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sites', type=Path, default=OUT / 'scored_sites.parquet')
    parser.add_argument('--out-dir', type=Path, default=OUT)
    parser.add_argument('--bootstrap', type=int, default=1000)
    args = parser.parse_args(argv)
    if args.bootstrap < 0:
        parser.error('--bootstrap must be nonnegative')
    evaluate(pd.read_parquet(args.sites), args.out_dir, args.bootstrap)


if __name__ == '__main__':
    main()
