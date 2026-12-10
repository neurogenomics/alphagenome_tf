"""Add reference-sequence AG1 and AG-TF scores to the K562 site table."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pysam

from .prepare_sites import BASE_INDEX, BIN, CENTRAL_HALF, HALF, OUT, SEQ_LEN


def window_means(prediction, centers, start):
    """Mean signal over exact 512 bp intervals, weighting partial edge bins."""
    n_bins = prediction.shape[-1]
    excess = SEQ_LEN - n_bins * BIN
    if excess < 0 or excess % (2 * BIN) or n_bins * BIN < 2 * CENTRAL_HALF:
        raise ValueError(f'Unexpected prediction width: {n_bins} bins')
    left = np.asarray(centers) - HALF - (start + excess // 2)
    right = left + 2 * HALF
    if left.min() < 0 or right.max() > n_bins * BIN:
        raise ValueError('A scoring interval falls outside the model output')
    bins = left[:, None] // BIN + np.arange(5)
    weights = (np.minimum((bins + 1) * BIN, right[:, None])
               - np.maximum(bins * BIN, left[:, None])).clip(min=0)
    return (prediction[:, bins.clip(max=n_bins - 1)] * weights).sum(axis=-1).T / (2 * HALF)


def score(predictor, sites, windows, genome, channels):
    result = np.full((len(sites), len(channels)), np.nan, dtype=np.float32)
    one_hot = np.vstack([np.eye(4, dtype=np.float32), np.zeros(4, dtype=np.float32)])
    with pysam.FastaFile(str(genome)) as fasta:
        for i, ((chrom, start), group) in enumerate(windows, 1):
            seq = fasta.fetch(chrom, start, start + SEQ_LEN).upper().encode('ascii')
            if len(seq) != SEQ_LEN:
                raise ValueError(f'Short model input: {chrom}:{start}')
            bases = BASE_INDEX[np.frombuffer(seq, dtype=np.uint8)]
            prediction = np.asarray(predictor.predict(one_hot[bases])[channels], dtype=np.float32)
            result[group.index] = window_means(prediction, group.center, start)
            if i == 1 or i % 25 == 0 or i == len(windows):
                print(f'  scored {i}/{len(windows)} windows', flush=True)
    if not np.isfinite(result).all():
        raise ValueError('Some model scores are missing or not finite')
    return result


def base_scores(args, sites, windows):
    from alphagenome_tf.vep.base import (
        BaseAlphaGenomePredictor, load_base_model, load_base_target_metadata,
    )

    targets = load_base_target_metadata(args.base_targets_csv)
    channels = targets.index[(targets.biosample_name == 'K562') &
                             (targets.transcription_factor == 'CTCF')]
    if len(channels) != 1:
        raise ValueError(f'Expected one AG1 K562 CTCF channel, found {list(channels)}')
    print(f'Scoring AG1 K562 CTCF (channel {channels[0]})', flush=True)
    predictor = BaseAlphaGenomePredictor(load_base_model(args.base_checkpoint), channels.to_numpy())
    return score(predictor, sites, windows, args.genome, [0])[:, 0]


def tf_scores(args, sites, windows):
    from alphagenome_tf.vep.inference import load_predictor_from_checkpoint

    targets = pd.read_csv(args.targets_csv).sort_values('index').reset_index(drop=True)
    channels = []
    for tf in ('CTCF', 'CTCFL'):
        ids = targets.index[(targets.cell_type.str.lower() == 'k562') & (targets.TF == tf)]
        if len(ids) != 1:
            raise ValueError(f'Expected one AG-TF K562 {tf} channel, found {list(ids)}')
        channels.append(int(ids[0]))
    print(f'Scoring AG-TF K562 CTCF and CTCFL (channels {channels})', flush=True)
    predictor = load_predictor_from_checkpoint(
        args.checkpoint_dir, targets_csv=args.targets_csv, head_name=args.head_name,
        seq_length=SEQ_LEN, base_checkpoint_path=args.base_checkpoint,
    )
    return score(predictor, sites, windows, args.genome, channels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sites', type=Path, default=OUT / 'sites.parquet')
    parser.add_argument('--genome', type=Path, default=Path('data/hg38.fa'))
    parser.add_argument('--checkpoint-dir', type=Path, required=True)
    parser.add_argument('--base-checkpoint', type=Path, help='Local AG1 all_folds checkpoint; otherwise use Kaggle')
    parser.add_argument('--head-name', help='Override the AG-TF head name from the checkpoint')
    parser.add_argument('--targets-csv', type=Path, default=Path('data/targets.csv'))
    parser.add_argument('--base-targets-csv', type=Path, default=Path('data/base_alphagenome_targets.csv'))
    parser.add_argument('--output', type=Path, default=OUT / 'scored_sites.parquet')
    parser.add_argument('--max-windows', type=int, help='Score only this many windows for a smoke test')
    args = parser.parse_args()
    if args.max_windows is not None and args.max_windows < 1:
        parser.error('--max-windows must be positive')
    if not args.checkpoint_dir.is_dir():
        parser.error(f'Checkpoint directory not found: {args.checkpoint_dir}')
    if args.base_checkpoint is not None and not args.base_checkpoint.exists():
        parser.error(f'Base checkpoint not found: {args.base_checkpoint}')
    sites = pd.read_parquet(args.sites)
    keys = ['chrom', 'window_start']
    if args.max_windows is not None:
        selected = sites[keys].drop_duplicates().sort_values(keys).iloc[:args.max_windows]
        sites = sites.merge(selected, on=keys, validate='many_to_one')
    windows = list(sites.groupby(keys))
    if not windows:
        raise ValueError('No windows to score')
    import jax

    sites['ag1_ctcf'] = base_scores(args, sites, windows)
    jax.clear_caches()
    sites[['agtf_ctcf', 'agtf_boris']] = tf_scores(args, sites, windows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sites.to_parquet(args.output, index=False)
    print(f'Wrote {len(sites):,} sites to {args.output}')


if __name__ == '__main__':
    main()
