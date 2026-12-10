"""Add the AG2 K562 BORIS prediction to the held-out CTCF site table.

Run in caqtl_benchmarking. Rerun with the same paths to resume; use only one
process per output path. The final Parquet is written only after all windows
have been scored.
"""

import argparse
from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import time

import numpy as np
import pandas as pd

from .prepare_sites import HALF, OUT, SEQ_LEN


ROOT = Path(__file__).resolve().parents[3]
CONDITION = 'EFO:0002067'
TRACK = 'EFO:0002067_TF ChIP-seq-encode-CTCFL-single-ended'
STRAND = '.'
MODEL = 'ALL_FOLDS'
SCORE = 'ag2_boris'
KEYS = ['chrom', 'window_start']


def site_means(track, request, centers):
    """Average the exact 512 bp spans using AG2's output origin and bin size."""
    if track is None or track.metadata.empty:
        raise ValueError('AG2 returned no CHIP_TF output')
    meta = track.metadata
    matches = np.flatnonzero(
        meta['name'].eq(TRACK) & meta['strand'].eq(STRAND)
        & meta['biosample_curie'].eq(CONDITION)
    )
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one {TRACK!r} track, found {len(matches)}')
    values = track.values[:, matches[0]]
    resolution = track.resolution
    width = len(values) * resolution
    interval = track.interval
    if interval is None:
        if width != request.width:
            raise ValueError('AG2 returned cropped predictions without output coordinates')
        interval = request
    if (resolution < 1 or interval.chromosome != request.chromosome
            or not request.start <= interval.start < interval.end <= request.end
            or width != interval.width):
        raise ValueError(f'Invalid AG2 prediction coordinates: {interval}, bin size {resolution}')

    left = np.asarray(centers) - HALF - interval.start
    right = left + 2 * HALF
    if left.min() < 0 or right.max() > width:
        raise ValueError('A 512 bp site interval falls outside the AG2 output')
    bins = left[:, None] // resolution + np.arange((2 * HALF - 1) // resolution + 2)
    weights = (np.minimum((bins + 1) * resolution, right[:, None])
               - np.maximum(bins * resolution, left[:, None])).clip(min=0)
    signal = np.where(weights > 0, values[bins.clip(max=len(values) - 1)], 0)
    scores = (signal * weights).sum(axis=1) / (2 * HALF)
    if not np.isfinite(scores).all():
        raise ValueError('AG2 returned a non-finite site score')
    return scores


def score_windows(sites, checkpoint, predict, delay):
    """Commit each complete window atomically and return scores in input row order."""
    windows = sites.groupby(KEYS).indices
    if not windows or sites[[*KEYS, 'center']].isna().to_numpy().any():
        raise ValueError('Expected nonempty sites with complete window and center coordinates')
    fingerprint = hashlib.sha256(repr((1, MODEL, CONDITION, TRACK, STRAND, SEQ_LEN, HALF)).encode())
    fingerprint.update(pd.util.hash_pandas_object(sites[[*KEYS, 'center']], index=False).to_numpy().tobytes())
    run_id = fingerprint.hexdigest()
    scores = np.full(len(sites), np.nan)

    with closing(sqlite3.connect(checkpoint)) as db:
        with db:
            db.execute('CREATE TABLE IF NOT EXISTS run (id TEXT PRIMARY KEY)')
            db.execute('CREATE TABLE IF NOT EXISTS windows ('
                       'chrom TEXT, start INTEGER, scores TEXT NOT NULL, PRIMARY KEY (chrom, start))')
            saved = db.execute('SELECT id FROM run').fetchone()
            if saved is None:
                db.execute('INSERT INTO run VALUES (?)', (run_id,))
            elif saved != (run_id,):
                raise ValueError(f'{checkpoint} belongs to different site coordinates or query settings; '
                                 'use a new --output path')
        cached = {(chrom, start): json.loads(values)
                  for chrom, start, values in db.execute('SELECT chrom, start, scores FROM windows')}
        print(f'{len(cached):,}/{len(windows):,} windows already checkpointed', flush=True)
        for (chrom, start), rows in windows.items():
            key = (chrom, int(start))
            if key not in cached:
                print(f'[{len(cached) + 1:,}/{len(windows):,}] {chrom}:{start}-{start + SEQ_LEN}', flush=True)
                values = predict(*key, sites['center'].iloc[rows].to_numpy())
                with db:
                    db.execute('INSERT INTO windows VALUES (?, ?, ?)',
                               (*key, json.dumps(values.tolist(), allow_nan=False)))
                cached[key] = values
                if delay and len(cached) < len(windows):
                    time.sleep(delay)
            scores[rows] = cached[key]
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sites', type=Path, default=OUT / 'scored_sites.parquet')
    parser.add_argument('--output', type=Path, default=OUT / 'scored_sites_ag2.parquet')
    parser.add_argument('--delay', type=float, default=1.0,
                        help='Seconds between successful API requests (default: 1)')
    args = parser.parse_args()
    if not math.isfinite(args.delay) or args.delay < 0:
        parser.error('--delay must be finite and nonnegative')
    checkpoint = args.output.with_name(args.output.name + '.checkpoint.sqlite3')
    temporary = args.output.with_name('.tmp-' + args.output.name)
    if args.sites.resolve() in {p.resolve() for p in (args.output, checkpoint, temporary)}:
        parser.error('--output and its sidecar paths must differ from --sites')

    import grpc
    from alphagenome.data import genome
    from alphagenome.models.v2 import dna_client
    from dotenv import load_dotenv

    sites = pd.read_parquet(args.sites)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    client = None

    def predict(chrom, start, centers):
        nonlocal client
        if client is None:
            load_dotenv(ROOT / '.env')
            api_key = os.getenv('ALPHAGENOME_API_KEY') or os.getenv('ALPHA_GENOME_API_KEY')
            if not api_key:
                parser.error('Set ALPHAGENOME_API_KEY in the environment or repo .env')
            client = dna_client.create(api_key, model_version=dna_client.ModelVersion[MODEL], timeout=30)
        interval = genome.Interval(chrom, start, start + SEQ_LEN)
        result = client.predict_interval(interval, condition=CONDITION,
                                         requested_outputs=[dna_client.OutputType.CHIP_TF])
        return site_means(result.chip_tf, interval, centers)

    try:
        sites[SCORE] = score_windows(sites, checkpoint, predict, args.delay)
    except (grpc.RpcError, KeyboardInterrupt) as error:
        detail = f'{error.code().name}: {error.details()}' if isinstance(error, grpc.RpcError) else 'Interrupted'
        raise SystemExit(f'{detail}\nRerun with the same --output to resume from {checkpoint}') from None

    sites.to_parquet(temporary, index=False)
    temporary.replace(args.output)
    print(f'Wrote {len(sites):,} sites to {args.output}', flush=True)


if __name__ == '__main__':
    main()
