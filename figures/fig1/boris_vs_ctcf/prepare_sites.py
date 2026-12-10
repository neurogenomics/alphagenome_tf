"""Build the held-out K562 CTCF site table from deposited ChIP-seq data."""

import argparse
import gzip
from importlib.metadata import version
from itertools import groupby
from pathlib import Path
import re

import numpy as np
import pandas as pd


DATA = Path('data/boris_vs_ctcf')
OUT = Path('figures/fig1/boris_vs_ctcf/results')
HALF = 256
BIN = 128
SEQ_LEN = 1_048_576
CENTRAL_HALF = 196_608 // 2
PWM_ID = 'MA0139.2'
BASE_INDEX = np.full(256, 4, dtype=np.uint8)
BASE_INDEX[list(b'ACGT')] = np.arange(4)


def read_bed(path):
    return pd.read_csv(path, sep='\t', header=None, usecols=[0, 1, 2],
                       names=['chrom', 'start', 'end']).sort_values(['chrom', 'start', 'end'])


def overlaps(start, end, other):
    if other.empty:
        return np.zeros(len(start), dtype=bool)
    ends = np.maximum.accumulate(other.end.to_numpy())
    i = np.searchsorted(other.start, end, side='left') - 1
    return (i >= 0) & (ends[np.maximum(i, 0)] > np.asarray(start))


def load_test_windows():
    from alphagenome_ft.finetune.data import prepare_intervals_from_fold

    splits = prepare_intervals_from_fold(fold=3, window_size=SEQ_LEN, organism='HOMO_SAPIENS')
    print(f'alphagenome-ft {version("alphagenome-ft")}, fold 3: '
          + ', '.join(f'{len(intervals):,} {name}' for name, intervals in splits.items()),
          flush=True)
    frames = {
        name: pd.DataFrame(
            [(iv.chromosome, iv.start, iv.end) for iv in splits[name]],
            columns=['chrom', 'start', 'end'],
        ).sort_values(['chrom', 'start', 'end'])
        for name in ('train', 'test')
    }
    windows = frames['test']
    if windows.empty or not (windows.end - windows.start).eq(SEQ_LEN).all():
        raise ValueError(f'Expected non-empty test split with {SEQ_LEN}-bp windows')
    train = frames['train']
    for chrom, group in windows.groupby('chrom'):
        if overlaps(group.start, group.end, train[train.chrom == chrom]).any():
            raise ValueError(f'Reconstructed training and test windows overlap on {chrom}')
    return windows


def wig_chromosomes(path, wanted):
    with gzip.open(path, 'rt') as handle:
        lines = (line for line in handle if line.strip() and not line.startswith(('#', 'track', 'browser')))
        chrom = None
        for header, block in groupby(lines, key=lambda line: line.startswith('variableStep')):
            if header:
                for line in block:
                    fields = dict(token.split('=') for token in line.split()[1:])
                    chrom = fields['chrom']
                    if fields.get('span') != '10':
                        raise ValueError(f'Expected 10 bp WIG bins: {line.strip()}')
            elif chrom in wanted:
                data = np.loadtxt(block, ndmin=2)
                yield chrom, data[:, 0].astype(np.int64) - 1, data[:, 1]


def peak_signal(start, end, positions, signal):
    # WIG positions are converted to zero-based bin starts before this call.
    lo, hi = np.searchsorted(positions, [start, end])
    if lo == hi:
        return None
    values = signal[lo:hi]
    centers = np.minimum(positions[lo:hi] + 5, end - 1)
    hits = np.flatnonzero(values == values.max())
    center = int(centers[hits[np.argmin(abs(centers[hits] - (start + end) // 2))]])
    left, right = center - HALF, center + HALF
    lo, hi = np.searchsorted(positions, [left - 9, right])
    pos = positions[lo:hi]
    weights = np.minimum(pos + 10, right) - np.maximum(pos, left)
    return center, float(weights @ signal[lo:hi] / (2 * HALF))


def load_pwm(path):
    with path.open() as handle:
        for line in handle:
            if line.split()[:2] == ['MOTIF', PWM_ID]:
                width = int(re.search(r'\bw=\s*(\d+)', next(handle))[1])
                ppm = np.array([next(handle).split() for _ in range(width)], dtype=float)
                ppm += 1e-4
                return np.log2(4 * ppm / ppm.sum(axis=1, keepdims=True))
    raise ValueError(f'{PWM_ID} not found in {path}')


def motif_features(sequence, pwm):
    bases = BASE_INDEX[np.frombuffer(sequence.upper().encode('ascii'), dtype=np.uint8)]
    words = np.lib.stride_tricks.sliding_window_view(bases, len(pwm))
    rows = np.arange(len(pwm))
    words_clipped = words.clip(max=3)
    scores = np.stack([p[rows, words_clipped].sum(axis=1) for p in (pwm, pwm[::-1, ::-1])])
    scores[:, (words == 4).any(axis=1)] = -np.inf
    strand, first = np.unravel_index(scores.argmax(), scores.shape)
    best = scores[strand, first]
    scores[:, max(0, first - len(pwm) + 1):first + len(pwm)] = -np.inf
    strand2, second = np.unravel_index(scores.argmax(), scores.shape)
    if not np.isfinite(scores[strand2, second]):
        return None
    if first > second:
        strand, strand2 = strand2, strand
    orientation = ('tandem' if strand == strand2 else 'convergent' if strand == 0 else 'divergent')
    return best, scores.max(), abs(first - second), orientation


def prepare(args):
    import pyBigWig
    import pysam
    from pyliftover import LiftOver

    ctcf = read_bed(DATA / 'GSM1817654_K562_CTCF_NarrowPeaks.bed.gz')
    boris = read_bed(DATA / 'GSM1817655_K562_BORIS_NarrowPeaks.bed.gz')
    windows = load_test_windows()
    centers = {c: g.start.sort_values().to_numpy() + SEQ_LEN // 2
               for c, g in windows.groupby('chrom')}
    lift = LiftOver(str(args.chain))
    pwm = load_pwm(args.motifs)
    blacklist = read_bed(args.blacklist) if args.blacklist else None
    ctcf_groups = dict(tuple(ctcf.groupby('chrom')))
    boris_groups = dict(tuple(boris.groupby('chrom')))
    print(f'{len(ctcf):,} CTCF peaks, {len(boris):,} BORIS peaks, {len(windows):,} test windows', flush=True)
    rows = []
    with pysam.FastaFile(str(args.genome)) as fasta, pyBigWig.open(str(args.atac)) as atac:
        atac_sizes = atac.chroms()
        for chrom, pos, values in wig_chromosomes(
                DATA / 'GSM1817654_K562_CTCF.wig.gz', ctcf_groups):
            peaks = ctcf_groups[chrom]
            labels = overlaps(peaks.start, peaks.end, boris_groups.get(chrom, boris.iloc[:0]))
            for (start, end), label in zip(zip(peaks.start, peaks.end), labels):
                signal = peak_signal(start, end, pos, values)
                if signal is None:
                    continue
                summit, ctcf_mean = signal
                mapped = lift.convert_coordinate(chrom, summit)
                if len(mapped or ()) != 1:
                    continue
                c, p, _, _ = mapped[0]
                if c not in centers or c not in atac_sizes:
                    continue
                if atac_sizes[c] != fasta.get_reference_length(c):
                    raise ValueError(f'ATAC and FASTA chromosome lengths disagree for {c}')
                cc = centers[c]
                i = int(np.searchsorted(cc, p))
                candidates = cc[max(0, i - 1):i + 1]
                middle = int(candidates[np.argmin(abs(candidates - p))])
                if abs(p - middle) + HALF > CENTRAL_HALF:
                    continue
                left, right = p - HALF, p + HALF
                features = motif_features(fasta.fetch(c, p - 100, p + 100), pwm)
                if features is None:
                    continue
                atac_mean = np.nan_to_num(atac.values(c, left, right, numpy=True), nan=0).mean()
                rows.append((chrom, start, end, summit, c, p, middle - SEQ_LEN // 2,
                             int(label), ctcf_mean, atac_mean, end - start, *features))
            print(f'{chrom}: {len(rows):,} eligible sites so far', flush=True)
    sites = pd.DataFrame(rows, columns=[
        'chrom_hg19', 'start_hg19', 'end_hg19', 'center_hg19', 'chrom', 'center',
        'window_start', 'boris_peak', 'ctcf_signal', 'atac_signal', 'peak_width',
        'motif_best', 'motif_second', 'motif_spacing', 'motif_orientation',
    ])
    if blacklist is not None:
        for chrom, g in sites.groupby('chrom'):
            mask = overlaps(g.center - HALF, g.center + HALF, blacklist[blacklist.chrom == chrom])
            sites = sites.drop(g.index[mask])
    if sites.boris_peak.nunique() != 2:
        raise ValueError('Need both BORIS-positive and BORIS-negative sites in the eligible windows.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sites.to_parquet(args.output, index=False)
    print(f'{args.output}: {len(sites):,} sites, {sites.boris_peak.sum():,} with a BORIS peak, '
          f'{len(sites[["chrom", "window_start"]].drop_duplicates()):,} inference windows')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--genome', type=Path, default=Path('data/hg38.fa'))
    parser.add_argument('--chain', type=Path, default=Path('data/hg19ToHg38.over.chain.gz'))
    parser.add_argument('--atac', type=Path, default=DATA / 'GSE170378_ENCFF102ARJ_fold_change_over_control_GRCh38.bigWig')
    parser.add_argument('--motifs', type=Path, default=Path('data/jaspar/JASPAR2026_CORE_vertebrates_non-redundant_pfms_meme.txt'))
    parser.add_argument('--blacklist', type=Path, help='Optional hg38 BED of excluded regions')
    parser.add_argument('--output', type=Path, default=OUT / 'sites.parquet')
    prepare(parser.parse_args())


if __name__ == '__main__':
    main()
