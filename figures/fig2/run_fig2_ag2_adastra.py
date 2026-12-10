"""Score ADASTRA CLTF with the default AlphaGenome 2 CHIP_TF variant scorer.

Run with the caqtl_benchmarking notebook environment (v2 SDK, pandas, pyarrow,
python-dotenv). Reads the API key from the environment or the repo's .env.
Rerun with the same labels, selection, and output path to resume automatically.
Only run one process per output path.
"""

import argparse
import hashlib
import os
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
CONDITIONS = {'HepG2': 'EFO:0001187', 'K562': 'EFO:0002067'}
ALLELE = ['chrom', 'pos', 'ref', 'alt']
DEFAULT_OUTPUT = ROOT / 'results/benchmarks/ag2_adastra_cltf.csv'


def save_atomically(frame, path, *, parquet=False):
  temporary = path.with_name('.tmp-' + path.name)
  if parquet:
    frame.to_parquet(temporary, index=False)
  else:
    frame.to_csv(temporary, index=False)
  temporary.replace(path)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--labels', type=Path,
                      default=ROOT / 'results/benchmarks/benchmark_labels.parquet')
  parser.add_argument('--output', type=Path,
                      help=f'Output CSV (full-run default: {DEFAULT_OUTPUT})')
  parser.add_argument('--batch-size', type=int, default=32)
  parser.add_argument('--max-workers', type=int, default=1)
  parser.add_argument('--cell-line', choices=CONDITIONS)
  parser.add_argument('--limit', type=int, help='Maximum unique alleles per cell line')
  args = parser.parse_args()
  if (min(args.batch_size, args.max_workers) < 1
      or (args.limit is not None and args.limit < 1)):
    parser.error('batch size, max workers and limit must be positive')
  if (args.limit is not None or args.cell_line) and args.output is None:
    parser.error('specify --output for a subset run')
  args.output = args.output or DEFAULT_OUTPUT
  if args.output.resolve() == args.labels.resolve():
    parser.error('--output must differ from --labels')

  from alphagenome import colab_utils
  from alphagenome.data import genome
  from alphagenome.models.v2 import dna_client, variant_scorers
  from dotenv import load_dotenv
  import grpc

  labels = pd.read_parquet(args.labels, filters=[('benchmark', '==', 'adastra_cltf')])
  if args.cell_line:
    labels = labels.loc[labels['cell_line'] == args.cell_line]
  if labels.empty:
    parser.error('no ADASTRA CLTF rows for the selected cell lines')
  labels = labels.copy()
  labels['_tf'] = labels['target_tf'].str.upper()

  checkpoint = args.output.with_name(args.output.name + '.partial.parquet')
  fingerprint = hashlib.sha256(
      pd.util.hash_pandas_object(labels, index=False).to_numpy().tobytes()
  )
  fingerprint.update(repr((args.limit, CONDITIONS, 'CHIP_TF_1MB_v1')).encode())
  run_id = fingerprint.hexdigest()
  saved = None
  completed = set()
  if checkpoint.exists():
    saved = pd.read_parquet(checkpoint)
    if set(saved.pop('_run_id')) != {run_id}:
      parser.error(f'{checkpoint} belongs to a different benchmark selection; '
                   'use a different --output path')
    completed = set(saved[['cell_line', *ALLELE]].itertuples(index=False, name=None))
    print(f'Resuming from {len(completed):,} saved allele-cell pairs', flush=True)

  args.output.parent.mkdir(parents=True, exist_ok=True)
  model = None
  scorer = variant_scorers.RECOMMENDED_VARIANT_SCORERS['CHIP_TF']
  for cell_line, rows in labels.groupby('cell_line', observed=True, sort=False):
    condition = CONDITIONS[cell_line]
    alleles = rows[ALLELE].drop_duplicates()
    if args.limit is not None:
      alleles = alleles.head(args.limit)
    pending = alleles.loc[
        [(cell_line, *key) not in completed
         for key in alleles.itertuples(index=False, name=None)]
    ]
    print(f'{cell_line}: {len(pending):,}/{len(alleles):,} alleles remaining', flush=True)
    for start in range(0, len(pending), args.batch_size):
      batch = pending.iloc[start:start + args.batch_size].copy()
      variants = [genome.Variant(chrom, int(pos), ref, alt)
                  for chrom, pos, ref, alt in batch.itertuples(index=False, name=None)]
      batch['variant_id'] = list(map(str, variants))
      if model is None:
        load_dotenv(ROOT / '.env')
        api_key = os.getenv('ALPHA_GENOME_API_KEY') or os.getenv('ALPHAGENOME_API_KEY')
        model = dna_client.create(api_key or colab_utils.get_api_key())
      try:
        scores = model.score_variants(
            intervals=[v.reference_interval.resize(dna_client.SEQUENCE_LENGTH_1MB)
                       for v in variants],
            variants=variants,
            variant_scorers=[scorer],
            conditions=[condition] * len(variants),
            max_workers=args.max_workers,
        )
      except grpc.RpcError as error:
        raise SystemExit(
            f'AlphaGenome API returned {error.code().name}: {error.details()}\n'
            f'{len(completed):,} allele-cell pairs saved. Rerun with the same '
            'output path to resume; the failed batch will be scored again.'
        ) from None
      tidy = variant_scorers.tidy_scores(scores)
      if tidy is None:
        raise RuntimeError(f'{cell_line}: API returned no scores')
      tidy['variant_id'] = tidy['variant_id'].map(str)
      if set(tidy['variant_id']) != set(batch['variant_id']):
        raise RuntimeError(f'{cell_line}: API scores do not match the requested alleles')
      tidy['_tf'] = tidy['transcription_factor'].str.upper()
      matched = rows.merge(batch, on=ALLELE, validate='many_to_one').merge(
          tidy[['variant_id', '_tf', 'track_name', 'imputation_mode', 'raw_score']],
          on=['variant_id', '_tf'], how='left',
      )
      # Keep separate assay channels and retain labels with no matching TF track.
      matched = matched.drop(columns='_tf').assign(condition=condition)
      saved = matched if saved is None else pd.concat([saved, matched], ignore_index=True)
      save_atomically(saved.assign(_run_id=run_id), checkpoint, parquet=True)
      completed.update((cell_line, *key) for key in batch[ALLELE].itertuples(
          index=False, name=None
      ))
      print(f'Checkpointed {len(completed):,} allele-cell pairs', flush=True)

  output = saved.sort_values(['benchmark_row', 'track_name'])
  save_atomically(output, args.output)
  missing = output.loc[output['track_name'].isna(), 'benchmark_row'].nunique()
  print(f'Wrote {len(output):,} rows to {args.output} ({missing:,} labels without a TF track)')


if __name__ == '__main__':
  main()
