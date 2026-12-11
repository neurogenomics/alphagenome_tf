# Run Variant Benchmarks

Benchmarking runs inference once for each SNP, saving the variant-centred score.

Benchmarks are joined on exact hg38, 1-based `(chrom, pos, ref, alt)` alleles:

- `adastra`: allele-specific binding calls.
- `adastra_cltf`: model-targeted v5.1 allele-specific binding calls, using the
  signed allelic enrichment contrast `es_mean_alt - es_mean_ref`.
- `raqtl`: SuRE raQTLs and source-provided controls.
- `encode_mpra`: ENCODE MPRA emVars and non-emVars.

## Build Labels

The source files belong under `data/benchmarking/`. Building labels also needs
the hg19/hg38 FASTAs, hg19 FAI, and liftover chain.

```bash
python -m alphagenome_tf.scripts.build_benchmark_labels \
  --benchmarking_dir data/benchmarking \
  --output_dir results/benchmarks/labels
```

This writes one Parquet file per benchmark.

## Prepare Benchmark Set

This aims to reduce the need for repeated inference by combining SNPs into a single
VCF for benchmarking so SNPs in multiple benchmarks only need to be run once.
The default selection is all four benchmarks; pass `--benchmarks` to run a subset.
Before writing the VCF, it keeps source-provided raQTL pairs and CLTF positives,
restricts MPRA to reporter-active elements, and keeps ADASTRA positives with one
coverage-matched negative from the same cell line and model split. The negative 
example must also be on the same chromosome within 10 kb and have coverage
within twofold of its positive.

```bash
python -m alphagenome_tf.scripts.prepare_benchmark_set \
  --labels_dir results/benchmarks/labels \
  --output_dir results/benchmarks \
  --fai data/hg38.fa.fai \
  --fold 3 \
  --seed 0
```

Outputs in `results/benchmarks/`:

- `benchmark_labels.parquet`: every selected measured label row, with
  `benchmark_row`.
- `benchmark_variants.vcf`: unique exact alleles for inference.

The ADASTRA benchmark selects the nearest-coverage eligible negative
without replacement, so the same positive-negative pairs should always be chosen.

## Infer Predictions

This performs variant scoring on the benchmark VCF, saving the scores
for each benchmark. The code can save prediction shards so that the benchmark
can be run in chunks by specifying non-overlapping `--start_idx` and `--stop_idx`.

```bash
python -m alphagenome_tf.scripts.score_benchmark_predictions \
  --checkpoint_dir <checkpoint_dir> \
  --benchmark_labels results/benchmarks/benchmark_labels.parquet \
  --vcf results/benchmarks/benchmark_variants.vcf \
  --fasta data/hg38.fa \
  --targets_csv data/targets.csv \
  --output_dir results/benchmarks/prediction_shards
```

### Base AlphaGenome

```bash
python -m alphagenome_tf.scripts.score_base_benchmark_predictions \
  --benchmark_labels results/benchmarks/benchmark_labels.parquet \
  --vcf results/benchmarks/benchmark_variants.vcf \
  --fasta data/hg38.fa \
  --output_dir results/benchmarks/base_prediction_shards
```

This saves intermediate CSVs every 2,000 variants. Rerunning the same command
validates and skips completed shards before resuming. Use
`--checkpoint_interval` to change the interval; keep the same value when
resuming so shard boundaries remain unchanged.

When all variants have been run, concatenate predictions:

```bash
python -m alphagenome_tf.scripts.concatenate_benchmark_predictions \
  results/benchmarks/prediction_shards/*.csv \
  --benchmark_labels results/benchmarks/benchmark_labels.parquet \
  --output_csv results/benchmarks/predictions.csv
```

For the base model, substitute `base_prediction_shards/*.csv` and write a
separate `results/benchmarks/base/predictions.csv`. Evaluate it with the same
`evaluate_benchmarks` command, using the base directory as `--output_dir`.

## Postprocess Metrics

The final metrics are based on `predictions.csv` with added fold labels:
`in_train` means a variant lies in a training interval, `in_test` marks the
configured test fold, and held-out metrics use `~in_train`.

```bash
python -m alphagenome_tf.scripts.evaluate_benchmarks \
  --predictions_csv results/benchmarks/predictions.csv \
  --benchmark_labels results/benchmarks/benchmark_labels.parquet \
  --output_dir results/benchmarks \
  --n_boot 1000 \
  --seed 0
```
