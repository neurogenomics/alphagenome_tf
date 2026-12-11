#!/bin/bash
#SBATCH --job-name=concat_benchmark_predictions
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --output=logs/concat_benchmark_predictions_%j.out
#SBATCH --error=logs/concat_benchmark_predictions_%j.err

set -euo pipefail

# Capture positional args before conda activation, which inherits shell args.
#   $1 = BENCHMARK_DIR (default: results/benchmarks)
BENCHMARK_DIR="${1:-results/benchmarks}"
set --

source "$HOME/miniforge3/bin/activate"
conda activate alphagenome

VCF="${BENCHMARK_DIR}/benchmark_variants.vcf"
BENCHMARK_LABELS="${BENCHMARK_DIR}/benchmark_labels.parquet"
SHARD_DIR="${BENCHMARK_DIR}/prediction_shards"
OUTPUT_CSV="${BENCHMARK_DIR}/predictions.csv"
CHUNK_SIZE=90000

[[ -f "$VCF" ]] || { echo "Missing benchmark VCF: $VCF" >&2; exit 1; }
[[ -f "$BENCHMARK_LABELS" ]] || { echo "Missing benchmark labels: $BENCHMARK_LABELS" >&2; exit 1; }
[[ -d "$SHARD_DIR" ]] || { echo "Missing shard directory: $SHARD_DIR" >&2; exit 1; }
[[ ! -e "$OUTPUT_CSV" ]] || { echo "Output already exists: $OUTPUT_CSV" >&2; exit 1; }

TOTAL_SNPS="$(python - "$VCF" <<'PY'
import sys

import pysam

with pysam.VariantFile(sys.argv[1]) as vcf:
  print(sum(1 for _ in vcf))
PY
)"
EXPECTED_SHARDS=$(( (TOTAL_SNPS + CHUNK_SIZE - 1) / CHUNK_SIZE ))

mapfile -t SHARDS < <(
    python - "$SHARD_DIR" <<'PY'
from pathlib import Path
import sys

for path in sorted(Path(sys.argv[1]).glob('*.csv')):
  print(path)
PY
)

if [[ "${#SHARDS[@]}" -ne "$EXPECTED_SHARDS" ]]; then
    echo "Expected ${EXPECTED_SHARDS} shard files in ${SHARD_DIR}; found ${#SHARDS[@]}" >&2
    exit 1
fi

echo "Host: $(hostname)"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "TOTAL_SNPS=${TOTAL_SNPS}"
echo "Merging ${#SHARDS[@]} prediction shards"
echo "Output: ${OUTPUT_CSV}"

# This command is CPU-only but requests a GPU because the cluster requires one.
python -m alphagenome_tf.scripts.concatenate_benchmark_predictions \
    "${SHARDS[@]}" \
    --benchmark_labels "$BENCHMARK_LABELS" \
    --output_csv "$OUTPUT_CSV"

echo "Merge complete at $(date)"
