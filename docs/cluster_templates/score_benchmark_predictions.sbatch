#!/bin/bash
#SBATCH --job-name=benchmark_predictions
#SBATCH --array=1-4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --output=logs/benchmark_predictions_%A_%a.out
#SBATCH --error=logs/benchmark_predictions_%A_%a.err

set -euo pipefail

# Capture positional args before conda activation, which inherits shell args.
#   $1 = FASTA         (default: data/hg38.fa)
#   $2 = BENCHMARK_DIR (default: results/benchmarks)
FASTA="${1:-data/hg38.fa}"
BENCHMARK_DIR="${2:-results/benchmarks}"
set --

source "$HOME/miniforge3/bin/activate"
conda activate alphagenome

MODEL_PATH="assets/alphagenome_tf/best/"
BASE_CHECKPOINT_PATH="${BASE_CHECKPOINT_PATH:-$PWD/assets/all_folds}"
TARGETS_CSV="data/targets.csv"
VCF="${BENCHMARK_DIR}/benchmark_variants.vcf"
BENCHMARK_LABELS="${BENCHMARK_DIR}/benchmark_labels.parquet"
OUTPUT_DIR="${BENCHMARK_DIR}/prediction_shards"
CHUNK_SIZE=90000
MAX_ARRAY_TASKS="${SLURM_ARRAY_TASK_COUNT:-4}"
BATCH_SIZE=8

[[ -f "$FASTA" ]] || { echo "Missing FASTA: $FASTA" >&2; exit 1; }
[[ -f "$VCF" ]] || { echo "Missing benchmark VCF: $VCF" >&2; exit 1; }
[[ -f "$BENCHMARK_LABELS" ]] || { echo "Missing benchmark labels: $BENCHMARK_LABELS" >&2; exit 1; }
[[ -f "$TARGETS_CSV" ]] || { echo "Missing targets CSV: $TARGETS_CSV" >&2; exit 1; }

TOTAL_SNPS="$(python - "$VCF" <<'PY'
import sys

import pysam

with pysam.VariantFile(sys.argv[1]) as vcf:
  print(sum(1 for _ in vcf))
PY
)"
REQUIRED_TASKS=$(( (TOTAL_SNPS + CHUNK_SIZE - 1) / CHUNK_SIZE ))
if (( REQUIRED_TASKS > MAX_ARRAY_TASKS )); then
    echo "Cohort needs ${REQUIRED_TASKS} tasks; resubmit with --array=1-${REQUIRED_TASKS}" >&2
    exit 1
fi

TASK_ID="${SLURM_ARRAY_TASK_ID}"
START_IDX=$(( (TASK_ID - 1) * CHUNK_SIZE ))
if (( START_IDX >= TOTAL_SNPS )); then
    echo "Task ${TASK_ID}: no variants assigned; exiting"
    exit 0
fi
STOP_IDX=$(( START_IDX + CHUNK_SIZE ))
if (( STOP_IDX > TOTAL_SNPS )); then
    STOP_IDX="$TOTAL_SNPS"
fi

mkdir -p "$OUTPUT_DIR"

echo "Host: $(hostname)"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Task ID: ${TASK_ID}/${REQUIRED_TASKS}"
echo "VCF=${VCF}"
echo "TOTAL_SNPS=${TOTAL_SNPS}"
echo "START_IDX=${START_IDX}"
echo "STOP_IDX=${STOP_IDX}"
echo "BATCH_SIZE=${BATCH_SIZE}"

python -m alphagenome_tf.scripts.score_benchmark_predictions \
    --checkpoint_dir "$MODEL_PATH" \
    --base_checkpoint_path "$BASE_CHECKPOINT_PATH" \
    --targets_csv "$TARGETS_CSV" \
    --benchmark_labels "$BENCHMARK_LABELS" \
    --vcf "$VCF" \
    --fasta "$FASTA" \
    --output_dir "$OUTPUT_DIR" \
    --batch_size "$BATCH_SIZE" \
    --start_idx "$START_IDX" \
    --stop_idx "$STOP_IDX"

echo "Done task ${TASK_ID} at $(date)"
