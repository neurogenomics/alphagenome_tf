#!/bin/bash
#SBATCH --job-name=base_benchmark_predictions
#SBATCH --array=1-4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --output=logs/base_benchmark_predictions_%A_%a.out
#SBATCH --error=logs/base_benchmark_predictions_%A_%a.err

set -euo pipefail

# $1 = FASTA (default: data/hg38.fa)
# $2 = BENCHMARK_DIR (default: results/benchmarks)
FASTA="${1:-data/hg38.fa}"
BENCHMARK_DIR="${2:-results/benchmarks}"
set --

source "$HOME/miniforge3/bin/activate"
conda activate alphagenome

BASE_CHECKPOINT_PATH="${BASE_CHECKPOINT_PATH:-$PWD/assets/all_folds}"
MODEL_TARGETS_CSV="data/targets.csv"
BASE_TARGETS_CSV="data/base_alphagenome_targets.csv"
VCF="${BENCHMARK_DIR}/benchmark_variants.vcf"
BENCHMARK_LABELS="${BENCHMARK_DIR}/benchmark_labels.parquet"
OUTPUT_DIR="${BENCHMARK_DIR}/base_prediction_shards"
CHUNK_SIZE=90000
MAX_ARRAY_TASKS="${SLURM_ARRAY_TASK_COUNT:-4}"
BATCH_SIZE=8

for path in "$FASTA" "$VCF" "$BENCHMARK_LABELS" "$MODEL_TARGETS_CSV" "$BASE_TARGETS_CSV"; do
  [[ -f "$path" ]] || { echo "Missing input: $path" >&2; exit 1; }
done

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

START_IDX=$(( (SLURM_ARRAY_TASK_ID - 1) * CHUNK_SIZE ))
if (( START_IDX >= TOTAL_SNPS )); then
  echo "Task ${SLURM_ARRAY_TASK_ID}: no variants assigned; exiting"
  exit 0
fi
STOP_IDX=$(( START_IDX + CHUNK_SIZE ))
if (( STOP_IDX > TOTAL_SNPS )); then
  STOP_IDX="$TOTAL_SNPS"
fi

mkdir -p "$OUTPUT_DIR"

python -m alphagenome_tf.scripts.score_base_benchmark_predictions \
    --base_checkpoint_path "$BASE_CHECKPOINT_PATH" \
    --model_targets_csv "$MODEL_TARGETS_CSV" \
    --base_targets_csv "$BASE_TARGETS_CSV" \
    --benchmark_labels "$BENCHMARK_LABELS" \
    --vcf "$VCF" \
    --fasta "$FASTA" \
    --output_dir "$OUTPUT_DIR" \
    --batch_size "$BATCH_SIZE" \
    --start_idx "$START_IDX" \
    --stop_idx "$STOP_IDX"
