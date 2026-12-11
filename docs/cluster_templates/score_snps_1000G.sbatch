#!/bin/bash
#SBATCH --job-name=score_snps
#SBATCH --array=1-12
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --output=logs/score_snps_%A_%a.out
#SBATCH --error=logs/score_snps_%A_%a.err

set -euo pipefail

# Capture positional args BEFORE sourcing conda: `source .../activate` inherits the
# shell's positional params, and conda activate errors if it sees $1/$2.
FASTA="${1:-data/hg38.fa}"
OUTPUT_DIR="${2:-results/score_chunks/1000G_hg38}"
set --

source "$HOME/miniforge3/bin/activate"
conda activate alphagenome

MODEL_PATH="assets/alphagenome_tf/best/"
BASE_CHECKPOINT_PATH="${BASE_CHECKPOINT_PATH:-$PWD/assets/all_folds}"

CHUNK_SIZE=100000
TOTAL_SNPS=1187189

TASK_ID="${SLURM_ARRAY_TASK_ID}"
START_IDX=$(( (TASK_ID - 1) * CHUNK_SIZE ))
STOP_IDX=$(( START_IDX + CHUNK_SIZE ))

if [ "${START_IDX}" -ge "${TOTAL_SNPS}" ]; then
    echo "Task ${TASK_ID}: START_IDX ${START_IDX} >= TOTAL_SNPS ${TOTAL_SNPS}; skipping"
    exit 0
fi

mkdir -p "${OUTPUT_DIR}"

echo "Host: $(hostname)"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Task ID: ${TASK_ID}"
echo "START_IDX=${START_IDX}"
echo "STOP_IDX=${STOP_IDX}"

python alphagenome_tf/scripts/score_snps.py \
    --checkpoint_dir "${MODEL_PATH}" \
    --vcf data/snps/1000G_hm3_noMHC_hg38_primary.vcf.gz \
    --fasta "${FASTA}" \
    --output_dir "${OUTPUT_DIR}" \
    --base_checkpoint_path "${BASE_CHECKPOINT_PATH}" \
    --start_idx "${START_IDX}" \
    --stop_idx "${STOP_IDX}" \

echo "Done task ${TASK_ID} at $(date)"
