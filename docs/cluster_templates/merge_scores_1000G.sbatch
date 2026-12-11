#!/bin/bash
#SBATCH --job-name=merge_scores_1000G
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --output=logs/merge_scores_1000G_%j.out
#SBATCH --error=logs/merge_scores_1000G_%j.err

set -euo pipefail

cd "$HOME/alphagenome_tf"

# Capture positional args BEFORE sourcing conda (conda activate errors on $1/$2).
GENOME_ID="${1:-${GENOME_ID:-NA19238}}"
set --

source "$HOME/miniforge3/bin/activate"
conda activate alphagenome
SCORE_HAPLOTYPES="${SCORE_HAPLOTYPES:-h1,h2}"
SCORE_OUTPUT_ROOT="${SCORE_OUTPUT_ROOT:-results/score_chunks}"
MERGED_OUTPUT_ROOT="${MERGED_OUTPUT_ROOT:-results/merged_scores}"
CHUNK_SIZE="${CHUNK_SIZE:-10000}"
EXPECTED_CHUNKS="${EXPECTED_CHUNKS:-12}"

mkdir -p "$MERGED_OUTPUT_ROOT"

echo "Host: $(hostname)"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "GENOME_ID=${GENOME_ID}"
echo "SCORE_HAPLOTYPES=${SCORE_HAPLOTYPES}"
echo "SCORE_OUTPUT_ROOT=${SCORE_OUTPUT_ROOT}"
echo "MERGED_OUTPUT_ROOT=${MERGED_OUTPUT_ROOT}"
echo "EXPECTED_CHUNKS=${EXPECTED_CHUNKS}"

IFS=',' read -r -a haplotypes <<< "$SCORE_HAPLOTYPES"
for hap in "${haplotypes[@]}"; do
  case "$hap" in
    h1|h2) ;;
    *)
      echo "Invalid haplotype '${hap}' in SCORE_HAPLOTYPES=${SCORE_HAPLOTYPES}; expected h1 and/or h2" >&2
      exit 1
      ;;
  esac

  input_dir="${SCORE_OUTPUT_ROOT}/${GENOME_ID}_${hap}"
  output_file="${MERGED_OUTPUT_ROOT}/${GENOME_ID}_${hap}.h5"

  [[ -d "$input_dir" ]] || { echo "Missing score chunk directory: $input_dir" >&2; exit 1; }
  if [[ -e "$output_file" ]]; then
    echo "Output file already exists: $output_file" >&2
    exit 1
  fi

  mapfile -t input_files < <(
    python - "$input_dir" <<'PY'
from pathlib import Path
import sys

for path in sorted(Path(sys.argv[1]).glob("*.h5")):
    print(path)
PY
  )

  if [[ "${#input_files[@]}" -ne "$EXPECTED_CHUNKS" ]]; then
    echo "Expected ${EXPECTED_CHUNKS} chunk files in ${input_dir}; found ${#input_files[@]}" >&2
    exit 1
  fi

  echo "Merging ${#input_files[@]} chunk files for ${GENOME_ID} ${hap}"
  echo "Input: ${input_dir}"
  echo "Output: ${output_file}"

  python -m alphagenome_tf.scripts.concatenate_scores \
    "${input_files[@]}" \
    "$output_file" \
    --chunk-size "$CHUNK_SIZE"
done

echo "Merge complete at $(date)"
