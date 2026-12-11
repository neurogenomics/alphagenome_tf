#!/bin/bash
#SBATCH --job-name=make_fasta
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/make_fasta_%j.out
#SBATCH --error=logs/make_fasta_%j.err

set -euo pipefail

# Positional args (fall back to env vars, then defaults). Capture BEFORE sourcing
# conda: `source .../activate` inherits the shell's positional params and would
# otherwise make `conda activate` choke on $1/$2.
#   $1 = GENOME_ID (default NA19238)
#   $2 = REFERENCE_FASTA (default data/hg38.fa)
GENOME_ID="${1:-${GENOME_ID:-NA19238}}"
REFERENCE_FASTA="${2:-${REFERENCE_FASTA:-data/hg38.fa}}"
set --

source "$HOME/.bashrc"
CONDA_BASE="${CONDA_BASE:-$(conda info --base)}"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate alphagenome

INPUT_DIR="${INPUT_DIR:-data/1000G}"
OUT_DIR="${OUT_DIR:-${INPUT_DIR}/${GENOME_ID}}"
MAX_JOBS="${MAX_JOBS:-8}"
SCORE_HAPLOTYPES="${SCORE_HAPLOTYPES:-h1,h2}"
SUBMIT_SCORING="${SUBMIT_SCORING:-1}"
CLEANUP_INTERMEDIATE="${CLEANUP_INTERMEDIATE:-1}"
SCORE_SCRIPT="${SCORE_SCRIPT:-score_snps_1000G.sbatch}"
SCORE_OUTPUT_ROOT="${SCORE_OUTPUT_ROOT:-results/score_chunks}"

[[ -d "$INPUT_DIR" ]] || { echo "Missing input directory: $INPUT_DIR" >&2; exit 1; }
[[ -f "$REFERENCE_FASTA" ]] || { echo "Missing reference FASTA: $REFERENCE_FASTA" >&2; exit 1; }
[[ -f "$SCORE_SCRIPT" ]] || { echo "Missing scoring script: $SCORE_SCRIPT" >&2; exit 1; }

mkdir -p "$OUT_DIR"
[[ -f "${REFERENCE_FASTA}.fai" ]] || samtools faidx "$REFERENCE_FASTA"

run_chr() {
  local c="$1"
  local in out

  if [[ "$c" == "X" ]]; then
    in="${INPUT_DIR}/1kGP_high_coverage_Illumina.chrX.filtered.SNV_INDEL_SV_phased_panel.v2.vcf.gz"
  else
    in="${INPUT_DIR}/1kGP_high_coverage_Illumina.chr${c}.filtered.SNV_INDEL_SV_phased_panel.vcf.gz"
  fi

  out="${OUT_DIR}/${GENOME_ID}.chr${c}.snps.biallelic.vcf.gz"

  [[ -f "$in" ]] || { echo "Missing input VCF: $in" >&2; exit 1; }

  echo "Processing ${GENOME_ID} chr${c}..."
  bcftools view \
    --threads 2 \
    -s "$GENOME_ID" \
    -v snps \
    -m2 -M2 \
    "$in" \
    -Oz -o "$out"

  bcftools index -t "$out"
}

export -f run_chr
export GENOME_ID INPUT_DIR OUT_DIR

echo "Host: $(hostname)"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "GENOME_ID=${GENOME_ID}"
echo "INPUT_DIR=${INPUT_DIR}"
echo "OUT_DIR=${OUT_DIR}"
echo "REFERENCE_FASTA=${REFERENCE_FASTA}"

active_jobs=0
for c in {1..22} X; do
  bash -c "run_chr '$c'" &
  active_jobs=$((active_jobs + 1))

  if [ "$active_jobs" -ge "$MAX_JOBS" ]; then
    wait -n
    active_jobs=$((active_jobs - 1))
  fi
done
while [ "$active_jobs" -gt 0 ]; do
  wait -n
  active_jobs=$((active_jobs - 1))
done

concat_inputs=()
for c in {1..22}; do
  concat_inputs+=("${OUT_DIR}/${GENOME_ID}.chr${c}.snps.biallelic.vcf.gz")
done
concat_inputs+=("${OUT_DIR}/${GENOME_ID}.chrX.snps.biallelic.vcf.gz")

bcftools concat \
  -Oz \
  -o "${OUT_DIR}/${GENOME_ID}.snps.biallelic.genome.vcf.gz" \
  "${concat_inputs[@]}"

bcftools index -t "${OUT_DIR}/${GENOME_ID}.snps.biallelic.genome.vcf.gz"

bcftools consensus \
  -f "$REFERENCE_FASTA" \
  -s "$GENOME_ID" \
  -H 1 \
  "${OUT_DIR}/${GENOME_ID}.snps.biallelic.genome.vcf.gz" > "${OUT_DIR}/${GENOME_ID}.h1.fa"

bcftools consensus \
  -f "$REFERENCE_FASTA" \
  -s "$GENOME_ID" \
  -H 2 \
  "${OUT_DIR}/${GENOME_ID}.snps.biallelic.genome.vcf.gz" > "${OUT_DIR}/${GENOME_ID}.h2.fa"

samtools faidx "${OUT_DIR}/${GENOME_ID}.h1.fa"
samtools faidx "${OUT_DIR}/${GENOME_ID}.h2.fa"

if [[ "$CLEANUP_INTERMEDIATE" == "1" ]]; then
  echo "Removing per-chromosome intermediate VCFs..."
  for c in {1..22} X; do
    rm -f "${OUT_DIR}/${GENOME_ID}.chr${c}.snps.biallelic.vcf.gz" \
          "${OUT_DIR}/${GENOME_ID}.chr${c}.snps.biallelic.vcf.gz.tbi"
  done
fi

echo "Done."
echo "Wrote:"
echo "  ${OUT_DIR}/${GENOME_ID}.h1.fa"
echo "  ${OUT_DIR}/${GENOME_ID}.h2.fa"

if [[ "$SUBMIT_SCORING" != "1" ]]; then
  echo "SUBMIT_SCORING=${SUBMIT_SCORING}; not submitting scoring jobs."
  exit 0
fi

IFS=',' read -r -a haplotypes <<< "$SCORE_HAPLOTYPES"
for hap in "${haplotypes[@]}"; do
  case "$hap" in
    h1|h2) ;;
    *)
      echo "Invalid haplotype '${hap}' in SCORE_HAPLOTYPES=${SCORE_HAPLOTYPES}; expected h1 and/or h2" >&2
      exit 1
      ;;
  esac

  fasta="${OUT_DIR}/${GENOME_ID}.${hap}.fa"
  output_dir="${SCORE_OUTPUT_ROOT}/${GENOME_ID}_${hap}"
  mkdir -p "$output_dir"

  echo "Submitting scoring for ${fasta} to ${output_dir}"
  sbatch "$SCORE_SCRIPT" "$fasta" "$output_dir"
done
