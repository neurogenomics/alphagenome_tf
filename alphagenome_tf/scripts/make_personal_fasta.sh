#!/usr/bin/env bash
set -euo pipefail

usage="Usage: bash $0 SAMPLE_ID REFERENCE_FASTA OUTPUT_DIR PHASED_VCF [PHASED_VCF ...]"
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    printf '%s\n' "$usage"
    exit 0
fi
if (( $# < 4 )); then
    printf '%s\n' "$usage" >&2
    exit 2
fi

sample=$1
reference=$2
output_dir=$3
shift 3

[[ $sample =~ ^[A-Za-z0-9._-]+$ && $sample != -* ]] || {
    printf 'Invalid sample ID: %s\n' "$sample" >&2
    exit 2
}
for tool in bcftools samtools; do
    command -v "$tool" >/dev/null || {
        printf 'Required command not found: %s\n' "$tool" >&2
        exit 1
    }
done
for input in "$reference" "$@"; do
    [[ -f $input ]] || {
        printf 'Missing input file: %s\n' "$input" >&2
        exit 1
    }
done

mkdir -p -- "$output_dir"
for haplotype in 1 2; do
    fasta="$output_dir/$sample.h$haplotype.fa"
    if [[ -e $fasta || -L $fasta || -e $fasta.fai || -L $fasta.fai ]]; then
        printf 'Refusing to overwrite %s or its index\n' "$fasta" >&2
        exit 1
    fi
done

work_dir=$(mktemp -d "$output_dir/.personal_fasta.XXXXXX")
trap 'rm -rf -- "$work_dir"' EXIT

# Apply only biallelic SNPs so reference coordinates are preserved.
parts=()
for vcf in "$@"; do
    part="$work_dir/${#parts[@]}.bcf"
    bcftools view -s "$sample" -v snps -m2 -M2 -Ob -o "$part" "$vcf"
    parts+=("$part")
done

variants=${parts[0]}
if (( ${#parts[@]} > 1 )); then
    variants="$work_dir/snps.bcf"
    bcftools concat -Ob -o "$variants" "${parts[@]}"
fi
bcftools index "$variants"

for haplotype in 1 2; do
    fasta="$work_dir/$sample.h$haplotype.fa"
    bcftools consensus -f "$reference" -s "$sample" -H "$haplotype" \
        -o "$fasta" "$variants"
    samtools faidx "$fasta"
done

for haplotype in 1 2; do
    name="$sample.h$haplotype.fa"
    mv -- "$work_dir/$name" "$work_dir/$name.fai" "$output_dir/"
    printf 'Wrote %s and its .fai index\n' "$output_dir/$name"
done
