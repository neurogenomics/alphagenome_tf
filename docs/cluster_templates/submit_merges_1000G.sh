#!/bin/bash
# Submit one merge_scores_1000G job per completed genome in results/score_chunks/.
# A genome qualifies if both _h1 and _h2 chunk dirs each contain exactly
# EXPECTED_CHUNKS .h5 files and no merged output exists yet.

set -euo pipefail

SCORE_OUTPUT_ROOT="${SCORE_OUTPUT_ROOT:-results/score_chunks}"
MERGED_OUTPUT_ROOT="${MERGED_OUTPUT_ROOT:-results/merged_scores}"
EXPECTED_CHUNKS="${EXPECTED_CHUNKS:-12}"
DRY_RUN="${DRY_RUN:-0}"

submitted=0
skipped=0
incomplete=0

for h1_dir in "${SCORE_OUTPUT_ROOT}"/*_h1; do
    [[ -d "$h1_dir" ]] || continue
    genome_id="$(basename "$h1_dir" _h1)"
    h2_dir="${SCORE_OUTPUT_ROOT}/${genome_id}_h2"

    # Both haplotype dirs must exist with the expected number of chunks.
    h1_count=$(find "$h1_dir" -maxdepth 1 -name "*.h5" | wc -l)
    h2_count=$(find "$h2_dir" -maxdepth 1 -name "*.h5" 2>/dev/null | wc -l)
    if [[ "$h1_count" -ne "$EXPECTED_CHUNKS" || "$h2_count" -ne "$EXPECTED_CHUNKS" ]]; then
        echo "SKIP (incomplete) ${genome_id}: h1=${h1_count} h2=${h2_count} chunks (expected ${EXPECTED_CHUNKS})"
        incomplete=$((incomplete + 1))
        continue
    fi

    # Skip if merged output already exists.
    if [[ -e "${MERGED_OUTPUT_ROOT}/${genome_id}_h1.h5" || \
          -e "${MERGED_OUTPUT_ROOT}/${genome_id}_h2.h5" ]]; then
        echo "SKIP (merged exists) ${genome_id}"
        skipped=$((skipped + 1))
        continue
    fi

    if [[ "$DRY_RUN" == "1" ]]; then
        echo "DRY RUN: sbatch merge_scores_1000G.sbatch ${genome_id}"
    else
        job_id=$(sbatch --parsable merge_scores_1000G.sbatch "$genome_id")
        echo "Submitted ${genome_id} -> job ${job_id}"
    fi
    submitted=$((submitted + 1))
done

echo ""
echo "Done: submitted=${submitted} skipped_merged=${skipped} skipped_incomplete=${incomplete}"
