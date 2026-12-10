# Figure 5: Personal Genomic Backgrounds

Panel A (schematic of scoring the same focal edit on hg38 and personal
haplotypes) is hand-formatted in the manuscript composite. Quantitative panels
5B, 5C, and 5D can be regenerated on CPU from `figure_data/fig5/`:

```bash
python -m figures.fig5.plot_fig5_panels
```

## Upstream pipeline (1000 Genomes personal haplotypes)

1. **Generate personalized haplotype FASTAs and score focal variants**:
   Use the sanitized Slurm templates in `docs/cluster_templates/`:
   `make_fasta_and_score.sbatch` → `score_snps_1000G.sbatch` →
   `submit_merges_1000G.sh` / `merge_scores_1000G.sbatch`.
2. **Summarize modifier counts and distance-stratified background effects**:
   ```bash
   python -m figures.fig5.calculate_modifier_counts
   python -m figures.fig5.calculate_background_effect_distance
   python -m figures.fig5.calculate_background_effect_distance_confidence
   python -m figures.fig5.calculate_background_effect_distance_enrichment
   python -m figures.fig5.plot_score_exceedance --chunk-rows 8192
   ```
3. **Run case-study interpretation for rs2120692 (Panels 5E–F)**:
   ```bash
   python -m figures.fig5.run_fig5ef_rs2120692 \
     --personal-fasta /path/to/HG02465_h1.fa
   ```

## Panel map

| Panel | Description | Upstream script(s) | Compact data | Plot output |
| --- | --- | --- | --- | --- |
| 5B | Background SNP counts per 1 Mb window by superpopulation | `calculate_modifier_counts.py` | `modifier_snp_count_histogram.csv.gz` | `modifier_snp_count_histogram.png` |
| 5C | Score-change exceedance by superpopulation | `plot_score_exceedance.py` | `max_track_score_exceedance.csv.gz` | `score_exceedance.png` |
| 5D | Top-1% background sensitivity by distance to nearest SNP | `calculate_background_effect_distance*.py` | `background_effect_by_distance_confidence.csv.gz` | `background_effect_by_distance.png` |
| 5E–F | NFE2 binding profiles and ISM for rs2120692 (hg38 vs. HG02465 h1) | `run_fig5ef_rs2120692.py` | Model checkpoint + personal FASTA + JASPAR motifs | `rs2120692/...` |

`calculate_background_effect_distance_enrichment.py` computes the ≤64 bp
enrichment test reported in the manuscript text.
