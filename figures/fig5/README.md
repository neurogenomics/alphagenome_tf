# Figure 5: Personal Genomic Backgrounds

Panel A was drawn manually. To regenerate panels 5B–5F
on CPU using data from `figure_data/fig5/`, run:

```bash
python -m figures.fig5.plot_fig5_panels
```

## Upstream pipeline (1000 Genomes personal haplotypes)

1. **Generate personalized haplotype FASTAs**:
   Follow the [personal FASTA guide](../../docs/variant_scoring.md#build-a-personal-fasta)
   to download the phased chr16 VCF and build the `HG02465` haplotypes for panels
   5E–F (this isn't needed if you use the precomputed data).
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
      --personal-fasta data/1000G/HG02465/HG02465.h1.fa
   ```

## Panel map

| Panel | Description | Upstream script(s) | Plotting data | Plot output |
| --- | --- | --- | --- | --- |
| 5B | Background SNP counts per 1 Mb window by superpopulation | `calculate_modifier_counts.py` | `modifier_snp_count_histogram.csv.gz` | `modifier_snp_count_histogram.png` |
| 5C | Score-change exceedance by superpopulation | `plot_score_exceedance.py` | `max_track_score_exceedance.csv.gz` | `score_exceedance.png` |
| 5D | Top-1% background sensitivity by distance to nearest SNP | `calculate_background_effect_distance*.py` | `background_effect_by_distance_confidence.csv.gz` | `background_effect_by_distance.png` |
| 5E–F | NFE2 binding profiles and ISM for rs2120692 (hg38 vs. HG02465 h1) | `run_fig5ef_rs2120692.py` | `rs2120692/{hg38_vep.npz, HG02465_vep.npz, hg38/*, personal/*, nfe2_motifs.meme}` | `hg38_vep.png`, `HG02465_vep.png`, `hg38_ism.png`, `HG02465_ism.png`, `four_state_ism.png` |

`calculate_background_effect_distance_enrichment.py` computes the ≤64 bp
enrichment test reported in the manuscript text.
