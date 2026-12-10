# Figure 4 & Supplementary Figures S7–S9

Panels A and B (schematics of caQTL distance classes and peak-interval scoring)
are hand-formatted in the manuscript composite. All quantitative panels can be
regenerated on CPU from `figure_data/fig4/`:

```bash
python -m figures.fig4.plot_fig4_panels
```

## Upstream pipeline

1. **Build benchmark pairs**: `python -m figures.fig4.run_fig4_prepare`
2. **Score experimental target peaks (GPU)**:
   - AG-TF (`--model-source finetuned`, default)
   - Base AG1 ATAC (`--model-source base-atac`, proximal/distal peaks)
   ```bash
   python -m figures.fig4.run_fig4_score_peaks --model-source finetuned ...
   python -m figures.fig4.run_fig4_score_peaks --model-source base-atac ...
   ```
3. **Fetch variant-centred AG1 ATAC scores (Atlas API)**:
   ```bash
   python -m figures.fig4.run_fig4_fetch_atlas
   ```
4. **Aggregate compact plotting tables**:
   ```bash
   python -m figures.fig4.run_fig4_aggregate
   ```

## Panel map

| Panel | Description | Compact data | Plot output |
| --- | --- | --- | --- |
| 4C | Overlapping caQTL effects vs. centre TF and AG1 ATAC | `pair_summary.csv.gz` | `overlap_tf_vs_atac.png` |
| 4D | Per-TF Pearson correlations on overlapping caQTLs | `per_tf_correlations.csv.gz`, `pair_summary.csv.gz` | `overlapping_pearson_histogram.png` |
| 4E | Proximal/distal Pearson concordance (TF vs. target ATAC) | `nonlocal_atac_thresholds.csv.gz` | `proximal_distal_pearson.png` |
| 4F | All-pair vs. top-decile Pearson concordance | `signed_max_retained_fraction.csv.gz`, `nonlocal_atac_thresholds.csv.gz` | `concordance_top10.png` |
| 4G | TF target-score exceedance by distance class | `score_exceedance.csv.gz` | `target_effect_exceedance.png` |
| 4H | Pairs exceeding |LFC| > 0.05 (variant-centred vs. peak-centred) | `centre_target_thresholds.csv.gz` | `centre_target_exceedance.png` |
| S7 | HepG2 NFIA peak-interval scores vs. overlapping caQTL effects | `nfia_overlap_scores.csv.gz` | `S7_NFIA_tf_vs_caqtl.png` |
| S8 | Variant-centred vs. peak-interval TF Pearson correlations | `tf_atac_comparison.csv.gz`, `nonlocal_atac_thresholds.csv.gz` | `S8_proximal_distal_pearson_tf_centre_vs_peak.png` |
| S9 | Variant-centred vs. peak-interval ATAC Pearson correlations | `tf_atac_comparison.csv.gz`, `nonlocal_atac_thresholds.csv.gz` | `S9_proximal_distal_pearson_atac_centre_vs_peak.png` |
