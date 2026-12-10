# Figure 3 & Supplementary Figures S5–S6

Regenerate quantitative panels 3A, 3B, 3C, and S5 on CPU from
`figure_data/fig3/`:

```bash
python -m figures.fig3.plot_fig3_panels
```

## Panel map

| Panel | Description | Upstream script(s) | Compact data | Plot output |
| --- | --- | --- | --- | --- |
| 3A | Predicted & observed CEBPB binding around ALB (HepG2 vs. K562) | `run_fig3a_locus.py` | `cebpb_alb_profiles.npz` *(optional cache)* | `cebpb_alb.png` |
| 3B | Matched vs. mismatched cell-line Pearson correlations on ADASTRA ASB | `run_fig3b_cross_cell.py` | `cross_cell_line_adastra_per_tf_cell.csv.gz` | `cross_cell_line_adastra_pearson.png` |
| 3C | Matched vs. mismatched GTEx eQTL SLDP Z-scores | Precomputed SLDP regression summaries | `eqtl_results_hepg2_k562_resid.csv.gz`, `eqtl_results_overlapping_tfs.csv.gz` | `eqtl_specificity.png` |
| 3D–E | Predicted CEBPB binding change & comparative ISM at rs12740374 | `run_fig3de_rs12740374.py` | Model checkpoint + hg38 + JASPAR motifs | `rs12740374/01_CEBPB_hepg2_{vep,ism}.png` |
| S5 | Matched vs. mismatched cell-line Spearman correlations on ADASTRA ASB | Same as 3B | `cross_cell_line_adastra_per_tf_cell.csv.gz` | `S5_cross_cell_line_adastra_spearman.png` |
| S6 | CEBPA, CEBPG, CEBPD binding predictions & ISM at rs12740374 | Same as 3D–E | Same as 3D–E | `rs12740374/0{2,3,4}_CEBP*_hepg2_{vep,ism}.png` |
