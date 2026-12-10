# Figure 1 & Supplementary Figures S1–S3

Panel A (architecture schematic) was drawn manually.
All quantitative panels can be regenerated on CPU from the data tables in
`figure_data/fig1/`:

```bash
python -m figures.fig1.plot_fig1_panels
```

## Panel map

| Panel | Description | Upstream script(s) | Plotting data | Plot output |
| --- | --- | --- | --- | --- |
| 1B | HepG2 CEBPA/CEBPB/FOXA2/HNF4A profiles at APOC3/APOA1 | `run_fig1b_locus.py` | `apoc3_apoa1_profiles.npz` | `locus_browser_apoc3_apoa1.png` |
| 1C | Test-set Pearson correlations by cell line | `run_fig1cd_eval.py --step eval_agtf` | `shuffled_per_track_eval_test.csv.gz` | `per_track_correlations.png` |
| 1D | Test-set correlations split by AG1 training overlap | `run_fig1cd_eval.py --step eval_agtf` | `shuffled_per_track_eval_test.csv.gz` + `data/base_alphagenome_targets.csv` | `per_track_correlations_overlap.png` |
| 1E | BORIS vs. CTCF ROC curves in K562 | `boris_vs_ctcf/{prepare_sites,score_sites,score_sites_ag2}.py` | `scored_sites_ag2.parquet` | `boris_vs_ctcf/roc_curves.svg` |
| S1 | Decoder-enabled vs. decoder-free inference latency | `run_fig1cd_eval.py --step decoder_latency` | `decoder_inference_benchmark.csv.gz` | `S1_decoder_inference_latency.png` |
| S2 | AG1 vs. AG-TF test-set concordance on shared tracks | `run_fig1cd_eval.py --step eval_base` | `base_per_track_test.csv.gz` + `shuffled_per_track_eval_test.csv.gz` | `S2_scatter_base_vs_chip.png` |
| S3 | Covariate-adjusted BORIS AUROC | Same BORIS workflow as 1E | `scored_sites_ag2.parquet` | `boris_vs_ctcf/auroc_adjusted.svg` |

See [`boris_vs_ctcf/README.md`](boris_vs_ctcf/README.md) for the full BORIS preparation and AG2 API scoring details.
