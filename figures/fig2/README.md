# Figure 2 & Supplementary Figure S4

Panel A (variant-centred TF scoring schematic) is hand-formatted in the
manuscript composite. All quantitative panels can be regenerated on CPU from
`figure_data/fig2/`:

```bash
python -m figures.fig2.plot_fig2_panels
```

## Panel map

| Panel | Description | Upstream script(s) | Compact data | Plot output |
| --- | --- | --- | --- | --- |
| 2B | AG1 vs. AG-TF ADASTRA CLTF effect-size correlations | `docs/benchmarks.md` + `prepare_adastra_cltf.py` + `run_fig2_aggregate.py` | `adastra_cltf_per_tf.csv.gz` | `adastra_cltf.png` |
| 2C | ADASTRA ASB classification AUROC | `docs/benchmarks.md` | `agtf_metrics.csv.gz`, `base_metrics.csv.gz` | `adastra_auroc.png` |
| 2D | SuRE raQTL & Siraj et al. emVar classification AUROC | Same as 2C | `agtf_metrics.csv.gz`, `base_metrics.csv.gz` | `mpra_auroc.png` |
| 2E | Observed HepG2 FOXA2 ASB vs. AG-TF predictions | `run_fig2_aggregate.py --foxa2-output ...` | `FOXA2_cltf.csv.gz` | `FOXA2_cltf.png` |
| 2F | REF/ALT FOXA2 binding profiles for top positive/negative variants | `run_fig2fg_examples.py` | `chr2_*_vep.npz` *(optional cache)* | `F.png` |
| 2G | Comparative ISM logos and matched FOX motifs | `run_fig2fg_examples.py` | `ism/chr2_*.npz`, `fox_motifs.meme` | `G_positive_variant.png`, `G_negative_variant.png` |
| S4 | AG1 vs. AG2 ADASTRA CLTF correlations | `run_fig2_ag2_adastra.py` + `run_fig2_aggregate.py --ag2-predictions ...` | `adastra_cltf_ag2_vs_ag1.csv.gz` | `S4_adastra_cltf_ag2_vs_ag1.png` |
