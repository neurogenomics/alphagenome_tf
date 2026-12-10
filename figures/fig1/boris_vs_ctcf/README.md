# BORIS vs. CTCF in K562

Among CTCF peaks measured in GSE70764, does the AG-TF BORIS (`CTCFL`) track help identify sites with a measured BORIS peak, beyond CTCF prediction, motif architecture, and accessibility?

Run from the repo root in the `alphagenome` conda environment. Sequence prep reconstructs the documented 1 Mb fold-3 test windows using `prepare_intervals_from_fold` from `alphagenome-ft==0.1.5` (later versions use different splits) to match model training.

```bash
# Prepare sequence windows for inference
python -m figures.fig1.boris_vs_ctcf.prepare_sites

# Run inference on GPU
python -m figures.fig1.boris_vs_ctcf.score_sites \
  --checkpoint-dir assets/alphagenome_tf/best \
  --output figures/fig1/boris_vs_ctcf/results/results.parquet

# CPU: summarize the full scored table (not the smoke run).
python -m figures.fig1.boris_vs_ctcf.evaluate
```

## What the scripts do

1. Label CTCF BED3 peaks by overlap with a BORIS BED3 peak in hg19. The peak summit is defined as the 10bp bin with the highest CTCF signal, with CTCF signal averaged around the summit. The peak centre is lifted to hg3, keeping sites whose full scoring interval lies in the central 192 Kb of a test window. Average hg38 K562 ATAC signal (`ENCFF102ARJ`) over the same interval. For the motif comparison, scan both strands within 100 bp of the centre using the CTCF PWM from JASPAR 2026 `MA0139.2`, retaining the two strongest non-overlapping match scores, spacing, and orientation.
2. For each occupied test window, run each model once on the reference strand and average the three output tracks over each site's 512 bp interval. Weight partial 128-bp bins by their overlap with the scoring interval. Save only the site-level means.
3. Treat it as a classification task (BORIS-bound vs. CTCF-only site) scored by AUROC, with AUPRC alongside it; AUPRC's chance level is the fraction of sites with a BORIS peak. First, use each raw track (AG-TF BORIS, AG-TF CTCF, AG1 CTCF, measured CTCF, measured ATAC) directly as the score, with no fitting. Second, fit out-of-fold logistic regressions on chromosome-grouped folds. The controls are measured CTCF, ATAC, CTCF peak width, and motif features. Compare the controls plus AG-TF CTCF with and without the BORIS prediction. 95% intervals resample whole chromosomes with replacement while holding the scores fixed. A leave-one-chromosome-out check reports the BORIS gain with each chromosome removed. The assay is independent of AG-TF's BORIS training data, and the windows are held out from AG-TF head fitting, not necessarily from AG1 pretraining.

Outputs in `figures/fig1/boris_vs_ctcf/results/`: `sites.parquet`, `scored_sites.parquet`, `auroc_raw.csv`, `auroc_adjusted.csv`, `added_boris.csv` (AUROC gain from adding BORIS, with its interval), `added_boris_leave_one_chromosome_out.csv`, and `roc_curves.{pdf,png,svg}`. The figure shows ROC curves for each raw track.

## AlphaGenome 2 comparison

After `score_sites` has produced the full `scored_sites.parquet`, use the AG2 SDK in `caqtl_benchmarking` to score the same occupied 1 MiB hg38 windows. Set `ALPHAGENOME_API_KEY` in the environment or the repo's `.env`.

```bash
python -m figures.fig1.boris_vs_ctcf.score_sites_ag2

python -m figures.fig1.boris_vs_ctcf.evaluate \
  --sites figures/fig1/boris_vs_ctcf/results/scored_sites_ag2.parquet \
  --out-dir figures/fig1/boris_vs_ctcf/results/ag2_comparison
```

The script selects the exact unstranded K562 track `EFO:0002067_TF ChIP-seq-encode-CTCFL-single-ended` and adds its overlap-weighted mean over each site's 512 bp span as `ag2_boris`. If the API hits rate-limits you can just resume by running the same command again.

Evaluation adds AG2 BORIS to the raw-track AUROC, and ROC plot. The adjusted table and plot also compare AG2 BORIS with AG-TF BORIS on top of the same measured controls and AG-TF CTCF score, using identical chromosome folds. The windows are held out from AG-TF head fitting; the AG2 API uses the all-folds checkpoint, so these are not necessarily held out from AG2 training.
