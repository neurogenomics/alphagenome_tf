# AlphaGenome-TF (`alphagenome_tf`)

Code, trained model head checkpoint, and reproducible figure workflows for **AlphaGenome-TF (AG-TF)**—a heads-only fine-tuning of [AlphaGenome](https://github.com/google-deepmind/alphagenome_research) predicting 901 ENCODE transcription factor ChIP-seq tracks across HepG2 and K562 cells at 128 bp resolution with the 1 bp decoder bypassed.

## Repository Layout

```text
alphagenome_tf/
├── alphagenome_tf/          # Installable Python package (training, inference, ISM, benchmarking, plotting)
├── assets/
│   └── alphagenome_tf/best/ # Trained 901-track heads-only checkpoint (~10 MB; non-commercial license)
├── data/                    # Sanitized track manifest (targets.csv), AG1 track list, ENCODE metadata
├── figures/                 # Pure-Python per-figure workflows (fig1/–fig5/ + aligned supplement S1–S9)
├── figure_data/             # Compact gzipped source tables (~5–8 MB) for instant CPU replotting
├── docs/                    # Preprocessing, training, scoring, benchmarking guides & cluster templates
└── tests/                   # Unit and regression test suite
```

## Installation

Install the core package (Python ≥ 3.11):

```bash
pip install -e .
```

Optional extras:
- **Motif matching & variant interpretation** (`interpret_variant`, `interpret_variant_background`): `pip install -e '.[motif]'`
- **BORIS vs. CTCF liftover preparation**: `pip install -e '.[boris]'`
- **Development / testing**: `pip install -e '.[dev]'`

> **Base AlphaGenome weights**: Inference and training require Google DeepMind's base `all_folds` AlphaGenome checkpoint in addition to the fine-tuned head shipped in `assets/alphagenome_tf/best/`. See [`assets/README.md`](assets/README.md) for Kaggle download instructions.

## Reproducing Paper Figures (CPU-only, Quick Start)

Every quantitative panel in Figures 1–5 and Supplementary Figures S1–S5 and S7–S9 can be regenerated in seconds on CPU from the compact gzipped tables in `figure_data/`—no GPU, checkpoints, or API keys required:

```bash
python -m figures.plot_all
```

Or run an individual figure script:

```bash
python -m figures.fig1.plot_fig1_panels   # Figs 1C–1E, S1–S3 (+ 1B if locus NPZ is cached)
python -m figures.fig2.plot_fig2_panels   # Figs 2B–2E, 2G, S4 (+ 2F if profile NPZs are cached)
python -m figures.fig3.plot_fig3_panels   # Figs 3B–3C, S5 (+ 3A if locus NPZ is cached)
python -m figures.fig4.plot_fig4_panels   # Figs 4C–4H, S7–S9
python -m figures.fig5.plot_fig5_panels   # Figs 5B–5D
```

See [`figures/README.md`](figures/README.md) and each `figures/fig*/README.md` for the full upstream inference (`run_*.py`) commands (including locus panels 1B/2F/3A, rs12740374 interpretation 3D–E/S6, and rs2120692 personal-background interpretation 5E–F).

## Core Package Workflows

### 1. Variant Scoring (SNPs & Indels)

Score variants in a VCF against all 901 TF tracks using the shipped head checkpoint:

```bash
python -m alphagenome_tf.scripts.score_snps \
  --checkpoint_dir assets/alphagenome_tf/best \
  --output_dir results/vep_scores \
  --targets_csv data/targets.csv \
  --vcf variants.vcf.gz \
  --fasta data/hg38.fa \
  --seq_length 1048576 \
  --batch_size 8
```

### 2. Variant Interpretation (Comparative ISM + Motif Matching)

Rank affected tracks for a variant, run comparative REF/ALT first-order ISM, and match motifs against JASPAR:

```bash
python -m alphagenome_tf.scripts.interpret_variant \
  --checkpoint_dir assets/alphagenome_tf/best \
  --base_checkpoint_path "$PWD/assets/all_folds" \
  --variant chr1:109274968:G:T \
  --cell_type hepg2
```

For personal haplotype comparisons (e.g., Figure 5E–F), see `alphagenome_tf.scripts.interpret_variant_background` in [`docs/variant_scoring.md`](docs/variant_scoring.md).

### 3. Preprocessing, Training, Evaluation & Benchmarks

- **Data preprocessing (ENCODE → HDF5 splits)**: [`docs/preprocessing.md`](docs/preprocessing.md)
- **Model training & test-set evaluation**: [`docs/training_and_eval.md`](docs/training_and_eval.md)
- **Variant scoring, ISM & personal backgrounds**: [`docs/variant_scoring.md`](docs/variant_scoring.md)
- **ADASTRA / SuRE raQTL / ENCODE MPRA benchmarks**: [`docs/benchmarks.md`](docs/benchmarks.md)

## Licensing

- **Source code**: Licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).
- **Model weights (`assets/alphagenome_tf/best/`)**: Derived from Google DeepMind's AlphaGenome and subject to the **AlphaGenome Model Terms of Use (non-commercial use only)** (see [`assets/LICENSE_WEIGHTS.md`](assets/LICENSE_WEIGHTS.md)).
