# Reproducing Paper Figures

Every main figure directory (`fig1/`–`fig5/`) contains both its main panels and
any supplementary figures produced by the same analysis workflow:

- **Fast CPU replotting (`plot_fig*_panels.py`)**: Reads the compact gzipped
  source data shipped in `figure_data/` and reproduces all quantitative panels
  in seconds on CPU with no GPU, checkpoints, or API keys.
- **Full upstream compute (`run_*.py`)**: Reruns model inference, API queries,
  and raw-score aggregation from upstream data (see each figure's `README.md`).

To regenerate all quantitative CPU panels in one command:

```bash
python -m figures.plot_all
```

Outputs are written under `outputs/figures/fig1/` through `outputs/figures/fig5/`.
Hand-formatted manuscript composites and schematics (1A, 2A, 4A, 4B, 5A) are not
generated programmatically.

## Master Figure Map

| Folder | Main Panels | Aligned Supplement | CPU Plot Script |
| --- | --- | --- | --- |
| [`fig1/`](fig1/README.md) | 1B, 1C, 1D, 1E | S1, S2, S3 | `python -m figures.fig1.plot_fig1_panels` |
| [`fig2/`](fig2/README.md) | 2B, 2C, 2D, 2E, 2F, 2G | S4 | `python -m figures.fig2.plot_fig2_panels` |
| [`fig3/`](fig3/README.md) | 3A, 3B, 3C, 3D, 3E | S5, S6 | `python -m figures.fig3.plot_fig3_panels` |
| [`fig4/`](fig4/README.md) | 4C, 4D, 4E, 4F, 4G, 4H | S7, S8, S9 | `python -m figures.fig4.plot_fig4_panels` |
| [`fig5/`](fig5/README.md) | 5B, 5C, 5D, 5E, 5F | — | `python -m figures.fig5.plot_fig5_panels` |
