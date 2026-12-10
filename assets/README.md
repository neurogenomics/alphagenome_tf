# Model Assets

- **`assets/alphagenome_tf/best/`**: Fine-tuned 901-track TF ChIP-seq head
  weights (HepG2 + K562, trained with shuffled batches and bypassed 1 bp
  decoder; 128 bp output resolution). This directory contains only the custom
  head parameters and `config.json` (~10 MB) and is subject to the AlphaGenome
  non-commercial weights license (see [`LICENSE_WEIGHTS.md`](LICENSE_WEIGHTS.md)).
- **Base AlphaGenome checkpoint (`assets/all_folds/`, not tracked in git)**:
  Required alongside the fine-tuned head for inference and training. Most
  scripts load the `all_folds` model automatically via Kaggle (`kagglehub`),
  or you can pre-download it locally:

  ```bash
  python -m alphagenome_tf.scripts.helpers.download_weights \
    --output_dir assets/all_folds
  ```

  Then pass `--base_checkpoint_path "$PWD/assets/all_folds"` to inference or
  evaluation scripts (Orbax requires absolute paths; the loaders resolve
  relative paths automatically).
