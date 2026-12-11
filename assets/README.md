# Model Assets

- **`assets/alphagenome_tf/best/`**: Fine-tuned 901-track TF ChIP-seq head
  weights (HepG2 + K562, trained with shuffled batches and bypassed 1 bp
  decoder; 128 bp output resolution). This directory contains only the custom
  head parameters and `config.json` (~10 MB) and is subject to the AlphaGenome
  non-commercial weights license (see [`LICENSE_WEIGHTS.md`](LICENSE_WEIGHTS.md)).
- **Base AlphaGenome checkpoint (not included)**: Required for training and
  inference. Follow the upstream [AlphaGenome model weights instructions](https://github.com/google-deepmind/alphagenome_research#model-weights)
  to accept the non-commercial model terms and access the JAX `all_folds`
  weights on Kaggle.
