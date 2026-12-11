# Training and Evaluation

## 1. Download Base AlphaGenome Weights

Follow the upstream [AlphaGenome model weights instructions](https://github.com/google-deepmind/alphagenome_research#model-weights)
to accept the non-commercial model terms and download the JAX `all_folds`
weights from Kaggle.

## 2. Heads-Only Fine-Tuning (AlphaGenome-TF)

Train the 901-track TF ChIP-seq head on top of the frozen AlphaGenome trunk
with the 1 bp decoder bypassed (128 bp output resolution):

```bash
python -m alphagenome_tf.scripts.train_heads_only \
  --data_dir data/ \
  --targets data/targets.csv \
  --checkpoint_dir checkpoints/heads_only \
  --num_workers 8 \
  --num_epochs 10
```

See [`docs/preprocessing.md`](preprocessing.md) for building `train.h5`,
`valid.h5`, and `test.h5` under `data/`.

Training saves head-only checkpoints under `--checkpoint_dir`: `best/` for the
lowest validation loss and `last/` for the latest epoch. To evaluate your own
run, pass the specific checkpoint directory, such as `checkpoints/heads_only/best`.

## 3. Test-Set Profile Evaluation

Evaluate a trained checkpoint on `test.h5` and write per-track Pearson/Spearman
correlations:

```bash
python -m alphagenome_tf.scripts.eval_checkpoint \
  --checkpoint_dir assets/alphagenome_tf/best \
  --targets data/targets.csv \
  --output_csv results/per_track_eval_test.csv
```

To benchmark inference latency with and without the 1 bp decoder (Fig. S1):

```bash
python -m alphagenome_tf.scripts.helpers.benchmark_decoder_inference \
  --output_csv results/decoder_inference_benchmark.csv
```

See [`cluster_templates/`](cluster_templates/) for Slurm job templates.
