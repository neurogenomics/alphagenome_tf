#!/bin/bash
#SBATCH --job-name=alphagenome-eval
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:4
#SBATCH --mem=400G

# Activate your Python/conda environment here, e.g.:
# conda activate alphagenome_tf

echo "Running on host: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "GPUs: $CUDA_VISIBLE_DEVICES"

python -m alphagenome_tf.scripts.eval_checkpoint \
    --data_dir data/ \
    --targets data/targets.csv \
    --checkpoint_dir assets/alphagenome_tf/best \
    --output_csv assets/shuffled_per_track_eval_test.csv \
    --head_name chip_tf_901 \
    --head_kind chip_tf \
    --batch_size 2 \
    --num_workers 8 \
    --target_bin_size 128 \
    --seq_length 1048576

echo "Job finished at $(date)"
