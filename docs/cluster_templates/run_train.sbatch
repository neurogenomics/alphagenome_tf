#!/bin/bash
#SBATCH --job-name=alphagenome-finetune
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:4
#SBATCH --mem=400G

# Activate your Python/conda environment here, e.g.:
# conda activate alphagenome_tf

# Print some info
echo "Running on host: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "GPUs: $CUDA_VISIBLE_DEVICES"

python alphagenome_tf/scripts/train_heads_only.py \
    --data_dir data/ \
    --targets data/targets.csv \
    --checkpoint_dir checkpoints/heads_only \
    --batch_size 2 \
    --num_workers 8 \
    --num_epochs 10 \
    --wandb \
    --wandb_run_name "shuffle_test"

echo "Job finished at $(date)"
