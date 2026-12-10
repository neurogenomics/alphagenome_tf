from __future__ import annotations

import argparse
from pathlib import Path

import jax

from alphagenome_tf.finetune import (
    H5DataModule,
    create_model_with_heads,
    prepare_head_specs_from_targets_csv,
)
from alphagenome_tf.finetune.train import register_predefined_heads, train


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a predefined AlphaGenome ChIP head on H5 data."
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        required=True,
        help="Directory containing preprocessed train.h5, valid.h5, and test.h5 files.",
    )
    parser.add_argument(
        "--targets", type=Path, required=True, help="Path to CSV file with head specs."
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Directory to save trained model.",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=Path,
        required=True,
        help="Directory to save checkpoints during training.",
    )
    parser.add_argument(
        "--batch_size", type=int, default=1, help="Training batch size per device."
    )
    parser.add_argument(
        "--head_name",
        type=str,
        default="chip_tf_901",
        help="Alias to register for the predefined head instance.",
    )
    parser.add_argument(
        "--head_kind",
        type=str,
        default="chip_tf",
        choices=("chip_tf", "chip_histone"),
        help="Predefined AlphaGenome head kind to instantiate.",
    )
    parser.add_argument(
        "--window_size",
        type=int,
        default=1_048_576,
        help="Input sequence window size.",
    )
    parser.add_argument(
        "--num_epochs", type=int, default=10, help="Number of training epochs."
    )
    parser.add_argument(
        "--lr", type=float, default=5e-4, help="Learning rate for optimizer."
    )
    parser.add_argument(
        "--weight_decay", type=float, default=1e-3, help="Weight decay for optimizer."
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility."
    )
    parser.add_argument(
        "--target_bin_size",
        type=int,
        default=128,
        help="Bin H5 targets by this factor before training.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="Number of H5 batch-loading worker processes.",
    )
    parser.add_argument(
        "--smoke_test",
        action="store_true",
        help="Run a quick smoke test with fewer epochs and smaller batch size.",
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Whether to log training metrics to Weights & Biases.",
    )
    parser.add_argument(
        "--wandb_run_name",
        type=str,
        default="chip-test",
        help="Run name in Weights & Biases.",
    )

    args = parser.parse_args()

    num_epochs = args.num_epochs
    num_devices = jax.device_count()
    batch_size = args.batch_size * num_devices

    print(f"Training on {num_devices} GPUs")

    if args.smoke_test:
        num_epochs = 1
        batch_size = num_devices

    head_specs = prepare_head_specs_from_targets_csv(
        targets_csv=args.targets,
        head_id=args.head_name,
        h5_path=args.data_dir / "train.h5",
        source="predefined",
        kind=args.head_kind,
        organism="HOMO_SAPIENS",
    )
    register_predefined_heads(head_specs)
    print(f"Registered predefined head: {args.head_name!r} ({args.head_kind})")

    data_module = H5DataModule(
        head_specs=head_specs,
        h5_path=args.data_dir,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        target_bin_size=args.target_bin_size,
        target_pooling="mean",
        num_workers=args.num_workers,
    )
    if args.smoke_test:
        for split, limit in (("train", 10), ("valid", 5), ("test", 5)):
            if split in data_module._intervals:
                data_module._intervals[split] = data_module._intervals[split][:limit]
            if split in data_module._split_metadata:
                data_module._split_metadata[split]["num_seqs"] = min(
                    int(data_module._split_metadata[split]["num_seqs"]),
                    limit,
                )

    model = create_model_with_heads(
        model_version="all_folds",
        heads=[args.head_name],
        use_transformer_output_only=True,
    )

    model.freeze_backbone()

    train(
        model,
        data_module,
        head_specs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        num_epochs=num_epochs,
        seed=args.seed,
        heads_only=True,
        checkpoint_dir=args.checkpoint_dir,
        organism="HOMO_SAPIENS",
        best_metric="valid_loss",
        best_metric_mode="min",
        early_stopping_patience=5,
        early_stopping_min_delta=0.0,
        verbose=True,
        use_wandb=args.wandb,
        wandb_run_name=args.wandb_run_name,
    )


if __name__ == "__main__":
    main()
