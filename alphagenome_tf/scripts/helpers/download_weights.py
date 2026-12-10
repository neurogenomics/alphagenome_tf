import kagglehub
import argparse
from pathlib import Path



def main():
    parser = argparse.ArgumentParser(description="Download model weights for AlphaGenome")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default="../../../assets/",
        help="Directory to save the downloaded model weights",
    )
    parser.add_argument(
        "--fold",
        type=str,
        default="all_folds",
        help="Which fold to download",
        choices=["fold_0", "fold_1", "fold_2", "fold_3", "all_folds"],
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Whether to overwrite existing files in the output directory",
    )
    args = parser.parse_args()

    Path.mkdir(args.output_dir, exist_ok=True)

    path = kagglehub.model_download(
        f"google/alphagenome/jax/{args.fold}",
        output_dir=args.output_dir / args.fold,
    )

    print(path)

if __name__ == "__main__":
    main()