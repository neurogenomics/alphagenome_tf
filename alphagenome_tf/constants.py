"""Project-local constants for preprocessing and training scripts."""

from __future__ import annotations

from pathlib import Path


SRC_PATH = Path(__file__).resolve().parent
PROJECT_PATH = SRC_PATH.parent

CHR_LIST = [
    "chr1",
    "chr2",
    "chr3",
    "chr4",
    "chr5",
    "chr6",
    "chr7",
    "chr8",
    "chr9",
    "chr10",
    "chr11",
    "chr12",
    "chr13",
    "chr14",
    "chr15",
    "chr16",
    "chr17",
    "chr18",
    "chr19",
    "chr20",
    "chr21",
    "chr22",
    "chrX",
    "chrY",
]

DATA_PATH = PROJECT_PATH / "data"
METADATA_PATH = DATA_PATH / "metadata"

HG38_PATH = DATA_PATH / "hg38.fa"
TARGETS_PATH = DATA_PATH / "targets.csv"
RESULTS_PATH = PROJECT_PATH / "results"
MODEL_PATH = PROJECT_PATH / "assets"
