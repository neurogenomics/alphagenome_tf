"""Count haplotype-specific background SNPs in each model input window.

The personalized FASTAs were generated from biallelic SNPs only. This script
therefore ignores indels, structural variants, and multiallelic records. The
focal panel SNP is excluded because scoring explicitly installs its reference
and alternate alleles after extracting the personalized sequence context.
"""

from __future__ import annotations

import argparse
from array import array
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pysam

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCORES_DIR = ROOT / "results" / "merged_scores"
DEFAULT_REFERENCE = DEFAULT_SCORES_DIR / "1000G_hg38.h5"
DEFAULT_VCF_DIR = ROOT / "data" / "1000G"
DEFAULT_METADATA = (
    ROOT / "data" / "metadata" / "20130606_g1k_3202_samples_ped_population.txt"
)
DEFAULT_OUTPUT = ROOT / "results" / "fig5" / "modifier_snp_counts.h5"
DEFAULT_SUMMARY = ROOT / "results" / "fig5" / "modifier_snp_count_histogram.csv"
MODEL_SEQUENCE_LENGTH = 1_048_576
HAPLOTYPES = (1, 2)


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--scores-dir", type=Path, default=DEFAULT_SCORES_DIR)
  parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
  parser.add_argument("--vcf-dir", type=Path, default=DEFAULT_VCF_DIR)
  parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
  parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
  parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
  parser.add_argument(
      "--sequence-length", type=int, default=MODEL_SEQUENCE_LENGTH
  )
  parser.add_argument(
      "--force", action="store_true", help="Replace existing outputs."
  )
  return parser.parse_args()


def discover_samples(scores_dir: Path) -> list[str]:
  """Return samples with both scored haplotypes."""
  haplotypes: dict[str, set[int]] = {}
  for path in scores_dir.glob("*_h[12].h5"):
    sample, haplotype = path.stem.rsplit("_h", maxsplit=1)
    haplotypes.setdefault(sample, set()).add(int(haplotype))

  incomplete = sorted(
      sample for sample, observed in haplotypes.items() if observed != {1, 2}
  )
  if incomplete:
    raise ValueError(
        "Scored samples are missing a haplotype: " + ", ".join(incomplete)
    )
  if not haplotypes:
    raise ValueError(f"No *_h1.h5 and *_h2.h5 files found in {scores_dir}")
  return sorted(haplotypes)


def chromosome_vcf_path(vcf_dir: Path, chromosome: str) -> Path:
  """Return the phased 1000 Genomes VCF for one chromosome."""
  chrom = chromosome.removeprefix("chr")
  suffix = ".v2" if chrom == "X" else ""
  return vcf_dir / (
      f"1kGP_high_coverage_Illumina.chr{chrom}.filtered."
      f"SNV_INDEL_SV_phased_panel{suffix}.vcf.gz"
  )


def load_nonreference_snp_positions(
    vcf_path: Path, samples: list[str]
) -> dict[tuple[str, int], np.ndarray]:
  """Load carried biallelic SNP positions for each phased haplotype."""
  positions = {
      (sample, haplotype): array("I")
      for sample in samples
      for haplotype in HAPLOTYPES
  }

  with pysam.VariantFile(vcf_path) as vcf:
    vcf.subset_samples(samples)
    for record in vcf:
      if (
          len(record.ref) != 1
          or not record.alts
          or len(record.alts) != 1
          or len(record.alts[0]) != 1
      ):
        continue

      for sample in samples:
        genotype = record.samples[sample].get("GT")
        if genotype is None:
          continue
        for haplotype_index in range(min(len(genotype), 2)):
          if genotype[haplotype_index] == 1:
            positions[(sample, haplotype_index + 1)].append(record.pos)

  return {
      key: np.unique(np.asarray(values, dtype=np.int64))
      for key, values in positions.items()
  }


def model_window_bounds(
    focal_positions: np.ndarray, sequence_length: int
) -> tuple[np.ndarray, np.ndarray]:
  """Return 1-based lower-inclusive and upper-exclusive model bounds."""
  lower = focal_positions.astype(np.int64, copy=False) - sequence_length // 2
  return lower, lower + sequence_length


def count_background_snps(
    focal_positions: np.ndarray,
    background_positions: np.ndarray,
    sequence_length: int,
) -> np.ndarray:
  """Count background SNPs in model windows, excluding each focal SNP."""
  lower, upper = model_window_bounds(focal_positions, sequence_length)
  left = np.searchsorted(background_positions, lower, side="left")
  right = np.searchsorted(background_positions, upper, side="left")
  counts = (right - left).astype(np.int64)

  focal_indices = np.searchsorted(background_positions, focal_positions)
  in_bounds = focal_indices < len(background_positions)
  focal_present = np.zeros(len(focal_positions), dtype=bool)
  focal_present[in_bounds] = (
      background_positions[focal_indices[in_bounds]]
      == focal_positions[in_bounds]
  )
  counts -= focal_present
  return counts


def update_histogram(
    histograms: dict[str, np.ndarray], group: str, counts: np.ndarray
) -> None:
  """Add integer observations to a dynamically sized histogram."""
  update = np.bincount(counts)
  current = histograms.get(group)
  if current is None:
    histograms[group] = update.astype(np.int64, copy=False)
    return
  if len(update) > len(current):
    current = np.pad(current, (0, len(update) - len(current)))
    histograms[group] = current
  current[: len(update)] += update


def summary_frame(histograms: dict[str, np.ndarray]) -> pd.DataFrame:
  """Convert exact-count histograms to a compact plotting table."""
  rows = []
  ordered_groups = ["ALL"] + sorted(
      group for group in histograms if group != "ALL"
  )
  for group in ordered_groups:
    histogram = histograms[group]
    total = int(histogram.sum())
    for count in np.flatnonzero(histogram):
      observations = int(histogram[count])
      rows.append({
          "superpopulation": group,
          "modifier_snp_count": int(count),
          "n_variant_haplotypes": observations,
          "fraction": observations / total,
      })
  return pd.DataFrame(rows)


def sample_superpopulations(
    metadata_path: Path, samples: list[str]
) -> dict[str, str]:
  """Map every scored sample to its 1000 Genomes superpopulation."""
  metadata = pd.read_csv(metadata_path, sep=r"\s+")
  mapping = metadata.set_index("SampleID")["Superpopulation"].to_dict()
  missing = sorted(set(samples) - mapping.keys())
  if missing:
    raise ValueError("Samples absent from metadata: " + ", ".join(missing))
  return {sample: str(mapping[sample]) for sample in samples}


def validate_panel_blocks(
    chromosomes: np.ndarray, positions: np.ndarray
) -> list[tuple[str, int, int]]:
  """Return contiguous chromosome blocks after validating panel ordering."""
  blocks = []
  seen: set[str] = set()
  start = 0
  while start < len(chromosomes):
    chromosome = str(chromosomes[start])
    stop = start + 1
    while stop < len(chromosomes) and chromosomes[stop] == chromosome:
      stop += 1
    if chromosome in seen:
      raise ValueError(f"Panel chromosome {chromosome} is not contiguous")
    if np.any(np.diff(positions[start:stop]) < 0):
      raise ValueError(f"Panel positions are not sorted within {chromosome}")
    seen.add(chromosome)
    blocks.append((chromosome, start, stop))
    start = stop
  return blocks


def calculate_counts(args: argparse.Namespace) -> None:
  """Calculate, store, and summarize all variant-haplotype SNP counts."""
  if args.sequence_length <= 0:
    raise ValueError("sequence length must be positive")
  for path in (args.reference, args.vcf_dir, args.metadata, args.scores_dir):
    if not path.exists():
      raise FileNotFoundError(path)
  for path in (args.output, args.summary):
    if path.exists() and not args.force:
      raise FileExistsError(
          f"Output exists; pass --force to replace it: {path}"
      )

  samples = discover_samples(args.scores_dir)
  populations = sample_superpopulations(args.metadata, samples)
  with h5py.File(args.reference, "r") as reference:
    chromosomes = reference["chr"][:].astype(str)
    positions = reference["pos"][:].astype(np.int64)
  blocks = validate_panel_blocks(chromosomes, positions)

  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.summary.parent.mkdir(parents=True, exist_ok=True)
  histograms: dict[str, np.ndarray] = {}
  max_uint16 = np.iinfo(np.uint16).max

  with h5py.File(args.output, "w") as output:
    output.attrs.update({
        "complete": False,
        "reference_h5": str(args.reference.resolve()),
        "vcf_dir": str(args.vcf_dir.resolve()),
        "sequence_length_bp": args.sequence_length,
        "window_coordinates": "1-based lower-inclusive, upper-exclusive",
        "variant_filter": "biallelic SNPs only",
        "focal_snp_excluded": True,
        "panel_row_alignment": "Rows match reference_h5",
    })
    string_dtype = h5py.string_dtype(encoding="utf-8")
    output.create_dataset("sample_id", data=samples, dtype=string_dtype)
    output.create_dataset("haplotype", data=HAPLOTYPES, dtype=np.uint8)
    dataset = output.create_dataset(
        "modifier_snp_count",
        shape=(len(positions), len(samples), len(HAPLOTYPES)),
        dtype=np.uint16,
        chunks=(min(8192, len(positions)), 1, len(HAPLOTYPES)),
        compression="gzip",
        compression_opts=4,
        shuffle=True,
    )

    for chromosome, start, stop in blocks:
      vcf_path = chromosome_vcf_path(args.vcf_dir, chromosome)
      if not vcf_path.exists():
        raise FileNotFoundError(vcf_path)
      backgrounds = load_nonreference_snp_positions(vcf_path, samples)
      focal_positions = positions[start:stop]

      for sample_index, sample in enumerate(samples):
        sample_counts = np.empty(
            (len(focal_positions), len(HAPLOTYPES)), dtype=np.uint16
        )
        for haplotype_index, haplotype in enumerate(HAPLOTYPES):
          counts = count_background_snps(
              focal_positions,
              backgrounds[(sample, haplotype)],
              args.sequence_length,
          )
          maximum = int(counts.max(initial=0))
          if maximum > max_uint16:
            raise OverflowError(
                f"{chromosome} {sample} h{haplotype} count {maximum} "
                "exceeds uint16"
            )
          sample_counts[:, haplotype_index] = counts
          update_histogram(histograms, "ALL", counts)
          update_histogram(histograms, populations[sample], counts)
        dataset[start:stop, sample_index, :] = sample_counts

      print(
          f"{chromosome}: counted {stop - start:,} panel variants across "
          f"{len(samples) * len(HAPLOTYPES)} haplotypes"
      )

    output.attrs["complete"] = True

  summary_frame(histograms).to_csv(args.summary, index=False)
  print(f"Wrote count matrix to {args.output}")
  print(f"Wrote histogram summary to {args.summary}")


def main() -> None:
  calculate_counts(parse_args())


if __name__ == "__main__":
  main()
