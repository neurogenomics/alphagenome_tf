"""Relate variant-score changes to local sequence divergence from hg38.

For each autosomal focal variant and haplotype, this script calculates the
largest absolute score difference from hg38 across output tracks. It then
groups those differences by the number of non-reference SNPs carried in
several windows around the focal variant.
"""

from __future__ import annotations

from array import array
from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pysam


ROOT = Path(__file__).resolve().parents[2]
SCORES_DIR = ROOT / "results" / "merged_scores"
DEFAULT_SCORES_DIR = SCORES_DIR
REFERENCE_PATH = SCORES_DIR / "1000G_hg38.h5"
DEFAULT_REFERENCE = REFERENCE_PATH
DEFAULT_METADATA = (
    ROOT / "data" / "metadata" / "20130606_g1k_3202_samples_ped_population.txt"
)
SCORE_DATASET = "centre_mask_lfc"
SUPERPOPULATIONS = ("AFR", "AMR", "EAS", "EUR", "SAS")
VCF_DIR = ROOT / "data" / "1000G"
OUTPUT_PATH = ROOT / "results" / "local_context_diffs_by_variant_count.csv"
NEAREST_OUTPUT_PATH = ROOT / "results" / "local_context_diffs_by_nearest_variant.csv"

AUTOSOMES = tuple(f"chr{chrom}" for chrom in range(1, 23))
WINDOW_RADII_BP = (1_000, 5_000, 10_000, 50_000)
NEAREST_BIN_UPPER_BP = (128, 512, 1_000, 5_000, 10_000, 50_000)
NEAREST_BIN_LABELS = (
    "0-128 bp",
    "129-512 bp",
    "0.5-1 kb",
    "1-5 kb",
    "5-10 kb",
    "10-50 kb",
    ">50 kb",
)
DELTA_HISTOGRAM_EDGES = np.linspace(0, 1, 10_001)
CHUNK_ROWS = 5_000


def discover_haplotypes(
    scores_dir: Path | None = None,
) -> list[tuple[str, int, Path]]:
  """Return scored haplotypes as (sample, haplotype number, HDF5 path)."""
  directory = SCORES_DIR if scores_dir is None else scores_dir
  discovered: dict[str, dict[int, Path]] = {}
  for path in directory.glob("*_h[12].h5"):
    sample, haplotype_text = path.stem.rsplit("_h", maxsplit=1)
    discovered.setdefault(sample, {})[int(haplotype_text)] = path
  if scores_dir is not None:
    incomplete = sorted(
        sample for sample, paths in discovered.items() if set(paths) != {1, 2}
    )
    if incomplete:
      raise ValueError(
          "Scored samples are missing a haplotype: " + ", ".join(incomplete)
      )
    if not discovered:
      raise ValueError(f"No *_h1.h5 and *_h2.h5 files found in {directory}")
  return [
      (sample, haplotype, discovered[sample][haplotype])
      for sample in sorted(discovered)
      for haplotype in sorted(discovered[sample])
  ]


def sample_superpopulations(
    metadata_path: Path, samples: set[str]
) -> dict[str, str]:
  """Map scored samples to 1000 Genomes superpopulations."""
  metadata = pd.read_csv(metadata_path, sep=r"\s+")
  mapping = metadata.set_index("SampleID")["Superpopulation"].to_dict()
  missing = sorted(samples - mapping.keys())
  if missing:
    raise ValueError("Samples absent from metadata: " + ", ".join(missing))
  populations = {sample: str(mapping[sample]) for sample in samples}
  unexpected = sorted(set(populations.values()) - set(SUPERPOPULATIONS))
  if unexpected:
    raise ValueError("Unexpected superpopulations: " + ", ".join(unexpected))
  return populations


def chromosome_vcf_path(chromosome: str) -> Path:
  """Return the phased 1000 Genomes VCF for an autosome."""
  chrom = chromosome.removeprefix("chr")
  return (
      VCF_DIR
      / f"1kGP_high_coverage_Illumina.chr{chrom}.filtered."
      "SNV_INDEL_SV_phased_panel.vcf.gz"
  )


def load_nonreference_positions(
    chromosome: str,
    haplotypes: list[tuple[str, int, Path]],
) -> dict[tuple[str, int], np.ndarray]:
  """Load positions at which each haplotype differs from hg38."""
  samples = sorted({sample for sample, _, _ in haplotypes})
  positions = {(sample, hap): array("I") for sample, hap, _ in haplotypes}

  with pysam.VariantFile(chromosome_vcf_path(chromosome)) as vcf:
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
        for hap_index in (0, 1):
          if len(genotype) > hap_index and genotype[hap_index] == 1:
            positions[(sample, hap_index + 1)].append(record.pos)

  return {
      haplotype: np.unique(
          np.asarray(haplotype_positions, dtype=np.int32)
      )
      for haplotype, haplotype_positions in positions.items()
  }


def count_background_variants(
    focal_positions: np.ndarray,
    background_positions: np.ndarray,
    radius_bp: int,
) -> np.ndarray:
  """Count nearby background SNPs, excluding the focal position itself."""
  left = np.searchsorted(
      background_positions, focal_positions - radius_bp, side="left"
  )
  right = np.searchsorted(
      background_positions, focal_positions + radius_bp, side="right"
  )
  counts = (right - left).astype(np.int32)

  focal_indices = np.searchsorted(background_positions, focal_positions)
  in_bounds = focal_indices < len(background_positions)
  focal_present = np.zeros(len(focal_positions), dtype=bool)
  focal_present[in_bounds] = (
      background_positions[focal_indices[in_bounds]]
      == focal_positions[in_bounds]
  )
  counts -= focal_present
  return counts


def nearest_background_distance(
    focal_positions: np.ndarray,
    background_positions: np.ndarray,
) -> np.ndarray:
  """Find the nearest background SNP while excluding the focal position."""
  if not len(background_positions):
    return np.full(len(focal_positions), np.iinfo(np.int32).max)

  right_indices = np.searchsorted(background_positions, focal_positions)
  right_in_bounds = right_indices < len(background_positions)
  focal_present = np.zeros(len(focal_positions), dtype=bool)
  focal_present[right_in_bounds] = (
      background_positions[right_indices[right_in_bounds]]
      == focal_positions[right_in_bounds]
  )
  right_indices = right_indices + focal_present

  right_distances = np.full(len(focal_positions), np.iinfo(np.int32).max)
  right_in_bounds = right_indices < len(background_positions)
  right_distances[right_in_bounds] = (
      background_positions[right_indices[right_in_bounds]]
      - focal_positions[right_in_bounds]
  )

  left_indices = np.searchsorted(background_positions, focal_positions) - 1
  left_distances = np.full(len(focal_positions), np.iinfo(np.int32).max)
  left_in_bounds = left_indices >= 0
  left_distances[left_in_bounds] = (
      focal_positions[left_in_bounds]
      - background_positions[left_indices[left_in_bounds]]
  )
  return np.minimum(left_distances, right_distances)


def update_nearest_histograms(
    totals: np.ndarray,
    histograms: np.ndarray,
    distances: np.ndarray,
    differences: np.ndarray,
) -> None:
  """Accumulate score-difference distributions by nearest distance."""
  bins = np.searchsorted(NEAREST_BIN_UPPER_BP, distances, side="left")
  totals += np.bincount(bins, minlength=len(NEAREST_BIN_LABELS))
  for bin_index in np.unique(bins):
    bin_differences = np.clip(
        differences[bins == bin_index],
        DELTA_HISTOGRAM_EDGES[0],
        DELTA_HISTOGRAM_EDGES[-1],
    )
    histograms[bin_index] += np.histogram(
        bin_differences, bins=DELTA_HISTOGRAM_EDGES
    )[0]


def histogram_quantile(histogram: np.ndarray, quantile: float) -> float:
  """Estimate a quantile by interpolation within a narrow histogram bin."""
  cumulative = np.cumsum(histogram)
  target = quantile * cumulative[-1]
  bin_index = min(
      int(np.searchsorted(cumulative, target, side="left")),
      len(histogram) - 1,
  )
  previous = cumulative[bin_index - 1] if bin_index else 0
  fraction = (
      (target - previous) / histogram[bin_index]
      if histogram[bin_index]
      else 0
  )
  lower = DELTA_HISTOGRAM_EDGES[bin_index]
  upper = DELTA_HISTOGRAM_EDGES[bin_index + 1]
  return float(lower + fraction * (upper - lower))


def nearest_summary_rows(
    totals: np.ndarray,
    histograms: np.ndarray,
) -> list[dict[str, object]]:
  """Return boxplot quantiles for each nearest-distance bin."""
  return [
      {
          "distance_bin": bin_index,
          "distance_label": label,
          "n_variant_haplotypes": int(totals[bin_index]),
          "q05": histogram_quantile(histograms[bin_index], 0.05),
          "q25": histogram_quantile(histograms[bin_index], 0.25),
          "median": histogram_quantile(histograms[bin_index], 0.5),
          "q75": histogram_quantile(histograms[bin_index], 0.75),
          "q95": histogram_quantile(histograms[bin_index], 0.95),
      }
      for bin_index, label in enumerate(NEAREST_BIN_LABELS)
  ]


def update_accumulator(
    accumulator: dict[str, np.ndarray],
    counts: np.ndarray,
    differences: np.ndarray,
) -> None:
  """Add a score chunk to exact-count summary accumulators."""
  required_size = int(counts.max()) + 1
  current_size = len(accumulator["n"])
  if required_size > current_size:
    padding = required_size - current_size
    accumulator["n"] = np.pad(accumulator["n"], (0, padding))
    accumulator["sum"] = np.pad(accumulator["sum"], (0, padding))
    accumulator["sum_squares"] = np.pad(
        accumulator["sum_squares"], (0, padding)
    )

  size = len(accumulator["n"])
  differences_float64 = differences.astype(np.float64, copy=False)
  accumulator["n"] += np.bincount(counts, minlength=size)
  accumulator["sum"] += np.bincount(
      counts, weights=differences_float64, minlength=size
  )
  accumulator["sum_squares"] += np.bincount(
      counts, weights=np.square(differences_float64), minlength=size
  )


def summarized_rows(
    radius_bp: int, accumulator: dict[str, np.ndarray]
) -> list[dict[str, object]]:
  """Collapse counts above their weighted 99th percentile into one bin."""
  sample_counts = accumulator["n"]
  cutoff = int(
      np.searchsorted(np.cumsum(sample_counts), 0.99 * sample_counts.sum())
  )
  rows = []

  for count in range(cutoff + 1):
    if sample_counts[count] == 0:
      continue
    rows.append(
        summary_row(
            radius_bp,
            count,
            str(count),
            False,
            sample_counts[count],
            accumulator["sum"][count],
            accumulator["sum_squares"][count],
        )
    )

  overflow_n = sample_counts[cutoff + 1 :].sum()
  if overflow_n:
    rows.append(
        summary_row(
            radius_bp,
            cutoff + 1,
            f">{cutoff}",
            True,
            overflow_n,
            accumulator["sum"][cutoff + 1 :].sum(),
            accumulator["sum_squares"][cutoff + 1 :].sum(),
        )
    )
  return rows


def summary_row(
    radius_bp: int,
    count: int,
    count_label: str,
    is_overflow: bool,
    n: int,
    value_sum: float,
    square_sum: float,
) -> dict[str, object]:
  """Create one count-bin summary row."""
  mean = value_sum / n
  variance = (
      max((square_sum - value_sum**2 / n) / (n - 1), 0) if n > 1 else 0
  )
  return {
      "window_radius_bp": radius_bp,
      "count": count,
      "count_label": count_label,
      "is_overflow": is_overflow,
      "n_variant_haplotypes": int(n),
      "mean_max_abs_delta": mean,
      "sd_max_abs_delta": np.sqrt(variance),
  }


def main() -> None:
  haplotypes = discover_haplotypes()
  accumulators = {
      radius: {
          "n": np.zeros(1, dtype=np.int64),
          "sum": np.zeros(1, dtype=np.float64),
          "sum_squares": np.zeros(1, dtype=np.float64),
      }
      for radius in WINDOW_RADII_BP
  }
  nearest_totals = np.zeros(len(NEAREST_BIN_LABELS), dtype=np.int64)
  nearest_histograms = np.zeros(
      (len(NEAREST_BIN_LABELS), len(DELTA_HISTOGRAM_EDGES) - 1),
      dtype=np.int64,
  )

  with ExitStack() as stack:
    reference_file = stack.enter_context(h5py.File(REFERENCE_PATH, "r"))
    reference_scores = reference_file["centre_mask_lfc"]
    panel_chromosomes = reference_file["chr"][:].astype(str)
    panel_positions = reference_file["pos"][:].astype(np.int64)
    haplotype_scores = {
        (sample, hap): stack.enter_context(h5py.File(path, "r"))[
            "centre_mask_lfc"
        ]
        for sample, hap, path in haplotypes
    }

    for chromosome in AUTOSOMES:
      chromosome_rows = np.flatnonzero(panel_chromosomes == chromosome)
      if not len(chromosome_rows):
        continue
      chromosome_start = int(chromosome_rows[0])
      chromosome_stop = int(chromosome_rows[-1]) + 1
      background_positions = load_nonreference_positions(
          chromosome, haplotypes
      )

      for start in range(chromosome_start, chromosome_stop, CHUNK_ROWS):
        stop = min(start + CHUNK_ROWS, chromosome_stop)
        focal_positions = panel_positions[start:stop]
        reference_chunk = reference_scores[start:stop].astype(np.float32)

        for sample, hap, _ in haplotypes:
          haplotype_chunk = haplotype_scores[(sample, hap)][
              start:stop
          ].astype(np.float32)
          differences = np.max(
              np.abs(haplotype_chunk - reference_chunk), axis=1
          )
          background = background_positions[(sample, hap)]
          distances = nearest_background_distance(focal_positions, background)
          update_nearest_histograms(
              nearest_totals,
              nearest_histograms,
              distances,
              differences,
          )
          for radius in WINDOW_RADII_BP:
            counts = count_background_variants(
              focal_positions,
              background,
              radius,
            )
            update_accumulator(accumulators[radius], counts, differences)

        print(
            f"{chromosome}: processed variants "
            f"{start - chromosome_start:,}-{stop - chromosome_start:,} "
            f"of {chromosome_stop - chromosome_start:,}"
        )

  rows = [
      row
      for radius in WINDOW_RADII_BP
      for row in summarized_rows(radius, accumulators[radius])
  ]
  pd.DataFrame(rows).to_csv(OUTPUT_PATH, index=False)
  print(f"Wrote {OUTPUT_PATH}")
  pd.DataFrame(
      nearest_summary_rows(nearest_totals, nearest_histograms)
  ).to_csv(NEAREST_OUTPUT_PATH, index=False)
  print(f"Wrote {NEAREST_OUTPUT_PATH}")


if __name__ == "__main__":
  main()
