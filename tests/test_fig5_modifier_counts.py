from __future__ import annotations

from argparse import Namespace

import h5py
import numpy as np
import pandas as pd
import pysam

from figures.fig5.calculate_modifier_counts import (
    calculate_counts,
    count_background_snps,
    model_window_bounds,
    summary_frame,
    update_histogram,
)
from figures.fig5.plot_modifier_counts import binned_histogram


def test_model_window_uses_exact_even_length_interval():
  lower, upper = model_window_bounds(np.array([1_000]), 8)
  assert lower.tolist() == [996]
  assert upper.tolist() == [1004]


def test_count_background_snps_respects_bounds_and_excludes_focal():
  focal = np.array([1_000])
  background = np.array([995, 996, 999, 1_000, 1_003, 1_004])
  counts = count_background_snps(focal, background, sequence_length=8)
  # The interval is [996, 1004); 1000 is then removed as the focal SNP.
  assert counts.tolist() == [3]


def test_count_background_snps_does_not_remove_absent_focal():
  focal = np.array([100, 200])
  background = np.array([98, 102, 198, 202])
  counts = count_background_snps(focal, background, sequence_length=10)
  assert counts.tolist() == [2, 2]


def test_histogram_summary_and_plot_rebinning():
  histograms: dict[str, np.ndarray] = {}
  update_histogram(histograms, "ALL", np.array([0, 1, 1, 3]))
  update_histogram(histograms, "ALL", np.array([3, 4]))
  update_histogram(histograms, "EUR", np.array([1, 3]))
  summary = summary_frame(histograms)

  all_rows = summary[summary.superpopulation == "ALL"]
  assert all_rows.n_variant_haplotypes.sum() == 6
  assert np.isclose(all_rows.fraction.sum(), 1)

  binned = binned_histogram(summary, bin_width=2)
  all_binned = binned[binned.superpopulation == "ALL"]
  assert all_binned.bin_start.tolist() == [0, 2, 4]
  assert all_binned.n_variant_haplotypes.tolist() == [3, 2, 1]
  assert np.isclose(all_binned.percentage.sum(), 100)


def test_binned_histogram_rejects_missing_columns():
  data = pd.DataFrame({"modifier_snp_count": [1]})
  try:
    binned_histogram(data, bin_width=10)
  except ValueError as error:
    assert "missing columns" in str(error).lower()
  else:
    raise AssertionError("Expected missing summary columns to be rejected")


def test_calculation_uses_only_biallelic_snps(tmp_path):
  scores_dir = tmp_path / "scores"
  scores_dir.mkdir()
  (scores_dir / "sample_h1.h5").touch()
  (scores_dir / "sample_h2.h5").touch()

  reference = scores_dir / "1000G_hg38.h5"
  with h5py.File(reference, "w") as handle:
    handle.create_dataset("chr", data=np.array([b"chr1", b"chr1"]))
    handle.create_dataset("pos", data=np.array([10, 20], dtype=np.uint32))

  metadata = tmp_path / "metadata.txt"
  metadata.write_text("SampleID Superpopulation\nsample EUR\n")
  vcf_dir = tmp_path / "vcfs"
  vcf_dir.mkdir()
  vcf = vcf_dir / (
      "1kGP_high_coverage_Illumina.chr1.filtered."
      "SNV_INDEL_SV_phased_panel.vcf.gz"
  )
  uncompressed_vcf = tmp_path / "records.vcf"
  uncompressed_vcf.write_text(
      "##fileformat=VCFv4.2\n"
      "##contig=<ID=chr1>\n"
      '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
      "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tsample\n"
      "chr1\t10\t.\tA\tG\t.\tPASS\t.\tGT\t1|0\n"
      "chr1\t12\t.\tC\tT\t.\tPASS\t.\tGT\t0|1\n"
      "chr1\t14\t.\tA\tAT\t.\tPASS\t.\tGT\t1|1\n"
      "chr1\t16\t.\tG\tA,C\t.\tPASS\t.\tGT\t1|2\n"
  )
  pysam.tabix_compress(str(uncompressed_vcf), str(vcf), force=True)
  output = tmp_path / "counts.h5"
  summary = tmp_path / "summary.csv"

  calculate_counts(
      Namespace(
          scores_dir=scores_dir,
          reference=reference,
          vcf_dir=vcf_dir,
          metadata=metadata,
          output=output,
          summary=summary,
          sequence_length=10,
          force=False,
      )
  )

  with h5py.File(output, "r") as handle:
    assert bool(handle.attrs["complete"])
    assert handle.attrs["variant_filter"] == "biallelic SNPs only"
    assert handle["modifier_snp_count"][:].tolist() == [[[0, 1]], [[0, 0]]]
  summary_data = pd.read_csv(summary)
  all_rows = summary_data[summary_data.superpopulation == "ALL"]
  assert all_rows.n_variant_haplotypes.sum() == 4
