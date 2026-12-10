from __future__ import annotations

import h5py
import numpy as np
import pandas as pd
import pytest

from figures.fig5.calculate_background_effect_distance import DISTANCE_LABELS
from figures.fig5.calculate_background_effect_distance_enrichment import (
    calculate_enrichment,
    centred_bootstrap_p_value,
    main as enrichment_main,
)
from figures.fig5.calculate_background_effect_distance_confidence import (
    assign_genomic_blocks,
    cluster_bootstrap_percentages,
)
from figures.fig5.plot_background_effect_distance import (
    compact_distance_label,
    load_confidence_summary,
    load_histograms,
    plot_figure,
    summarize_tail,
)


def test_summarize_tail_uses_one_pooled_threshold():
  edges = np.array([0.0, 1.0, 2.0, 3.0])
  histograms = np.array([[80, 15, 5], [20, 20, 60]])

  summary = summarize_tail(histograms, edges, tail_fraction=0.25)

  assert summary["tail_index"] == 2
  assert summary["threshold"] == 2.0
  assert summary["observed_fraction"] == 0.325
  np.testing.assert_array_equal(summary["tail_counts"], [5, 60])
  np.testing.assert_allclose(
      summary["fold_enrichment"], [0.05 / 0.325, 0.6 / 0.325]
  )


def test_assign_genomic_blocks_keeps_chromosomes_separate():
  chromosomes = np.array(["chr1", "chr1", "chr1", "chr2"])
  positions = np.array([1, 99, 101, 1])

  indices, block_chromosomes, starts, ends = assign_genomic_blocks(
      chromosomes, positions, block_size_bp=100
  )

  np.testing.assert_array_equal(indices, [0, 0, 1, 2])
  np.testing.assert_array_equal(block_chromosomes, ["chr1", "chr1", "chr2"])
  np.testing.assert_array_equal(starts, [0, 100, 0])
  np.testing.assert_array_equal(ends, [100, 200, 100])


def test_cluster_bootstrap_percentages_are_reproducible():
  totals = np.full((4, 3, 2), 100, dtype=np.int64)
  events = np.empty((4, 3, 2, 2), dtype=np.int64)
  events[:, :, 0, :] = (20, 10)
  events[:, :, 1, :] = (5, 1)
  block_chromosomes = np.array(["chr1", "chr1", "chr2", "chr2"])

  first = cluster_bootstrap_percentages(
      totals, events, block_chromosomes, replicates=20, random_seed=7
  )
  second = cluster_bootstrap_percentages(
      totals, events, block_chromosomes, replicates=20, random_seed=7
  )

  for first_values, second_values in zip(first, second):
    np.testing.assert_array_equal(first_values, second_values)
  np.testing.assert_allclose(first[0], [[20, 10], [5, 1]])
  np.testing.assert_allclose(first[1], first[0])
  np.testing.assert_allclose(first[2], first[0])


def test_cluster_bootstrap_rejects_unstable_sparse_cells():
  totals = np.zeros((2, 2, 1), dtype=np.int64)
  totals[0, 0, 0] = 100
  events = np.zeros((2, 2, 1, 1), dtype=np.int64)
  events[0, 0, 0, 0] = 10

  with pytest.raises(ValueError, match="Too few bootstrap replicates"):
    cluster_bootstrap_percentages(
        totals,
        events,
        np.array(["chr1", "chr1"]),
        replicates=100,
        random_seed=7,
    )


def test_load_inputs_and_plot_run_end_to_end(tmp_path):
  input_path = tmp_path / "histograms.h5"
  confidence_path = tmp_path / "confidence.h5"
  edges = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
  histograms = np.array([
      [40, 30, 20, 10],
      [55, 25, 15, 5],
      [70, 20, 8, 2],
  ])
  labels = np.array(["1-32 bp", "33-64 bp", ">64 bp"], dtype=object)
  with h5py.File(input_path, "w") as handle:
    handle.attrs["complete"] = True
    handle.create_dataset("difference_edges", data=edges)
    handle.create_dataset("histogram_counts", data=histograms)
    handle.create_dataset(
        "distance_labels",
        data=labels,
        dtype=h5py.string_dtype(encoding="utf-8"),
    )
  fractions = np.array([0.1, 0.05, 0.01, 0.005, 0.001])
  percentages = np.array([
      [30.0, 20.0, 10.0],
      [20.0, 10.0, 5.0],
      [10.0, 5.0, 1.0],
      [5.0, 2.0, 0.5],
      [1.0, 0.1, 0.0],
  ])
  with h5py.File(confidence_path, "w") as handle:
    handle.attrs["complete"] = True
    handle.create_dataset("tail_fractions", data=fractions)
    handle.create_dataset("percentages", data=percentages)
    handle.create_dataset("confidence_low", data=percentages * 0.9)
    handle.create_dataset("confidence_high", data=percentages * 1.1)
    handle.create_dataset(
        "grouped_totals", data=np.full((2, 2, 3), 25, dtype=np.int64)
    )
    handle.create_dataset(
        "distance_labels",
        data=labels,
        dtype=h5py.string_dtype(encoding="utf-8"),
    )

  loaded_edges, loaded_histograms, loaded_labels = load_histograms(input_path)
  np.testing.assert_array_equal(loaded_edges, edges)
  np.testing.assert_array_equal(loaded_histograms, histograms)
  assert loaded_labels == labels.tolist()
  loaded_confidence = load_confidence_summary(confidence_path)
  np.testing.assert_array_equal(loaded_confidence[0], fractions)
  np.testing.assert_array_equal(loaded_confidence[1], percentages)
  np.testing.assert_allclose(
      loaded_confidence[4], percentages.mean(axis=1)
  )
  assert loaded_confidence[5] == labels.tolist()

  output = tmp_path / "figure"
  plot_figure(
      loaded_confidence[0],
      loaded_confidence[1],
      loaded_confidence[2],
      loaded_confidence[3],
      loaded_confidence[4],
      loaded_labels,
      output,
  )
  assert output.with_suffix(".pdf").exists()
  assert output.with_suffix(".png").exists()
  sensitivity = output.with_name(f"{output.name}_sensitivity")
  assert sensitivity.with_suffix(".pdf").exists()
  assert sensitivity.with_suffix(".png").exists()


def test_compact_distance_label_uses_two_lines():
  assert compact_distance_label("33-64 bp") == "33–64\nbp"


def test_enrichment_aggregates_bins_and_is_reproducible():
  totals = np.full((4, 3, 11), 100, dtype=np.int64)
  events = np.full_like(totals, 10)
  events[:, :, :2] = 20
  chromosomes = np.array(["chr1", "chr1", "chr2", "chr2"])
  first = calculate_enrichment(totals, events, chromosomes, 20, 7)
  assert first == calculate_enrichment(totals, events, chromosomes, 20, 7)
  assert first["near_events"] == 480
  assert first["near_non_events"] == 1920
  assert first["far_events"] == 1080
  assert first["far_non_events"] == 9720
  assert first["near_percentage"] == 20
  assert first["far_percentage"] == 10
  assert first["odds_ratio"] == pytest.approx(2.25)
  assert first["confidence_low"] == pytest.approx(2.25)
  assert first["confidence_high"] == pytest.approx(2.25)
  assert first["p_value"] == 1 / 21
  assert first["p_value_at_resolution_limit"]


def test_enrichment_centred_p_value_uses_two_sided_plus_one_correction():
  p_value, extreme = centred_bootstrap_p_value(2, np.array([-1, 1, 2, 4, 5]))
  assert extreme == 3
  assert p_value == 4 / 6
  assert centred_bootstrap_p_value(0, np.array([-1, 0, 1])) == (1, 3)


def test_enrichment_intervals_capture_block_and_individual_variation():
  totals = np.full((4, 3, 11), 100, dtype=np.int64)
  events = np.full_like(totals, 10)
  events[:, :, :2] = (
      np.array([10, 20, 30, 40])[:, None, None]
      + np.array([0, 5, 10])[None, :, None]
  )
  result = calculate_enrichment(
      totals, events, np.array(["chr1", "chr1", "chr2", "chr2"]), 200, 7
  )
  assert result["odds_ratio"] == pytest.approx((0.30 / 0.70) / (0.10 / 0.90))
  assert result["confidence_low"] < result["odds_ratio"] < result["confidence_high"]


def test_enrichment_rejects_undefined_and_invalid_tables():
  totals = np.full((2, 2, 11), 100, dtype=np.int64)
  chromosomes = np.array(["chr1", "chr2"])
  with pytest.raises(ValueError, match="Pooled odds ratio is undefined"):
    calculate_enrichment(totals, np.zeros_like(totals), chromosomes, 20, 7)
  with pytest.raises(ValueError, match="Counts must be"):
    calculate_enrichment(totals, totals + 1, chromosomes, 20, 7)
  sparse_events = np.zeros_like(totals)
  sparse_events[:, 0, :] = 10
  with pytest.raises(ValueError, match="Bootstrap odds ratio is undefined"):
    calculate_enrichment(totals, sparse_events, chromosomes, 100, 7)


def test_enrichment_hdf5_to_csv_and_input_validation(tmp_path, monkeypatch):
  source = tmp_path / "counts.h5"
  output = tmp_path / "enrichment.csv"
  totals = np.full((4, 3, 11), 100, dtype=np.int64)
  events = np.full((4, 3, 2, 11), 10, dtype=np.int64)
  events[:, :, 1, :2] = 20
  with h5py.File(source, "w") as handle:
    handle.attrs.update({"complete": True, "block_size_bp": 5_000_000})
    handle.create_dataset("tail_fractions", data=[0.05, 0.01])
    handle.create_dataset("effect_thresholds", data=[0.02, 0.04])
    handle.create_dataset("grouped_totals", data=totals)
    handle.create_dataset("grouped_events", data=events)
    for name, values in (
        ("distance_labels", DISTANCE_LABELS),
        ("block_chromosomes", ["chr1", "chr1", "chr2", "chr2"]),
    ):
      handle.create_dataset(name, data=np.array(values, dtype=object),
                            dtype=h5py.string_dtype("utf-8"))
  monkeypatch.setattr("sys.argv", ["enrichment", "--input", str(source),
                                  "--output", str(output),
                                  "--bootstrap-replicates", "20", "--force"])
  enrichment_main()
  result = pd.read_csv(output).iloc[0]
  assert result["odds_ratio"] == pytest.approx(2.25)
  assert result["effect_threshold"] == 0.04
  assert result["block_size_bp"] == 5_000_000
  with h5py.File(source, "r+") as handle:
    handle.attrs["complete"] = False
  with pytest.raises(ValueError, match="incomplete"):
    enrichment_main()
  with h5py.File(source, "r+") as handle:
    handle.attrs["complete"] = True
    handle["tail_fractions"][:] = [0.05, 0.005]
  with pytest.raises(ValueError, match="exactly one global top-1%"):
    enrichment_main()
