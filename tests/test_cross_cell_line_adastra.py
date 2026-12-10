"""Tests for the cross-cell-line ADASTRA analysis."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from figures.fig3.run_fig3b_cross_cell import (
    assign_genomic_blocks,
    calculate_stratum_metrics,
    equal_tf_summary,
    extract_observation_scores,
    filter_eligible_observations,
    load_cohort,
    paired_block_bootstrap,
    paired_delta_tests,
)
from figures.fig3.plot_fig3_panels import _format_p_value, plot_3b_and_s5


def test_load_cohort_requires_both_model_cell_tracks(tmp_path: Path):
  targets = pd.DataFrame({
      "index": [0, 1, 2],
      "cell_type": ["hepg2", "k562", "hepg2"],
      "TF": ["TF1", "TF1", "TF2"],
  })
  targets_path = tmp_path / "targets.csv"
  targets.to_csv(targets_path, index=False)
  cltf_dir = tmp_path / "cltf"
  cltf_dir.mkdir()
  source = pd.DataFrame({
      "#chr": ["chr1", "chr1"],
      "pos": [10, 20],
      "ID": ["rs1", "rs2"],
      "ref": ["a", "c"],
      "alt": ["g", "t"],
      "delta_es": [1.0, -2.0],
      "total_cover": [30, 40],
      "fdrp_bh_ref": [0.1, 0.01],
      "fdrp_bh_alt": [0.01, 0.1],
  })
  source.to_csv(cltf_dir / "TF1_HepG2.tsv", sep="\t", index=False)
  source.to_csv(cltf_dir / "TF2_HepG2.tsv", sep="\t", index=False)

  cohort = load_cohort(cltf_dir, targets_path, min_variants=2)

  assert cohort["target_tf"].unique().tolist() == ["TF1"]
  assert cohort["target_index_HepG2"].unique().tolist() == [0]
  assert cohort["target_index_K562"].unique().tolist() == [1]
  assert cohort["ref"].tolist() == ["A", "C"]
  assert cohort["effect_preferred_allele"].tolist() == ["G", "C"]


def test_load_cohort_rejects_targets_out_of_prediction_order(tmp_path: Path):
  targets_path = tmp_path / "targets.csv"
  pd.DataFrame({
      "index": [0, 2],
      "cell_type": ["hepg2", "k562"],
      "TF": ["TF1", "TF1"],
  }).to_csv(targets_path, index=False)

  with pytest.raises(ValueError, match="prediction-vector order"):
    load_cohort(tmp_path, targets_path)


def test_extract_observation_scores_uses_tf_specific_cell_tracks():
  predictions = np.asarray([
      [0.2, 0.5, 0.7, 0.9],
      [1.2, 1.5, 1.7, 1.9],
  ])
  observations = pd.DataFrame({
      "variant_index": [0, 1, 0],
      "target_index_HepG2": [2, 5, 5],
      "target_index_K562": [7, 9, 9],
  })

  result = extract_observation_scores(
      predictions, observations, np.asarray([2, 5, 7, 9])
  )

  assert result["score_HepG2"].tolist() == pytest.approx([0.2, 1.5, 0.5])
  assert result["score_K562"].tolist() == pytest.approx([0.7, 1.9, 0.9])


def test_complete_case_threshold_and_correlation_deltas():
  effect = np.arange(1.0, 6.0)
  frame = pd.DataFrame({
      "target_tf": ["TF1"] * 5 + ["TF2"] * 4,
      "cell_line": ["HepG2"] * 9,
      "delta_es": np.concatenate([effect, np.arange(4.0)]),
      "score_HepG2": np.concatenate([effect, np.arange(4.0)]),
      "score_K562": np.concatenate([-effect, np.arange(4.0)]),
  })
  frame.loc[4, "score_K562"] = np.nan

  eligible = filter_eligible_observations(frame, min_variants=4)
  metrics = calculate_stratum_metrics(eligible)

  assert set(metrics["target_tf"]) == {"TF1", "TF2"}
  tf1 = metrics.set_index("target_tf").loc["TF1"]
  assert tf1["n_variants"] == 4
  assert tf1["rho_matched"] == pytest.approx(1.0)
  assert tf1["rho_mismatched"] == pytest.approx(-1.0)
  assert tf1["delta_rho"] == pytest.approx(2.0)
  assert tf1["delta_r"] == pytest.approx(2.0)


def test_equal_tf_summary_averages_cells_within_tf_first():
  metrics = pd.DataFrame({
      "target_tf": ["TF1", "TF1", "TF2"],
      "rho_matched": [1.0, 0.0, 3.0],
      "rho_mismatched": [-1.0, 0.0, 0.0],
      "delta_rho": [2.0, 0.0, 3.0],
      "r_matched": [1.0, 0.0, 3.0],
      "r_mismatched": [-1.0, 0.0, 0.0],
      "delta_r": [2.0, 0.0, 3.0],
      "direction_matched": [1.0, 0.5, 1.0],
      "direction_mismatched": [0.0, 0.5, 0.0],
      "delta_direction": [1.0, 0.0, 1.0],
  })

  summary = equal_tf_summary(metrics).set_index("metric")

  assert summary.loc["spearman", "delta"] == pytest.approx(2.0)
  assert summary.loc["pearson", "delta"] == pytest.approx(2.0)
  assert summary.loc["direction", "delta"] == pytest.approx(0.75)
  assert summary.loc["spearman", "n_tf"] == 2


def test_paired_block_bootstrap_preserves_perfect_deltas():
  effect = np.tile(np.arange(1.0, 6.0), 8)
  frame = pd.DataFrame({
      "target_tf": np.repeat(["TF1", "TF2"], 20),
      "cell_line": ["HepG2"] * 20 + ["K562"] * 20,
      "chrom": ["chr1"] * 40,
      "pos": np.arange(40) * 100 + 1,
      "delta_es": effect,
      "score_HepG2": np.concatenate([effect[:20], -effect[20:]]),
      "score_K562": np.concatenate([-effect[:20], effect[20:]]),
  })
  frame["genomic_block"] = assign_genomic_blocks(frame, 500)

  result = paired_block_bootstrap(frame, n_boot=30, seed=3).set_index("metric")

  assert result.loc["spearman", "delta_ci_low"] == pytest.approx(2.0)
  assert result.loc["spearman", "delta_ci_high"] == pytest.approx(2.0)
  assert result.loc["pearson", "delta_ci_low"] == pytest.approx(2.0)
  assert result.loc["direction", "delta_ci_low"] == pytest.approx(1.0)
  assert result["n_boot_valid"].ge(29).all()


def _delta_metrics(deltas: dict[str, list[float]]) -> pd.DataFrame:
  """Build a per-TF-cell table carrying the given per-stratum deltas."""
  frame = pd.DataFrame(deltas)
  for column in ("delta_rho", "delta_r", "delta_direction"):
    if column not in frame:
      frame[column] = 0.0
  return frame


def test_paired_delta_tests_covers_each_metric_and_scope():
  metrics = _delta_metrics({
      "target_tf": ["TF1", "TF1", "TF2", "TF3"],
      "cell_line": ["HepG2", "K562", "HepG2", "K562"],
      "delta_rho": [0.1, 0.3, 0.2, 0.4],
  })

  tests = paired_delta_tests(metrics)

  assert set(tests["metric"]) == {"spearman", "pearson", "direction"}
  assert set(tests["scope"]) == {"HepG2", "K562", "overall"}
  assert len(tests) == 9
  spearman = tests.loc[tests["metric"] == "spearman"].set_index("scope")
  assert spearman.loc["HepG2", "n"] == 2
  assert spearman.loc["K562", "n"] == 2
  assert spearman.loc["overall", "n"] == 3
  assert spearman.loc["HepG2", "mean_delta"] == pytest.approx(0.15)
  assert spearman.loc["overall", "mean_delta"] == pytest.approx(
      np.mean([0.2, 0.2, 0.4])
  )


def test_paired_delta_tests_is_two_sided_and_exact():
  deltas = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]
  metrics = _delta_metrics({
      "target_tf": [f"TF{index}" for index in range(8)],
      "cell_line": ["HepG2"] * 8,
      "delta_rho": deltas,
  })

  positive = paired_delta_tests(metrics)
  flipped = paired_delta_tests(
      metrics.assign(delta_rho=[-value for value in deltas])
  )

  positive_row = positive.loc[
      (positive["metric"] == "spearman") & (positive["scope"] == "HepG2")
  ].iloc[0]
  flipped_row = flipped.loc[
      (flipped["metric"] == "spearman") & (flipped["scope"] == "HepG2")
  ].iloc[0]
  assert positive_row["p_value"] == pytest.approx(2 * 0.5**8)
  assert flipped_row["p_value"] == pytest.approx(positive_row["p_value"])
  assert positive_row["mean_delta"] == pytest.approx(-flipped_row["mean_delta"])
  assert positive_row["median_delta"] == pytest.approx(0.225)


def test_paired_delta_tests_matches_scipy_on_panel_strata():
  rng = np.random.default_rng(11)
  deltas = rng.normal(0.1, 0.2, size=12)
  metrics = _delta_metrics({
      "target_tf": [f"TF{index}" for index in range(12)],
      "cell_line": ["K562"] * 12,
      "delta_r": deltas,
  })

  tests = paired_delta_tests(metrics).set_index(["metric", "scope"])

  expected = stats.wilcoxon(deltas, alternative="two-sided")
  assert tests.loc[("pearson", "K562"), "statistic"] == pytest.approx(
      expected.statistic
  )
  assert tests.loc[("pearson", "K562"), "p_value"] == pytest.approx(
      expected.pvalue
  )


def test_paired_delta_tests_ignores_missing_strata():
  metrics = _delta_metrics({
      "target_tf": ["TF1", "TF2", "TF3"],
      "cell_line": ["HepG2", "HepG2", "K562"],
      "delta_rho": [0.1, np.nan, 0.2],
  })

  tests = paired_delta_tests(metrics).set_index(["metric", "scope"])

  assert tests.loc[("spearman", "HepG2"), "n"] == 1
  assert tests.loc[("spearman", "overall"), "n"] == 2


def test_paired_delta_tests_requires_delta_columns():
  metrics = pd.DataFrame({
      "target_tf": ["TF1"],
      "cell_line": ["HepG2"],
      "delta_rho": [0.1],
  })

  with pytest.raises(ValueError, match="delta_r"):
    paired_delta_tests(metrics)


def test_plot_3b_and_s5_writes_pearson_and_spearman(tmp_path: Path):
  per_tf_cell = pd.DataFrame({
      "target_tf": ["TF1", "TF2", "TF3", "TF4"],
      "cell_line": ["HepG2", "HepG2", "K562", "K562"],
      "rho_mismatched": [0.1, 0.2, -0.1, 0.0],
      "rho_matched": [0.3, 0.4, 0.2, 0.1],
      "delta_rho": [0.2, 0.2, 0.3, 0.1],
      "r_mismatched": [0.0, 0.1, -0.2, 0.0],
      "r_matched": [0.2, 0.5, 0.1, 0.2],
      "delta_r": [0.2, 0.4, 0.3, 0.2],
  })
  data_dir = tmp_path / "data"
  out_dir = tmp_path / "out"
  data_dir.mkdir()
  out_dir.mkdir()
  per_tf_cell.to_csv(
      data_dir / "cross_cell_line_adastra_per_tf_cell.csv", index=False
  )
  outputs = plot_3b_and_s5(data_dir, out_dir, dpi=100)
  assert len(outputs) == 2
  for path in outputs:
    assert path.exists() and path.stat().st_size > 0


@pytest.mark.parametrize(
    "p_value,expected",
    [(0.00211, "P = 2.11e-03"), (1.59e-05, "P = 1.59e-05"), (float("nan"), "P = n/a")],
)
def test_format_p_value(p_value: float, expected: str):
  assert _format_p_value(p_value) == expected
