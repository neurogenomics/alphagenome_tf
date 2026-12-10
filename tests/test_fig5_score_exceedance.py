from __future__ import annotations

import h5py
import numpy as np
import pandas as pd
import pytest

from figures.fig5.plot_score_exceedance import (
    AGGREGATION,
    calculate_curves,
    exceedance_counts,
    plot_curves,
    score_thresholds,
)


def test_exceedance_is_strict_and_retains_zeros():
  counts = exceedance_counts(
      np.array([0, 0.1, 0.1, 0.2, 2]), np.array([0, 0.1, 0.2, 1])
  )
  np.testing.assert_array_equal(counts, [4, 2, 1, 1])
  inclusive = exceedance_counts(
      np.array([0, 0.1, 0.1, 0.2, 2]), np.array([0, 0.1, 0.2, 1]),
      inclusive=True,
  )
  np.testing.assert_array_equal(inclusive, [5, 4, 2, 1])
  with pytest.raises(ValueError, match="finite"):
    exceedance_counts(np.array([np.nan]), np.array([0, 1]))


def test_threshold_grid_covers_zero_small_changes_and_tail():
  thresholds = score_thresholds(1e-8, 10, 2001)
  assert len(thresholds) == 2001
  assert thresholds[0] == 0
  assert thresholds[1] == 1e-8
  assert thresholds[-1] == 10
  assert np.all(np.diff(thresholds) > 0)
  assert np.count_nonzero((thresholds > 0) & (thresholds < 0.0025)) > 1000
  np.testing.assert_allclose(
      np.diff(np.log10(thresholds[1:])), 9 / 1999
  )


@pytest.mark.parametrize("arguments", [
    (0, 1, 10), (-1, 1, 10), (1, 1, 10), (2, 1, 10),
    (1e-8, np.inf, 10), (np.nan, 1, 10), (1e-8, 1, 2),
])
def test_threshold_grid_rejects_invalid_arguments(arguments):
  with pytest.raises(ValueError):
    score_thresholds(*arguments)


def write_scores(path, scores, positions=(1, 2), targets=(b"a", b"b")):
  with h5py.File(path, "w") as handle:
    handle.create_dataset("centre_mask_lfc", data=scores)
    handle.create_dataset("chr", data=np.array([b"chr1", b"chr1"]))
    handle.create_dataset("pos", data=positions)
    handle.create_dataset("target_ids", data=targets)


@pytest.fixture
def score_files(tmp_path):
  reference = tmp_path / "hg38.h5"
  write_scores(reference, [[1, 0], [0, 0]])
  # One track reverses sign in one background; the other haplotype is unchanged.
  # This must contribute a change of 2, not a median change of 1.
  write_scores(tmp_path / "sample_h1.h5", [[-1, 0], [0, 0]])
  write_scores(tmp_path / "sample_h2.h5", [[1, 0], [0, 0]])
  metadata = tmp_path / "metadata.txt"
  pd.DataFrame({"SampleID": ["sample"], "Superpopulation": ["AFR"]}).to_csv(
      metadata, sep="\t", index=False
  )
  return tmp_path, reference, metadata


def test_calculation_and_plot_end_to_end(score_files, tmp_path):
  data = calculate_curves(*score_files, np.array([0, 0.5, 1]), chunk_rows=1)
  np.testing.assert_array_equal(data.n_exceeding, [1, 1, 1])
  np.testing.assert_array_equal(data.fraction_exceeding, [0.25, 0.25, 0.25])
  assert (data.n_variant_haplotypes == 4).all()
  assert (data.aggregation == AGGREGATION).all()
  assert set(data.ancestry) == {"AFR"}
  assert (data.loc[data.ancestry == "AFR", "n_haplotypes"] == 2).all()
  all_at_once = calculate_curves(*score_files, np.array([0, 0.5, 1]), chunk_rows=2)
  pd.testing.assert_frame_equal(data, all_at_once)
  plot_curves(data, tmp_path / "figure")
  for suffix in ("pdf", "png", "svg"):
    assert (tmp_path / f"figure.{suffix}").exists()


def test_ancestries_are_normalized_by_their_haplotype_counts(score_files):
  directory, reference, metadata = score_files
  for sample in ("other", "third"):
    for haplotype in (1, 2):
      write_scores(directory / f"{sample}_h{haplotype}.h5", [[-1, 0], [0, 0]])
  pd.DataFrame({
      "SampleID": ["sample", "other", "third"],
      "Superpopulation": ["AFR", "EUR", "EUR"],
  }).to_csv(metadata, sep="\t", index=False)
  data = calculate_curves(directory, reference, metadata, np.array([0, 1]))
  assert (data.loc[data.ancestry == "AFR", "n_variant_haplotypes"] == 4).all()
  assert (data.loc[data.ancestry == "EUR", "n_variant_haplotypes"] == 8).all()
  assert (data.loc[data.ancestry == "AFR", "n_haplotypes"] == 2).all()
  assert (data.loc[data.ancestry == "EUR", "n_haplotypes"] == 4).all()
  eur_change = data[(data.ancestry == "EUR") & (data.quantity == "change")]
  np.testing.assert_array_equal(eur_change.n_exceeding, [4, 4])
  np.testing.assert_array_equal(eur_change.fraction_exceeding, [0.5, 0.5])


def test_plot_uses_only_cached_changes(tmp_path, monkeypatch):
  from matplotlib.figure import Figure

  data = pd.DataFrame({
      "ancestry": ["hg38", "hg38", "AFR", "AFR", "AFR", "AFR", "EUR", "EUR"],
      "quantity": ["effect"] * 4 + ["change"] * 4,
      "threshold": [0, 1] * 4,
      "fraction_exceeding": [0.9, 0.8, 0.7, 0.6, 0.5, 0, 0.4, 0.1],
      "aggregation": AGGREGATION,
  })
  figures = []
  monkeypatch.setattr(Figure, "savefig", lambda self, *args, **kwargs: figures.append(self))
  plot_curves(data, tmp_path / "figure")
  ax = figures[0].axes[0]
  assert [line.get_label() for line in ax.lines] == ["AFR", "EUR"]
  assert all(line.get_linestyle() == "-" for line in ax.lines)
  np.testing.assert_allclose(ax.lines[0].get_xdata(), [0, 50, 100])
  np.testing.assert_allclose(ax.lines[0].get_ydata(), [0, 0, 1])
  np.testing.assert_allclose(ax.lines[1].get_xdata(), [0, 60, 90])
  np.testing.assert_allclose(ax.lines[1].get_ydata(), [0, 0, 1])
  assert ax.get_xscale() == "linear"
  assert ax.get_yscale() == "symlog"
  assert ax.yaxis.get_transform().linthresh == 1e-3
  assert ax.get_xlim() == (0, 100)
  assert ax.get_xlabel() == "Variant-haplotype pairs at\nor below threshold (%)"
  assert ax.get_ylabel() == r"Max $|\Delta |$ across tracks "
  assert ax.get_legend().get_title().get_text() == "Ancestry"
  assert not ax.child_axes
  assert ax.get_ylim()[0] == 0


def test_quantiles_stop_at_first_zero_exceedance(tmp_path, monkeypatch):
  from matplotlib.figure import Figure

  data = pd.DataFrame({
      "ancestry": ["AFR"] * 5,
      "quantity": ["change"] * 5,
      "threshold": [0, 0.1, 0.2, 0.3, 1],
      "fraction_exceeding": [0.5, 0.1, 0.1, 0, 0],
      "aggregation": AGGREGATION,
  })
  figures = []
  monkeypatch.setattr(Figure, "savefig", lambda self, *args, **kwargs: figures.append(self))
  plot_curves(data, tmp_path / "figure")
  line = figures[0].axes[0].lines[0]
  np.testing.assert_allclose(line.get_xdata(), [0, 50, 90, 100])
  np.testing.assert_allclose(line.get_ydata(), [0, 0, 0.1, 0.3])


def test_single_panel_retains_full_tail_and_zero(tmp_path, monkeypatch):
  from matplotlib.figure import Figure

  data = pd.DataFrame({
      "ancestry": ["AFR"] * 4,
      "quantity": ["change"] * 4,
      "threshold": [0, 0.001, 0.01, 1],
      "fraction_exceeding": [0.5, 0.01, 0.001, 0],
      "aggregation": AGGREGATION,
  })
  figures = []
  monkeypatch.setattr(Figure, "savefig", lambda self, *args, **kwargs: figures.append(self))
  plot_curves(data, tmp_path / "figure")
  ax = figures[0].axes[0]
  assert ax.get_ylim()[0] == 0
  assert ax.get_ylim()[1] >= 1
  assert not ax.child_axes
  np.testing.assert_allclose(ax.lines[0].get_xdata(), [0, 50, 99, 99.9, 100])
  np.testing.assert_allclose(ax.lines[0].get_ydata(), [0, 0, 0.001, 0.01, 1])
  assert 0 in ax.get_yticks()
  assert 1 in ax.get_yticks()


def test_distance_thresholds_are_exact_and_tail_counts_include_ties(score_files):
  directory, _, _ = score_files
  write_scores(directory / "sample_h1.h5", [[1.5, 0], [0, 0]])
  data = calculate_curves(
      *score_files, np.array([0, 1]), tail_thresholds={0.01: 0.5}
  )
  assert 0.5 in data.threshold.to_numpy()
  row = data.loc[data.threshold == 0.5].iloc[0]
  assert row.n_exceeding == 0
  assert row.n_at_or_above == 1
  assert row.fraction_at_or_above == 0.25
  assert row.d_top_1pct_threshold == 0.5


def test_only_autosomal_variants_contribute(score_files):
  directory, reference, _ = score_files
  for path in (reference, directory / "sample_h1.h5", directory / "sample_h2.h5"):
    with h5py.File(path, "r+") as handle:
      handle["chr"][1] = b"chrX"
  data = calculate_curves(*score_files, np.array([0, 1]))
  assert (data.n_variants == 1).all()
  assert (data.n_variant_haplotypes == 2).all()
  np.testing.assert_array_equal(data.fraction_exceeding, [0.5, 0.5])


def test_plot_validates_shared_distance_cutoff(score_files, tmp_path, monkeypatch):
  from matplotlib.figure import Figure

  data = calculate_curves(
      *score_files, np.array([0, 1, 2]), tail_thresholds={0.01: 0.5}
  )
  figures = []
  monkeypatch.setattr(Figure, "savefig", lambda self, *args, **kwargs: figures.append(self))
  plot_curves(data, tmp_path / "figure")
  assert len(figures) == 3
  assert set(data["d_top_1pct_threshold"]) == {0.5}


def test_old_median_cache_cannot_be_replotted(tmp_path):
  data = pd.DataFrame({
      "ancestry": ["AFR"], "quantity": ["change"],
      "aggregation": ["median_of_absolute_values"],
      "threshold": [0], "fraction_exceeding": [1],
  })
  with pytest.raises(ValueError, match="Recalculate"):
    plot_curves(data, tmp_path / "figure")


@pytest.mark.parametrize("mismatch", ["positions", "targets", "nonfinite"])
def test_rejects_unmatched_or_invalid_backgrounds(score_files, mismatch):
  directory, _, _ = score_files
  scores = [[1, 0], [0, np.nan if mismatch == "nonfinite" else 0]]
  write_scores(
      directory / "sample_h1.h5", scores,
      positions=(2, 1) if mismatch == "positions" else (1, 2),
      targets=(b"b", b"a") if mismatch == "targets" else (b"a", b"b"),
  )
  with pytest.raises(ValueError):
    calculate_curves(*score_files, np.array([0, 1]))
