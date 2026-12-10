"""Tests for the streaming base AlphaGenome evaluator helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphagenome_tf.scripts.base_alphagenome import evaluate_base_alphagenome as evaluator


def test_masked_per_track_moments_matches_manual_pearson():
  predictions = np.array([[[1.0, 5.0], [2.0, 1.0], [3.0, 3.0]]])
  targets = np.array([[[3.0, 4.0], [2.0, 1.0], [1.0, 8.0]]])
  mask = np.array([[[True, True], [True, False], [True, True]]])

  moments = evaluator.PerTrackMoments.create(2)
  moments.update(predictions, targets, mask)

  assert moments.count.tolist() == [3.0, 2.0]
  assert moments.pearson_r() == pytest.approx([-1.0, -1.0])


def test_masked_per_track_moments_ignores_nonfinite_values():
  predictions = np.array([[[1.0], [np.nan], [3.0]]])
  targets = np.array([[[1.0], [2.0], [np.inf]]])

  moments = evaluator.PerTrackMoments.create(1)
  moments.update(predictions, targets, np.ones((1, 1, 1), dtype=bool))

  assert moments.count.tolist() == [1.0]
  assert np.isnan(moments.pearson_r()[0])


def test_center_crop_predictions_returns_label_window():
  predictions = np.arange(10, dtype=np.float32).reshape(1, 10, 1)

  cropped = evaluator.centre_crop_predictions(predictions, target_bins=4)

  np.testing.assert_array_equal(cropped[:, :, 0], [[3, 4, 5, 6]])


def test_load_target_metadata_preserves_original_channel_indices(tmp_path):
  path = tmp_path / "targets.csv"
  pd.DataFrame(
      {
          "biosample_name": ["HepG2", "K562"],
          "transcription_factor": ["HNF4A", "GATA1"],
      },
      index=pd.Index([216, 1300]),
  ).to_csv(path)

  targets = evaluator.load_target_metadata(path)

  assert targets.index.name == "track_index"
  assert targets.index.tolist() == [216, 1300]


def test_load_target_metadata_rejects_non_target_biosamples(tmp_path):
  path = tmp_path / "targets.csv"
  pd.DataFrame(
      {"biosample_name": ["HepG2", "GM12878"]}, index=[1, 2]
  ).to_csv(path)

  with pytest.raises(ValueError, match="HepG2/K562"):
    evaluator.load_target_metadata(path)
