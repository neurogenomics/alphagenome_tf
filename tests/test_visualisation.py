from __future__ import annotations

from pathlib import Path

import h5py
import matplotlib
import numpy as np
import pandas as pd
import pytest
from alphagenome.data import genome as ag_genome
from alphagenome.data import track_data

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from alphagenome_tf.scripts import plot_prediction_vs_actual as locus_cli
from alphagenome_tf.scripts import plot_variant_effect as variant_cli
from alphagenome_tf.visualisation import adapters, measured, plotting, tracks


TARGETS_ROOT = Path("data")


class FakeFasta:
  def __init__(self, length: int = 2_000) -> None:
    self.sequence = "A" * length

  def get_reference_length(self, chrom: str) -> int:
    del chrom
    return len(self.sequence)

  def fetch(self, chrom: str, start: int, end: int) -> str:
    del chrom
    return self.sequence[start:end]


class FakePredictor:
  seq_length = 512

  def __init__(self) -> None:
    self.calls: list[str] = []

  def predict_with_rc(self, sequence: np.ndarray) -> np.ndarray:
    self.calls.append("rc")
    marker = float(sequence[0, 0])
    return np.asarray(
        [
            [marker + 0, marker + 1, marker + 2, marker + 3],
            [10, 11, 12, 13],
            [20, 20, 20, 20],
        ],
        dtype=np.float32,
    )

  def predict(self, sequence: np.ndarray) -> np.ndarray:
    self.calls.append("forward")
    return self.predict_with_rc(sequence)


@pytest.fixture
def targets_csv(tmp_path: Path) -> Path:
  path = tmp_path / "targets.csv"
  pd.DataFrame(
      {
          "index": [2, 0, 1],
          "cell_type": ["k562", "hepg2", "hepg2"],
          "TF": ["CTCF", "CTCF", "GATA1"],
          "file_path": [
              str(TARGETS_ROOT / "k562" / "CTCF" / "merged.h5"),
              str(TARGETS_ROOT / "hepg2" / "CTCF" / "merged.h5"),
              str(TARGETS_ROOT / "hepg2" / "GATA1" / "merged.h5"),
          ],
      }
  ).to_csv(path, index=False)
  return path


def test_load_targets_sorts_and_selects_model_channels(
    targets_csv: Path, tmp_path: Path
) -> None:
  target_table = tracks.load_targets(targets_csv)
  selection = tracks.select_tracks(
      target_table,
      tf="CTCF",
      data_root=tmp_path,
  )

  assert target_table["index"].tolist() == [0, 1, 2]
  assert selection.indices.tolist() == [0, 2]
  assert selection.metadata["name"].tolist() == [
      "CTCF (HepG2)",
      "CTCF (K562)",
  ]
  assert selection.metadata["measured_path"].tolist() == [
      tmp_path / "hepg2" / "CTCF" / "merged.h5",
      tmp_path / "k562" / "CTCF" / "merged.h5",
  ]


def test_select_tracks_filters_cell_type_and_reports_unknowns(
    targets_csv: Path,
) -> None:
  target_table = tracks.load_targets(targets_csv)
  selection = tracks.select_tracks(
      target_table,
      tf=["CTCF", "GATA1"],
      cell_type="hepg2",
      data_root=None,
  )
  assert selection.indices.tolist() == [0, 1]

  with pytest.raises(ValueError, match="Unknown TF: NOT_A_TF"):
    tracks.select_tracks(target_table, tf="NOT_A_TF")
  with pytest.raises(ValueError, match="At least one TF"):
    tracks.select_tracks(target_table, tf=[])


def test_load_targets_rejects_invalid_indices(tmp_path: Path) -> None:
  path = tmp_path / "targets.csv"
  pd.DataFrame(
      {
          "index": [0, 2],
          "cell_type": ["a", "b"],
          "TF": ["X", "Y"],
          "file_path": ["x.h5", "y.h5"],
      }
  ).to_csv(path, index=False)
  with pytest.raises(ValueError, match="contiguous"):
    tracks.load_targets(path)


def test_read_measured_signal_mean_pools(tmp_path: Path) -> None:
  path = tmp_path / "signal.h5"
  with h5py.File(path, "w") as handle:
    handle.create_dataset("chr1", data=np.arange(8, dtype=np.float32))

  values = measured.read_measured_signal(
      path, "chr1", 0, 8, resolution=4
  )
  np.testing.assert_array_equal(values, np.asarray([1.5, 5.5]))

  with pytest.raises(KeyError, match="Chromosome 'chr2'"):
    measured.read_measured_signal(path, "chr2", 0, 8, resolution=4)


def test_track_data_from_array_transposes_and_validates() -> None:
  metadata = pd.DataFrame({"name": ["x"], "strand": ["."]})
  interval = ag_genome.Interval("chr1", 0, 256)
  result = adapters.track_data_from_array(
      np.asarray([[1, 2]], dtype=np.float32),
      metadata=metadata,
      interval=interval,
      resolution=128,
  )
  assert result.values.shape == (2, 1)

  with pytest.raises(ValueError, match="does not match"):
    adapters.track_data_from_array(
        np.asarray([[1, 2]], dtype=np.float32),
        metadata=metadata,
        interval=ag_genome.Interval("chr1", 0, 128),
        resolution=128,
    )


def test_model_interval_aligns_plot_to_prediction_bins() -> None:
  plot_interval = ag_genome.Interval("chr1", 390, 646)
  model_interval = adapters.model_interval_for(plot_interval, 512, 128)
  assert model_interval == ag_genome.Interval("chr1", 262, 774)
  assert (plot_interval.start - model_interval.start) % 128 == 0


def test_predict_variant_tracks_selects_ref_alt_channels(
    targets_csv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  def fake_prepare_sequences(snp, genome, *, seq_length):
    del snp, genome
    ref = np.zeros((seq_length, 4), dtype=np.float32)
    alt = np.zeros_like(ref)
    ref[0, 0] = 1
    alt[0, 0] = 2
    return ref, alt, 244

  monkeypatch.setattr(plotting, "prepare_sequences", fake_prepare_sequences)
  result = plotting.predict_variant_tracks(
      FakePredictor(),
      object(),
      "chr1:500:A:G",
      tf="CTCF",
      targets=targets_csv,
      plot_width=129,
  )

  assert result.model_interval == ag_genome.Interval("chr1", 244, 756)
  assert result.plot_interval.width == 256
  assert result.ref.metadata["name"].tolist() == [
      "CTCF (HepG2)",
      "CTCF (K562)",
  ]
  np.testing.assert_array_equal(result.ref.values[:, 0], [1, 2, 3, 4])
  np.testing.assert_array_equal(result.alt.values[:, 0], [2, 3, 4, 5])
  np.testing.assert_array_equal(result.ref.values[:, 1], [20, 20, 20, 20])


def test_predict_locus_tracks_loads_actual_and_labels_correlations(
    targets_csv: Path, tmp_path: Path
) -> None:
  _write_measured(
      tmp_path / "hepg2" / "CTCF" / "merged.h5",
      [1.0, 2.0],
      start=384,
  )
  _write_measured(
      tmp_path / "k562" / "CTCF" / "merged.h5",
      [3.0, 3.0],
      start=384,
  )

  result = plotting.predict_locus_tracks(
      FakePredictor(),
      FakeFasta(),
      "chr1:384-640",
      tf="CTCF",
      targets=targets_csv,
      data_root=tmp_path,
  )

  assert result.model_interval == ag_genome.Interval("chr1", 256, 768)
  assert result.predicted.values.shape == (4, 2)
  assert result.measured.values.shape == (2, 2)
  assert result.predicted.metadata.equals(result.measured.metadata)
  assert result.predicted.metadata["label"].tolist() == [
      "CTCF (HepG2)  r=1.00",
      "CTCF (K562)  r=n/a",
  ]


def test_plot_variant_builds_overlay_and_annotation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  metadata = pd.DataFrame({"name": ["CTCF (hepg2)"], "strand": ["."]})
  interval = ag_genome.Interval("chr1", 0, 256)
  data = track_data.TrackData(
      values=np.zeros((2, 1), dtype=np.float32),
      metadata=metadata,
      resolution=128,
      interval=interval,
  )
  variant_result = plotting.VariantTracks(
      variant=adapters.parse_variant("chr1:129:A:G"),
      model_interval=interval,
      plot_interval=interval,
      ref=data,
      alt=data,
  )
  captured = {}
  monkeypatch.setattr(
      plotting, "predict_variant_tracks", lambda *args, **kwargs: variant_result
  )

  def fake_plot(components, **kwargs):
    captured["components"] = components
    captured.update(kwargs)
    return "figure"

  monkeypatch.setattr(plotting.plot_components, "plot", fake_plot)
  figure = plotting.plot_variant(object(), object(), "chr1:129:A:G", tf="CTCF")
  assert figure == "figure"
  assert len(captured["components"]) == 1
  assert len(captured["annotations"]) == 1
  assert captured["interval"] == interval


@pytest.mark.parametrize(
    ("cell_types", "expected_labels"),
    [
        (["hepg2", "hepg2"], ["CTCF", "GATA1"]),
        (
            ["hepg2", "k562"],
            ["CTCF (HepG2)", "GATA1 (K562)"],
        ),
    ],
)
def test_plot_prediction_labels_include_cell_type_when_needed(
    monkeypatch: pytest.MonkeyPatch,
    cell_types: list[str],
    expected_labels: list[str],
) -> None:
  result = _locus_tracks(cell_types)
  monkeypatch.setattr(
      plotting, "predict_locus_tracks", lambda *args, **kwargs: result
  )

  figure = plotting.plot_prediction_vs_actual(
      object(), object(), result.plot_interval, tf=["CTCF", "GATA1"]
  )

  assert [axis.get_ylabel() for axis in figure.axes] == expected_labels
  plt.close(figure)


def test_plot_prediction_can_share_y_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  result = _locus_tracks(["hepg2", "k562"])
  monkeypatch.setattr(
      plotting, "predict_locus_tracks", lambda *args, **kwargs: result
  )

  figure = plotting.plot_prediction_vs_actual(
      object(), object(), result.plot_interval, tf="CTCF", sharey=True
  )

  assert len({axis.get_ylim() for axis in figure.axes}) == 1
  plt.close(figure)


def test_cli_parsers_accept_multiple_track_filters(tmp_path: Path) -> None:
  common = [
      "--checkpoint_dir",
      str(tmp_path / "checkpoint"),
      "--tf",
      "CTCF",
      "GATA1",
      "--cell_type",
      "hepg2",
      "k562",
      "--output",
      str(tmp_path / "figure.png"),
  ]
  variant_args = variant_cli._parse_args(
      ["--variant", "chr1:10:A:G", *common]
  )
  locus_args = locus_cli._parse_args(
      ["--locus", "chr1:0-128", "--sharey", *common]
  )
  assert variant_args.tf == ["CTCF", "GATA1"]
  assert locus_args.cell_type == ["hepg2", "k562"]
  assert locus_args.sharey is True


def test_variant_cli_uses_compact_locus_formatting(tmp_path: Path) -> None:
  args = variant_cli._parse_args([
      "--checkpoint_dir",
      str(tmp_path),
      "--variant",
      "chr1:129:A:G",
      "--tf",
      "CTCF",
      "--output",
      str(tmp_path / "figure.png"),
  ])
  assert args.dpi == 300

  figure, axes = plt.subplots(2, 1)
  for ax in axes:
    ax.plot([0, 1], label="Reference")
    ax.legend()

  variant_cli._format_locus_figure(
      figure,
      "chr1:129:A:G",
      plot_width=129,
      resolution=128,
  )

  assert axes[0].get_legend() is None
  assert [text.get_text() for text in axes[1].get_legend().get_texts()] == [
      "REF",
      "ALT",
  ]
  assert not axes[1].get_xticks().size
  assert axes[1].get_xlabel() == "chr1:0-256 (256 bp)"
  plt.close(figure)


def _locus_tracks(cell_types: list[str]) -> plotting.LocusTracks:
  interval = ag_genome.Interval("chr1", 0, 256)
  display_names = {"hepg2": "HepG2", "k562": "K562"}
  metadata = pd.DataFrame(
      {
          "name": [
              f"CTCF ({display_names[cell_types[0]]})",
              f"GATA1 ({display_names[cell_types[1]]})",
          ],
          "TF": ["CTCF", "GATA1"],
          "cell_type": cell_types,
          "strand": [".", "."],
      }
  )
  predicted = adapters.track_data_from_array(
      np.asarray([[1, 2], [10, 20]], dtype=np.float32),
      metadata=metadata,
      interval=interval,
      resolution=128,
  )
  measured_data = adapters.track_data_from_array(
      np.asarray([[3, 4], [30, 40]], dtype=np.float32),
      metadata=metadata,
      interval=interval,
      resolution=128,
  )
  return plotting.LocusTracks(
      model_interval=interval,
      plot_interval=interval,
      predicted=predicted,
      measured=measured_data,
  )


def _write_measured(path: Path, bins: list[float], *, start: int) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  values = np.zeros(2_000, dtype=np.float32)
  for index, value in enumerate(bins):
    bin_start = start + index * 128
    values[bin_start : bin_start + 128] = value
  with h5py.File(path, "w") as handle:
    handle.create_dataset("chr1", data=values)
