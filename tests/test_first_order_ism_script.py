from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alphagenome_tf.scripts import first_order_ism as script
from alphagenome_tf.vep.attribution import FirstOrderISMResult


def _one_hot(sequence: str) -> np.ndarray:
  bases = {"A": 0, "C": 1, "G": 2, "T": 3}
  encoded = np.zeros((len(sequence), 4), dtype=np.float32)
  encoded[np.arange(len(sequence)), [bases[base] for base in sequence]] = 1.0
  return encoded


def test_parser_uses_low_memory_and_default_output_directory() -> None:
  args = script.build_parser().parse_args(
      [
          "--checkpoint_dir",
          "checkpoint",
          "--variant",
          "chr1:1,024:A:G",
          "--cell_type",
          "hepg2",
          "k562",
          "--tf",
          "FOXA2",
      ]
  )

  assert args.batch_size == 2
  assert args.allele == "ref"
  assert args.output_dir == Path("results/ism")
  assert args.variant.pos == 1024
  assert args.cell_type == ["hepg2", "k562"]


@pytest.mark.parametrize(
    "spec",
    ["chr1:20:A", "chr1:x:A:G", "chr1:20:AT:G", "chr1:20:A:A"],
)
def test_parse_variant_rejects_invalid_specs(spec: str) -> None:
  with pytest.raises(argparse.ArgumentTypeError):
    script.parse_variant(spec)


def test_select_tracks_preserves_model_order_and_matches_case(
    tmp_path: Path,
) -> None:
  targets_csv = tmp_path / "targets.csv"
  pd.DataFrame(
      {
          "index": [2, 0, 1],
          "cell_type": ["k562", "hepg2", "hepg2"],
          "TF": ["GATA1", "FOXA2", "GATA1"],
      }
  ).to_csv(targets_csv, index=False)

  selected = script.select_tracks(
      targets_csv,
      cell_types=["HEPG2", "K562"],
      tfs=["gata1"],
  )

  assert selected[["cell_type", "TF", "track_idx"]].values.tolist() == [
      ["hepg2", "GATA1", 1],
      ["k562", "GATA1", 2],
  ]


def test_write_outputs_creates_raw_csv_and_minimal_motif_npz(
    tmp_path: Path,
) -> None:
  sequence = _one_hot("AACGTTAA")
  tested = np.zeros((4, 4), dtype=bool)
  tested[1, 0] = True
  tested[1, 1] = True
  mutated = np.full((4, 4), np.nan, dtype=np.float32)
  mutated[1, 0] = 2.5
  mutated[1, 1] = 3.5
  changes = np.full((4, 4), np.nan, dtype=np.float32)
  changes[1, 0] = -0.5
  changes[1, 1] = 0.5
  result = FirstOrderISMResult(
      baseline_log_signal=3.0,
      mutated_log_signals=mutated,
      log_signal_changes=changes,
      tested=tested,
      local_start=2,
      local_end=6,
  )
  tracks = pd.DataFrame(
      {"cell_type": ["hepg2"], "TF": ["FOXA2"], "track_idx": [7]}
  )
  variant = script.parse_variant("chr1:104:G:A")

  csv_path, npz_path = script.write_outputs(
      tmp_path,
      variant,
      sequence,
      100,
      tracks,
      [result],
      sequence_allele="ref",
      force=False,
  )

  table = pd.read_csv(csv_path)
  assert len(table) == 2
  assert table["position"].tolist() == [104, 104]
  assert table["is_focal_variant"].tolist() == [True, False]
  assert table["log_signal_change"].tolist() == [-0.5, 0.5]
  with np.load(npz_path) as arrays:
    assert set(arrays.files) == {
        "one_hot",
        "contributions",
        "track_idx",
        "tf",
        "cell_type",
        "sequence_allele",
        "positions",
    }
    assert arrays["one_hot"].shape == (1, 4, 4)
    assert arrays["contributions"].shape == (1, 4, 4)
    assert arrays["tf"].dtype.kind == "U"
    assert arrays["cell_type"].dtype.kind == "U"
    assert arrays["sequence_allele"].tolist() == ["ref"]
    np.testing.assert_array_equal(arrays["positions"], [103, 104, 105, 106])


def test_alt_outputs_are_labelled_and_use_distinct_filenames(
    tmp_path: Path,
) -> None:
  sequence = _one_hot("AACGTTAA")
  tested = np.zeros((4, 4), dtype=bool)
  tested[0, 0] = True
  values = np.full((4, 4), np.nan, dtype=np.float32)
  values[0, 0] = 1.0
  result = FirstOrderISMResult(
      baseline_log_signal=2.0,
      mutated_log_signals=values,
      log_signal_changes=values,
      tested=tested,
      local_start=2,
      local_end=6,
  )
  tracks = pd.DataFrame(
      {"cell_type": ["hepg2"], "TF": ["FOXA2"], "track_idx": [7]}
  )

  csv_path, npz_path = script.write_outputs(
      tmp_path,
      script.parse_variant("chr1:104:G:A"),
      sequence,
      100,
      tracks,
      [result],
      sequence_allele="alt",
      force=False,
  )

  assert csv_path.name == "chr1_104_G_A_alt.csv"
  assert npz_path.name == "chr1_104_G_A_alt.npz"
  assert pd.read_csv(csv_path)["sequence_allele"].tolist() == ["alt"]
  with np.load(npz_path, allow_pickle=False) as arrays:
    assert arrays["sequence_allele"].tolist() == ["alt"]


def test_run_both_uses_reference_and_alternate_sequences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  checkpoint = tmp_path / "checkpoint"
  checkpoint.mkdir()
  fasta = tmp_path / "genome.fa"
  fasta.touch()
  targets_csv = tmp_path / "targets.csv"
  pd.DataFrame(
      {"index": [0], "cell_type": ["hepg2"], "TF": ["FOXA2"]}
  ).to_csv(targets_csv, index=False)
  args = script.build_parser().parse_args(
      [
          "--checkpoint_dir",
          str(checkpoint),
          "--targets_csv",
          str(targets_csv),
          "--fasta",
          str(fasta),
          "--variant",
          "chr1:5:T:C",
          "--cell_type",
          "hepg2",
          "--tf",
          "FOXA2",
          "--seq_length",
          "128",
          "--allele",
          "both",
      ]
  )
  ref_sequence = _one_hot("AAAATAAA")
  alt_sequence = _one_hot("AAAACAAA")

  class FakeGenome:
    def __enter__(self):
      return self

    def __exit__(self, *_args):
      return None

    def fetch(self, *_args):
      return "T"

  monkeypatch.setattr(script.pysam, "FastaFile", lambda *_: FakeGenome())
  monkeypatch.setattr(
      script,
      "prepare_sequences",
      lambda *_args, **_kwargs: (ref_sequence, alt_sequence, 0),
  )
  monkeypatch.setattr(
      script, "load_predictor_from_checkpoint", lambda *_args, **_kwargs: object()
  )
  scored_sequences = []

  def fake_ism(_predictor, sequence, _targets, **_kwargs):
    scored_sequences.append(sequence.copy())
    return (object(),)

  written_alleles = []

  def fake_write(*_args, sequence_allele, **_kwargs):
    written_alleles.append(sequence_allele)
    return tmp_path / f"{sequence_allele}.csv", tmp_path / f"{sequence_allele}.npz"

  monkeypatch.setattr(script, "first_order_ism_many", fake_ism)
  monkeypatch.setattr(script, "write_outputs", fake_write)

  outputs = script.run(args)

  assert len(outputs) == 2
  assert written_alleles == ["ref", "alt"]
  np.testing.assert_array_equal(scored_sequences[0], ref_sequence)
  np.testing.assert_array_equal(scored_sequences[1], alt_sequence)
