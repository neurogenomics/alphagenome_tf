from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from alphagenome_tf.scripts import interpret_variant as script
from alphagenome_tf.vep import motif_matching
from alphagenome_tf.vep.motif_matching import strongest_attribution_match


def _one_hot(sequence: str) -> np.ndarray:
  indices = {base: index for index, base in enumerate("ACGT")}
  result = np.zeros((len(sequence), 4), dtype=np.float32)
  result[np.arange(len(sequence)), [indices[base] for base in sequence]] = 1
  return result


def test_parser_defaults_to_five_tracks_and_variant_directory() -> None:
  args = script.build_parser().parse_args(
      ["--checkpoint_dir", "checkpoint", "--variant", "chr1:1,024:A:G"]
  )

  assert args.top_n == 5
  assert args.cell_type is None
  assert args.output_root.name == "ism"
  assert args.variant.pos == 1024


def test_parser_accepts_supported_cell_types_case_insensitively() -> None:
  args = script.build_parser().parse_args([
      "--checkpoint_dir",
      "checkpoint",
      "--variant",
      "chr1:1:A:G",
      "--cell_type",
      "HepG2",
  ])

  assert args.cell_type == "hepg2"


def test_rank_tracks_uses_stable_absolute_lfc_order() -> None:
  targets = pd.DataFrame({
      "index": [0, 1, 2, 3],
      "TF": ["A", "B", "C", "D"],
      "cell_type": ["x"] * 4,
  })

  ranked = script.rank_tracks(
      targets, np.asarray([0.5, -2.0, 2.0, np.nan]), top_n=3
  )

  assert ranked["track_idx"].tolist() == [1, 2, 0]
  assert ranked["rank"].tolist() == [1, 2, 3]
  assert ranked["centre_lfc"].tolist() == [-2.0, 2.0, 0.5]


def test_rank_tracks_restricts_ranking_to_cell_type() -> None:
  targets = pd.DataFrame({
      "index": [0, 1, 2, 3],
      "TF": ["A", "B", "C", "D"],
      "cell_type": ["hepg2", "k562", "HepG2", "k562"],
  })

  ranked = script.rank_tracks(
      targets,
      np.asarray([0.5, -4.0, -2.0, 3.0]),
      top_n=2,
      cell_type="hepg2",
  )

  assert ranked["track_idx"].tolist() == [2, 0]
  assert ranked["cell_type"].str.casefold().tolist() == ["hepg2", "hepg2"]


def test_rank_tracks_rejects_missing_cell_type() -> None:
  targets = pd.DataFrame({
      "index": [0], "TF": ["A"], "cell_type": ["hepg2"]
  })

  with pytest.raises(ValueError, match="No tracks found for cell type 'k562'"):
    script.rank_tracks(
        targets, np.asarray([1.0]), top_n=1, cell_type="k562"
    )


def test_strongest_attribution_match_compares_both_alleles() -> None:
  matches = pd.DataFrame({
      "track_idx": [4, 4],
      "ref_tfmindi_top_motif": ["MA1 A", "MA2 B"],
      "ref_tfmindi_top_similarity": [3.0, 5.0],
      "alt_tfmindi_top_motif": ["MA3 C", pd.NA],
      "alt_tfmindi_top_similarity": [8.0, np.nan],
      "ref_tfmindi_top_strand": ["+", "+"],
      "alt_tfmindi_top_strand": ["-", pd.NA],
  })

  result = strongest_attribution_match(matches, 4)

  assert result is not None
  assert result.motif == "MA3 C"
  assert result.allele == "alt"
  assert result.similarity == 8.0
  assert result.reverse_complement


def test_motif_scan_records_missing_tf_motif_in_best_effort_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  positions = np.asarray([101, 102, 103])
  ref_one_hot = np.moveaxis(_one_hot("ACA"), 0, 1)[None]
  alt_one_hot = np.moveaxis(_one_hot("ATA"), 0, 1)[None]

  def arrays(one_hot, allele):
    return motif_matching.IsmArrays(
        one_hot=one_hot,
        contributions=np.zeros_like(one_hot),
        track_idx=np.asarray([4]),
        tf=np.asarray(["FOXA2"]),
        cell_type=np.asarray(["hepg2"]),
        positions=positions,
        allele=allele,
    )

  ref = arrays(ref_one_hot, "ref")
  alt = arrays(alt_one_hot, "alt")
  monkeypatch.setattr(
      motif_matching,
      "load_ism",
      lambda path, _allele: alt if path.name.endswith("_alt.npz") else ref,
  )

  class FakePreprocessing:

    @staticmethod
    def extract_seqlets(**_kwargs):
      return pd.DataFrame(columns=["start", "end", "example_idx"]), []

  fake_tm = SimpleNamespace(pp=FakePreprocessing())
  monkeypatch.setattr(
      motif_matching,
      "_load_tools",
      lambda: (
          fake_tm,
          lambda *_args, **_kwargs: pytest.fail("FIMO should not run"),
          lambda *_args, **_kwargs: pytest.fail("TomTom should not run"),
          lambda _path: {"MA0001.1 OTHER": np.ones((3, 4)) / 4},
      ),
  )
  motifs = tmp_path / "motifs.txt"
  motifs.touch()

  result = motif_matching.scan_variant(
      motif_matching.Variant("chr1", 102, "C", "T"),
      ism_dir=tmp_path,
      motifs_path=motifs,
      continue_on_error=True,
  )

  assert result[["track_idx", "status"]].values.tolist() == [[4, "no_match"]]
  assert "No motif named 'FOXA2'" in result.loc[0, "error"]


def test_run_scores_once_and_interprets_ranked_tracks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  checkpoint = tmp_path / "checkpoint"
  checkpoint.mkdir()
  fasta = tmp_path / "genome.fa"
  fasta.touch()
  motifs = tmp_path / "motifs.txt"
  motifs.touch()
  targets_csv = tmp_path / "targets.csv"
  pd.DataFrame({
      "index": [0, 1, 2],
      "cell_type": ["c0", "c1", "c2"],
      "TF": ["T0", "T1", "T2"],
      "file_path": ["a", "b", "c"],
  }).to_csv(targets_csv, index=False)
  args = script.build_parser().parse_args([
      "--checkpoint_dir",
      str(checkpoint),
      "--targets_csv",
      str(targets_csv),
      "--fasta",
      str(fasta),
      "--motifs",
      str(motifs),
      "--output_root",
      str(tmp_path / "results"),
      "--variant",
      "chr1:5:T:C",
      "--seq_length",
      "128",
      "--plot_width",
      "128",
      "--top_n",
      "2",
  ])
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
  predictor = SimpleNamespace(model_crop=0, model_resolution=128)
  monkeypatch.setattr(
      script,
      "load_predictor_from_checkpoint",
      lambda *_args, **_kwargs: predictor,
  )
  score_calls = []

  def fake_score(*call_args, **_kwargs):
    score_calls.append(call_args)
    predictions = np.zeros((1, 3, 1), dtype=np.float32)
    return predictions, predictions + 1, np.asarray([[0.2, -3.0, 2.0]])

  monkeypatch.setattr(script, "predict_centre_lfc_batch", fake_score)
  locus_tracks = []
  monkeypatch.setattr(
      script,
      "_plot_locus",
      lambda _output, _variant, _ref, _alt, **kwargs: locus_tracks.append(
          int(kwargs["track"].track_idx)
      ),
  )
  ism_targets = []

  def fake_ism(_predictor, sequence, targets, **_kwargs):
    ism_targets.append((sequence.copy(), [item.track_idx for item in targets]))
    return (object(), object())

  monkeypatch.setattr(script, "first_order_ism_many", fake_ism)
  monkeypatch.setattr(script, "write_outputs", lambda *_args, **_kwargs: None)
  motif_table = pd.DataFrame({
      "track_idx": [1, 2],
      "status": ["matched", "no_match"],
  })
  monkeypatch.setattr(
      script, "scan_variant", lambda *_args, **_kwargs: motif_table
  )
  fake_arrays = SimpleNamespace(track_idx=np.asarray([1, 2]))
  monkeypatch.setattr(script, "load_ism", lambda *_args, **_kwargs: fake_arrays)
  ism_plots = []
  monkeypatch.setattr(
      script,
      "_plot_ism",
      lambda _output, track, *_args, **_kwargs: ism_plots.append(
          int(track.track_idx)
      ),
  )

  output_dir = script.run(args)

  assert len(score_calls) == 1
  assert locus_tracks == [1, 2]
  assert ism_plots == [1, 2]
  assert [item[1] for item in ism_targets] == [[1, 2], [1, 2]]
  np.testing.assert_array_equal(ism_targets[0][0], ref_sequence)
  np.testing.assert_array_equal(ism_targets[1][0], alt_sequence)
  scores = pd.read_csv(output_dir / "track_scores.csv")
  assert scores[["track_idx", "motif_status"]].values.tolist() == [
      [1, "matched"],
      [2, "no_match"],
  ]
  assert (output_dir / "motif_matches.csv").is_file()
