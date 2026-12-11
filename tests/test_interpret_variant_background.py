from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from alphagenome_tf.scripts import interpret_variant_background as script
from alphagenome_tf.vep.attribution import DoubleMutantResult
from alphagenome_tf.vep.variants import (
    BackgroundSequences,
    SNP,
    prepare_background_sequences,
)


def _one_hot(sequence: str) -> np.ndarray:
  indices = {base: index for index, base in enumerate("ACGT")}
  result = np.zeros((len(sequence), 4), dtype=np.float32)
  for offset, base in enumerate(sequence):
    if base in indices:
      result[offset, indices[base]] = 1.0
  return result


class FakeGenome:

  def __init__(self, sequence: str):
    self.sequence = sequence

  def get_reference_length(self, _chrom: str) -> int:
    return len(self.sequence)

  def fetch(self, _chrom: str, start: int, end: int) -> str:
    return self.sequence[start:end]


def test_prepare_background_sequences_forces_focal_pair() -> None:
  variant = SNP("chr1", 5, "v", "A", "G")
  sequences = prepare_background_sequences(
      variant, FakeGenome("CCCCTCCCC"), seq_length=8
  )

  assert sequences.seq_start == 0
  assert sequences.observed_focal_allele == "T"
  np.testing.assert_array_equal(sequences.observed, _one_hot("CCCCTCCC"))
  np.testing.assert_array_equal(sequences.ref, _one_hot("CCCCACCC"))
  np.testing.assert_array_equal(sequences.alt, _one_hot("CCCCGCCC"))
  assert np.flatnonzero(
      np.any(sequences.ref != sequences.alt, axis=1)
  ).tolist() == [4]


def test_background_differences_excludes_focal_and_breaks_ties_by_position() -> (
    None
):
  reference = _one_hot("AACAAAA")
  personal = _one_hot("ATGATAA")

  differences = script.background_differences(
      reference, personal, seq_start=99, focal_pos=102
  )
  modifier = script.nearest_modifier(differences)

  assert differences["position"].tolist() == [101, 104]
  assert modifier.position == 101
  assert modifier.hg38_allele == "A"
  assert modifier.personal_allele == "T"


def test_background_differences_ignores_ambiguous_bases() -> None:
  reference = _one_hot("AANAA")
  personal = _one_hot("AATAA")

  differences = script.background_differences(
      reference, personal, seq_start=0, focal_pos=1
  )

  assert differences.empty


def test_safe_name_rejects_parent_directory() -> None:
  assert script._safe_name("..") == "background"


def test_chromosome_name_rejects_path_components() -> None:
  with pytest.raises(ValueError, match="path components"):
    script._validate_chromosome_name("../../chr1")


def test_parser_limits_batch_size_to_two() -> None:
  with pytest.raises(SystemExit):
    script.build_parser().parse_args([
        "--checkpoint_dir",
        "checkpoint",
        "--variant",
        "chr1:5:A:G",
        "--personal_fasta",
        "sample.fa",
        "--background_label",
        "sample_h1",
        "--tf",
        "ATF2",
        "--cell_type",
        "HepG2",
        "--batch_size",
        "3",
    ])


def test_local_sequence_validation_rejects_ambiguous_bases() -> None:
  sequence = _one_hot("AAANAAAA")

  with pytest.raises(ValueError, match="ambiguous base"):
    script._validate_local_sequence(
        sequence, focal_offset=4, window_size=8, label="Test background"
    )


@pytest.mark.parametrize("skip_ism", [False, True])
@pytest.mark.parametrize("background_label", [None, "custom label"])
def test_run_reports_full_background_and_isolated_effects(
    tmp_path: Path, monkeypatch, skip_ism: bool, background_label: str | None
) -> None:
  checkpoint = tmp_path / "checkpoint"
  checkpoint.mkdir()
  reference_fasta = tmp_path / "hg38.fa"
  personal_fasta = tmp_path / "sample_h1.fa.gz"
  motifs = tmp_path / "motifs.txt"
  for path in (reference_fasta, personal_fasta, motifs):
    path.touch()
  targets = tmp_path / "targets.csv"
  pd.DataFrame({
      "index": [0],
      "cell_type": ["HepG2"],
      "TF": ["ATF2"],
      "file_path": ["track.bigWig"],
  }).to_csv(targets, index=False)
  args = script.build_parser().parse_args([
      "--checkpoint_dir",
      str(checkpoint),
      "--variant",
      "chr1:5:A:G",
      "--personal_fasta",
      str(personal_fasta),
      "--tf",
      "ATF2",
      "--cell_type",
      "hepg2",
      "--reference_fasta",
      str(reference_fasta),
      "--targets_csv",
      str(targets),
      "--motifs",
      str(motifs),
      "--output_root",
      str(tmp_path / "results"),
      "--seq_length",
      "128",
      "--batch_size",
      "1",
  ] + (["--background_label", background_label] if background_label else []))
  for width in (0, -1, float("nan"), float("inf")):
    args.fig_width = width
    with pytest.raises(ValueError, match="finite and positive"):
      script.run(args)
  args.fig_width = 8
  args.skip_ism = skip_ism
  expected_label = "sample_h1" if background_label is None else "custom_label"
  output_dir = args.output_root / "chr1_5_A_G_ATF2_hepg2" / expected_label
  if skip_ism:
    motifs.unlink()
    output_dir.mkdir(parents=True)
    for name in ("summary.csv", "background_differences.csv", "ism.png"):
      (output_dir / name).write_bytes(b"original result")
    with pytest.raises(FileExistsError):
      script.run(args)
    args.force = True
  reference = BackgroundSequences(
      observed=_one_hot("AAAAAAAA"),
      ref=_one_hot("AAAAAAAA"),
      alt=_one_hot("AAAAGAAA"),
      seq_start=0,
      observed_focal_allele="A",
  )
  personal = BackgroundSequences(
      observed=_one_hot("AATAAAAA"),
      ref=_one_hot("AATAAAAA"),
      alt=_one_hot("AATAGAAA"),
      seq_start=0,
      observed_focal_allele="A",
  )
  monkeypatch.setattr(
      script,
      "_prepare_background",
      lambda path, *_args: personal if path == personal_fasta else reference,
  )
  predictor = SimpleNamespace(model_crop=0, model_resolution=128)
  monkeypatch.setattr(
      script,
      "load_predictor_from_checkpoint",
      lambda *_args, **_kwargs: predictor,
  )

  score_batch_sizes = []

  def fake_score(_predictor, ref_batch, _alt_batch, *_args, **_kwargs):
    score_batch_sizes.append(len(ref_batch))
    if len(score_batch_sizes) == 1:
      return (
          np.asarray([[[3.0]]], dtype=np.float32),
          np.asarray([[[15.0]]], dtype=np.float32),
          np.asarray([[2.0]], dtype=np.float32),
      )
    return (
        np.asarray([[[1.0]]], dtype=np.float32),
        np.asarray([[[3.0]]], dtype=np.float32),
        np.asarray([[1.0]], dtype=np.float32),
    )

  monkeypatch.setattr(script, "predict_centre_lfc_batch", fake_score)
  interaction = DoubleMutantResult(
      state_log_signals=np.asarray([1.0, 3.0, 2.0, 3.25]),
      focal_lfc_modifier_ref=2.0,
      focal_lfc_modifier_alt=1.25,
      interaction=-0.75,
  )
  interaction_calls = []

  def fake_interaction(*_args, **kwargs):
    interaction_calls.append(kwargs)
    return interaction

  monkeypatch.setattr(script, "evaluate_double_mutant", fake_interaction)
  ism_batch_sizes = []

  def fake_ism(*_args, **kwargs):
    ism_batch_sizes.append(kwargs["batch_size"])
    return (object(),)

  monkeypatch.setattr(script, "first_order_ism_many", fake_ism)
  monkeypatch.setattr(script, "write_outputs", lambda *_args, **_kwargs: None)
  monkeypatch.setattr(
      script,
      "scan_variant",
      lambda *_args, **_kwargs: pd.DataFrame(
          {"track_idx": [0], "status": ["no_match"]}
      ),
  )
  fake_ism = SimpleNamespace(
      track_idx=np.asarray([0]),
      positions=np.arange(-11, 21),
      one_hot=np.zeros((1, 4, 32)),
      contributions=np.zeros((1, 4, 32)),
  )
  monkeypatch.setattr(script, "load_ism", lambda *_args, **_kwargs: fake_ism)
  locus_calls = []
  monkeypatch.setattr(
      script, "_plot_locus",
      lambda *args, **kwargs: locus_calls.append((args, kwargs)),
  )
  monkeypatch.setattr(script, "_plot_ism", lambda *_args, **_kwargs: None)
  four_state_labels = []
  monkeypatch.setattr(
      script, "_plot_four_state_ism",
      lambda *_args, **kwargs: four_state_labels.append(kwargs["personal_label"]),
  )
  monkeypatch.setattr(
      script, "_plot_interaction", lambda *_args, **_kwargs: None
  )

  output = script.run(args)
  assert output == output_dir
  assert [call[0][0].name for call in locus_calls] == [
      "hg38_vep.png", f"{expected_label}_vep.png"
  ]
  assert all(call[1]["fig_width"] == 8 for call in locus_calls)
  assert score_batch_sizes == [1, 1]
  if skip_ism:
    assert interaction_calls == []
    assert ism_batch_sizes == []
    for name in ("summary.csv", "background_differences.csv", "ism.png"):
      assert (output / name).read_bytes() == b"original result"
    assert not (output / "hg38").exists()
    assert not (output / "personal").exists()
    return

  assert four_state_labels == [background_label or "sample_h1"]
  summary = pd.read_csv(output / "summary.csv").iloc[0]
  assert summary.hg38_lfc == 2.0
  assert summary.personal_lfc == 1.0
  assert summary.signed_delta == -1.0
  assert summary.abs_delta == 1.0
  assert summary.modifier_position == 3
  assert summary.modifier_hg38_allele == "A"
  assert summary.modifier_personal_allele == "T"
  assert summary.isolated_interaction == -0.75
  assert score_batch_sizes == [1, 1]
  assert interaction_calls[0]["batch_size"] == 1
  assert ism_batch_sizes == [1, 1, 1, 1]
  assert (output / "background_differences.csv").is_file()
  assert (output / "hg38" / "motif_matches.csv").is_file()
  assert (output / "personal" / "motif_matches.csv").is_file()
