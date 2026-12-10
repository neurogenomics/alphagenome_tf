from __future__ import annotations

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from alphagenome_tf.scripts.helpers import benchmark_decoder_inference as benchmark


def _required_paths(tmp_path: Path) -> tuple[Path, Path]:
  checkpoint_dir = tmp_path / "all_folds"
  checkpoint_dir.mkdir()
  targets_csv = tmp_path / "base_targets.csv"
  targets_csv.touch()
  return checkpoint_dir, targets_csv


def _args(tmp_path: Path, *extra: str):
  checkpoint_dir, targets_csv = _required_paths(tmp_path)
  return benchmark.build_parser().parse_args([
      "--base_checkpoint_path",
      str(checkpoint_dir),
      "--base_targets_csv",
      str(targets_csv),
      *extra,
  ])


def test_parser_defaults_to_controlled_base_comparison() -> None:
  args = benchmark.build_parser().parse_args([])

  assert args.batch_sizes == benchmark.DEFAULT_BATCH_SIZES
  assert args.mode == "both"
  assert args.warmup_iterations == 1
  assert args.sequences_per_repeat == 100
  assert args.repeats == 10
  assert args.csv_output == benchmark.DEFAULT_CSV_OUTPUT


def test_validate_args_accepts_existing_base_inputs(tmp_path: Path) -> None:
  benchmark.validate_args(_args(tmp_path))


def test_validate_args_rejects_nonpositive_sequence_count(
    tmp_path: Path,
) -> None:
  args = _args(tmp_path, "--sequences_per_repeat", "0")

  with pytest.raises(ValueError, match="sequences_per_repeat must be positive"):
    benchmark.validate_args(args)


def test_validate_args_requires_a_compilation_warmup(tmp_path: Path) -> None:
  args = _args(tmp_path, "--warmup_iterations", "0")

  with pytest.raises(ValueError, match="exclude compilation"):
    benchmark.validate_args(args)


def test_validate_args_requires_full_batches(tmp_path: Path) -> None:
  args = _args(
      tmp_path,
      "--batch_sizes",
      "4",
      "3",
      "--sequences_per_repeat",
      "100",
  )

  with pytest.raises(ValueError, match=r"incompatible batch sizes: \[3\]"):
    benchmark.validate_args(args)


def test_benchmark_forward_measures_100_sequences_per_repeat(
    monkeypatch,
) -> None:
  calls = []
  fake_jax = SimpleNamespace(block_until_ready=lambda value: value)
  monkeypatch.setitem(sys.modules, "jax", fake_jax)

  def forward(sequences):
    calls.append(sequences)
    return sequences

  results = benchmark.benchmark_forward(
      argparse.Namespace(
          warmup_iterations=1,
          sequences_per_repeat=100,
          repeats=10,
          seq_length=benchmark.DEFAULT_SEQ_LENGTH,
      ),
      batch_size=4,
      mode="full_alphagenome",
      forward=forward,
      sequences=object(),
  )

  assert len(calls) == 1 + 10 * 25
  assert len(results) == 10
  assert all(result["iterations"] == 25 for result in results)
  assert all(result["sequence_count"] == 100 for result in results)


def test_results_dataframe_has_figure_ready_columns() -> None:
  dataframe = benchmark.results_dataframe([
      {
          "mode": "full_alphagenome",
          "batch_size": 4,
          "amortized_milliseconds_per_sequence": 12.5,
      },
      {
          "mode": "decoder_inactive",
          "batch_size": 2,
          "amortized_milliseconds_per_sequence": 8.0,
      },
  ])

  assert dataframe.to_dict(orient="records") == [
      {
          "inference_time_per_sequence_ms": 12.5,
          "batch_size": 4,
          "decoder_active": True,
      },
      {
          "inference_time_per_sequence_ms": 8.0,
          "batch_size": 2,
          "decoder_active": False,
      },
  ]


def test_print_summary_reports_decoder_speedup(capsys) -> None:
  benchmark.print_summary([
      {
          "mode": "full_alphagenome",
          "repeat": 1,
          "batch_size": 4,
          "sequences_per_second": 2.0,
          "amortized_milliseconds_per_sequence": 500.0,
      },
      {
          "mode": "decoder_inactive",
          "repeat": 1,
          "batch_size": 4,
          "sequences_per_second": 5.0,
          "amortized_milliseconds_per_sequence": 200.0,
      },
  ])

  assert "batch 4 decoder-free speedup: 2.500x" in capsys.readouterr().out
