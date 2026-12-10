"""Run local first-order ISM for selected tracks at one variant."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pysam

from alphagenome_tf.vep.attribution import (
    DEFAULT_ATTRIBUTION_WINDOW,
    AttributionTarget,
    FirstOrderISMResult,
    first_order_ism_many,
    to_tf_mindi_arrays,
)
from alphagenome_tf.vep.inference import (
    DEFAULT_RESOLUTION,
    DEFAULT_SEQ_LENGTH,
    load_predictor_from_checkpoint,
)
from alphagenome_tf.vep.scoring import CENTRE_MASK_BINS
from alphagenome_tf.vep.variants import SNP, prepare_sequences

_BASES = np.asarray(list("ACGT"))
_CSV_COLUMNS = (
    "variant",
    "chrom",
    "variant_pos",
    "variant_ref",
    "variant_alt",
    "sequence_allele",
    "cell_type",
    "TF",
    "track_idx",
    "position",
    "ref_base",
    "alt_base",
    "is_focal_variant",
    "baseline_log_signal",
    "mutated_log_signal",
    "log_signal_change",
)


def parse_variant(spec: str) -> SNP:
  """Parse a single-base, 1-based ``chrom:pos:ref:alt`` variant."""
  parts = spec.split(":")
  if len(parts) != 4:
    raise argparse.ArgumentTypeError(
        "variant must be formatted as chrom:pos:ref:alt"
    )
  chrom, position, ref, alt = parts
  try:
    pos = int(position.replace(",", ""))
  except ValueError as error:
    raise argparse.ArgumentTypeError(
        "variant position must be an integer"
    ) from error
  ref = ref.upper()
  alt = alt.upper()
  if not chrom or pos <= 0:
    raise argparse.ArgumentTypeError(
        "variant chromosome must be non-empty and position must be positive"
    )
  if len(ref) != 1 or len(alt) != 1 or ref not in "ACGT" or alt not in "ACGT":
    raise argparse.ArgumentTypeError(
        "first-order ISM requires single-base A/C/G/T REF and ALT alleles"
    )
  if ref == alt:
    raise argparse.ArgumentTypeError("variant REF and ALT alleles must differ")
  return SNP(chrom, pos, f"{chrom}_{pos}_{ref}_{alt}", ref, alt)


def select_tracks(
    targets_csv: Path,
    *,
    cell_types: Sequence[str],
    tfs: Sequence[str],
) -> pd.DataFrame:
  """Return matching tracks in model output-channel order."""
  targets = pd.read_csv(targets_csv)
  missing = {"cell_type", "TF"} - set(targets.columns)
  if missing:
    raise ValueError(
        f"Targets CSV missing required columns: {', '.join(sorted(missing))}"
    )
  if "index" in targets:
    targets = targets.sort_values("index", kind="stable")
  targets = targets.reset_index(drop=True)
  targets["track_idx"] = np.arange(len(targets), dtype=np.int64)

  requested_cells = {value.casefold() for value in cell_types}
  requested_tfs = {value.casefold() for value in tfs}
  selected = targets[
      targets["cell_type"].astype(str).str.casefold().isin(requested_cells)
      & targets["TF"].astype(str).str.casefold().isin(requested_tfs)
  ].copy()
  if selected.empty:
    raise ValueError(
        "No tracks matched the requested cell types and transcription factors"
    )
  return selected.reset_index(drop=True)


def results_dataframe(
    variant: SNP,
    sequence: np.ndarray,
    seq_start: int,
    tracks: pd.DataFrame,
    results: Sequence[FirstOrderISMResult],
    *,
    sequence_allele: str,
) -> pd.DataFrame:
  """Convert tested substitutions to a long-form result table."""
  if len(tracks) != len(results):
    raise ValueError("Track metadata and ISM result counts do not match")
  rows = []
  for track, result in zip(tracks.itertuples(index=False), results):
    for local_offset, alt_index in np.argwhere(result.tested):
      sequence_offset = result.local_start + int(local_offset)
      ref_index = int(np.argmax(sequence[sequence_offset]))
      position = seq_start + sequence_offset + 1
      alt_base = str(_BASES[alt_index])
      rows.append({
          "variant": (
              f"{variant.chrom}:{variant.pos}:{variant.ref_allele}:{variant.alt_allele}"
          ),
          "chrom": variant.chrom,
          "variant_pos": variant.pos,
          "variant_ref": variant.ref_allele,
          "variant_alt": variant.alt_allele,
          "sequence_allele": sequence_allele,
          "cell_type": str(track.cell_type),
          "TF": str(track.TF),
          "track_idx": int(track.track_idx),
          "position": position,
          "ref_base": str(_BASES[ref_index]),
          "alt_base": alt_base,
          "is_focal_variant": (
              position == variant.pos and alt_base == variant.alt_allele
          ),
          "baseline_log_signal": result.baseline_log_signal,
          "mutated_log_signal": float(
              result.mutated_log_signals[local_offset, alt_index]
          ),
          "log_signal_change": float(
              result.log_signal_changes[local_offset, alt_index]
          ),
      })
  return pd.DataFrame(rows, columns=_CSV_COLUMNS)


def write_outputs(
    output_dir: Path,
    variant: SNP,
    sequence: np.ndarray,
    seq_start: int,
    tracks: pd.DataFrame,
    results: Sequence[FirstOrderISMResult],
    *,
    sequence_allele: str,
    force: bool,
) -> tuple[Path, Path]:
  """Write raw CSV results and minimal motif-matching arrays."""
  if sequence_allele not in {"ref", "alt"}:
    raise ValueError("sequence_allele must be 'ref' or 'alt'")
  stem = (
      f"{variant.chrom}_{variant.pos}_{variant.ref_allele}_{variant.alt_allele}"
  )
  if sequence_allele == "alt":
    stem += "_alt"
  csv_path = output_dir / f"{stem}.csv"
  npz_path = output_dir / f"{stem}.npz"
  existing = [path for path in (csv_path, npz_path) if path.exists()]
  if existing and not force:
    names = ", ".join(str(path) for path in existing)
    raise FileExistsError(
        f"Output already exists: {names}. Use --force to replace it."
    )

  arrays = [to_tf_mindi_arrays(sequence, result) for result in results]
  local_start = results[0].local_start
  local_end = results[0].local_end
  positions = np.arange(
      seq_start + local_start + 1,
      seq_start + local_end + 1,
      dtype=np.int64,
  )

  output_dir.mkdir(parents=True, exist_ok=True)
  results_dataframe(
      variant,
      sequence,
      seq_start,
      tracks,
      results,
      sequence_allele=sequence_allele,
  ).to_csv(csv_path, index=False)
  np.savez_compressed(
      npz_path,
      one_hot=np.concatenate([item.one_hot for item in arrays], axis=0),
      contributions=np.concatenate(
          [item.contributions for item in arrays], axis=0
      ),
      track_idx=tracks["track_idx"].to_numpy(dtype=np.int64),
      tf=np.asarray(tracks["TF"].astype(str).tolist(), dtype=np.str_),
      cell_type=np.asarray(
          tracks["cell_type"].astype(str).tolist(), dtype=np.str_
      ),
      sequence_allele=np.asarray(
          [sequence_allele] * len(tracks), dtype=np.str_
      ),
      positions=positions,
  )
  return csv_path, npz_path


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
      description=(
          "Run local first-order ISM for selected AlphaGenome ChIP tracks"
      )
  )
  parser.add_argument("--checkpoint_dir", type=Path, required=True)
  parser.add_argument("--variant", type=parse_variant, required=True)
  parser.add_argument("--cell_type", nargs="+", required=True)
  parser.add_argument("--tf", nargs="+", required=True)
  parser.add_argument(
      "--targets_csv", type=Path, default=Path("data/targets.csv")
  )
  parser.add_argument("--fasta", type=Path, default=Path("data/hg38.fa"))
  parser.add_argument("--output_dir", type=Path, default=Path("results/ism"))
  parser.add_argument("--head_name", default=None)
  parser.add_argument("--base_checkpoint_path", default=None)
  parser.add_argument("--base_model_version", default="all_folds")
  parser.add_argument("--seq_length", type=int, default=DEFAULT_SEQ_LENGTH)
  parser.add_argument(
      "--window_size", type=int, default=DEFAULT_ATTRIBUTION_WINDOW
  )
  parser.add_argument("--window_bins", type=int, default=CENTRE_MASK_BINS)
  parser.add_argument("--batch_size", type=int, default=2)
  parser.add_argument(
      "--allele",
      choices=("ref", "alt", "both"),
      default="ref",
      help="Sequence background on which to run ISM (default: ref)",
  )
  parser.add_argument("--no_rc", action="store_true")
  parser.add_argument("--force", action="store_true")
  return parser


def run(args: argparse.Namespace) -> tuple[tuple[Path, Path], ...]:
  """Run one parsed first-order ISM request."""
  for path, label in (
      (args.checkpoint_dir, "Checkpoint directory"),
      (args.targets_csv, "Targets CSV"),
      (args.fasta, "FASTA"),
  ):
    if not path.exists():
      raise FileNotFoundError(f"{label} not found: {path}")
  if args.seq_length <= 0 or args.seq_length % DEFAULT_RESOLUTION:
    raise ValueError(
        f"seq_length must be positive and divisible by {DEFAULT_RESOLUTION}"
    )
  if args.window_size <= 0 or args.window_bins <= 0 or args.batch_size <= 0:
    raise ValueError(
        "window_size, window_bins, and batch_size must be positive"
    )

  tracks = select_tracks(
      args.targets_csv, cell_types=args.cell_type, tfs=args.tf
  )
  variant = args.variant
  with pysam.FastaFile(str(args.fasta)) as genome:
    observed_ref = genome.fetch(
        variant.chrom, variant.pos - 1, variant.pos
    ).upper()
    if observed_ref != variant.ref_allele:
      raise ValueError(
          f"FASTA has {observed_ref!r} at {variant.chrom}:{variant.pos}, "
          f"not variant REF {variant.ref_allele!r}"
      )
    ref_sequence, alt_sequence, seq_start = prepare_sequences(
        variant, genome, seq_length=args.seq_length
    )

  predictor = load_predictor_from_checkpoint(
      args.checkpoint_dir,
      targets_csv=args.targets_csv,
      head_name=args.head_name,
      seq_length=args.seq_length,
      base_model_version=args.base_model_version,
      base_checkpoint_path=args.base_checkpoint_path,
  )
  targets = tuple(
      AttributionTarget(
          track_idx=int(track_idx),
          seq_start=seq_start,
          snp_pos=variant.pos,
          window_bins=args.window_bins,
      )
      for track_idx in tracks["track_idx"]
  )
  sequences = {"ref": ref_sequence, "alt": alt_sequence}
  alleles = ("ref", "alt") if args.allele == "both" else (args.allele,)
  outputs = []
  for sequence_allele in alleles:
    sequence = sequences[sequence_allele]
    results = first_order_ism_many(
        predictor,
        sequence,
        targets,
        window_size=args.window_size,
        batch_size=args.batch_size,
        rc=not args.no_rc,
    )
    outputs.append(
        write_outputs(
            args.output_dir,
            variant,
            sequence,
            seq_start,
            tracks,
            results,
            sequence_allele=sequence_allele,
            force=args.force,
        )
    )
  return tuple(outputs)


def main() -> int:
  args = build_parser().parse_args()
  try:
    outputs = run(args)
  except (FileExistsError, FileNotFoundError, ValueError) as error:
    raise SystemExit(f"Error: {error}") from error
  for csv_path, npz_path in outputs:
    print(f"Wrote {csv_path}")
    print(f"Wrote {npz_path}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
