"""Interpret a variant on hg38 and a personal haplotype background."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pysam

from alphagenome_tf.constants import HG38_PATH, RESULTS_PATH, TARGETS_PATH
from alphagenome_tf.scripts.first_order_ism import (
    parse_variant,
    select_tracks,
    write_outputs,
)
from alphagenome_tf.scripts.interpret_variant import _plot_ism, _plot_locus
from alphagenome_tf.vep.attribution import (
    DEFAULT_ATTRIBUTION_WINDOW,
    AttributionTarget,
    evaluate_double_mutant,
    first_order_ism_many,
)
from alphagenome_tf.vep.inference import (
    DEFAULT_RESOLUTION,
    DEFAULT_SEQ_LENGTH,
    load_predictor_from_checkpoint,
)
from alphagenome_tf.vep.motif_matching import (
    DEFAULT_MOTIFS,
    Variant,
    load_ism,
    scan_variant,
)
from alphagenome_tf.vep.scoring import (
    CENTRE_MASK_BINS,
    compute_variant_window_sums,
    predict_centre_lfc_batch,
)
from alphagenome_tf.vep.variants import (
    BackgroundSequences,
    prepare_background_sequences,
)
from alphagenome_tf.visualisation.interpretation import (
    apply_figure2_style,
    observed_ism_scores,
    plot_ism_logo,
)

_BASES = np.asarray(list("ACGT"))


def _safe_name(value: str) -> str:
  cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")
  return "background" if not cleaned or cleaned in {".", ".."} else cleaned


def _validate_chromosome_name(chrom: str) -> None:
  if chrom in {".", ".."} or "/" in chrom or "\\" in chrom:
    raise ValueError("Variant chromosome must not contain path components")


def background_differences(
    reference: np.ndarray,
    personal: np.ndarray,
    *,
    seq_start: int,
    focal_pos: int,
) -> pd.DataFrame:
  """Return unambiguous non-focal SNP differences between two backgrounds."""
  reference = np.asarray(reference, dtype=np.float32)
  personal = np.asarray(personal, dtype=np.float32)
  if reference.shape != personal.shape or reference.ndim != 2:
    raise ValueError(
        "Background sequences must have matching [length, 4] shapes"
    )
  reference_valid = np.isclose(reference.sum(axis=1), 1.0)
  personal_valid = np.isclose(personal.sum(axis=1), 1.0)
  reference_indices = np.argmax(reference, axis=1)
  personal_indices = np.argmax(personal, axis=1)
  offsets = np.flatnonzero(
      reference_valid & personal_valid & (reference_indices != personal_indices)
  )
  positions = seq_start + offsets + 1
  keep = positions != focal_pos
  offsets = offsets[keep]
  positions = positions[keep]
  frame = pd.DataFrame({
      "position": positions.astype(np.int64),
      "hg38_allele": _BASES[reference_indices[offsets]],
      "personal_allele": _BASES[personal_indices[offsets]],
  })
  frame["distance"] = frame["position"] - focal_pos
  frame["absolute_distance"] = frame["distance"].abs()
  return frame.sort_values("position", kind="stable").reset_index(drop=True)


def nearest_modifier(differences: pd.DataFrame) -> pd.Series:
  """Select the closest modifier, breaking distance ties by genomic position."""
  if differences.empty:
    raise ValueError("No non-focal SNP differences found in the model context")
  order = differences.sort_values(
      ["absolute_distance", "position"], kind="stable"
  )
  return order.iloc[0]


def _validate_local_sequence(
    sequence: np.ndarray, *, focal_offset: int, window_size: int, label: str
) -> None:
  start = max(0, focal_offset - window_size // 2)
  end = min(len(sequence), start + window_size)
  start = max(0, end - window_size)
  if not np.all(np.isclose(sequence[start:end].sum(axis=1), 1.0)):
    raise ValueError(
        f"{label} contains an ambiguous base in the local ISM window"
    )


def _track_log_signals(
    ref_predictions: np.ndarray,
    alt_predictions: np.ndarray,
    *,
    track_idx: int,
    seq_start: int,
    snp_pos: int,
    model_crop: int,
    model_resolution: int,
    window_bins: int,
) -> tuple[float, float]:
  ref_sums, alt_sums = compute_variant_window_sums(
      ref_predictions,
      alt_predictions,
      seq_start=seq_start,
      snp_pos=snp_pos,
      model_crop=model_crop,
      model_resolution=model_resolution,
      window_bins=window_bins,
  )
  return (
      float(np.log2(ref_sums[track_idx] + 1.0)),
      float(np.log2(alt_sums[track_idx] + 1.0)),
  )


def _plot_four_state_ism(
    output: Path,
    variant_pos: int,
    reference_ref: Any,
    reference_alt: Any,
    personal_ref: Any,
    personal_alt: Any,
    *,
    reference_label: str,
    personal_label: str,
    dpi: int,
) -> None:
  arrays = (reference_ref, reference_alt, personal_ref, personal_alt)
  labels = (
      f"{reference_label} REF",
      f"{reference_label} ALT",
      f"{personal_label} REF",
      f"{personal_label} ALT",
  )
  scores = []
  focal_index = None
  for item in arrays:
    keep = np.abs(item.positions - variant_pos) <= 10
    if np.count_nonzero(keep) != 21:
      raise ValueError("Expected a 21 bp ISM window centred on the variant")
    current_focal = int(np.flatnonzero(item.positions[keep] == variant_pos)[0])
    focal_index = current_focal if focal_index is None else focal_index
    scores.append(
        observed_ism_scores(
            item.one_hot[0][:, keep], item.contributions[0][:, keep]
        )
    )
  limit = max(float(np.max(np.abs(score))) for score in scores)
  limit = max(limit * 1.1, 1e-6)
  figure, axes = plt.subplots(
      2, 2, figsize=(9.0, 4.5), sharex=True, sharey=True
  )
  for ax, score, label in zip(axes.flat, scores, labels, strict=True):
    plot_ism_logo(
        ax,
        score,
        allele=label,
        limit=limit,
        focal_index=int(focal_index),
    )
  for ax in axes[-1]:
    ax.tick_params(axis="x", bottom=True, labelbottom=True)
    ax.set_xlabel("Position relative to focal SNP")
  figure.tight_layout()
  figure.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
  plt.close(figure)


def _plot_interaction(
    output: Path,
    state_log_signals: np.ndarray,
    *,
    modifier_label: str,
    dpi: int,
) -> None:
  values = np.asarray(state_log_signals, dtype=np.float32)
  labels = ("REF / hg38", "ALT / hg38", "REF / modifier", "ALT / modifier")
  figure, ax = plt.subplots(figsize=(6.4, 3.2))
  colors = ("#4C78A8", "#F58518", "#72B7B2", "#E45756")
  ax.bar(np.arange(4), values, color=colors, width=0.72)
  ax.set_xticks(np.arange(4), labels, rotation=20, ha="right")
  ax.set_ylabel(r"log$_2$(signal + 1)")
  ax.set_title(f"Isolated focal-by-modifier states: {modifier_label}")
  ax.spines[["top", "right"]].set_visible(False)
  figure.tight_layout()
  figure.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
  plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint_dir", type=Path, required=True)
  parser.add_argument("--variant", type=parse_variant, required=True)
  parser.add_argument("--personal_fasta", type=Path, required=True)
  parser.add_argument(
      "--background_label",
      help="Label for personal-background outputs and plots (default: personal "
      "FASTA filename without its extension). Does not affect scoring.",
  )
  parser.add_argument("--tf", required=True)
  parser.add_argument("--cell_type", required=True)
  parser.add_argument("--reference_fasta", type=Path, default=HG38_PATH)
  parser.add_argument("--targets_csv", type=Path, default=TARGETS_PATH)
  parser.add_argument("--motifs", type=Path, default=DEFAULT_MOTIFS)
  parser.add_argument(
      "--output_root", type=Path, default=RESULTS_PATH / "background_ism"
  )
  parser.add_argument("--head_name", default=None)
  parser.add_argument("--base_checkpoint_path", default=None)
  parser.add_argument("--base_model_version", default="all_folds")
  parser.add_argument("--seq_length", type=int, default=DEFAULT_SEQ_LENGTH)
  parser.add_argument("--plot_width", type=int, default=1_024)
  parser.add_argument(
      "--fig_width",
      type=float,
      default=9,
      help="VEP figure width in inches (default: 9)",
  )
  parser.add_argument(
      "--skip_ism",
      action="store_true",
      help="Write only VEP plots; skip ISM, motifs, modifier analysis, and tables",
  )
  parser.add_argument(
      "--window_size", type=int, default=DEFAULT_ATTRIBUTION_WINDOW
  )
  parser.add_argument("--window_bins", type=int, default=CENTRE_MASK_BINS)
  parser.add_argument(
      "--batch_size",
      type=int,
      choices=(1, 2),
      default=1,
      help="Maximum model inference batch size (default: 1)",
  )
  parser.add_argument("--seqlet_threshold", type=float, default=0.05)
  parser.add_argument("--n_jobs", type=int, default=1)
  parser.add_argument("--dpi", type=int, default=300)
  parser.add_argument("--no_rc", action="store_true")
  parser.add_argument("--force", action="store_true")
  return parser


def _prepare_background(
    path: Path, variant: Any, seq_length: int
) -> BackgroundSequences:
  with pysam.FastaFile(str(path)) as genome:
    return prepare_background_sequences(variant, genome, seq_length=seq_length)


def run(args: argparse.Namespace) -> Path:
  """Run one reference-versus-haplotype interpretation request."""
  for path, label in (
      (args.checkpoint_dir, "Checkpoint directory"),
      (args.reference_fasta, "Reference FASTA"),
      (args.personal_fasta, "Personal FASTA"),
      (args.targets_csv, "Targets CSV"),
  ):
    if not path.exists():
      raise FileNotFoundError(f"{label} not found: {path}")
  if not args.skip_ism and not args.motifs.exists():
    raise FileNotFoundError(f"Motif collection not found: {args.motifs}")
  if args.seq_length <= 0 or args.seq_length % DEFAULT_RESOLUTION:
    raise ValueError(
        f"seq_length must be positive and divisible by {DEFAULT_RESOLUTION}"
    )
  if not args.skip_ism and args.window_size < 21:
    raise ValueError("window_size must be at least 21 for ISM figures")
  if args.batch_size not in {1, 2}:
    raise ValueError("batch_size must be 1 or 2 for background interpretation")
  if any(
      not np.isfinite(value) or value <= 0
      for value in (
          args.plot_width,
          args.fig_width,
          args.window_bins,
          args.n_jobs,
          args.dpi,
      )
  ):
    raise ValueError(
        "Size, count, job, and DPI arguments must be finite and positive"
    )

  variant = args.variant
  _validate_chromosome_name(variant.chrom)
  stem = (
      f"{variant.chrom}_{variant.pos}_{variant.ref_allele}_{variant.alt_allele}"
  )
  personal_label = args.background_label
  if personal_label is None:
    fasta = args.personal_fasta
    if fasta.suffix.lower() == ".gz":
      fasta = fasta.with_suffix("")
    personal_label = fasta.stem
  background_label = _safe_name(personal_label)
  if background_label.lower() == "hg38":
    raise ValueError("The label 'hg38' is reserved; set a different --background_label")
  output_dir = (
      args.output_root / f"{stem}_{args.tf}_{args.cell_type}" / background_label
  )
  if output_dir.exists() and any(output_dir.iterdir()) and not args.force:
    raise FileExistsError(
        f"Output directory is not empty: {output_dir}. Use --force to replace"
        " files."
    )
  output_dir.mkdir(parents=True, exist_ok=True)

  selected = select_tracks(
      args.targets_csv, cell_types=(args.cell_type,), tfs=(args.tf,)
  )
  if len(selected) != 1:
    raise ValueError(
        f"Expected exactly one {args.tf} / {args.cell_type} track, found"
        f" {len(selected)}"
    )
  selected.insert(0, "rank", 1)
  track_idx = int(selected.iloc[0].track_idx)

  reference = _prepare_background(
      args.reference_fasta, variant, args.seq_length
  )
  personal = _prepare_background(args.personal_fasta, variant, args.seq_length)
  if reference.seq_start != personal.seq_start:
    raise ValueError("Reference and personal sequence coordinates do not align")
  if reference.observed_focal_allele != variant.ref_allele:
    raise ValueError(
        f"Reference FASTA has {reference.observed_focal_allele!r} at "
        f"{variant.chrom}:{variant.pos}, not variant REF {variant.ref_allele!r}"
    )
  differences = background_differences(
      reference.observed,
      personal.observed,
      seq_start=reference.seq_start,
      focal_pos=variant.pos,
  )
  modifier = None if differences.empty else nearest_modifier(differences)
  focal_offset = variant.pos - 1 - reference.seq_start
  if not args.skip_ism:
    _validate_local_sequence(
        reference.ref,
        focal_offset=focal_offset,
        window_size=args.window_size,
        label="Reference background",
    )
    _validate_local_sequence(
        personal.ref,
        focal_offset=focal_offset,
        window_size=args.window_size,
        label="Personal background",
    )
    differences.to_csv(output_dir / "background_differences.csv", index=False)

  predictor = load_predictor_from_checkpoint(
      args.checkpoint_dir,
      targets_csv=args.targets_csv,
      head_name=args.head_name,
      seq_length=args.seq_length,
      base_model_version=args.base_model_version,
      base_checkpoint_path=args.base_checkpoint_path,
  )
  model_crop = int(getattr(predictor, "model_crop", 0))
  resolution = int(getattr(predictor, "model_resolution", DEFAULT_RESOLUTION))
  ref_batch = np.stack([reference.ref, personal.ref])
  alt_batch = np.stack([reference.alt, personal.alt])
  prediction_chunks = []
  for start in range(0, len(ref_batch), args.batch_size):
    stop = min(start + args.batch_size, len(ref_batch))
    prediction_chunks.append(
        predict_centre_lfc_batch(
            predictor,
            ref_batch[start:stop],
            alt_batch[start:stop],
            np.full(stop - start, reference.seq_start, dtype=np.int64),
            np.full(stop - start, variant.pos, dtype=np.int64),
            model_crop=model_crop,
            model_resolution=resolution,
            window_bins=args.window_bins,
            rc=not args.no_rc,
        )
    )
  ref_predictions = np.concatenate(
      [chunk[0] for chunk in prediction_chunks], axis=0
  )
  alt_predictions = np.concatenate(
      [chunk[1] for chunk in prediction_chunks], axis=0
  )
  apply_figure2_style()
  track = next(selected.itertuples(index=False))
  for index, label in enumerate(("hg38", background_label)):
    _plot_locus(
        output_dir / f"{label}_vep.png",
        variant,
        ref_predictions[index],
        alt_predictions[index],
        model_start=reference.seq_start + model_crop,
        track=track,
        plot_width=args.plot_width,
        resolution=resolution,
        dpi=args.dpi,
        fig_width=args.fig_width,
    )
  if args.skip_ism:
    return output_dir

  lfcs = np.concatenate([chunk[2] for chunk in prediction_chunks], axis=0)
  hg38_lfc = float(lfcs[0, track_idx])
  personal_lfc = float(lfcs[1, track_idx])
  selected["hg38_lfc"] = hg38_lfc
  selected["personal_lfc"] = personal_lfc
  selected["signed_delta"] = personal_lfc - hg38_lfc
  selected["abs_delta"] = abs(personal_lfc - hg38_lfc)

  reference_logs = _track_log_signals(
      ref_predictions[0],
      alt_predictions[0],
      track_idx=track_idx,
      seq_start=reference.seq_start,
      snp_pos=variant.pos,
      model_crop=model_crop,
      model_resolution=resolution,
      window_bins=args.window_bins,
  )
  personal_logs = _track_log_signals(
      ref_predictions[1],
      alt_predictions[1],
      track_idx=track_idx,
      seq_start=reference.seq_start,
      snp_pos=variant.pos,
      model_crop=model_crop,
      model_resolution=resolution,
      window_bins=args.window_bins,
  )

  target = AttributionTarget(
      track_idx=track_idx,
      seq_start=reference.seq_start,
      snp_pos=variant.pos,
      window_bins=args.window_bins,
  )
  interaction = None
  if modifier is not None:
    modifier_offset = int(modifier.position) - 1 - reference.seq_start
    modifier_alt_index = "ACGT".index(str(modifier.personal_allele))
    interaction = evaluate_double_mutant(
        predictor,
        reference.ref,
        target,
        focal_alt_index="ACGT".index(variant.alt_allele),
        modifier_offset=modifier_offset,
        modifier_alt_index=modifier_alt_index,
        batch_size=args.batch_size,
        rc=not args.no_rc,
    )

  selected["hg38_observed_focal_allele"] = reference.observed_focal_allele
  selected["personal_observed_focal_allele"] = personal.observed_focal_allele
  selected["hg38_ref_log_signal"] = reference_logs[0]
  selected["hg38_alt_log_signal"] = reference_logs[1]
  selected["personal_ref_log_signal"] = personal_logs[0]
  selected["personal_alt_log_signal"] = personal_logs[1]
  selected["modifier_position"] = (
      pd.NA if modifier is None else int(modifier.position)
  )
  selected["modifier_hg38_allele"] = (
      pd.NA if modifier is None else str(modifier.hg38_allele)
  )
  selected["modifier_personal_allele"] = (
      pd.NA if modifier is None else str(modifier.personal_allele)
  )
  selected["modifier_distance"] = (
      pd.NA if modifier is None else int(modifier.distance)
  )
  selected["isolated_lfc_modifier_hg38"] = (
      np.nan if interaction is None else interaction.focal_lfc_modifier_ref
  )
  selected["isolated_lfc_modifier_personal"] = (
      np.nan if interaction is None else interaction.focal_lfc_modifier_alt
  )
  selected["isolated_interaction"] = (
      np.nan if interaction is None else interaction.interaction
  )
  state_names = (
      "focal_ref_modifier_hg38",
      "focal_alt_modifier_hg38",
      "focal_ref_modifier_personal",
      "focal_alt_modifier_personal",
  )
  state_signals = (
      [np.nan] * 4 if interaction is None else interaction.state_log_signals
  )
  for name, signal in zip(state_names, state_signals, strict=True):
    selected[f"isolated_{name}_log_signal"] = float(signal)
  selected.to_csv(output_dir / "summary.csv", index=False)

  track = next(selected.itertuples(index=False))
  reference_dir = output_dir / "hg38"
  personal_dir = output_dir / "personal"
  reference_dir.mkdir(exist_ok=True)
  personal_dir.mkdir(exist_ok=True)

  sequence_states = (
      (reference_dir, reference.ref, reference.alt),
      (personal_dir, personal.ref, personal.alt),
  )
  loaded = []
  motif_variant = Variant(
      variant.chrom, variant.pos, variant.ref_allele, variant.alt_allele
  )
  for directory, ref_sequence, alt_sequence in sequence_states:
    ref_results = first_order_ism_many(
        predictor,
        ref_sequence,
        (target,),
        window_size=args.window_size,
        batch_size=args.batch_size,
        rc=not args.no_rc,
    )
    alt_results = first_order_ism_many(
        predictor,
        alt_sequence,
        (target,),
        window_size=args.window_size,
        batch_size=args.batch_size,
        rc=not args.no_rc,
    )
    write_outputs(
        directory,
        variant,
        ref_sequence,
        reference.seq_start,
        selected,
        ref_results,
        sequence_allele="ref",
        force=args.force,
    )
    write_outputs(
        directory,
        variant,
        alt_sequence,
        reference.seq_start,
        selected,
        alt_results,
        sequence_allele="alt",
        force=args.force,
    )
    motif_matches = scan_variant(
        motif_variant,
        ism_dir=directory,
        motifs_path=args.motifs,
        seqlet_threshold=args.seqlet_threshold,
        n_jobs=args.n_jobs,
        continue_on_error=True,
    )
    motif_matches.to_csv(directory / "motif_matches.csv", index=False)
    ref_ism = load_ism(directory / f"{stem}.npz", "ref")
    alt_ism = load_ism(directory / f"{stem}_alt.npz", "alt")
    loaded.extend((ref_ism, alt_ism))
    _plot_ism(
        directory / "ism.png",
        track,
        variant,
        ref_ism,
        alt_ism,
        motif_matches,
        args.motifs,
        dpi=args.dpi,
    )

  _plot_four_state_ism(
      output_dir / "four_state_ism.png",
      variant.pos,
      *loaded,
      reference_label="hg38",
      personal_label=personal_label,
      dpi=args.dpi,
  )
  if modifier is not None and interaction is not None:
    modifier_label = (
        f"{variant.chrom}:{int(modifier.position)} "
        f"{modifier.hg38_allele}>{modifier.personal_allele}"
    )
    _plot_interaction(
        output_dir / "modifier_interaction.png",
        interaction.state_log_signals,
        modifier_label=modifier_label,
        dpi=args.dpi,
    )
  elif args.force:
    stale_interaction = output_dir / "modifier_interaction.png"
    if stale_interaction.exists():
      stale_interaction.unlink()
  return output_dir


def main(cli_args: list[str] | None = None) -> int:
  args = build_parser().parse_args(cli_args)
  try:
    output_dir = run(args)
  except (
      FileExistsError,
      FileNotFoundError,
      KeyError,
      RuntimeError,
      ValueError,
  ) as error:
    raise SystemExit(f"Error: {error}") from error
  print(f"Wrote background interpretation to {output_dir}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
