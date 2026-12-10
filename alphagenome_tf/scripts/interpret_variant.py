"""Score and interpret one variant across the strongest affected ChIP tracks."""

from __future__ import annotations

import argparse
from io import BytesIO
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
    write_outputs,
)
from alphagenome_tf.vep.attribution import (
    DEFAULT_ATTRIBUTION_WINDOW,
    AttributionTarget,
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
    motif_parts,
    scan_variant,
    strongest_attribution_match,
)
from alphagenome_tf.vep.scoring import CENTRE_MASK_BINS, predict_centre_lfc_batch
from alphagenome_tf.vep.variants import SNP, prepare_sequences
from alphagenome_tf.visualisation import (
    load_targets,
    plot_variant_tracks,
    variant_tracks_from_predictions,
)
from alphagenome_tf.visualisation.interpretation import (
    apply_figure2_style,
    comparative_ism_figure,
    format_variant_locus_figure,
    observed_ism_scores,
    read_meme_matrix,
)


def rank_tracks(
    targets: pd.DataFrame,
    scores: np.ndarray,
    top_n: int,
    *,
    cell_type: str | None = None,
) -> pd.DataFrame:
  """Rank finite scores by absolute effect with model index as the tie-breaker."""
  values = np.asarray(scores, dtype=np.float32)
  if values.ndim != 1 or len(values) != len(targets):
    raise ValueError(
        f"Expected one score for each of {len(targets)} targets, got"
        f" {values.shape}"
    )
  if top_n <= 0:
    raise ValueError("top_n must be positive")
  if cell_type is not None:
    keep = (
        targets["cell_type"].astype(str).str.casefold().eq(cell_type.casefold())
    )
    if not keep.any():
      raise ValueError(f"No tracks found for cell type {cell_type!r}")
    targets = targets.loc[keep]
    values = values[keep.to_numpy()]
  finite = np.flatnonzero(np.isfinite(values))
  if finite.size == 0:
    raise ValueError("Variant scorer returned no finite track scores")
  order = finite[np.argsort(-np.abs(values[finite]), kind="stable")]
  selected_indices = order[: min(top_n, len(order))]
  selected = targets.iloc[selected_indices].copy().reset_index(drop=True)
  selected.insert(0, "rank", np.arange(1, len(selected) + 1))
  selected["track_idx"] = selected["index"].to_numpy(dtype=np.int64)
  selected["centre_lfc"] = values[selected_indices]
  selected["abs_centre_lfc"] = np.abs(values[selected_indices])
  return selected


def _safe_name(value: str) -> str:
  cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")
  return cleaned or "track"


def _track_stem(track: Any) -> str:
  return (
      f"{int(track.rank):02d}_{_safe_name(str(track.TF))}_"
      f"{_safe_name(str(track.cell_type))}"
  )


def _plot_locus(
    output: Path,
    variant: SNP,
    ref_prediction: np.ndarray,
    alt_prediction: np.ndarray,
    *,
    model_start: int,
    track: Any,
    plot_width: int,
    resolution: int,
    dpi: int,
    fig_width: float = 9,
) -> None:
  metadata = pd.DataFrame({
      "index": [int(track.track_idx)],
      "TF": [str(track.TF)],
      "cell_type": [str(track.cell_type)],
      "name": [f"{track.TF} ({track.cell_type})"],
      "strand": ["."],
  })
  index = int(track.track_idx)
  tracks = variant_tracks_from_predictions(
      variant,
      ref_prediction[index : index + 1],
      alt_prediction[index : index + 1],
      model_start=model_start,
      metadata=metadata,
      plot_width=plot_width,
      resolution=resolution,
  )
  figure = plot_variant_tracks(tracks, fig_width=fig_width, max_num_tracks=1)
  interval = tracks.plot_interval
  format_variant_locus_figure(
      figure,
      f"{interval.chromosome}:{interval.start:,}-{interval.end:,} "
      f"({interval.width:,} bp)",
  )
  figure.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
  plt.close(figure)


def _plot_ism(
    output: Path | BytesIO,
    track: Any,
    variant: SNP,
    ref_ism: Any,
    alt_ism: Any,
    motif_matches: pd.DataFrame,
    motifs_path: Path,
    *,
    dpi: int,
) -> None:
  matches = np.flatnonzero(ref_ism.track_idx == int(track.track_idx))
  if len(matches) != 1:
    raise ValueError(
        f"Expected one ISM result for track {track.track_idx}, found"
        f" {len(matches)}"
    )
  track_offset = int(matches[0])
  keep = np.abs(ref_ism.positions - variant.pos) <= 10
  if np.count_nonzero(keep) != 21:
    raise ValueError("Expected a 21 bp ISM window centred on the variant")
  focal_index = int(np.flatnonzero(ref_ism.positions[keep] == variant.pos)[0])
  ref_scores = observed_ism_scores(
      ref_ism.one_hot[track_offset][:, keep],
      ref_ism.contributions[track_offset][:, keep],
  )
  alt_scores = observed_ism_scores(
      alt_ism.one_hot[track_offset][:, keep],
      alt_ism.contributions[track_offset][:, keep],
  )
  match = strongest_attribution_match(motif_matches, int(track.track_idx))
  motif_matrix = None
  motif_name = None
  motif_reverse_complement = False
  motif_note = "No focal TF-MINDI motif match"
  if match is not None:
    motif_id, display_name = motif_parts(match.motif)
    try:
      motif_matrix = read_meme_matrix(motifs_path, motif_id)
      motif_name = display_name
      motif_reverse_complement = match.reverse_complement
    except ValueError as error:
      motif_note = str(error)
  figure = comparative_ism_figure(
      ref_scores,
      alt_scores,
      focal_index=focal_index,
      motif_matrix=motif_matrix,
      motif_name=motif_name,
      motif_reverse_complement=motif_reverse_complement,
      motif_note=motif_note,
  )
  figure.savefig(
      output, dpi=dpi, bbox_inches="tight", facecolor="white",
      format="png" if isinstance(output, BytesIO) else None,
  )
  plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint_dir", type=Path, required=True)
  parser.add_argument("--variant", type=parse_variant, required=True)
  parser.add_argument("--targets_csv", type=Path, default=TARGETS_PATH)
  parser.add_argument("--fasta", type=Path, default=HG38_PATH)
  parser.add_argument("--output_root", type=Path, default=RESULTS_PATH / "ism")
  parser.add_argument("--motifs", type=Path, default=DEFAULT_MOTIFS)
  parser.add_argument("--head_name", default=None)
  parser.add_argument("--base_checkpoint_path", default=None)
  parser.add_argument("--base_model_version", default="all_folds")
  parser.add_argument("--seq_length", type=int, default=DEFAULT_SEQ_LENGTH)
  parser.add_argument(
      "--cell_type",
      type=str.casefold,
      choices=("hepg2", "k562"),
      default=None,
      help="Restrict track ranking and interpretation to one cell type",
  )
  parser.add_argument("--top_n", type=int, default=5)
  parser.add_argument("--plot_width", type=int, default=1_024)
  parser.add_argument(
      "--window_size", type=int, default=DEFAULT_ATTRIBUTION_WINDOW
  )
  parser.add_argument("--window_bins", type=int, default=CENTRE_MASK_BINS)
  parser.add_argument("--batch_size", type=int, default=2)
  parser.add_argument("--seqlet_threshold", type=float, default=0.05)
  parser.add_argument("--n_jobs", type=int, default=1)
  parser.add_argument("--dpi", type=int, default=300)
  parser.add_argument("--no_rc", action="store_true")
  parser.add_argument("--force", action="store_true")
  return parser


def run(args: argparse.Namespace) -> Path:
  """Run one end-to-end variant interpretation request."""
  for path, label in (
      (args.checkpoint_dir, "Checkpoint directory"),
      (args.targets_csv, "Targets CSV"),
      (args.fasta, "FASTA"),
      (args.motifs, "Motif collection"),
  ):
    if not path.exists():
      raise FileNotFoundError(f"{label} not found: {path}")
  if args.seq_length <= 0 or args.seq_length % DEFAULT_RESOLUTION:
    raise ValueError(
        f"seq_length must be positive and divisible by {DEFAULT_RESOLUTION}"
    )
  if any(
      value <= 0
      for value in (
          args.top_n,
          args.plot_width,
          args.window_size,
          args.window_bins,
          args.batch_size,
          args.n_jobs,
          args.dpi,
      )
  ):
    raise ValueError("Size, count, job, and DPI arguments must be positive")

  variant = args.variant
  stem = (
      f"{variant.chrom}_{variant.pos}_{variant.ref_allele}_{variant.alt_allele}"
  )
  output_dir = args.output_root / stem
  if output_dir.exists() and any(output_dir.iterdir()) and not args.force:
    raise FileExistsError(
        f"Output directory is not empty: {output_dir}. Use --force to replace"
        " files."
    )
  output_dir.mkdir(parents=True, exist_ok=True)

  targets = load_targets(args.targets_csv)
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
  model_crop = int(getattr(predictor, "model_crop", 0))
  resolution = int(getattr(predictor, "model_resolution", DEFAULT_RESOLUTION))
  ref_predictions, alt_predictions, lfc = predict_centre_lfc_batch(
      predictor,
      ref_sequence[None],
      alt_sequence[None],
      np.asarray([seq_start], dtype=np.int64),
      np.asarray([variant.pos], dtype=np.int64),
      model_crop=model_crop,
      model_resolution=resolution,
      window_bins=args.window_bins,
      rc=not args.no_rc,
  )
  selected = rank_tracks(
      targets, lfc[0], args.top_n, cell_type=args.cell_type
  )
  apply_figure2_style()
  for track in selected.itertuples(index=False):
    _plot_locus(
        output_dir / f"{_track_stem(track)}_vep.png",
        variant,
        ref_predictions[0],
        alt_predictions[0],
        model_start=seq_start + model_crop,
        track=track,
        plot_width=args.plot_width,
        resolution=resolution,
        dpi=args.dpi,
    )

  attribution_targets = tuple(
      AttributionTarget(
          track_idx=int(track_idx),
          seq_start=seq_start,
          snp_pos=variant.pos,
          window_bins=args.window_bins,
      )
      for track_idx in selected["track_idx"]
  )
  ref_results = first_order_ism_many(
      predictor,
      ref_sequence,
      attribution_targets,
      window_size=args.window_size,
      batch_size=args.batch_size,
      rc=not args.no_rc,
  )
  alt_results = first_order_ism_many(
      predictor,
      alt_sequence,
      attribution_targets,
      window_size=args.window_size,
      batch_size=args.batch_size,
      rc=not args.no_rc,
  )
  write_outputs(
      output_dir,
      variant,
      ref_sequence,
      seq_start,
      selected,
      ref_results,
      sequence_allele="ref",
      force=args.force,
  )
  write_outputs(
      output_dir,
      variant,
      alt_sequence,
      seq_start,
      selected,
      alt_results,
      sequence_allele="alt",
      force=args.force,
  )

  motif_variant = Variant(
      variant.chrom, variant.pos, variant.ref_allele, variant.alt_allele
  )
  motif_matches = scan_variant(
      motif_variant,
      ism_dir=output_dir,
      motifs_path=args.motifs,
      seqlet_threshold=args.seqlet_threshold,
      n_jobs=args.n_jobs,
      continue_on_error=True,
  )
  motif_matches.to_csv(output_dir / "motif_matches.csv", index=False)
  statuses = (
      motif_matches.groupby("track_idx")["status"]
      .agg(lambda values: "matched" if "matched" in set(values) else "no_match")
      .to_dict()
  )
  selected["motif_status"] = [
      statuses.get(int(track_idx), "no_match")
      for track_idx in selected["track_idx"]
  ]
  selected.to_csv(output_dir / "track_scores.csv", index=False)

  ref_ism = load_ism(output_dir / f"{stem}.npz", "ref")
  alt_ism = load_ism(output_dir / f"{stem}_alt.npz", "alt")
  for track in selected.itertuples(index=False):
    _plot_ism(
        output_dir / f"{_track_stem(track)}_ism.png",
        track,
        variant,
        ref_ism,
        alt_ism,
        motif_matches,
        args.motifs,
        dpi=args.dpi,
    )
  return output_dir


def main(cli_args: list[str] | None = None) -> int:
  args = build_parser().parse_args(cli_args)
  try:
    output_dir = run(args)
  except (
      FileExistsError,
      FileNotFoundError,
      RuntimeError,
      ValueError,
  ) as error:
    raise SystemExit(f"Error: {error}") from error
  print(f"Wrote variant interpretation to {output_dir}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
