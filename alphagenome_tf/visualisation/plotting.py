"""Prediction and plotting APIs for ChIP locus visualisations."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from alphagenome.data import genome as ag_genome
from alphagenome.data import track_data
from alphagenome.visualization import plot_components

from alphagenome_tf.constants import DATA_PATH, TARGETS_PATH
from alphagenome_tf.vep.inference import DEFAULT_RESOLUTION
from alphagenome_tf.vep.variants import (
    SNP,
    encode_sequence,
    extract_sequence,
    prepare_sequences,
)
from alphagenome_tf.visualisation.adapters import (
    centred_interval,
    model_interval_for,
    parse_interval,
    parse_variant,
    snapped_width,
    track_data_from_array,
    variant_annotation,
)
from alphagenome_tf.visualisation.measured import read_measured_tracks
from alphagenome_tf.visualisation.tracks import load_targets, select_tracks

COLOR_REF = "#0072B2"
COLOR_ALT = "#D55E00"
COLOR_PREDICTED = "#0072B2"
COLOR_MEASURED = "#808080"
DEFAULT_PLOT_WIDTH = 20_480


@dataclass(frozen=True)
class VariantTracks:
  """Reference and alternate predictions for one variant."""

  variant: SNP
  model_interval: ag_genome.Interval
  plot_interval: ag_genome.Interval
  ref: track_data.TrackData
  alt: track_data.TrackData


@dataclass(frozen=True)
class LocusTracks:
  """Predicted and measured tracks for one genomic locus."""

  model_interval: ag_genome.Interval
  plot_interval: ag_genome.Interval
  predicted: track_data.TrackData
  measured: track_data.TrackData


def predict_variant_tracks(
    predictor: Any,
    genome: Any,
    variant: SNP | str,
    *,
    tf: str | Sequence[str],
    cell_type: str | Sequence[str] | None = None,
    targets: str | Path = TARGETS_PATH,
    plot_width: int = DEFAULT_PLOT_WIDTH,
    use_rc: bool = True,
    resolution: int = DEFAULT_RESOLUTION,
) -> VariantTracks:
  """Predict selected reference and alternate ChIP tracks around a variant."""
  snp = parse_variant(variant)
  seq_length = int(predictor.seq_length)
  if seq_length % resolution:
    raise ValueError("predictor.seq_length must be divisible by resolution")
  display_width = snapped_width(plot_width, resolution)
  if display_width > seq_length:
    raise ValueError("plot_width cannot exceed predictor.seq_length")

  target_table = load_targets(targets)
  selection = select_tracks(target_table, tf=tf, cell_type=cell_type)
  ref_sequence, alt_sequence, model_start = prepare_sequences(
      snp,
      genome,
      seq_length=seq_length,
  )
  predict = predictor.predict_with_rc if use_rc else predictor.predict
  ref_prediction = _validate_prediction(
      predict(ref_sequence), len(target_table)
  )
  alt_prediction = _validate_prediction(
      predict(alt_sequence), len(target_table)
  )
  model_interval = ag_genome.Interval(
      snp.chrom,
      model_start,
      model_start + seq_length,
  )
  plot_interval = centred_interval(snp.chrom, snp.pos - 1, display_width)
  if not model_interval.contains(plot_interval):
    raise ValueError(
        f"Plot interval {plot_interval} does not fit in model window"
    )

  metadata = selection.metadata.copy()
  return VariantTracks(
      variant=snp,
      model_interval=model_interval,
      plot_interval=plot_interval,
      ref=track_data_from_array(
          ref_prediction[selection.indices],
          metadata=metadata,
          interval=model_interval,
          resolution=resolution,
      ),
      alt=track_data_from_array(
          alt_prediction[selection.indices],
          metadata=metadata,
          interval=model_interval,
          resolution=resolution,
      ),
  )


def variant_tracks_from_predictions(
    variant: SNP | str,
    ref_prediction: np.ndarray,
    alt_prediction: np.ndarray,
    *,
    model_start: int,
    metadata: pd.DataFrame,
    plot_width: int = DEFAULT_PLOT_WIDTH,
    resolution: int = DEFAULT_RESOLUTION,
) -> VariantTracks:
  """Build variant tracks from existing ``[tracks, bins]`` predictions."""
  snp = parse_variant(variant)
  ref_values = np.asarray(ref_prediction, dtype=np.float32)
  alt_values = np.asarray(alt_prediction, dtype=np.float32)
  if ref_values.shape != alt_values.shape:
    raise ValueError(
        f"Prediction shape mismatch: ref={ref_values.shape}"
        f" alt={alt_values.shape}"
    )
  if ref_values.ndim != 2 or ref_values.shape[0] != len(metadata):
    raise ValueError(
        "Predictions must have shape [len(metadata), bins], got "
        f"{ref_values.shape} for {len(metadata)} metadata rows"
    )
  model_width = ref_values.shape[1] * resolution
  display_width = snapped_width(plot_width, resolution)
  if display_width > model_width:
    raise ValueError("plot_width cannot exceed the prediction interval")
  model_interval = ag_genome.Interval(
      snp.chrom,
      int(model_start),
      int(model_start) + model_width,
  )
  plot_interval = centred_interval(snp.chrom, snp.pos - 1, display_width)
  if not model_interval.contains(plot_interval):
    raise ValueError(
        f"Plot interval {plot_interval} does not fit in model window"
    )
  return VariantTracks(
      variant=snp,
      model_interval=model_interval,
      plot_interval=plot_interval,
      ref=track_data_from_array(
          ref_values,
          metadata=metadata,
          interval=model_interval,
          resolution=resolution,
      ),
      alt=track_data_from_array(
          alt_values,
          metadata=metadata,
          interval=model_interval,
          resolution=resolution,
      ),
  )


def predict_locus_tracks(
    predictor: Any,
    genome: Any,
    interval: ag_genome.Interval | str,
    *,
    tf: str | Sequence[str],
    cell_type: str | Sequence[str] | None = None,
    targets: str | Path = TARGETS_PATH,
    data_root: str | Path | None = DATA_PATH,
    use_rc: bool = True,
    resolution: int = DEFAULT_RESOLUTION,
) -> LocusTracks:
  """Predict and load measured signal for selected tracks at a locus."""
  plot_interval = parse_interval(interval)
  if plot_interval.width % resolution:
    raise ValueError(
        f"Locus width {plot_interval.width} must be divisible by resolution "
        f"{resolution}"
    )
  seq_length = int(predictor.seq_length)
  model_interval = model_interval_for(plot_interval, seq_length, resolution)
  target_table = load_targets(targets)
  selection = select_tracks(
      target_table,
      tf=tf,
      cell_type=cell_type,
      data_root=data_root,
  )

  sequence = encode_sequence(
      extract_sequence(
          genome,
          model_interval.chromosome,
          model_interval.start,
          model_interval.end,
      )
  )
  predict = predictor.predict_with_rc if use_rc else predictor.predict
  prediction = _validate_prediction(predict(sequence), len(target_table))
  selected_prediction = prediction[selection.indices]
  measured_values = read_measured_tracks(
      selection,
      plot_interval,
      resolution=resolution,
  )

  initial_metadata = selection.metadata.copy()
  predicted_full = track_data_from_array(
      selected_prediction,
      metadata=initial_metadata,
      interval=model_interval,
      resolution=resolution,
  )
  predicted_plot = predicted_full.slice_by_interval(
      plot_interval,
      match_resolution=True,
  )
  if predicted_plot.interval != plot_interval:
    raise ValueError(
        f"Aligned prediction slice {predicted_plot.interval} does not match "
        f"requested interval {plot_interval}"
    )
  correlations = _pearson_by_track(predicted_plot.values.T, measured_values)
  metadata = _with_correlation_labels(initial_metadata, correlations)

  return LocusTracks(
      model_interval=model_interval,
      plot_interval=plot_interval,
      predicted=track_data_from_array(
          selected_prediction,
          metadata=metadata,
          interval=model_interval,
          resolution=resolution,
      ),
      measured=track_data_from_array(
          measured_values,
          metadata=metadata,
          interval=plot_interval,
          resolution=resolution,
      ),
  )


def plot_variant(
    predictor: Any,
    genome: Any,
    variant: SNP | str,
    *,
    tf: str | Sequence[str],
    cell_type: str | Sequence[str] | None = None,
    targets: str | Path = TARGETS_PATH,
    plot_width: int = DEFAULT_PLOT_WIDTH,
    use_rc: bool = True,
    resolution: int = DEFAULT_RESOLUTION,
    title: str | None = None,
    fig_width: int = 20,
    max_num_tracks: int = 50,
):
  """Return a figure overlaying reference and alternate predictions."""
  tracks = predict_variant_tracks(
      predictor,
      genome,
      variant,
      tf=tf,
      cell_type=cell_type,
      targets=targets,
      plot_width=plot_width,
      use_rc=use_rc,
      resolution=resolution,
  )
  return plot_variant_tracks(
      tracks,
      title=title,
      fig_width=fig_width,
      max_num_tracks=max_num_tracks,
  )


def plot_variant_tracks(
    tracks: VariantTracks,
    *,
    title: str | None = None,
    fig_width: int = 20,
    max_num_tracks: int = 50,
):
  """Plot precomputed reference and alternate variant tracks."""
  variant_title = (
      f"{tracks.variant.chrom}:{tracks.variant.pos}:"
      f"{tracks.variant.ref_allele}>{tracks.variant.alt_allele}"
  )
  component = plot_components.OverlaidTracks(
      {"Reference": tracks.ref, "Alternate": tracks.alt},
      colors={"Reference": COLOR_REF, "Alternate": COLOR_ALT},
      max_num_tracks=max_num_tracks,
      ylabel_template="{name}",
      order_tdata_by_mean=False,
      legend_loc="upper right",
      linewidth=1.0,
  )
  return plot_components.plot(
      [component],
      interval=tracks.plot_interval,
      fig_width=fig_width,
      title=title,
      annotations=[
          variant_annotation(
              tracks.variant,
              colors=COLOR_ALT,
              alpha=0.45,
              use_default_labels=False,
              labels=[variant_title],
              label_angle=0,
              label_position="center",
          )
      ],
  )


def plot_locus_tracks(
    tracks: LocusTracks,
    *,
    title: str | None = None,
    fig_width: int = 20,
    max_num_tracks: int = 50,
    sharey: bool = False,
):
  """Plot precomputed predicted and measured ChIP signal tracks."""
  predicted = tracks.predicted.slice_by_interval(
      tracks.plot_interval,
      match_resolution=True,
  )
  ylabel_template = (
      "{name}"
      if tracks.predicted.metadata["cell_type"].nunique() > 1
      else "{TF}"
  )
  component = plot_components.OverlaidTracks(
      {"Predicted": predicted, "Observed": tracks.measured},
      colors={"Predicted": COLOR_PREDICTED, "Observed": COLOR_MEASURED},
      max_num_tracks=max_num_tracks,
      ylabel_template=ylabel_template,
      shared_y_scale=sharey,
      order_tdata_by_mean=False,
      legend_loc="upper right",
      linewidth=1.0,
  )
  locus_title = (
      f"{tracks.plot_interval.chromosome}:"
      f"{tracks.plot_interval.start}-{tracks.plot_interval.end} "
      f"({round(tracks.plot_interval.width / 1_000)} kb)"
  )
  figure = plot_components.plot(
      [component],
      interval=tracks.plot_interval,
      fig_width=fig_width,
      title=title or locus_title,
      xlabel="Chromosome position",
  )
  for axis in figure.axes[:-1]:
    axis.spines["bottom"].set_visible(False)
  figure.axes[-1].spines["bottom"].set_visible(True)
  for axis in figure.axes:
    legend = axis.get_legend()
    if legend is not None:
      legend.set_frame_on(False)
  return figure


def save_locus_tracks(tracks: LocusTracks, path: str | Path) -> Path:
  """Save sliced predicted and measured locus tracks to a compact NPZ file."""
  destination = Path(path)
  destination.parent.mkdir(parents=True, exist_ok=True)
  predicted = tracks.predicted.slice_by_interval(
      tracks.plot_interval,
      match_resolution=True,
  )
  # TrackData.values has shape [bins, tracks]; store as [tracks, bins].
  pred_values = np.asarray(predicted.values.T, dtype=np.float32)
  meas_values = np.asarray(tracks.measured.values.T, dtype=np.float32)
  meta_cols = [
      col for col in predicted.metadata.columns if col != "measured_path"
  ]
  meta_json = predicted.metadata[meta_cols].to_json(orient="records")
  np.savez_compressed(
      destination,
      predicted=pred_values,
      measured=meas_values,
      chrom=np.asarray(tracks.plot_interval.chromosome),
      start=np.asarray(tracks.plot_interval.start, dtype=np.int64),
      end=np.asarray(tracks.plot_interval.end, dtype=np.int64),
      resolution=np.asarray(predicted.resolution, dtype=np.int64),
      metadata_json=np.asarray(meta_json),
  )
  return destination


def load_locus_tracks(path: str | Path) -> LocusTracks:
  """Load saved predicted and measured locus tracks from a compact NPZ file."""
  with np.load(Path(path), allow_pickle=False) as data:
    chrom = str(data["chrom"].item())
    start = int(data["start"].item())
    end = int(data["end"].item())
    resolution = int(data["resolution"].item())
    metadata = pd.DataFrame(json.loads(str(data["metadata_json"].item())))
    predicted = np.asarray(data["predicted"], dtype=np.float32)
    measured = np.asarray(data["measured"], dtype=np.float32)
  interval = ag_genome.Interval(chrom, start, end)
  return LocusTracks(
      model_interval=interval,
      plot_interval=interval,
      predicted=track_data_from_array(
          predicted,
          metadata=metadata,
          interval=interval,
          resolution=resolution,
      ),
      measured=track_data_from_array(
          measured,
          metadata=metadata,
          interval=interval,
          resolution=resolution,
      ),
  )


def save_variant_tracks(tracks: VariantTracks, path: str | Path) -> Path:
  """Save sliced reference/alternate variant tracks to a compact NPZ file."""
  destination = Path(path)
  destination.parent.mkdir(parents=True, exist_ok=True)
  ref_sliced = tracks.ref.slice_by_interval(
      tracks.plot_interval,
      match_resolution=True,
  )
  alt_sliced = tracks.alt.slice_by_interval(
      tracks.plot_interval,
      match_resolution=True,
  )
  meta_cols = [
      col for col in ref_sliced.metadata.columns if col != "measured_path"
  ]
  meta_json = ref_sliced.metadata[meta_cols].to_json(orient="records")
  np.savez_compressed(
      destination,
      ref=np.asarray(ref_sliced.values.T, dtype=np.float32),
      alt=np.asarray(alt_sliced.values.T, dtype=np.float32),
      variant_chrom=np.asarray(tracks.variant.chrom),
      variant_pos=np.asarray(tracks.variant.pos, dtype=np.int64),
      variant_id=np.asarray(tracks.variant.snp_id),
      variant_ref=np.asarray(tracks.variant.ref_allele),
      variant_alt=np.asarray(tracks.variant.alt_allele),
      chrom=np.asarray(tracks.plot_interval.chromosome),
      start=np.asarray(tracks.plot_interval.start, dtype=np.int64),
      end=np.asarray(tracks.plot_interval.end, dtype=np.int64),
      resolution=np.asarray(ref_sliced.resolution, dtype=np.int64),
      metadata_json=np.asarray(meta_json),
  )
  return destination


def load_variant_tracks(path: str | Path) -> VariantTracks:
  """Load saved reference/alternate variant tracks from a compact NPZ file."""
  with np.load(Path(path), allow_pickle=False) as data:
    snp = SNP(
        chrom=str(data["variant_chrom"].item()),
        pos=int(data["variant_pos"].item()),
        snp_id=str(data["variant_id"].item()) if "variant_id" in data else ".",
        ref_allele=str(data["variant_ref"].item()),
        alt_allele=str(data["variant_alt"].item()),
    )
    chrom = str(data["chrom"].item())
    start = int(data["start"].item())
    end = int(data["end"].item())
    resolution = int(data["resolution"].item())
    metadata = pd.DataFrame(json.loads(str(data["metadata_json"].item())))
    ref_arr = np.asarray(data["ref"], dtype=np.float32)
    alt_arr = np.asarray(data["alt"], dtype=np.float32)
  interval = ag_genome.Interval(chrom, start, end)
  return VariantTracks(
      variant=snp,
      model_interval=interval,
      plot_interval=interval,
      ref=track_data_from_array(
          ref_arr,
          metadata=metadata,
          interval=interval,
          resolution=resolution,
      ),
      alt=track_data_from_array(
          alt_arr,
          metadata=metadata,
          interval=interval,
          resolution=resolution,
      ),
  )


def plot_prediction_vs_actual(
    predictor: Any,
    genome: Any,
    interval: ag_genome.Interval | str,
    *,
    tf: str | Sequence[str],
    cell_type: str | Sequence[str] | None = None,
    targets: str | Path = TARGETS_PATH,
    data_root: str | Path | None = DATA_PATH,
    use_rc: bool = True,
    resolution: int = DEFAULT_RESOLUTION,
    title: str | None = None,
    fig_width: int = 20,
    max_num_tracks: int = 50,
    sharey: bool = False,
):
  """Return a figure overlaying predicted and measured ChIP signal."""
  tracks = predict_locus_tracks(
      predictor,
      genome,
      interval,
      tf=tf,
      cell_type=cell_type,
      targets=targets,
      data_root=data_root,
      use_rc=use_rc,
      resolution=resolution,
  )
  return plot_locus_tracks(
      tracks,
      title=title,
      fig_width=fig_width,
      max_num_tracks=max_num_tracks,
      sharey=sharey,
  )


def _validate_prediction(
    prediction: np.ndarray, expected_tracks: int
) -> np.ndarray:
  values = np.asarray(prediction, dtype=np.float32)
  if values.ndim != 2:
    raise ValueError(
        f"Expected a 2D [tracks, bins] prediction, got {values.shape}"
    )
  if values.shape[0] != expected_tracks:
    raise ValueError(
        f"Prediction has {values.shape[0]} tracks, expected {expected_tracks}"
    )
  return values


def _pearson_by_track(
    predicted: np.ndarray, measured: np.ndarray
) -> np.ndarray:
  if predicted.shape != measured.shape:
    raise ValueError(
        f"Predicted shape {predicted.shape} does not match measured shape "
        f"{measured.shape}"
    )
  correlations = np.full(predicted.shape[0], np.nan, dtype=np.float64)
  for index, (predicted_track, measured_track) in enumerate(
      zip(predicted, measured, strict=True)
  ):
    predicted64 = predicted_track.astype(np.float64)
    measured64 = measured_track.astype(np.float64)
    if np.std(predicted64) < 1e-12 or np.std(measured64) < 1e-12:
      continue
    correlations[index] = np.corrcoef(predicted64, measured64)[0, 1]
  return correlations


def _with_correlation_labels(
    metadata: pd.DataFrame,
    correlations: np.ndarray,
) -> pd.DataFrame:
  enriched = metadata.copy().reset_index(drop=True)
  enriched["pearson_r"] = correlations
  enriched["label"] = [
      f"{name}  r={correlation:.2f}"
      if np.isfinite(correlation)
      else f"{name}  r=n/a"
      for name, correlation in zip(enriched["name"], correlations, strict=True)
  ]
  return enriched


__all__ = [
    "COLOR_ALT",
    "COLOR_MEASURED",
    "COLOR_PREDICTED",
    "COLOR_REF",
    "DEFAULT_PLOT_WIDTH",
    "LocusTracks",
    "VariantTracks",
    "load_locus_tracks",
    "load_variant_tracks",
    "plot_locus_tracks",
    "plot_prediction_vs_actual",
    "plot_variant",
    "plot_variant_tracks",
    "predict_locus_tracks",
    "predict_variant_tracks",
    "save_locus_tracks",
    "save_variant_tracks",
    "variant_tracks_from_predictions",
]
