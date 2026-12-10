"""Adapters between genomic inputs, arrays, and AlphaGenome plotting data."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from alphagenome.data import genome as ag_genome
from alphagenome.data import track_data
from alphagenome.visualization import plot_components

from alphagenome_tf.vep.variants import SNP


def parse_variant(spec: SNP | str) -> SNP:
  """Parse a 1-based ``chrom:pos:ref:alt`` variant specification."""
  if isinstance(spec, SNP):
    return spec
  parts = str(spec).split(":")
  if len(parts) != 4:
    raise ValueError("Variant must be formatted as chrom:pos:ref:alt")
  chrom, position, ref, alt = parts
  try:
    pos = int(position.replace(",", ""))
  except ValueError as error:
    raise ValueError("Variant position must be an integer") from error
  if not chrom or pos <= 0 or not ref or not alt:
    raise ValueError("Variant must be formatted as chrom:pos:ref:alt")
  return SNP(chrom, pos, f"{chrom}_{pos}_{ref}_{alt}", ref, alt)


def parse_interval(spec: ag_genome.Interval | str) -> ag_genome.Interval:
  """Parse a zero-based, half-open ``chrom:start-end`` interval."""
  if isinstance(spec, ag_genome.Interval):
    return spec
  try:
    chrom, span = str(spec).split(":", 1)
    start_text, end_text = span.split("-", 1)
    start = int(start_text.replace(",", ""))
    end = int(end_text.replace(",", ""))
  except ValueError as error:
    raise ValueError("Interval must be formatted as chrom:start-end") from error
  if not chrom or start < 0 or end <= start:
    raise ValueError("Interval must have 0 <= start < end")
  return ag_genome.Interval(chrom, start, end)


def centred_interval(chrom: str, centre: int, width: int) -> ag_genome.Interval:
  """Return a fixed-width, zero-based interval centred on a coordinate."""
  if width <= 0:
    raise ValueError("width must be positive")
  start = int(centre) - width // 2
  return ag_genome.Interval(chrom, start, start + width)


def model_interval_for(
    plot_interval: ag_genome.Interval,
    seq_length: int,
    resolution: int,
) -> ag_genome.Interval:
  """Return a centred model window aligned to the plot interval's bin edges."""
  if seq_length <= 0 or resolution <= 0:
    raise ValueError("seq_length and resolution must be positive")
  if seq_length % resolution:
    raise ValueError("seq_length must be divisible by resolution")
  if plot_interval.width > seq_length:
    raise ValueError(
        f"Plot interval width {plot_interval.width} exceeds model input "
        f"length {seq_length}"
    )
  centre = (plot_interval.start + plot_interval.end) // 2
  start = centre - seq_length // 2
  shift = (plot_interval.start - start) % resolution
  start -= shift
  interval = ag_genome.Interval(
      plot_interval.chromosome,
      start,
      start + seq_length,
  )
  if not interval.contains(plot_interval):
    raise ValueError(f"Plot interval {plot_interval} does not fit in {interval}")
  return interval


def snapped_width(width: int, resolution: int) -> int:
  """Round a positive width up to a whole number of bins."""
  if width <= 0 or resolution <= 0:
    raise ValueError("width and resolution must be positive")
  return int(math.ceil(width / resolution) * resolution)


def track_data_from_array(
    array: np.ndarray,
    *,
    metadata: pd.DataFrame,
    interval: ag_genome.Interval,
    resolution: int,
) -> track_data.TrackData:
  """Convert ``[tracks, bins]`` values into AlphaGenome ``TrackData``."""
  values = np.asarray(array, dtype=np.float32)
  if values.ndim != 2:
    raise ValueError(f"Expected a 2D [tracks, bins] array, got {values.shape}")
  if values.shape[0] != len(metadata):
    raise ValueError(
        f"Array has {values.shape[0]} tracks, metadata has {len(metadata)} rows"
    )
  if resolution <= 0:
    raise ValueError("resolution must be positive")
  expected_width = values.shape[1] * resolution
  if interval.width != expected_width:
    raise ValueError(
        f"Interval width {interval.width} does not match array width "
        f"{expected_width}"
    )
  return track_data.TrackData(
      values=values.T,
      metadata=metadata.reset_index(drop=True),
      resolution=resolution,
      interval=interval,
  )


def variant_annotation(
    snp: SNP,
    **kwargs: Any,
) -> plot_components.VariantAnnotation:
  """Create an AlphaGenome annotation for a project SNP."""
  variant = ag_genome.Variant(
      snp.chrom,
      snp.pos,
      snp.ref_allele,
      snp.alt_allele,
      name=snp.snp_id,
  )
  return plot_components.VariantAnnotation([variant], **kwargs)


__all__ = [
    "centred_interval",
    "model_interval_for",
    "parse_interval",
    "parse_variant",
    "snapped_width",
    "track_data_from_array",
    "variant_annotation",
]
