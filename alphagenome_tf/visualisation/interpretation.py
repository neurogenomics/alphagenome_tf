"""Figure helpers shared by variant interpretation and paper Figure 2."""

from __future__ import annotations

from pathlib import Path
import re

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from alphagenome.visualization import plot

from alphagenome_tf.visualisation.plotting import COLOR_ALT, COLOR_REF


def apply_figure2_style() -> None:
  """Apply the compact typography used by paper Figure 2."""
  plt.rcParams.update({
      "font.family": "sans-serif",
      "font.size": 9,
      "axes.titlesize": 10,
      "axes.labelsize": 9,
      "xtick.labelsize": 8,
      "ytick.labelsize": 8,
      "axes.linewidth": 0.7,
  })


def format_variant_locus_figure(
    figure: plt.Figure, interval_label: str
) -> None:
  """Apply REF/ALT locus presentation"""
  for ax in figure.axes:
    legend = ax.get_legend()
    if legend is not None:
      legend.remove()
  signal_ax = figure.axes[-1]
  signal_ax.set_xticks([])
  signal_ax.tick_params(axis="x", which="both", bottom=False)
  signal_ax.set_xlabel(interval_label)
  signal_ax.set_ylabel("")
  signal_ax.legend(
      handles=[
          Line2D([], [], color=COLOR_REF, linewidth=2, label="REF"),
          Line2D([], [], color=COLOR_ALT, linewidth=2, label="ALT"),
      ],
      loc="upper right",
      frameon=False,
      borderaxespad=0.5,
  )


def observed_ism_scores(
    one_hot: np.ndarray, contributions: np.ndarray
) -> np.ndarray:
  """Return position-major observed-base attribution scores."""
  one_hot = np.asarray(one_hot, dtype=np.float32)
  contributions = np.asarray(contributions, dtype=np.float32)
  if one_hot.shape != contributions.shape or one_hot.ndim != 2:
    raise ValueError("ISM arrays must have matching [4, positions] shapes")
  return (one_hot * contributions).T


def plot_ism_logo(
    ax: plt.Axes,
    scores: np.ndarray,
    *,
    allele: str,
    limit: float,
    focal_index: int,
) -> None:
  """Draw a signed ISM logo"""
  first_position = -int(focal_index)
  plot.seqlogo(
      scores,
      ax=ax,
      start=first_position - 1,
      one_based=True,
      letter_colors="factorbook",
  )
  ax.set_ylim(-limit, limit)
  ax.set_xlim(first_position - 0.75, first_position + len(scores) - 0.25)
  ax.axhline(0, color="black", linewidth=0.6)
  ax.set_ylabel(allele, fontweight="bold")
  ax.tick_params(axis="x", bottom=False, labelbottom=False)
  ax.spines["top"].set_visible(False)
  ax.spines["right"].set_visible(False)
  ax.spines["bottom"].set_visible(False)


def read_meme_matrix(filename: Path, query: str) -> np.ndarray:
  """Read one probability matrix from a MEME motif collection."""
  lines = filename.read_text(encoding="utf-8").splitlines()
  for index, line in enumerate(lines):
    if not line.startswith("MOTIF "):
      continue
    parts = line.split()
    motif_id = parts[1]
    motif_name = parts[2] if len(parts) > 2 else ""
    if query.lower() not in {motif_id.lower(), motif_name.lower()}:
      continue
    matrix_index = index + 1
    while (
        matrix_index < len(lines)
        and "letter-probability matrix" not in lines[matrix_index]
    ):
      matrix_index += 1
    if matrix_index == len(lines):
      raise ValueError(f"No matrix found for {query}")
    match = re.search(r"w=\s*(\d+)", lines[matrix_index])
    if match is None:
      raise ValueError(f"Could not determine motif width for {query}")
    width = int(match.group(1))
    rows = lines[matrix_index + 1 : matrix_index + 1 + width]
    if len(rows) != width:
      raise ValueError(f"Incomplete matrix for {query}")
    return np.asarray([[float(value) for value in row.split()] for row in rows])
  raise ValueError(f"Motif {query} not found in {filename}")


def plot_motif_logo(
    ax: plt.Axes,
    pfm: np.ndarray,
    *,
    motif_name: str,
    reverse_complement: bool = False,
) -> None:
  """Draw a JASPAR information-content logo"""
  if reverse_complement:
    pfm = pfm[::-1, ::-1]
  entropy_terms = np.zeros_like(pfm)
  positive = pfm > 0
  entropy_terms[positive] = pfm[positive] * np.log2(pfm[positive])
  information = 2 + np.sum(entropy_terms, axis=1)
  scores = pfm * information[:, None]
  plot.seqlogo(
      scores,
      ax=ax,
      alphabet="ACGT",
      letter_colors="factorbook",
  )
  ax.set_xlim(0.25, len(pfm) + 0.75)
  ax.set_ylim(0, 2)
  ax.tick_params(
      axis="both",
      bottom=False,
      left=False,
      labelbottom=False,
      labelleft=False,
  )
  title = f"{motif_name} (RC)" if reverse_complement else motif_name
  ax.set_title(title, pad=2, fontweight="bold")
  for spine in ax.spines.values():
    spine.set_visible(False)


def comparative_ism_figure(
    ref_scores: np.ndarray,
    alt_scores: np.ndarray,
    *,
    focal_index: int,
    motif_matrix: np.ndarray | None = None,
    motif_name: str | None = None,
    motif_reverse_complement: bool = False,
    motif_note: str | None = None,
) -> plt.Figure:
  """Create paired REF/ALT ISM logos and an optional matched motif."""
  if ref_scores.shape != alt_scores.shape:
    raise ValueError("REF and ALT ISM scores must have matching shapes")
  limit = max(
      float(np.max(np.abs(ref_scores))),
      float(np.max(np.abs(alt_scores))),
  )
  limit = max(limit * 1.1, 1e-6)
  figure = plt.figure(figsize=(7.0, 2.6))
  grid = figure.add_gridspec(1, 2, width_ratios=(4.5, 2.0), wspace=0.18)
  ism_grid = grid[0, 0].subgridspec(2, 1, hspace=0.12)
  motif_grid = grid[0, 1].subgridspec(4, 1)
  ref_ax = figure.add_subplot(ism_grid[0])
  alt_ax = figure.add_subplot(ism_grid[1], sharex=ref_ax, sharey=ref_ax)
  motif_ax = figure.add_subplot(motif_grid[1:3])
  plot_ism_logo(
      ref_ax, ref_scores, allele="REF", limit=limit, focal_index=focal_index
  )
  plot_ism_logo(
      alt_ax, alt_scores, allele="ALT", limit=limit, focal_index=focal_index
  )
  if motif_matrix is not None and motif_name is not None:
    plot_motif_logo(
        motif_ax,
        motif_matrix,
        motif_name=motif_name,
        reverse_complement=motif_reverse_complement,
    )
  else:
    motif_ax.axis("off")
    motif_ax.text(
        0.5,
        0.5,
        motif_note or "No focal motif match",
        ha="center",
        va="center",
        wrap=True,
        transform=motif_ax.transAxes,
    )
  return figure


__all__ = [
    "apply_figure2_style",
    "comparative_ism_figure",
    "format_variant_locus_figure",
    "observed_ism_scores",
    "plot_ism_logo",
    "plot_motif_logo",
    "read_meme_matrix",
]
