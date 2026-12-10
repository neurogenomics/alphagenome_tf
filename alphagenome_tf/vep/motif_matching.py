"""Motif matching for paired reference and alternate ISM outputs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from alphagenome_tf.constants import DATA_PATH, RESULTS_PATH

DEFAULT_ISM_DIR = RESULTS_PATH / "ism"
DEFAULT_MOTIFS = (
    DATA_PATH
    / "jaspar"
    / "JASPAR2026_CORE_vertebrates_non-redundant_pfms_meme.txt"
)
_BASES = np.asarray(list("ACGT"))
_COMPLEMENT = str.maketrans("ACGT", "TGCA")


@dataclass(frozen=True)
class Variant:
  """One single-nucleotide variant in 1-based genomic coordinates."""

  chrom: str
  pos: int
  ref: str
  alt: str

  @property
  def stem(self) -> str:
    return f"{self.chrom}_{self.pos}_{self.ref}_{self.alt}"

  @property
  def label(self) -> str:
    return f"{self.chrom}:{self.pos}:{self.ref}:{self.alt}"


@dataclass(frozen=True)
class IsmArrays:
  """Validated arrays and metadata loaded from one ISM NPZ."""

  one_hot: np.ndarray
  contributions: np.ndarray
  track_idx: np.ndarray
  tf: np.ndarray
  cell_type: np.ndarray
  positions: np.ndarray
  allele: str


@dataclass(frozen=True)
class AttributionMotifMatch:
  """Strongest focal TF-MINDI motif match across both alleles."""

  motif: str
  allele: str
  similarity: float
  reverse_complement: bool


def parse_variant(spec: str) -> Variant:
  """Parse ``chrom:pos:ref:alt`` into a single-nucleotide variant."""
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
  ref, alt = ref.upper(), alt.upper()
  if not chrom or pos <= 0:
    raise argparse.ArgumentTypeError(
        "variant chromosome must be non-empty and position must be positive"
    )
  if ref not in "ACGT" or alt not in "ACGT" or len(ref) != 1 or len(alt) != 1:
    raise argparse.ArgumentTypeError(
        "variant REF and ALT must each be one of A/C/G/T"
    )
  if ref == alt:
    raise argparse.ArgumentTypeError("variant REF and ALT must differ")
  return Variant(chrom, pos, ref, alt)


def load_ism(path: Path, expected_allele: str) -> IsmArrays:
  """Load and validate one first-order ISM archive."""
  if not path.is_file():
    raise FileNotFoundError(f"ISM result does not exist: {path}")
  required = {
      "one_hot",
      "contributions",
      "track_idx",
      "tf",
      "cell_type",
      "sequence_allele",
      "positions",
  }
  with np.load(path, allow_pickle=False) as data:
    missing = required.difference(data.files)
    if missing:
      raise ValueError(f"{path} is missing arrays: {sorted(missing)}")
    alleles = np.unique(data["sequence_allele"].astype(str))
    if alleles.tolist() != [expected_allele]:
      raise ValueError(
          f"{path} has sequence_allele={alleles.tolist()}, expected "
          f"{expected_allele!r}"
      )
    result = IsmArrays(
        one_hot=np.asarray(data["one_hot"], dtype=np.float32),
        contributions=np.asarray(data["contributions"], dtype=np.float32),
        track_idx=np.asarray(data["track_idx"], dtype=np.int64),
        tf=data["tf"].astype(str),
        cell_type=data["cell_type"].astype(str),
        positions=np.asarray(data["positions"], dtype=np.int64),
        allele=expected_allele,
    )
  if result.one_hot.shape != result.contributions.shape:
    raise ValueError(
        f"one_hot and contributions have different shapes in {path}"
    )
  if result.one_hot.ndim != 3 or result.one_hot.shape[1] != 4:
    raise ValueError(f"{path} arrays must have shape (tracks, 4, positions)")
  n_tracks = result.one_hot.shape[0]
  if any(
      len(values) != n_tracks
      for values in (result.track_idx, result.tf, result.cell_type)
  ):
    raise ValueError(f"Track metadata length does not match arrays in {path}")
  if len(result.positions) != result.one_hot.shape[2]:
    raise ValueError(f"Position count does not match array width in {path}")
  if not np.allclose(result.one_hot.sum(axis=1), 1.0):
    raise ValueError(f"{path} contains invalid or ambiguous one-hot sequence")
  if not np.all(result.one_hot == result.one_hot[0:1]):
    raise ValueError(f"Tracks in {path} do not contain the same sequence")
  return result


def validate_pair(ref: IsmArrays, alt: IsmArrays, variant: Variant) -> int:
  """Validate paired ISM arrays and return their focal sequence index."""
  if ref.one_hot.shape != alt.one_hot.shape:
    raise ValueError("Reference and alternate ISM arrays have different shapes")
  for name in ("track_idx", "tf", "cell_type", "positions"):
    if not np.array_equal(getattr(ref, name), getattr(alt, name)):
      raise ValueError(f"Reference and alternate {name} values do not match")
  focal = np.flatnonzero(ref.positions == variant.pos)
  if len(focal) != 1:
    raise ValueError(
        f"Variant position {variant.pos} occurs {len(focal)} times in positions"
    )
  focal_idx = int(focal[0])
  ref_base = _BASES[int(np.argmax(ref.one_hot[0, :, focal_idx]))]
  alt_base = _BASES[int(np.argmax(alt.one_hot[0, :, focal_idx]))]
  if ref_base != variant.ref or alt_base != variant.alt:
    raise ValueError(
        "NPZ focal alleles do not match variant: "
        f"found {ref_base}>{alt_base}, expected {variant.ref}>{variant.alt}"
    )
  differing = np.any(ref.one_hot != alt.one_hot, axis=(0, 1))
  if np.flatnonzero(differing).tolist() != [focal_idx]:
    raise ValueError(
        "Reference and alternate sequences must differ only at variant"
    )
  return focal_idx


def motif_parts(name: str) -> tuple[str, str]:
  """Split a MEME motif key into ID and display name."""
  parts = name.split(maxsplit=1)
  return parts[0], parts[1] if len(parts) == 2 else parts[0]


def motifs_for_tf(
    motifs: dict[str, np.ndarray], tf: str
) -> dict[str, np.ndarray]:
  """Select exact, case-insensitive motif-name matches for one TF."""
  tf_upper = tf.upper()
  selected = {
      name: matrix
      for name, matrix in motifs.items()
      if motif_parts(name)[1].upper() == tf_upper
  }
  if not selected:
    raise ValueError(f"No motif named {tf!r} was found in the motif collection")
  return selected


def _decode(one_hot: np.ndarray, start: int, end: int, strand: str) -> str:
  word = "".join(_BASES[np.argmax(one_hot[:, start:end], axis=0)])
  return word if strand == "+" else word.translate(_COMPLEMENT)[::-1]


def best_paired_hit(
    hits: pd.DataFrame, focal_idx: int
) -> tuple[pd.Series, pd.Series]:
  """Choose the strongest shared REF/ALT placement overlapping the variant."""
  hits = hits[(hits["start"] <= focal_idx) & (hits["end"] > focal_idx)]
  if hits.empty:
    raise ValueError("FIMO found no variant-overlapping placement")
  keys = ["start", "end", "strand"]
  ref = hits[hits["sequence_name"] == 0].set_index(keys)
  alt = hits[hits["sequence_name"] == 1].set_index(keys)
  paired = ref[["score", "p-value"]].join(
      alt[["score", "p-value"]],
      how="inner",
      lsuffix="_ref",
      rsuffix="_alt",
  )
  if paired.empty:
    raise ValueError("FIMO returned no placement shared by both alleles")
  paired["best_p"] = paired[["p-value_ref", "p-value_alt"]].min(axis=1)
  best_key = paired.sort_values(
      ["best_p", "score_ref", "score_alt"],
      ascending=[True, False, False],
  ).index[0]
  return ref.loc[best_key], alt.loc[best_key]


def _load_tools() -> (
    tuple[Any, Callable[..., Any], Callable[..., Any], Callable[..., Any]]
):
  try:
    import tfmindi as tm
    from memelite import fimo, tomtom
    from memelite.io import read_meme
  except ImportError as error:
    raise RuntimeError(
        "Motif analysis dependencies are not installed. Run "
        "`pip install -e '.[motif]'`."
    ) from error
  return tm, fimo, tomtom, read_meme


def select_focal_seqlets(
    seqlets: pd.DataFrame, focal_idx: int, n_examples: int
) -> dict[int, int]:
  """Select one highest-confidence focal seqlet per example."""
  selected: dict[int, int] = {}
  overlapping = seqlets[
      (seqlets["start"] <= focal_idx) & (seqlets["end"] > focal_idx)
  ]
  for example_idx in range(n_examples):
    candidates = overlapping[overlapping["example_idx"] == example_idx]
    if candidates.empty:
      continue
    if "score" in candidates:
      selected[example_idx] = int(candidates["score"].idxmax())
    elif "p-value" in candidates:
      selected[example_idx] = int(candidates["p-value"].idxmin())
    else:
      raise ValueError("TF-MINDI seqlets contain neither score nor p-value")
  return selected


def _failure_row(
    variant: Variant,
    ref: IsmArrays,
    track: int,
    error: Exception,
) -> dict[str, Any]:
  return {
      "variant": variant.label,
      "TF": str(ref.tf[track]),
      "cell_type": str(ref.cell_type[track]),
      "track_idx": int(ref.track_idx[track]),
      "status": "no_match",
      "error": str(error),
  }


def scan_variant(
    variant: Variant,
    *,
    ism_dir: Path = DEFAULT_ISM_DIR,
    motifs_path: Path = DEFAULT_MOTIFS,
    seqlet_threshold: float = 0.05,
    n_jobs: int = 1,
    continue_on_error: bool = False,
) -> pd.DataFrame:
  """Scan paired ISM files for sequence and attribution motif matches."""
  ref = load_ism(ism_dir / f"{variant.stem}.npz", "ref")
  alt = load_ism(ism_dir / f"{variant.stem}_alt.npz", "alt")
  focal_idx = validate_pair(ref, alt, variant)
  if not motifs_path.is_file():
    raise FileNotFoundError(f"Motif collection does not exist: {motifs_path}")

  tm, fimo, tomtom, read_meme = _load_tools()
  motifs = read_meme(str(motifs_path))
  motif_names = list(motifs)
  motif_indices = {name: index for index, name in enumerate(motif_names)}
  one_hot = np.concatenate([ref.one_hot, alt.one_hot], axis=0)
  contributions = np.concatenate([ref.contributions, alt.contributions], axis=0)
  seqlets, seqlet_matrices = tm.pp.extract_seqlets(
      contrib=contributions,
      oh=one_hot,
      threshold=seqlet_threshold,
  )
  focal_seqlets = select_focal_seqlets(seqlets, focal_idx, len(one_hot))
  similarities = None
  strands = None
  if seqlet_matrices:
    p_values, _, _, _, strands = tomtom(
        Qs=seqlet_matrices,
        Ts=list(motifs.values()),
        n_jobs=n_jobs,
    )
    similarities = np.nan_to_num(-np.log10(p_values + 1e-10)).astype(np.float32)

  sequence_pair = np.concatenate([ref.one_hot[0:1], alt.one_hot[0:1]], axis=0)
  rows: list[dict[str, Any]] = []
  n_tracks = ref.one_hot.shape[0]
  for track in range(n_tracks):
    tf = str(ref.tf[track])
    try:
      target_motifs = motifs_for_tf(motifs, tf)
    except ValueError as error:
      if not continue_on_error:
        raise
      rows.append(_failure_row(variant, ref, track, error))
      continue
    sequence_hits = fimo(
        target_motifs,
        sequence_pair,
        threshold=1.0,
        reverse_complement=True,
        dim=0,
    )
    matched = False
    errors = []
    for motif_name, motif_hits in zip(
        target_motifs, sequence_hits, strict=True
    ):
      try:
        ref_hit, alt_hit = best_paired_hit(motif_hits, focal_idx)
      except ValueError as error:
        if not continue_on_error:
          raise
        errors.append(str(error))
        continue
      matched = True
      start, end, strand = ref_hit.name
      row: dict[str, Any] = {
          "variant": variant.label,
          "TF": tf,
          "cell_type": str(ref.cell_type[track]),
          "track_idx": int(ref.track_idx[track]),
          "status": "matched",
          "error": pd.NA,
          "motif_id": motif_parts(motif_name)[0],
          "motif_name": motif_parts(motif_name)[1],
          "motif_start": int(ref.positions[int(start)]),
          "motif_end": int(ref.positions[int(end) - 1]),
          "strand": strand,
          "ref_word": _decode(ref.one_hot[track], int(start), int(end), strand),
          "alt_word": _decode(alt.one_hot[track], int(start), int(end), strand),
          "ref_fimo_score": float(ref_hit["score"]),
          "alt_fimo_score": float(alt_hit["score"]),
          "fimo_score_change": float(alt_hit["score"] - ref_hit["score"]),
          "ref_fimo_pvalue": float(ref_hit["p-value"]),
          "alt_fimo_pvalue": float(alt_hit["p-value"]),
      }
      target_index = motif_indices[motif_name]
      for allele, example_idx in (("ref", track), ("alt", track + n_tracks)):
        seqlet_idx = focal_seqlets.get(example_idx)
        if seqlet_idx is None or similarities is None:
          row.update({
              f"{allele}_seqlet_start": pd.NA,
              f"{allele}_seqlet_end": pd.NA,
              f"{allele}_seqlet_attribution": np.nan,
              f"{allele}_tfmindi_top_motif": pd.NA,
              f"{allele}_tfmindi_top_similarity": np.nan,
              f"{allele}_tfmindi_target_similarity": np.nan,
              f"{allele}_tfmindi_target_rank": pd.NA,
          })
          continue
        seqlet = seqlets.loc[seqlet_idx]
        scores = similarities[seqlet_idx]
        order = np.argsort(-scores, kind="stable")
        rank = int(np.flatnonzero(order == target_index)[0]) + 1
        top_index = int(order[0])
        row.update({
            f"{allele}_seqlet_start": int(ref.positions[int(seqlet["start"])]),
            f"{allele}_seqlet_end": int(ref.positions[int(seqlet["end"]) - 1]),
            f"{allele}_seqlet_attribution": float(seqlet["attribution"]),
            f"{allele}_tfmindi_top_motif": motif_names[top_index],
            f"{allele}_tfmindi_top_similarity": float(scores[top_index]),
            f"{allele}_tfmindi_top_strand": (
                "-" if int(strands[seqlet_idx, top_index]) else "+"
            ),
            f"{allele}_tfmindi_target_similarity": float(scores[target_index]),
            f"{allele}_tfmindi_target_strand": (
                "-" if int(strands[seqlet_idx, target_index]) else "+"
            ),
            f"{allele}_tfmindi_target_rank": rank,
        })
      rows.append(row)
    if not matched and continue_on_error:
      rows.append(
          _failure_row(
              variant,
              ref,
              track,
              ValueError("; ".join(dict.fromkeys(errors))),
          )
      )
  return pd.DataFrame(rows)


def strongest_attribution_match(
    matches: pd.DataFrame, track_idx: int
) -> AttributionMotifMatch | None:
  """Return the strongest focal TF-MINDI hit for one model track."""
  selected = matches[matches["track_idx"] == track_idx]
  candidates: list[AttributionMotifMatch] = []
  for row in selected.itertuples(index=False):
    for allele in ("ref", "alt"):
      motif = getattr(row, f"{allele}_tfmindi_top_motif", pd.NA)
      similarity = getattr(row, f"{allele}_tfmindi_top_similarity", np.nan)
      strand = getattr(row, f"{allele}_tfmindi_top_strand", "+")
      if pd.notna(motif) and np.isfinite(float(similarity)):
        candidates.append(
            AttributionMotifMatch(
                str(motif), allele, float(similarity), strand == "-"
            )
        )
  if not candidates:
    return None
  return max(candidates, key=lambda item: item.similarity)


__all__ = [
    "AttributionMotifMatch",
    "DEFAULT_ISM_DIR",
    "DEFAULT_MOTIFS",
    "IsmArrays",
    "Variant",
    "best_paired_hit",
    "load_ism",
    "motif_parts",
    "motifs_for_tf",
    "parse_variant",
    "scan_variant",
    "select_focal_seqlets",
    "strongest_attribution_match",
    "validate_pair",
]
