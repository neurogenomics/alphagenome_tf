"""Compare matched and mismatched cell-line scores for ADASTRA CLTF."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pysam
from scipy import stats
from tqdm import tqdm

from alphagenome_tf.constants import HG38_PATH, RESULTS_PATH, TARGETS_PATH
from alphagenome_tf.vep import (
    CENTRE_MASK_BINS,
    DEFAULT_MODEL_CROP,
    DEFAULT_RESOLUTION,
    DEFAULT_SEQ_LENGTH,
    SNP,
    load_predictor_from_checkpoint,
    predict_centre_lfc_batch,
    prepare_sequences,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLTF_DIR = ROOT / "data" / "benchmarking" / "ADASTRA" / "CLTF_updated"
DEFAULT_OUTPUT_PREFIX = RESULTS_PATH / "benchmarks" / "cross_cell_line_adastra"
KEY_COLUMNS = ["chrom", "pos", "ref", "alt"]
CELLS = ("HepG2", "K562")
MIN_VARIANTS = 20
DEFAULT_BLOCK_SIZE_BP = 5_000_000
DEFAULT_N_BOOT = 2_000


def load_target_lookup(targets_path: Path) -> dict[tuple[str, str], int]:
  """Return unique model indices keyed by uppercase TF and display cell name."""
  targets = pd.read_csv(targets_path)
  required = {"index", "cell_type", "TF"}
  missing = required - set(targets)
  if missing:
    raise ValueError(f"{targets_path} missing columns: {sorted(missing)}")
  target_indices = pd.to_numeric(targets["index"], errors="raise").to_numpy()
  if not np.array_equal(target_indices, np.arange(len(targets))):
    raise ValueError(
        f"{targets_path} index column must equal its prediction-vector order"
    )

  lookup = {}
  cell_names = {cell.lower(): cell for cell in CELLS}
  for row in targets.itertuples(index=False):
    cell = cell_names.get(str(row.cell_type).lower())
    if cell is None:
      continue
    key = (str(row.TF).upper(), cell)
    if key in lookup:
      raise ValueError(f"Duplicate target in {targets_path}: {key}")
    lookup[key] = int(row.index)
  return lookup


def load_cohort(
    cltf_dir: Path,
    targets_path: Path,
    *,
    min_variants: int = MIN_VARIANTS,
) -> pd.DataFrame:
  """Load qualifying CLTF strata with model tracks in both cell lines."""
  lookup = load_target_lookup(targets_path)
  dual_cell_tfs = {
      tf
      for tf, _ in lookup
      if (tf, "HepG2") in lookup and (tf, "K562") in lookup
  }
  frames = []
  for path in sorted(cltf_dir.glob("*.tsv")):
    target_tf, cell_line = path.stem.rsplit("_", maxsplit=1)
    target_tf = target_tf.upper()
    if cell_line not in CELLS or target_tf not in dual_cell_tfs:
      continue
    frame = pd.read_csv(path, sep="\t").rename(columns={"#chr": "chrom"})
    if len(frame) < min_variants:
      continue
    frame["target_tf"] = target_tf
    frame["cell_line"] = cell_line
    frame["source_file"] = path.name
    frames.append(frame)

  if not frames:
    raise ValueError(f"No qualifying CLTF files found in {cltf_dir}")
  cohort = pd.concat(frames, ignore_index=True)
  required = {*KEY_COLUMNS, "delta_es", "target_tf", "cell_line"}
  missing = required - set(cohort)
  if missing:
    raise ValueError(f"CLTF input missing columns: {sorted(missing)}")

  cohort["chrom"] = cohort["chrom"].astype(str)
  cohort["pos"] = pd.to_numeric(cohort["pos"], errors="raise").astype("int64")
  cohort["ref"] = cohort["ref"].astype(str).str.upper()
  cohort["alt"] = cohort["alt"].astype(str).str.upper()
  cohort["delta_es"] = pd.to_numeric(cohort["delta_es"], errors="coerce")
  cohort["target_index_HepG2"] = cohort["target_tf"].map(
      lambda tf: lookup[(tf, "HepG2")]
  )
  cohort["target_index_K562"] = cohort["target_tf"].map(
      lambda tf: lookup[(tf, "K562")]
  )
  cohort["effect_preferred_allele"] = np.where(
      cohort["delta_es"] > 0,
      cohort["alt"],
      np.where(cohort["delta_es"] < 0, cohort["ref"], ""),
  )
  cohort["observation_id"] = np.arange(len(cohort), dtype=np.int64)
  duplicate = cohort.duplicated(["target_tf", "cell_line", *KEY_COLUMNS])
  if duplicate.any():
    raise ValueError("CLTF input has duplicate variants within a TF-cell stratum")
  return cohort


def extract_observation_scores(
    selected_lfcs: np.ndarray,
    observations: pd.DataFrame,
    track_indices: np.ndarray,
) -> pd.DataFrame:
  """Extract each observation's same-TF HepG2 and K562 scores."""
  if selected_lfcs.ndim != 2 or selected_lfcs.shape[1] != len(track_indices):
    raise ValueError("Selected predictions do not align with track indices")
  index_map = {int(track): index for index, track in enumerate(track_indices)}
  variant_indices = observations["variant_index"].to_numpy(dtype=np.int64)
  result = observations.copy()
  for cell in CELLS:
    model_indices = observations[f"target_index_{cell}"].to_numpy(dtype=np.int64)
    try:
      columns = np.asarray([index_map[index] for index in model_indices])
    except KeyError as error:
      raise ValueError(f"Missing selected target index: {error.args[0]}") from error
    result[f"score_{cell}"] = selected_lfcs[variant_indices, columns]
  return result


def score_cohort(
    predictor,
    genome: pysam.FastaFile,
    cohort: pd.DataFrame,
    *,
    batch_size: int,
    seq_length: int,
    centre_mask_bins: int,
) -> pd.DataFrame:
  """Score unique variants once and expand dual-cell scores to observations."""
  variants = cohort.drop_duplicates(KEY_COLUMNS, keep="first").reset_index(drop=True)
  variant_lookup = pd.Series(variants.index, index=pd.MultiIndex.from_frame(variants[KEY_COLUMNS]))
  observation_keys = pd.MultiIndex.from_frame(cohort[KEY_COLUMNS])
  observations = cohort.copy()
  observations["variant_index"] = variant_lookup.loc[observation_keys].to_numpy()

  track_indices = np.unique(
      observations[["target_index_HepG2", "target_index_K562"]].to_numpy()
  ).astype(np.int64)
  batches = []
  for start in tqdm(range(0, len(variants), batch_size), desc="Scoring variants"):
    batch = variants.iloc[start : start + batch_size]
    snps = [
        SNP(
            row.chrom,
            int(row.pos),
            str(getattr(row, "ID", "")),
            row.ref,
            row.alt,
        )
        for row in batch.itertuples(index=False)
    ]
    prepared = [
        prepare_sequences(snp, genome, seq_length=seq_length) for snp in snps
    ]
    lfcs = predict_centre_lfc_batch(
        predictor,
        np.stack([item[0] for item in prepared]),
        np.stack([item[1] for item in prepared]),
        np.asarray([item[2] for item in prepared], dtype=np.int64),
        np.asarray([snp.pos for snp in snps], dtype=np.int64),
        model_crop=DEFAULT_MODEL_CROP,
        model_resolution=DEFAULT_RESOLUTION,
        window_bins=centre_mask_bins,
    )[-1]
    if track_indices[-1] >= lfcs.shape[1]:
      raise ValueError(
          f"Target index {track_indices[-1]} exceeds model output width {lfcs.shape[1]}"
      )
    batches.append(lfcs[:, track_indices])
  return extract_observation_scores(
      np.concatenate(batches, axis=0), observations, track_indices
  )


def assign_genomic_blocks(frame: pd.DataFrame, block_size_bp: int) -> pd.Series:
  """Assign chromosome-specific fixed-width block labels."""
  if block_size_bp <= 0:
    raise ValueError("block_size_bp must be positive")
  block = (frame["pos"].to_numpy(dtype=np.int64) - 1) // block_size_bp
  return frame["chrom"].astype(str) + ":" + pd.Series(block, index=frame.index).astype(str)


def _correlation(x: np.ndarray, y: np.ndarray, method: str) -> float:
  if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
    return float("nan")
  if method == "spearman":
    return float(stats.spearmanr(x, y).statistic)
  if method == "pearson":
    return float(stats.pearsonr(x, y).statistic)
  raise ValueError(f"Unknown correlation method: {method}")


def calculate_stratum_metrics(frame: pd.DataFrame) -> pd.DataFrame:
  """Calculate matched and mismatched metrics for each TF-cell stratum."""
  rows = []
  for (target_tf, cell_line), group in frame.groupby(
      ["target_tf", "cell_line"], sort=True
  ):
    matched_cell = cell_line
    mismatched_cell = "K562" if cell_line == "HepG2" else "HepG2"
    effect = group["delta_es"].to_numpy(dtype=np.float64)
    matched = group[f"score_{matched_cell}"].to_numpy(dtype=np.float64)
    mismatched = group[f"score_{mismatched_cell}"].to_numpy(dtype=np.float64)
    row = {
        "target_tf": target_tf,
        "cell_line": cell_line,
        "n_variants": len(group),
    }
    for metric in ("spearman", "pearson"):
      matched_value = _correlation(matched, effect, metric)
      mismatched_value = _correlation(mismatched, effect, metric)
      suffix = "rho" if metric == "spearman" else "r"
      row[f"{suffix}_matched"] = matched_value
      row[f"{suffix}_mismatched"] = mismatched_value
      row[f"delta_{suffix}"] = matched_value - mismatched_value

    direction_mask = (
        (effect != 0) & (matched != 0) & (mismatched != 0)
    )
    row["n_direction"] = int(direction_mask.sum())
    if direction_mask.any():
      matched_direction = float(
          np.mean(
              np.sign(matched[direction_mask])
              == np.sign(effect[direction_mask])
          )
      )
      mismatched_direction = float(
          np.mean(
              np.sign(mismatched[direction_mask])
              == np.sign(effect[direction_mask])
          )
      )
    else:
      matched_direction = mismatched_direction = float("nan")
    row["direction_matched"] = matched_direction
    row["direction_mismatched"] = mismatched_direction
    row["delta_direction"] = matched_direction - mismatched_direction
    rows.append(row)
  return pd.DataFrame(rows)


def filter_eligible_observations(
    frame: pd.DataFrame, *, min_variants: int = MIN_VARIANTS
) -> pd.DataFrame:
  """Apply joint complete-case filtering and the stratum size threshold."""
  columns = ["delta_es", "score_HepG2", "score_K562"]
  finite = np.isfinite(frame[columns].to_numpy(dtype=np.float64)).all(axis=1)
  complete = frame.loc[finite].copy()
  sizes = complete.groupby(["target_tf", "cell_line"])["target_tf"].transform(
      "size"
  )
  eligible = complete.loc[sizes >= min_variants].copy()
  group_columns = ["target_tf", "cell_line"]
  variable = pd.DataFrame({
      column: eligible.groupby(group_columns)[column].transform(
          lambda values: values.max() > values.min()
      )
      for column in columns
  }).all(axis=1)
  return eligible.loc[variable].copy()


def equal_tf_summary(metrics: pd.DataFrame) -> pd.DataFrame:
  """Average cell-specific values within TF, then weight TFs equally."""
  definitions = {
      "spearman": ("rho_matched", "rho_mismatched", "delta_rho"),
      "pearson": ("r_matched", "r_mismatched", "delta_r"),
      "direction": (
          "direction_matched",
          "direction_mismatched",
          "delta_direction",
      ),
  }
  rows = []
  for metric, columns in definitions.items():
    by_tf = metrics.groupby("target_tf", sort=True)[list(columns)].mean()
    rows.append({
        "metric": metric,
        "matched": by_tf[columns[0]].mean(),
        "mismatched": by_tf[columns[1]].mean(),
        "delta": by_tf[columns[2]].mean(),
        "n_tf": int(by_tf[columns[2]].notna().sum()),
    })
  return pd.DataFrame(rows)


DELTA_COLUMNS = {
    "spearman": "delta_rho",
    "pearson": "delta_r",
    "direction": "delta_direction",
}


def paired_delta_tests(
    metrics: pd.DataFrame,
    *,
    test_metrics: Sequence[str] = tuple(DELTA_COLUMNS),
) -> pd.DataFrame:
  """Test whether matched and mismatched correlations differ.

  Within a stratum the two correlations share the same variants and the same
  ADASTRA effect sizes, so the matched-minus-mismatched delta is paired and the
  unit of replication is the TF. Under the null the matched and mismatched
  labels are exchangeable, which makes the deltas symmetric about zero and a
  Wilcoxon signed-rank test the natural choice. The test is two-sided because a
  reversed result would itself be reportable; direction is carried by the
  signed mean delta. Each cell line is tested on its own strata; the overall
  scope averages a TF's cell lines first so that TFs assayed in both count once.
  """
  unknown = set(test_metrics) - set(DELTA_COLUMNS)
  if unknown:
    raise ValueError(f"Unknown metrics: {sorted(unknown)}")
  required = {DELTA_COLUMNS[metric] for metric in test_metrics}
  missing = (required | {"target_tf", "cell_line"}) - set(metrics)
  if missing:
    raise ValueError(f"Per-TF table missing columns: {sorted(missing)}")

  rows = []
  for metric in test_metrics:
    column = DELTA_COLUMNS[metric]
    scopes = {
        cell: metrics.loc[metrics["cell_line"] == cell] for cell in CELLS
    }
    scopes["overall"] = metrics
    for scope, frame in scopes.items():
      deltas = frame.groupby("target_tf", sort=True)[column].mean().dropna()
      rows.append({
          "metric": metric,
          "scope": scope,
          "n": int(len(deltas)),
          **_signed_rank_test(deltas.to_numpy(dtype=np.float64)),
      })
  return pd.DataFrame(rows)


def _signed_rank_test(deltas: np.ndarray) -> dict[str, float]:
  """Summarise deltas with a two-sided Wilcoxon signed-rank test."""
  if not len(deltas) or not np.any(deltas != 0):
    return {
        "mean_delta": float("nan"),
        "median_delta": float("nan"),
        "statistic": float("nan"),
        "p_value": float("nan"),
    }
  result = stats.wilcoxon(deltas, alternative="two-sided")
  return {
      "mean_delta": float(np.mean(deltas)),
      "median_delta": float(np.median(deltas)),
      "statistic": float(result.statistic),
      "p_value": float(result.pvalue),
  }


def _sample_block_rows(
    frame: pd.DataFrame, rng: np.random.Generator
) -> np.ndarray:
  sampled_rows = []
  for _, chromosome in frame.groupby("chrom", sort=False):
    groups = list(chromosome.groupby("genomic_block", sort=False).indices.values())
    sampled = rng.integers(0, len(groups), size=len(groups))
    sampled_rows.extend(chromosome.index.to_numpy()[groups[index]] for index in sampled)
  return np.concatenate(sampled_rows)


def paired_block_bootstrap(
    observations: pd.DataFrame,
    *,
    n_boot: int,
    seed: int,
) -> pd.DataFrame:
  """Bootstrap equal-TF matched-minus-mismatched metrics by genomic block."""
  if n_boot <= 0:
    raise ValueError("n_boot must be positive")
  frame = observations.reset_index(drop=True)
  point_metrics = calculate_stratum_metrics(frame).set_index(
      ["target_tf", "cell_line"]
  )
  delta_columns = DELTA_COLUMNS
  expected_strata = {
      metric: point_metrics.index[point_metrics[column].notna()]
      for metric, column in delta_columns.items()
  }
  rng = np.random.default_rng(seed)
  draws = {
      metric: np.full(n_boot, np.nan) for metric in delta_columns
  }
  for draw in tqdm(range(n_boot), desc="Bootstrap"):
    sampled = frame.iloc[_sample_block_rows(frame, rng)]
    metrics = calculate_stratum_metrics(sampled).set_index(
        ["target_tf", "cell_line"]
    )
    for metric, column in delta_columns.items():
      strata = expected_strata[metric]
      if not len(strata) or not strata.isin(metrics.index).all():
        continue
      values = metrics.loc[strata, column]
      if values.isna().any():
        continue
      draws[metric][draw] = values.groupby(level="target_tf").mean().mean()

  rows = []
  for metric, values in draws.items():
    finite = values[np.isfinite(values)]
    if not len(finite):
      raise ValueError(f"No valid {metric} block-bootstrap replicates")
    ci_low, ci_high = np.percentile(finite, [2.5, 97.5])
    rows.append({
        "metric": metric,
        "delta_ci_low": ci_low,
        "delta_ci_high": ci_high,
        "n_boot_valid": len(finite),
    })
  return pd.DataFrame(rows)


def output_path(prefix: Path, suffix: str) -> Path:
  return prefix.with_name(f"{prefix.name}_{suffix}")


def parse_args(cli_args: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint_dir", type=Path, required=True)
  parser.add_argument("--cltf_dir", type=Path, default=DEFAULT_CLTF_DIR)
  parser.add_argument("--targets", type=Path, default=TARGETS_PATH)
  parser.add_argument("--fasta", type=Path, default=HG38_PATH)
  parser.add_argument("--output_prefix", type=Path, default=DEFAULT_OUTPUT_PREFIX)
  parser.add_argument("--head_name", default=None)
  parser.add_argument("--base_model_version", default="all_folds")
  parser.add_argument("--base_checkpoint_path", default=None)
  parser.add_argument("--batch_size", type=int, default=1)
  parser.add_argument("--seq_length", type=int, default=DEFAULT_SEQ_LENGTH)
  parser.add_argument("--centre_mask_bins", type=int, default=CENTRE_MASK_BINS)
  parser.add_argument("--min_variants", type=int, default=MIN_VARIANTS)
  parser.add_argument("--block_size_bp", type=int, default=DEFAULT_BLOCK_SIZE_BP)
  parser.add_argument("--n_boot", type=int, default=DEFAULT_N_BOOT)
  parser.add_argument("--seed", type=int, default=17)
  args = parser.parse_args(cli_args)
  for name in ("batch_size", "seq_length", "centre_mask_bins"):
    if getattr(args, name) <= 0:
      parser.error(f"--{name} must be positive")
  if args.min_variants < 3:
    parser.error("--min_variants must be at least three")
  if args.block_size_bp <= 0 or args.n_boot <= 0:
    parser.error("--block_size_bp and --n_boot must be positive")
  return args


def main(cli_args: list[str] | None = None) -> int:
  args = parse_args(cli_args)
  cohort = load_cohort(
      args.cltf_dir, args.targets, min_variants=args.min_variants
  )
  predictor = load_predictor_from_checkpoint(
      args.checkpoint_dir,
      targets_csv=args.targets,
      head_name=args.head_name,
      seq_length=args.seq_length,
      base_model_version=args.base_model_version,
      base_checkpoint_path=args.base_checkpoint_path,
  )
  with pysam.FastaFile(str(args.fasta)) as genome:
    observations = score_cohort(
        predictor,
        genome,
        cohort,
        batch_size=args.batch_size,
        seq_length=args.seq_length,
        centre_mask_bins=args.centre_mask_bins,
    )
  observations = filter_eligible_observations(
      observations, min_variants=args.min_variants
  )
  observations["genomic_block"] = assign_genomic_blocks(
      observations, args.block_size_bp
  )
  metrics = calculate_stratum_metrics(observations)
  summary = equal_tf_summary(metrics).merge(
      paired_block_bootstrap(
          observations,
          n_boot=args.n_boot,
          seed=args.seed,
      ),
      on="metric",
      validate="one_to_one",
  )
  summary["n_boot"] = args.n_boot
  summary["seed"] = args.seed
  summary["block_size_bp"] = args.block_size_bp

  args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
  outputs = {
      "observations.csv": observations,
      "per_tf_cell.csv": metrics,
      "summary.csv": summary,
  }
  for suffix, table in outputs.items():
    path = output_path(args.output_prefix, suffix)
    table.to_csv(path, index=False)
    print(f"Wrote {len(table):,} rows to {path}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
