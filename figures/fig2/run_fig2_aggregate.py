"""Aggregate per-TF ADASTRA correlations for AG1, AG-TF, and AG2 (Fig. 2B, 2E, S4)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from scipy import stats


DEFAULT_CLTF_DIR = Path("data/benchmarking/ADASTRA/CLTF_updated")
DEFAULT_BASE_PREDICTIONS = Path(
    "results/benchmarks/base-alphagenome/predictions.csv"
)
DEFAULT_FT_PREDICTIONS = Path(
    "results/benchmarks/tf-alphagenome/predictions.csv"
)
DEFAULT_OUTPUT = Path("figure_data/fig2/adastra_cltf_per_tf.csv.gz")
MIN_VARIANTS = 20
KEY_COLUMNS = ["cell_line", "target_tf", "chrom", "pos", "ref", "alt"]


def load_cltf(cltf_dir: Path) -> pd.DataFrame:
  frames = []
  for path in sorted(cltf_dir.glob("*.tsv")):
    target_tf, cell_line = path.stem.rsplit("_", 1)
    frame = pd.read_csv(
        path,
        sep="\t",
        usecols=["#chr", "pos", "ID", "ref", "alt", "delta_es"],
    ).rename(columns={"#chr": "chrom", "ID": "rsid"})
    frame["pos"] = frame["pos"].astype("int64")
    frame["target_tf"] = target_tf
    frame["cell_line"] = cell_line
    frames.append(frame)
  return pd.concat(frames, ignore_index=True)


def load_scores(path: Path, score_name: str) -> pd.DataFrame:
  columns = ["benchmark", *KEY_COLUMNS, "signed_lfc_target"]
  scores = pd.read_csv(
      path,
      usecols=columns,
      dtype={"target_tf": "string"},
      low_memory=False,
  )
  scores = scores[scores["benchmark"] == "adastra_cltf"]
  return scores[KEY_COLUMNS + ["signed_lfc_target"]].rename(
      columns={"signed_lfc_target": score_name}
  )


def aggregate(
    cltf_dir: Path,
    base_predictions: Path,
    ft_predictions: Path,
    *,
    foxa2_output: Path | None = None,
) -> pd.DataFrame:
  data = load_cltf(cltf_dir)
  data = data.merge(
      load_scores(base_predictions, "prediction_base"),
      on=KEY_COLUMNS,
      validate="one_to_one",
  ).merge(
      load_scores(ft_predictions, "prediction_ft"),
      on=KEY_COLUMNS,
      validate="one_to_one",
  )
  data = data.dropna(subset=["delta_es", "prediction_base", "prediction_ft"])

  if foxa2_output is not None:
    foxa2 = data.loc[
        data["target_tf"].eq("FOXA2") & data["cell_line"].eq("HepG2"),
        [
            "chrom",
            "pos",
            "rsid",
            "ref",
            "alt",
            "delta_es",
            "prediction_base",
            "prediction_ft",
        ],
    ]
    if foxa2.empty:
      raise ValueError("No matched HepG2 FOXA2 predictions to export")
    foxa2_output.parent.mkdir(parents=True, exist_ok=True)
    foxa2.to_csv(foxa2_output, index=False)
    print(f"Wrote {len(foxa2)} matched HepG2 FOXA2 variants to {foxa2_output}")

  rows = []
  for (target_tf, cell_line), frame in data.groupby(
      ["target_tf", "cell_line"], sort=True
  ):
    if len(frame) < MIN_VARIANTS:
      continue
    rows.append({
        "TF": target_tf,
        "Cell Type": cell_line,
        "n_variants": len(frame),
        "pearson_base": stats.pearsonr(
            frame["delta_es"], frame["prediction_base"]
        ).statistic,
        "spearman_base": stats.spearmanr(
            frame["delta_es"], frame["prediction_base"]
        ).statistic,
        "pearson_ft": stats.pearsonr(
            frame["delta_es"], frame["prediction_ft"]
        ).statistic,
        "spearman_ft": stats.spearmanr(
            frame["delta_es"], frame["prediction_ft"]
        ).statistic,
    })
  return pd.DataFrame(rows)


def aggregate_ag2_vs_ag1(
    base_predictions: Path,
    ag2_predictions: Path,
    *,
    min_variants: int = MIN_VARIANTS,
) -> pd.DataFrame:
  """Compute matched per-TF Pearson correlations for AG1 vs AG2 (Fig. S4)."""
  ag1 = load_scores(base_predictions, "ag1_score")
  ag2 = pd.read_csv(
      ag2_predictions,
      usecols=[*KEY_COLUMNS, "raw_score", "effect_size"],
  )
  ag2 = ag2.groupby(KEY_COLUMNS, as_index=False).agg(
      ag2_score=("raw_score", "mean"),
      effect_size=("effect_size", "first"),
  )
  score_cols = ["ag1_score", "ag2_score", "effect_size"]
  paired = ag1.merge(ag2, on=KEY_COLUMNS, validate="one_to_one").dropna(
      subset=score_cols
  )
  summary = (
      paired.groupby(["cell_line", "target_tf"])[score_cols]
      .apply(
          lambda g: pd.Series({
              "n_variants": len(g),
              "pearson_ag1": g["ag1_score"].corr(
                  g["effect_size"], min_periods=min_variants
              ),
              "pearson_ag2": g["ag2_score"].corr(
                  g["effect_size"], min_periods=min_variants
              ),
          })
      )
      .dropna(subset=["pearson_ag1", "pearson_ag2"])
      .reset_index()
  )
  return summary


def main(cli_args: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--cltf_dir", type=Path, default=DEFAULT_CLTF_DIR)
  parser.add_argument(
      "--base_predictions", type=Path, default=DEFAULT_BASE_PREDICTIONS
  )
  parser.add_argument(
      "--ft_predictions", type=Path, default=DEFAULT_FT_PREDICTIONS
  )
  parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
  parser.add_argument(
      "--foxa2-output",
      type=Path,
      help="Also export matched HepG2 FOXA2 rows used in Fig. 2E.",
  )
  parser.add_argument(
      "--ag2-predictions",
      type=Path,
      default=None,
      help="Optional AG2 ADASTRA CLTF CSV to summarize for Fig. S4.",
  )
  parser.add_argument(
      "--ag2-summary-output",
      type=Path,
      default=None,
      help="Output CSV path for compact Fig. S4 AG1-vs-AG2 summary.",
  )
  args = parser.parse_args(cli_args)

  result = aggregate(
      args.cltf_dir,
      args.base_predictions,
      args.ft_predictions,
      foxa2_output=args.foxa2_output,
  )
  args.output.parent.mkdir(parents=True, exist_ok=True)
  result.to_csv(args.output, index=False)
  print(f"Wrote {len(result)} TF/cell rows to {args.output}")

  if args.ag2_predictions is not None and args.ag2_summary_output is not None:
    ag2_summary = aggregate_ag2_vs_ag1(
        args.base_predictions, args.ag2_predictions
    )
    args.ag2_summary_output.parent.mkdir(parents=True, exist_ok=True)
    ag2_summary.to_csv(args.ag2_summary_output, index=False)
    print(f"Wrote {len(ag2_summary)} AG1-vs-AG2 rows to {args.ag2_summary_output}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
