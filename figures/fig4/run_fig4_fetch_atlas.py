"""Query AlphaGenome Atlas for variant-centred HepG2 ATAC scores (Fig. 4).

Pure-Python replacement for the liver section of ``get_atlas_scores.ipynb``.
Requires ``ALPHAGENOME_API_KEY`` in the environment.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd


HEPG2_ONTOLOGY = "EFO:0001187"
SCORER = "ATAC"


def parse_args(cli_args: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--variants-csv",
      type=Path,
      default=Path("data/currin_caqtl/benchmark_full/variants-to-predict.csv"),
      help="CSV with variant_id, chrom, pos, ref, alt columns.",
  )
  parser.add_argument(
      "--output",
      type=Path,
      default=Path(
          "data/currin_caqtl/benchmark_full/base-alphagenome-atac-scores.csv"
      ),
  )
  parser.add_argument("--max-workers", type=int, default=5)
  parser.add_argument("--timeout", type=int, default=30)
  return parser.parse_args(cli_args)


def main(cli_args: list[str] | None = None) -> int:
  args = parse_args(cli_args)
  api_key = os.environ.get("ALPHAGENOME_API_KEY")
  if not api_key:
    raise SystemExit("Set ALPHAGENOME_API_KEY before running Atlas queries.")

  from alphagenome.atlas import atlas
  from alphagenome.data import genome

  variant_df = pd.read_csv(args.variants_csv)
  variants = [
      genome.Variant(
          chromosome=row.chrom,
          position=int(row.pos),
          reference_bases=row.ref,
          alternate_bases=row.alt,
      )
      for row in variant_df.itertuples(index=False)
  ]
  client = atlas.create(api_key=api_key, timeout=args.timeout)
  results = client.query_variants(
      variants,
      requested_scorers=[SCORER],
      ontology_terms=[HEPG2_ONTOLOGY],
      max_workers=args.max_workers,
  )
  scores = results[SCORER]
  returned_variants = [
      genome.Variant.from_str(str(v)) for v in scores.obs["variant"]
  ]
  if scores.shape != (len(returned_variants), 1):
    raise ValueError(f"Unexpected Atlas score matrix shape: {scores.shape}")
  if not scores.var["ontology_curie"].eq(HEPG2_ONTOLOGY).all():
    raise ValueError("Returned Atlas tracks do not all match HepG2 ontology")

  returned_scores = pd.DataFrame({
      "variant_id": [
          f"{v.chromosome}:{v.position}:{v.reference_bases}:{v.alternate_bases}"
          for v in returned_variants
      ],
      "atac_score_raw": np.asarray(scores.X).reshape(-1),
      "atac_score_quantile": np.asarray(scores.layers["quantiles"]).reshape(-1),
  })
  if set(returned_scores["variant_id"]) != set(variant_df["variant_id"]):
    raise ValueError("Returned Atlas variants do not match input variant list")

  scores_df = variant_df.merge(
      returned_scores,
      on="variant_id",
      how="left",
      validate="one_to_one",
      sort=False,
  )
  if not np.isfinite(
      scores_df[["atac_score_raw", "atac_score_quantile"]].to_numpy()
  ).all():
    raise ValueError("Non-finite ATAC scores returned from Atlas")

  args.output.parent.mkdir(parents=True, exist_ok=True)
  scores_df.to_csv(args.output, index=False)
  print(f"Wrote {len(scores_df):,} HepG2 Atlas ATAC scores to {args.output}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
