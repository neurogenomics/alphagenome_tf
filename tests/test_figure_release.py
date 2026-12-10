"""Tests for NPZ track caching and CPU-only paper figure regeneration."""

from __future__ import annotations

from pathlib import Path

from alphagenome.data import genome as ag_genome
import numpy as np
import pandas as pd

from alphagenome_tf.vep.variants import SNP
from alphagenome_tf.visualisation.adapters import track_data_from_array
from alphagenome_tf.visualisation.plotting import (
    LocusTracks,
    VariantTracks,
    load_locus_tracks,
    load_variant_tracks,
    plot_locus_tracks,
    save_locus_tracks,
    save_variant_tracks,
)
from figures import plot_all


def test_locus_tracks_npz_roundtrip(tmp_path: Path) -> None:
  interval = ag_genome.Interval("chr1", 10_000, 11_024)
  metadata = pd.DataFrame({
      "name": ["CEBPB (HepG2)", "CEBPB (K562)"],
      "cell_type": ["hepg2", "k562"],
      "TF": ["CEBPB", "CEBPB"],
      "strand": [".", "."],
  })
  predicted = np.arange(16, dtype=np.float32).reshape(2, 8)
  measured = predicted + 0.5
  tracks = LocusTracks(
      model_interval=interval,
      plot_interval=interval,
      predicted=track_data_from_array(
          predicted, metadata=metadata, interval=interval, resolution=128
      ),
      measured=track_data_from_array(
          measured, metadata=metadata, interval=interval, resolution=128
      ),
  )
  npz_path = save_locus_tracks(tracks, tmp_path / "locus.npz")
  loaded = load_locus_tracks(npz_path)
  assert loaded.plot_interval == interval
  np.testing.assert_allclose(loaded.predicted.values, tracks.predicted.values)
  np.testing.assert_allclose(loaded.measured.values, tracks.measured.values)
  fig = plot_locus_tracks(loaded, fig_width=6, sharey=True)
  assert len(fig.axes) >= 2


def test_variant_tracks_npz_roundtrip(tmp_path: Path) -> None:
  interval = ag_genome.Interval("chr2", 10_000, 11_024)
  snp = SNP(chrom="chr2", pos=10_512, snp_id="rs1", ref_allele="A", alt_allele="C")
  metadata = pd.DataFrame({
      "name": ["FOXA2 (HepG2)"],
      "cell_type": ["hepg2"],
      "TF": ["FOXA2"],
      "strand": ["."],
  })
  ref = np.ones((1, 8), dtype=np.float32)
  alt = np.full((1, 8), 2.5, dtype=np.float32)
  tracks = VariantTracks(
      variant=snp,
      model_interval=interval,
      plot_interval=interval,
      ref=track_data_from_array(
          ref, metadata=metadata, interval=interval, resolution=128
      ),
      alt=track_data_from_array(
          alt, metadata=metadata, interval=interval, resolution=128
      ),
  )
  npz_path = save_variant_tracks(tracks, tmp_path / "variant.npz")
  loaded = load_variant_tracks(npz_path)
  assert loaded.variant == snp
  np.testing.assert_allclose(loaded.ref.values, tracks.ref.values)
  np.testing.assert_allclose(loaded.alt.values, tracks.alt.values)


def test_plot_all_cpu_smoke(tmp_path: Path) -> None:
  rc = plot_all.main(["--output-dir", str(tmp_path), "--dpi", "100"])
  assert rc == 0
  expected_files = [
      "fig1/locus_browser_apoc3_apoa1.png",
      "fig1/per_track_correlations.png",
      "fig1/per_track_correlations_overlap.png",
      "fig1/boris_vs_ctcf/roc_curves.svg",
      "fig1/boris_vs_ctcf/auroc_adjusted.svg",
      "fig1/S1_decoder_inference_latency.png",
      "fig1/S2_scatter_base_vs_chip.png",
      "fig2/adastra_cltf.png",
      "fig2/adastra_auroc.png",
      "fig2/mpra_auroc.png",
      "fig2/FOXA2_cltf.png",
      "fig2/F.png",
      "fig2/G_positive_variant.png",
      "fig2/G_negative_variant.png",
      "fig2/S4_adastra_cltf_ag2_vs_ag1.png",
      "fig3/cebpb_alb.png",
      "fig3/cross_cell_line_adastra_pearson.png",
      "fig3/S5_cross_cell_line_adastra_spearman.png",
      "fig3/eqtl_specificity.png",
      "fig3/01_CEBPB_hepg2_vep.png",
      "fig3/01_CEBPB_hepg2_ism.png",
      "fig3/S6_combined.png",
      "fig4/overlap_tf_vs_atac.png",
      "fig4/overlapping_pearson_histogram.png",
      "fig4/proximal_distal_pearson.png",
      "fig4/concordance_top10.png",
      "fig4/target_effect_exceedance.png",
      "fig4/centre_target_exceedance.png",
      "fig4/S7_NFIA_tf_vs_caqtl.png",
      "fig4/S8_proximal_distal_pearson_tf_centre_vs_peak.png",
      "fig4/S9_proximal_distal_pearson_atac_centre_vs_peak.png",
      "fig5/modifier_snp_count_histogram.png",
      "fig5/score_exceedance.png",
      "fig5/background_effect_by_distance.png",
      "fig5/hg38_vep.png",
      "fig5/HG02465_vep.png",
      "fig5/hg38_ism.png",
      "fig5/HG02465_ism.png",
      "fig5/four_state_ism.png",
  ]
  for rel in expected_files:
    path = tmp_path / rel
    assert path.exists(), f"Missing generated panel: {rel}"
    assert path.stat().st_size > 1_000, f"Panel appears empty: {rel}"
  assert {p.name for p in (tmp_path / "fig3").glob("S6_*.png")} == {"S6_combined.png"}
