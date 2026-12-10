import numpy as np
import pandas as pd
import pytest

from figures.fig4.analysis_lib.plot_benchmark import (
    composite_scores,
    correlation,
    correlation_table,
    load_data,
)


def test_composites_and_constants():
    scores = composite_scores(np.array([[3, -4], [0, 0]]))
    np.testing.assert_allclose(scores["rms"], [np.sqrt(12.5), 0])
    np.testing.assert_allclose(scores["max_abs"], [4, 0])
    np.testing.assert_allclose(scores["mean_abs"], [3.5, 0])
    np.testing.assert_allclose(scores["signed_mean"], [-.5, 0])
    np.testing.assert_allclose(scores["signed_median"], [-.5, 0])
    np.testing.assert_allclose(scores["signed_max"], [-4, 0])
    assert np.isnan(correlation([0, 0, 0], [1, 2, 3]))
    assert correlation([1, 2, 3], [3, 2, 1]) == pytest.approx(-1)
    with pytest.raises(ValueError, match="finite"):
        composite_scores([[np.nan]])


def test_load_alignment_and_distances(tmp_path):
    import json

    variants = ["chr1:101:A:C", "chr1:201:A:C", "chr1:301:A:C"]
    pairs = pd.DataFrame(dict(variant_id=variants, peak_id=["a", "b", "c"],
                              peak_chr="chr1", peak_start=[100, 201, 500], peak_end=[110, 210, 510],
                              proximity_class=["local_overlap", "proximal", "proximal"], beta=[1., -2., 3.]))
    pairs.to_csv(tmp_path / "pairs.csv", index=False)
    pd.DataFrame(dict(cell_type=["hepg2", "k562"], TF=["A", "B"], track_column=["track_0", "track_1"])).to_csv(tmp_path / "track_metadata.csv", index=False)
    peak = pairs.drop(columns="beta").assign(track_0=[.1, .2, .3], track_1=99)
    peak.iloc[::-1].to_csv(tmp_path / "0_end_target_peak_lfc.csv", index=False)
    pd.DataFrame(dict(variant_id=variants, track_0=[.4, .5, .6], track_1=99)).iloc[::-1].to_csv(tmp_path / "0_end_variant_centre_lfc.csv", index=False)
    (tmp_path / "0_end_score_metadata.json").write_text(json.dumps(dict(resolution_bp=128, seq_length_bp=1024, model_crop_bp=0)))
    data, _, tracks, _ = load_data(tmp_path / "pairs.csv", tmp_path, "0_end", "hepg2")
    assert len(tracks) == 1
    np.testing.assert_allclose(data.target_rms, [.1, .2, .3])
    np.testing.assert_allclose(data.centre_rms, [.4, .5, .6])
    assert data.edge_distance_bp.tolist() == [0, 1, 200]
    assert data.nonoverlap_shared_bin.tolist() == [False, True, False]
    peak.iloc[:2].to_csv(tmp_path / "0_end_target_peak_lfc.csv", index=False)
    with pytest.raises(ValueError, match="exactly the same pairs"):
        load_data(tmp_path / "pairs.csv", tmp_path, "0_end", "hepg2")


def test_block_bootstrap_reproducible_with_empty_classes():
    data = pd.DataFrame(dict(abs_beta=[1., 2., 3., 4.], block_id=["a", "a", "b", "c"],
                              variant_id=["a", "b", "c", "d"], proximity_class="local_overlap"))
    for endpoint in ("target", "centre"):
        for composite in ("rms", "max_abs", "mean_abs"):
            data[f"{endpoint}_{composite}"] = data.abs_beta
    first = correlation_table(data, 10, 42)
    pd.testing.assert_frame_equal(first, correlation_table(data, 10, 42))
    assert first.loc[first.proximity_class.eq("all"), "spearman"].eq(1).all()
    assert first.loc[first.proximity_class.eq("distal"), "spearman"].isna().all()


def test_atac_join_identity_and_coverage(tmp_path):
    from figures.fig4.analysis_lib.signed_analysis import join_atac

    data = pd.DataFrame(dict(variant_id=["chr1:1:A:C", "chr1:1:A:C", "chr1:2:G:T"]))
    atac = pd.DataFrame(dict(variant_id=["chr1:2:G:T", "chr1:1:A:C"], chrom="chr1", pos=[2, 1],
                             ref=["G", "A"], alt=["T", "C"], atac_score_raw=[-.2, .1], atac_score_quantile=[-.5, .3]))
    path = tmp_path / "atac.csv"
    atac.to_csv(path, index=False)
    result = join_atac(data, path)
    np.testing.assert_allclose(result.atac_raw, [.1, .1, -.2])
    atac.iloc[:1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="exactly one"):
        join_atac(data, path)
    atac.loc[0, "ref"] = "A"
    atac.to_csv(path, index=False)
    with pytest.raises(ValueError, match="identity"):
        join_atac(data, path)


def test_signed_comparisons_and_zero_abstentions():
    from figures.fig4.analysis_lib.signed_analysis import (
        PREDICTORS, agreement, comparison_table, direction_tables,
    )

    beta = np.array([-2., -1., 1., 2.])
    assert agreement(beta, np.array([-1., 0., -1., 1.])) == pytest.approx(2 / 3)
    assert np.isnan(agreement(beta, np.zeros(4)))
    data = pd.DataFrame(dict(beta=beta, proximity_class="local_overlap", variant_id=list("abcd"), block_id=list("aabc")))
    for predictor in PREDICTORS:
        data[predictor] = beta
    for endpoint in ("target", "centre"):
        for composite in ("rms", "max_abs", "mean_abs"):
            data[f"{endpoint}_{composite}"] = np.abs(beta)
    result = comparison_table(data, 5, 42)
    pd.testing.assert_frame_equal(result, comparison_table(data, 5, 42))
    subset = result.loc[result.proximity_class.eq("local_overlap") & result["mode"].eq("signed")]
    np.testing.assert_allclose(subset.spearman, 1)
    np.testing.assert_allclose(subset.pearson, 1)
    np.testing.assert_allclose(subset.pearson_ci_low, 1)
    np.testing.assert_allclose(subset.pearson_ci_high, 1)
    np.testing.assert_allclose(subset.pearson_minus_atac_raw, 0)
    target = subset.loc[subset.predictor.str.startswith("target_")]
    np.testing.assert_allclose(target.pearson_minus_centre, 0)
    np.testing.assert_allclose(target.pearson_minus_centre_ci_low, 0)
    np.testing.assert_allclose(subset.direction_agreement, 1)
    directions, categories = direction_tables(data)
    selected = directions.loc[directions.proximity_class.eq("local_overlap")]
    np.testing.assert_allclose(selected.direction_agreement, 1)
    counts = categories.loc[categories.proximity_class.eq("local_overlap")].groupby("predictor").n_pairs.sum()
    assert counts.eq(4).all()


def test_pearson_is_not_rank_correlation():
    x, y = [1., 2., 3., 4.], [1., 2., 3., 100.]
    assert correlation(x, y) == pytest.approx(1)
    assert correlation(x, y, rank=False) == pytest.approx(np.corrcoef(x, y)[0, 1])
    assert correlation(x, y, rank=False) < .9


def test_retained_subset_ties_zeros_and_selection():
    from figures.fig4.analysis_lib.retained_fraction import subset_statistics

    beta = np.array([-2., 1., -1., 2., 3.])
    scores = np.array([-3., 0., 1., 3., 3.])
    result = subset_statistics(beta, scores, .1)
    assert result["abs_score_threshold"] == 3
    assert result["n_retained"] == 3  # Threshold ties are all retained.
    assert result["actual_retained_fraction"] == pytest.approx(.6)
    assert result["direction_agreement"] == 1
    assert result["pearson"] == pytest.approx(np.corrcoef(beta[[0, 3, 4]], scores[[0, 3, 4]])[0, 1])
    full = subset_statistics(beta, scores, 1.)
    assert full["n_retained"] == 5
    assert full["n_direction_scored"] == 4
    assert full["direction_agreement"] == .75
    zero = subset_statistics(beta, np.zeros(5), .1)
    assert zero["n_retained"] == 5
    assert zero["n_direction_scored"] == 0
    assert np.isnan(zero["pearson"])
    assert np.isnan(zero["direction_agreement"])


def test_retained_fraction_bootstrap_and_full_sample():
    from figures.fig4.analysis_lib.retained_fraction import (
        PREDICTORS, retained_fraction_table,
    )

    beta = np.arange(-5., 5.)
    data = pd.DataFrame(dict(beta=beta, variant_id=[f"v{i}" for i in range(10)],
                              peak_id=[f"p{i}" for i in range(10)],
                              proximity_class="distal", block_id=[f"b{i // 2}" for i in range(10)]))
    for predictor in PREDICTORS:
        data[predictor] = beta * 2
    table = retained_fraction_table(data, 10, 42)
    pd.testing.assert_frame_equal(table, retained_fraction_table(data, 10, 42))
    full = table.loc[table.requested_retained_fraction.eq(1)]
    np.testing.assert_allclose(full.pearson, 1)
    np.testing.assert_allclose(full.spearman, 1)
    np.testing.assert_allclose(full.direction_agreement, 1)
    np.testing.assert_allclose(full.direction_coverage, .9)
    assert full.n_retained.eq(10).all()
    assert full.pearson_bootstrap_valid.eq(10).all()
    small = table.loc[table.requested_retained_fraction.eq(.1)]
    assert small.pearson.isna().all()  # Fewer than three retained pairs.
    with pytest.raises(ValueError, match="unique"):
        retained_fraction_table(pd.concat([data, data]), 0)
    data.loc[0, "atac_raw"] = np.nan
    with pytest.raises(ValueError, match="finite"):
        retained_fraction_table(data, 0)


def test_target_atac_pair_join(tmp_path):
    from figures.fig4.analysis_lib.nonlocal_atac import join_target_atac

    pairs = pd.DataFrame(dict(variant_id=["a", "b", "c"], peak_id=["x", "y", "z"],
                              proximity_class=["local_overlap", "proximal", "distal"],
                              peak_chr="chr1", peak_start=[0, 10, 20], peak_end=[5, 15, 25],
                              beta=[1., -2., 3.], block_id=["a", "b", "c"],
                              target_signed_max=[.1, -.2, .3], atac_raw=[.01, -.02, .03]))
    scores = pairs.iloc[[2, 1]][["variant_id", "peak_id", "proximity_class", "peak_chr", "peak_start", "peak_end"]].assign(track_0=[.4, -.5])
    path = tmp_path / "scores.csv"
    scores.to_csv(path, index=False)
    joined = join_target_atac(pairs, path)
    assert set(joined.variant_id) == {"b", "c"}
    assert joined.set_index("variant_id").loc["b", "target_atac"] == -.5
    scores.iloc[:1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="exactly"):
        join_target_atac(pairs, path)
    scores.loc[scores.index[0], "peak_start"] = 999
    scores.to_csv(path, index=False)
    with pytest.raises(ValueError, match="mismatch"):
        join_target_atac(pairs, path)


def test_nonlocal_matched_selection_and_paired_bootstrap():
    from figures.fig4.analysis_lib.nonlocal_atac import (
        nonlocal_table, selected_statistics,
    )

    beta = np.array([-4., -3., -2., -1., 1., 2., 3., 4.])
    tf, atac = beta, -beta
    result, selected = selected_statistics(beta, tf, atac, .5)
    assert selected.tolist() == [True, True, False, False, False, False, True, True]
    assert result["pearson"] == pytest.approx(-1)
    assert result["direction_agreement"] == 0
    data = pd.DataFrame(dict(beta=beta, variant_id=[f"v{i}" for i in range(8)],
                              peak_id=[f"p{i}" for i in range(8)], proximity_class="distal",
                              block_id=[f"b{i // 2}" for i in range(8)],
                              target_signed_max=tf, target_atac=atac, atac_raw=atac / 2))
    table = nonlocal_table(data, 5, 42)
    pd.testing.assert_frame_equal(table, nonlocal_table(data, 5, 42))
    matched = table.loc[table.selector.eq("target_signed_max") & table.requested_retained_fraction.eq(.5)]
    assert matched.n_retained.eq(4).all()
    atac_result = matched.loc[matched.predictor.eq("target_atac")].iloc[0]
    assert atac_result.pearson_minus_tf == pytest.approx(-2)
    assert atac_result.pearson_minus_tf_ci_low == pytest.approx(-2)
    assert atac_result.direction_agreement_minus_tf == -1
    full = table.loc[table.requested_retained_fraction.eq(1)]
    assert full.n_retained.eq(8).all()
