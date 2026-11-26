"""Unit tests for per-model ranking, ensemble aggregation, and ablation tables."""

import pandas as pd
import pytest

from copal.analysis.metrics import EnsembleSpec, ModelMetricSpec, RankingConfig
from copal.analysis.ranking import (
    build_ablation_table,
    build_done_dict,
    compute_all_rankings,
    make_ensemble_ranking,
    make_ranking,
)


def test_make_ranking_tie_invariance_under_row_permutation():
    rows = [
        {"luxr_ahl": "R1_L1", "iptm": 0.9},
        {"luxr_ahl": "R1_L2", "iptm": 0.8},
        {"luxr_ahl": "R1_L3", "iptm": 0.8},
        {"luxr_ahl": "R1_L4", "iptm": 0.5},
    ]
    r_fwd = make_ranking(pd.DataFrame(rows), "iptm", ascending=False, expected_ligand_count=4)
    r_rev = make_ranking(pd.DataFrame(list(reversed(rows))), "iptm", ascending=False, expected_ligand_count=4)
    pd.testing.assert_frame_equal(r_fwd.reset_index(drop=True), r_rev.reset_index(drop=True))
    ranks = dict(zip(r_fwd["luxr_ahl"], r_fwd["rank"], strict=True))
    assert ranks == {"R1_L1": 1.0, "R1_L2": 2.0, "R1_L3": 2.0, "R1_L4": 4.0}


def test_make_ranking_guards_missing_ligands():
    df = pd.DataFrame([{"luxr_ahl": "R1_L1", "iptm": 0.9}])
    with pytest.raises(ValueError, match="expected 4"):
        make_ranking(df, "iptm", expected_ligand_count=4)


def test_compute_all_rankings_custom_multichain_expression_and_pooling():
    df = pd.DataFrame([
        # Sample 0 and Sample 1 for R1_L1 (sum = 1.2 and 1.6 -> mean = 1.4)
        {"luxr": "R1", "ahl": "L1", "luxr_ahl": "R1_L1", "model": "af3", "iptm__A_B": 0.6, "iptm__C_D": 0.6},
        {"luxr": "R1", "ahl": "L1", "luxr_ahl": "R1_L1", "model": "af3", "iptm__A_B": 0.8, "iptm__C_D": 0.8},
        # Sample 0 and Sample 1 for R1_L2 (sum = 1.5 and 1.5 -> mean = 1.5)
        {"luxr": "R1", "ahl": "L2", "luxr_ahl": "R1_L2", "model": "af3", "iptm__A_B": 0.9, "iptm__C_D": 0.6},
        {"luxr": "R1", "ahl": "L2", "luxr_ahl": "R1_L2", "model": "af3", "iptm__A_B": 0.7, "iptm__C_D": 0.8},
    ])
    cfg_max = RankingConfig(
        models={"af3": ModelMetricSpec("af3", "af3", "AF3.iptm[A,B] + AF3.iptm[C,D]", pool="max")},
        ensemble=EnsembleSpec(include=("af3",)),
    )
    cfg_mean = RankingConfig(
        models={"af3": ModelMetricSpec("af3", "af3", "AF3.iptm[A,B] + AF3.iptm[C,D]", pool="mean")},
        ensemble=EnsembleSpec(include=("af3",)),
    )
    # Under max pooling: L1=1.6 > L2=1.5 -> L1 is rank 1.
    r_max = compute_all_rankings(df, expected_ligand_count=2, ranking_config=cfg_max)
    assert r_max.set_index("ahl")["rank"].to_dict() == {"L1": 1.0, "L2": 2.0}
    # Under mean pooling: L2=1.5 > L1=1.4 -> L2 is rank 1.
    r_mean = compute_all_rankings(df, expected_ligand_count=2, ranking_config=cfg_mean)
    assert r_mean.set_index("ahl")["rank"].to_dict() == {"L2": 1.0, "L1": 2.0}


def test_ensemble_aggregations_sum_rrf_and_weighted():
    rankings = pd.DataFrame([
        {"luxr": "R1", "luxr_ahl": "R1_L1", "ahl": "L1", "model": "af3", "rank": 1.0},
        {"luxr": "R1", "luxr_ahl": "R1_L2", "ahl": "L2", "model": "af3", "rank": 2.0},
        {"luxr": "R1", "luxr_ahl": "R1_L1", "ahl": "L1", "model": "rf3", "rank": 2.0},
        {"luxr": "R1", "luxr_ahl": "R1_L2", "ahl": "L2", "model": "rf3", "rank": 1.0},
    ])
    # Equal sum ties L1 and L2 at score=3, rank=1.
    ens_sum = make_ensemble_ranking(rankings, ["af3", "rf3"], aggregation="sum")
    assert ens_sum.set_index("luxr_ahl")["ensemble_rank"].to_dict() == {"R1_L1": 1.0, "R1_L2": 1.0}

    # Weighted sum favoring af3 (w=3) puts L1 ahead (1*3 + 2*1 = 5 < 2*3 + 1*1 = 7).
    ens_wsum = make_ensemble_ranking(
        rankings, ["af3", "rf3"], aggregation="weighted_sum", weights={"af3": 3.0, "rf3": 1.0}
    )
    assert ens_wsum.set_index("luxr_ahl")["ensemble_score"].to_dict() == {"R1_L1": 5.0, "R1_L2": 7.0}
    assert ens_wsum.set_index("luxr_ahl")["ensemble_rank"].to_dict() == {"R1_L1": 1.0, "R1_L2": 2.0}

    # Weighted RRF favoring rf3 puts L2 ahead.
    ens_wrrf = make_ensemble_ranking(
        rankings, ["af3", "rf3"], aggregation="weighted_rrf", rrf_k=10, weights={"af3": 1.0, "rf3": 4.0}
    )
    assert ens_wrrf.set_index("luxr_ahl")["ensemble_rank"].to_dict() == {"R1_L2": 1.0, "R1_L1": 2.0}
    expected_l2 = 1.0 / 12.0 + 4.0 / 11.0
    assert ens_wrrf.set_index("luxr_ahl").loc["R1_L2", "ensemble_score"] == pytest.approx(expected_l2)


def test_ablation_only_enumerates_present_models():
    rankings = pd.DataFrame([
        {"luxr": "R1", "luxr_ahl": "R1_L1", "ahl": "L1", "model": "af3", "rank": 1.0},
        {"luxr": "R1", "luxr_ahl": "R1_L2", "ahl": "L2", "model": "af3", "rank": 2.0},
        {"luxr": "R1", "luxr_ahl": "R1_L1", "ahl": "L1", "model": "rf3", "rank": 2.0},
        {"luxr": "R1", "luxr_ahl": "R1_L2", "ahl": "L2", "model": "rf3", "rank": 1.0},
    ])
    labels = pd.DataFrame([{"luxr": "R1", "true_ahl_id": "L1"}])
    abl = build_ablation_table(rankings, labels)
    # 2 present models -> 2^2 - 1 = 3 combinations, not 15.
    assert len(abl) == 3
    assert "boltz2 included" not in abl.columns
    assert {"af3 included", "rf3 included"} <= set(abl.columns)


def test_build_done_dict_filters_null_affinity():
    df = pd.DataFrame([
        {"luxr_ahl": "r1_l1", "model": "af3", "affinity_probability_binary": None},
        {"luxr_ahl": "r1_l1", "model": "boltz2affinity", "affinity_probability_binary": None},
        {"luxr_ahl": "r1_l2", "model": "boltz2affinity", "affinity_probability_binary": 0.9},
    ])
    done = build_done_dict(df)
    assert done == {"R1_L1": ["af3"], "R1_L2": ["boltz2affinity"]}
