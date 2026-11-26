"""Unit tests for the safe AST metric expression engine and RankingConfig."""

import pandas as pd
import pytest

from copal.analysis.metrics import (
    ModelMetricSpec,
    default_ranking_config,
    evaluate_metric_expression,
    load_ranking_config,
    ranking_config_from_dict,
)


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "iptm": 0.70,
            "iptm__A_B": 0.70,
            "iptm__B_A": 0.85,
            "iptm__C_D": 0.60,
            "pae_interface__A_B": 2.5,
            "affinity_probability_binary": 0.92,
        },
        {
            "iptm": 0.50,
            "iptm__A_B": 0.50,
            "iptm__B_A": 0.40,
            "iptm__C_D": 0.90,
            "pae_interface__A_B": 6.0,
            "affinity_probability_binary": 0.35,
        },
    ])


def test_chain_pair_sum_expression():
    df = _sample_df()
    vals = evaluate_metric_expression(df, "AF3.iptm[A,B] + AF3.iptm[C,D]", source_model="af3")
    assert vals.tolist() == pytest.approx([1.30, 1.40])


def test_asymmetric_boltz2_max_expression():
    df = _sample_df()
    vals = evaluate_metric_expression(
        df, "max(Boltz2.iptm[A,B], Boltz2.iptm[B,A])", source_model="boltz2"
    )
    assert vals.tolist() == pytest.approx([0.85, 0.50])


def test_boltz2_binding_affinity_alias_and_chain_index():
    df = _sample_df()
    vals = evaluate_metric_expression(
        df, "Boltz2.binding_affinity_probability[A,B]", source_model="boltz2affinity"
    )
    assert vals.tolist() == pytest.approx([0.92, 0.35])


def test_arithmetic_mean_and_negation():
    df = _sample_df()
    neg_pae = evaluate_metric_expression(df, "-pae_interface[A,B]", source_model="rf3")
    assert neg_pae.tolist() == pytest.approx([-2.5, -6.0])

    avg = evaluate_metric_expression(df, "mean(iptm[A,B], iptm[C,D])")
    assert avg.tolist() == pytest.approx([0.65, 0.70])


def test_legacy_1to1_fallback_and_missing_multichain_error():
    legacy = pd.DataFrame([{"iptm": 0.8}, {"iptm": 0.6}])
    assert evaluate_metric_expression(legacy, "AF3.iptm[A,B]", source_model="af3").tolist() == pytest.approx([0.8, 0.6])
    with pytest.raises(KeyError, match=r"iptm\[C,D\]"):
        evaluate_metric_expression(legacy, "AF3.iptm[C,D]", source_model="af3")


def test_rejects_mismatched_model_prefix():
    df = _sample_df()
    with pytest.raises(ValueError, match="does not match model source"):
        evaluate_metric_expression(df, "AF3.iptm[A,B]", source_model="boltz2")


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os').system('echo nope')",
        "eval('1 + 1')",
        "iptm[A]",
        "iptm[A,B,C]",
        "max(iptm[A,B], key=abs)",
        "unknown_fn(iptm)",
        "1 ** 2",
    ],
)
def test_rejects_unsafe_or_invalid_expressions(expr):
    df = _sample_df()
    with pytest.raises(ValueError):
        evaluate_metric_expression(df, expr)


def test_ranking_config_yaml_and_overrides(tmp_path):
    cfg_path = tmp_path / "ranking.yaml"
    cfg_path.write_text(
        "ranking:\n"
        "  models:\n"
        "    af3:\n"
        "      source: af3\n"
        "      metric: 'AF3.iptm[A,B] + AF3.iptm[C,D]'\n"
        "      pool: mean\n"
        "  ensemble:\n"
        "    include: [af3, rf3]\n"
        "    aggregation: weighted_rrf\n"
        "    rrf_k: 30\n"
        "    weights:\n"
        "      af3: 2.0\n"
    )
    cfg = load_ranking_config(cfg_path)
    assert cfg.models["af3"].pool == "mean"
    assert cfg.ensemble.aggregation == "weighted_rrf"
    assert cfg.ensemble.rrf_k == 30
    assert cfg.ensemble.weights == {"af3": 2.0}

    overridden = default_ranking_config().with_overrides(
        metric_overrides={"af3": "AF3.iptm[A,B] + AF3.iptm[C,D]"},
        pool_overrides={"af3": "mean"},
        aggregation="weighted_sum",
        weights={"af3": 2.0},
    )
    assert overridden.models["af3"].metric == "AF3.iptm[A,B] + AF3.iptm[C,D]"
    assert overridden.models["af3"].pool == "mean"
    assert overridden.ensemble.aggregation == "weighted_sum"

    with pytest.raises(ValueError):
        ModelMetricSpec(name="af3", source="af3", metric="iptm", pool="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ranking_config_from_dict({"ensemble": {"weights": {"af3": -1.0}}})
