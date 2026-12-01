"""Compute COPAL per-model and ensemble rankings."""
from __future__ import annotations

import json
from collections.abc import Mapping
from itertools import combinations
from pathlib import Path

import pandas as pd

from copal.analysis.metrics import (
    AGGREGATIONS,
    DEFAULT_AGGREGATION,
    DEFAULT_RRF_K,
    RankingConfig,
    default_ranking_config,
    evaluate_metric_expression,
)

MODEL_NAME_MAP = {
    "af3": "AF3",
    "boltz2": "Boltz2",
    "boltz2affinity": "Boltz2Affinity",
    "rf3": "RF3",
}
RANKING_MODELS_ORDER = ["AF3", "Boltz2", "Boltz2Affinity", "RF3", "Ensemble"]
PROCESSED_CSV_NAME = "predictions.csv"
RANKINGS_CSV_NAME = "per_model_rankings.csv"
ENSEMBLE_CSV_NAME = "ensemble_rankings.csv"
DONE_PAIRS_NAME = "done_pairs.json"


def display_name_for_model(model_key: str) -> str:
    """Map a lowercase model track key to its canonical display name."""
    return MODEL_NAME_MAP.get(model_key.lower(), model_key)


def make_ranking(
    df: pd.DataFrame,
    col: str,
    ascending: bool = True,
    pool: str = "max",
    expected_ligand_count: int = 58,
) -> pd.DataFrame:
    """Rank luxr_ahl by col (after grouping by luxr_ahl and aggregating with pool).

    Guards against partial inputs by requiring exactly `expected_ligand_count`
    unique (luxr, ligand) pairs per receptor — defaults to 58 (the paper
    benchmark) but can be set to whatever the ligands CSV provides.
    """
    if col not in df.columns:
        raise ValueError(f"Column {col} not found in DataFrame")
    df = df.dropna(subset=[col])
    df = (
        df.groupby("luxr_ahl")
        .agg({col: pool, **{k: "first" for k in df.columns if k not in [col, "luxr_ahl"]}})
        .reset_index()
    )
    if df.luxr_ahl.nunique() != expected_ligand_count:
        raise ValueError(
            f"DataFrame contains {df.luxr_ahl.nunique()} unique luxr_ahl pairs, "
            f"expected {expected_ligand_count}"
        )
    if df[col].isna().any():
        raise ValueError(f"Column {col} contains NaN values")
    df = df.sort_values([col, "luxr_ahl"], ascending=[ascending, True])
    # Ties at the per-model score level (e.g. exact ipTM ties) get the same
    # rank rather than a row-order-dependent break. This makes downstream
    # aggregation reproducible under input row reorderings.
    df["rank"] = df[col].rank(ascending=ascending, method="min")
    return df


def compute_all_rankings(
    all_df: pd.DataFrame,
    expected_ligand_count: int = 58,
    ranking_config: RankingConfig | None = None,
) -> pd.DataFrame:
    """Produce per-model rankings according to `ranking_config` (defaults to paper metrics).

    Only ranks receptors that have a complete set of ligand predictions
    (`expected_ligand_count` unique luxr_ahl pairs) — this is the
    "all predictions present" guard. Set to the number of ligands in
    your ligands CSV.
    """
    cfg = ranking_config if ranking_config is not None else default_ranking_config()
    model_col = all_df["model"].astype(str).str.strip().str.lower()

    rankings: list[pd.DataFrame] = []
    for track_name, spec in cfg.models.items():
        mdf = all_df[model_col == spec.source.lower()].copy()
        if mdf.empty:
            continue
        mdf["score"] = evaluate_metric_expression(mdf, spec.metric, source_model=spec.source)
        mdf["model"] = track_name

        # Preserve legacy iptm / affinity_probability_binary columns alongside `score`
        # when using standard metrics so downstream scripts remain compatible.
        extra_col: str | None = None
        if spec.metric.strip() == "iptm":
            extra_col = "iptm"
        elif spec.metric.strip() in {"affinity_probability_binary", "binding_affinity_probability"}:
            extra_col = "affinity_probability_binary"

        for _, ldf in mdf.groupby("luxr"):
            if ldf.luxr_ahl.nunique() != expected_ligand_count:
                continue
            ranked_ldf = make_ranking(
                ldf,
                "score",
                ascending=not spec.higher_is_better,
                pool=spec.pool,
                expected_ligand_count=expected_ligand_count,
            )
            if extra_col is not None:
                ranked_ldf[extra_col] = ranked_ldf["score"]
            cols = ["rank", "luxr", "luxr_ahl", "ahl", "model", "score"]
            if extra_col is not None:
                cols.append(extra_col)
            rankings.append(ranked_ldf[cols])

    if not rankings:
        raise RuntimeError(
            f"No rankings were produced. Every receptor had fewer than "
            f"{expected_ligand_count} unique luxr_ahl pairs — either the inference "
            f"is incomplete, or pass --expected-ligand-count to match your "
            f"actual ligand set."
        )
    return pd.concat(rankings, ignore_index=True)


def make_ensemble_ranking(
    rankings_df: pd.DataFrame,
    models_to_include: list[str] | tuple[str, ...],
    aggregation: str = DEFAULT_AGGREGATION,
    rrf_k: int = DEFAULT_RRF_K,
    weights: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Aggregate per-model ranks into an ensemble rank per (luxr, luxr_ahl).

    Strictly rank-based aggregations (no fitting):
      * ``rrf``          — Reciprocal Rank Fusion: ``sum_m 1 / (k + rank_m)``
      * ``weighted_rrf`` — Weighted RRF: ``sum_m w_m / (k + rank_m)``
      * ``weighted_sum`` — Weighted rank sum: ``sum_m w_m * rank_m``
      * ``sum`` / ``mean`` / ``median`` / ``min`` / ``max`` — standard reductions
                           over per-model ranks.

    For RRF variants, higher score = better (descending). For rank reductions,
    lower score = better (ascending). Ties share the better rank (``method="min"``),
    ensuring invariance under input row reorderings.
    """
    if aggregation not in AGGREGATIONS:
        raise ValueError(
            f"Unknown aggregation {aggregation!r}; expected one of {AGGREGATIONS}"
        )
    include_lower = [str(m).strip().lower() for m in models_to_include]
    df = rankings_df[rankings_df.model.astype(str).str.lower().isin(include_lower)].copy()
    if df.empty:
        return pd.DataFrame(columns=["luxr_ahl", "ensemble_rank", "ensemble_score"])

    weight_map = {str(k).strip().lower(): float(v) for k, v in (weights or {}).items()}
    df["_weight"] = df["model"].astype(str).str.lower().map(lambda m: weight_map.get(m, 1.0))

    if aggregation in {"rrf", "weighted_rrf"}:
        w = df["_weight"] if aggregation == "weighted_rrf" else 1.0
        df["_score"] = w / (rrf_k + df["rank"].astype(float))
        agg = (
            df.groupby(["luxr", "luxr_ahl"], as_index=False)["_score"].sum()
            .rename(columns={"_score": "ensemble_score"})
        )
        agg["ensemble_rank"] = agg.groupby("luxr")["ensemble_score"].rank(
            ascending=False, method="min"
        )
    elif aggregation == "weighted_sum":
        df["_score"] = df["_weight"] * df["rank"].astype(float)
        agg = (
            df.groupby(["luxr", "luxr_ahl"], as_index=False)["_score"].sum()
            .rename(columns={"_score": "ensemble_score"})
        )
        agg["ensemble_rank"] = agg.groupby("luxr")["ensemble_score"].rank(
            ascending=True, method="min"
        )
    else:
        agg = (
            df.groupby(["luxr", "luxr_ahl"], as_index=False)["rank"]
            .agg(aggregation)
            .rename(columns={"rank": "ensemble_score"})
        )
        agg["ensemble_rank"] = agg.groupby("luxr")["ensemble_score"].rank(
            ascending=True, method="min"
        )

    return agg[["luxr_ahl", "ensemble_rank", "ensemble_score"]]


def get_true_ahl_ranking(
    labels_df: pd.DataFrame, ensemble_df: pd.DataFrame
) -> pd.DataFrame:
    """For each label row, attach the ensemble rank of the true AHL (luxr + true_ahl_id)."""
    recs = []
    for _, row in labels_df.iterrows():
        luxr_ahl = f"{row['luxr']}_{row['true_ahl_id']}"
        ranking = ensemble_df[ensemble_df.luxr_ahl == luxr_ahl]
        if ranking.empty:
            continue
        recs.append({"true_pred_ranking": ranking["ensemble_rank"].values[0], **row.to_dict()})
    return pd.DataFrame(recs)


def _ablation_flag_col(model_key: str) -> str:
    if model_key == "boltz2affinity":
        return "boltz2 affinity included"
    return f"{model_key} included"


def build_ablation_table(
    rankings_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    aggregation: str = DEFAULT_AGGREGATION,
    rrf_k: int = DEFAULT_RRF_K,
    weights: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Compute top-1/3/5/6 success rates for all non-empty subsets of models present in `rankings_df`."""
    present_set = set(rankings_df["model"].astype(str).str.lower().unique())
    canonical = ["af3", "boltz2", "boltz2affinity", "rf3"]
    all_models = [m for m in canonical if m in present_set] + sorted(
        present_set - set(canonical)
    )
    flag_cols = [_ablation_flag_col(m) for m in all_models]
    empty_cols = [
        "top 5 success rate",
        "top 6 success rate",
        "top 3 success rate",
        "top 1 success rate",
        *flag_cols,
    ]

    model_combos: list[list[str]] = []
    for r in range(1, len(all_models) + 1):
        for combo in combinations(all_models, r):
            model_combos.append(list(combo))

    results = []
    for combo in model_combos:
        ens = make_ensemble_ranking(
            rankings_df, combo, aggregation=aggregation, rrf_k=rrf_k, weights=weights
        )
        true_ranks = get_true_ahl_ranking(ablation_df, ens)
        if true_ranks.empty:
            continue
        row: dict[str, object] = {
            "top 5 success rate": (true_ranks.true_pred_ranking <= 5).mean(),
            "top 6 success rate": (true_ranks.true_pred_ranking <= 6).mean(),
            "top 3 success rate": (true_ranks.true_pred_ranking <= 3).mean(),
            "top 1 success rate": (true_ranks.true_pred_ranking <= 1).mean(),
        }
        for model_key, col in zip(all_models, flag_cols, strict=True):
            row[col] = model_key in combo
        results.append(row)
    if not results:
        return pd.DataFrame(columns=empty_cols)
    return (
        pd.DataFrame(results)
        .sort_values("top 6 success rate", ascending=False)
        .reset_index(drop=True)
    )


def build_done_dict(all_df: pd.DataFrame) -> dict[str, list[str]]:
    """Build luxr_ahl -> list of completed model names for done_pairs.json."""
    done_dict: dict[str, list[str]] = {}
    if "affinity_probability_binary" in all_df.columns:
        affinity_pairs = set(
            all_df[
                (all_df.model == "boltz2affinity")
                & (all_df.affinity_probability_binary.notna())
            ]["luxr_ahl"]
            .str.upper()
            .unique()
        )
    else:
        affinity_pairs = set()

    for luxr_ahl, model in all_df[["luxr_ahl", "model"]].drop_duplicates().values:
        luxr_ahl_upper = str(luxr_ahl).upper()
        done_dict.setdefault(luxr_ahl_upper, [])
        if model == "boltz2affinity" and luxr_ahl_upper not in affinity_pairs:
            continue
        done_dict[luxr_ahl_upper].append(str(model))
    return done_dict


def load_labels_with_true(labels_path: Path) -> pd.DataFrame:
    """Load labels CSV and filter to rows with known true_ahl_id (not unknown/pending)."""
    labels = pd.read_csv(labels_path)
    if "luxr" not in labels.columns and "refahl_id" in labels.columns:
        labels["luxr"] = labels["refahl_id"].astype(str).str.upper().str.strip()
    labels_with_true = labels[
        (labels.true_ahl_id != "unknown") & (labels.true_ahl_id != "pending")
    ].copy()
    return labels_with_true


def run_postprocess(
    processed_csv: Path,
    workflow_dir: Path,
    labels_path: Path | None = None,
    skip_rankings: bool = False,
    skip_ensemble: bool = False,
    skip_ablation: bool = False,
    skip_done_json: bool = False,
    expected_ligand_count: int = 58,
    aggregation: str = DEFAULT_AGGREGATION,
    rrf_k: int = DEFAULT_RRF_K,
    ranking_config: RankingConfig | None = None,
) -> None:
    """Read processed CSV, write rankings, ensemble, ablation table, and done JSON to workflow_dir."""
    workflow_dir.mkdir(parents=True, exist_ok=True)
    all_df = pd.read_csv(processed_csv)
    cfg = (
        ranking_config
        if ranking_config is not None
        else default_ranking_config(aggregation=aggregation, rrf_k=rrf_k)
    )
    effective_agg = cfg.ensemble.aggregation
    effective_rrf_k = cfg.ensemble.rrf_k

    all_rankings: pd.DataFrame | None = None
    if not skip_rankings:
        all_rankings = compute_all_rankings(
            all_df,
            expected_ligand_count=expected_ligand_count,
            ranking_config=cfg,
        )
        rankings_path = workflow_dir / RANKINGS_CSV_NAME
        all_rankings.to_csv(rankings_path, index=False)
        print(f"Wrote {rankings_path} ({len(all_rankings)} rows)")

    labels_with_true: pd.DataFrame | None = None
    if labels_path is not None and labels_path.exists():
        labels_with_true = load_labels_with_true(labels_path)
    elif labels_path is not None:
        print(
            f"Labels file not found at {labels_path}; ensemble/ablation metrics may be skipped."
        )

    if (not skip_ensemble) and all_rankings is not None:
        ensemble_rankings = make_ensemble_ranking(
            all_rankings,
            cfg.ensemble.include,
            aggregation=effective_agg,
            rrf_k=effective_rrf_k,
            weights=cfg.ensemble.weights,
        )
        ensemble_path = workflow_dir / ENSEMBLE_CSV_NAME
        ensemble_rankings.to_csv(ensemble_path, index=False)
        print(f"Wrote {ensemble_path} ({len(ensemble_rankings)} rows; aggregation={effective_agg})")

        if (not skip_ablation) and labels_with_true is not None:
            ablation_df = labels_with_true.copy()
            ablation_df = ablation_df[ablation_df.split == "RefAHL"].copy()
            ablation_df["refahl_confidence_rating"] = ablation_df[
                "refahl_confidence_rating"
            ].fillna(4)
            ablation_df = ablation_df[
                ablation_df.refahl_confidence_rating == 1.0
            ]
            ablation_df = ablation_df[
                ~(
                    ablation_df.luxr.str.endswith("SHORT")
                    | ablation_df.luxr.str.endswith("MED")
                    | ablation_df.luxr.str.endswith("LONG")
                    | ablation_df.luxr.str.endswith("CORRECT")
                )
            ]
            ablation_table = build_ablation_table(
                all_rankings,
                ablation_df,
                aggregation=effective_agg,
                rrf_k=effective_rrf_k,
                weights=cfg.ensemble.weights,
            )
            ablation_path = workflow_dir / "ablation_table.csv"
            ablation_table.to_csv(ablation_path, index=False)
            print(f"Wrote {ablation_path} ({len(ablation_table)} rows)")

    if not skip_done_json:
        done_dict = build_done_dict(all_df)
        done_path = workflow_dir / DONE_PAIRS_NAME
        with done_path.open("w") as fh:
            json.dump(done_dict, fh)
        print(f"Wrote {done_path} ({len(done_dict)} pairs)")
