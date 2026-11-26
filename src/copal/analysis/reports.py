"""Build benchmark tables and ranked Excel workbooks."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr

from copal.analysis.chem_sim import mcs_similarity_smiles
from copal.analysis.normalization import SMILES_COL, normalize_token
from copal.analysis.ranking import (
    MODEL_NAME_MAP,
    RANKING_MODELS_ORDER,
    display_name_for_model,
)


def get_openpyxl() -> tuple[Any, Any]:
    """Lazy import of openpyxl and PatternFill for Excel output with highlighting."""
    try:
        import openpyxl
        from openpyxl.styles import PatternFill
    except ImportError as exc:
        raise RuntimeError("openpyxl is required for Excel outputs.") from exc
    return openpyxl, PatternFill


def compute_avg_agreement_all(
    group: pd.DataFrame, rank_cols: list[str]
) -> float:
    """Average Kendall tau over all pairs of rank columns in group."""
    n = len(rank_cols)
    if n < 2:
        return float("nan")
    agreements: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            tau, _ = kendalltau(group[rank_cols[i]], group[rank_cols[j]])
            agreements.append(float(tau))
    return float(np.mean(agreements)) if agreements else float("nan")


def build_true_rank_lookup(
    labels_df: pd.DataFrame,
    rankings_df: pd.DataFrame,
    ensemble_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build LuxR_name x model_name -> true_rank (rank of true AHL) lookup."""
    valid = labels_df[labels_df["true_ahl_id"].notna()][
        ["LuxR_name", "true_ahl_id"]
    ].drop_duplicates().copy()
    valid["luxr_ahl"] = valid["LuxR_name"] + "_" + valid["true_ahl_id"]

    single_true = rankings_df.merge(
        valid[["LuxR_name", "luxr_ahl"]], on="luxr_ahl", how="inner"
    )[["LuxR_name", "model", "rank"]].copy()
    single_true["model_name"] = single_true["model"].map(display_name_for_model)
    single_true = single_true[single_true["model_name"].notna()][
        ["LuxR_name", "model_name", "rank"]
    ]
    single_true = single_true.rename(columns={"rank": "true_rank"})

    ensemble_true = ensemble_df.merge(
        valid[["LuxR_name", "luxr_ahl"]], on="luxr_ahl", how="inner"
    )[["LuxR_name", "ensemble_rank"]].copy()
    ensemble_true["model_name"] = "Ensemble"
    ensemble_true = ensemble_true.rename(columns={"ensemble_rank": "true_rank"})

    return pd.concat([single_true, ensemble_true], ignore_index=True)


def build_ranking_performance(
    subset_labels: pd.DataFrame,
    true_rank_lookup: pd.DataFrame,
) -> pd.DataFrame:
    """One row per LuxR_name with columns AF3, Boltz2, ... Ensemble = true rank of true AHL."""
    out = subset_labels[["LuxR_name"]].drop_duplicates().copy()
    extra_models = [
        m
        for m in sorted(true_rank_lookup["model_name"].dropna().unique())
        if m not in RANKING_MODELS_ORDER
    ]
    model_order = [*RANKING_MODELS_ORDER[:-1], *extra_models, "Ensemble"]
    for model_name in model_order:
        model_part = true_rank_lookup[
            true_rank_lookup["model_name"] == model_name
        ][["LuxR_name", "true_rank"]].copy()
        model_part = model_part.rename(columns={"true_rank": model_name})
        out = out.merge(model_part, on="LuxR_name", how="left")
    return out.sort_values("LuxR_name").reset_index(drop=True)


def build_acyl_moiety(
    subset_labels: pd.DataFrame,
    ligands_df: pd.DataFrame,
    true_rank_lookup: pd.DataFrame,
    rank_model_name: str = "Ensemble",
) -> pd.DataFrame:
    """Per-LuxR model true rank broken down by subcategory (Short, Medium, Long, Atypical)."""
    model_true = true_rank_lookup[
        true_rank_lookup["model_name"] == rank_model_name
    ][["LuxR_name", "true_rank"]].rename(columns={"true_rank": "All"})

    meta = subset_labels.merge(
        ligands_df[["AHLid", "subcategory"]],
        left_on="true_ahl_id",
        right_on="AHLid",
        how="left",
    )[["LuxR_name", "subcategory"]]

    out = subset_labels[["LuxR_name"]].drop_duplicates().merge(
        model_true, on="LuxR_name", how="left"
    )
    out = out.merge(meta, on="LuxR_name", how="left")

    for sub in ["Short", "Medium", "Long", "Atypical"]:
        out[sub] = np.where(out["subcategory"] == sub, out["All"], np.nan)
    out = out[["LuxR_name", "All", "Short", "Medium", "Long", "Atypical"]]
    return out.sort_values("LuxR_name").reset_index(drop=True)


def build_chemical_similarity(
    subset_labels: pd.DataFrame,
    ensemble_df: pd.DataFrame,
    ligands_df: pd.DataFrame,
    sim_table: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Max chemical similarity to true AHL in top-1/3/5/6 ensemble predictions per LuxR.

    If ``sim_table`` is provided (square AHLid-indexed DataFrame, e.g. produced
    by ``copal sim-matrix``), scores come from O(1) lookup. Otherwise falls
    back to on-the-fly ``mcs_similarity_smiles`` (the historical baseline
    using bondCompare=CompareOrder).
    """
    true_by_luxr = subset_labels[["LuxR_name", "true_ahl_id"]].drop_duplicates()

    top1 = ensemble_df[ensemble_df["ensemble_rank"] <= 1][["luxr", "ahl"]].copy()
    top3 = ensemble_df[ensemble_df["ensemble_rank"] <= 3][["luxr", "ahl"]].copy()
    top5 = ensemble_df[ensemble_df["ensemble_rank"] <= 5][["luxr", "ahl"]].copy()
    top6 = ensemble_df[ensemble_df["ensemble_rank"] <= 6][["luxr", "ahl"]].copy()

    if sim_table is not None:
        def sim_score(a_id: str, b_id: str) -> float:
            try:
                return float(sim_table.loc[a_id, b_id])
            except KeyError:
                return float("nan")
    else:
        ahl_to_smiles = dict(zip(ligands_df["AHLid"], ligands_df[SMILES_COL], strict=True))

        def sim_score(a_id: str, b_id: str) -> float:
            sa = ahl_to_smiles.get(a_id)
            sb = ahl_to_smiles.get(b_id)
            if not isinstance(sa, str) or not isinstance(sb, str):
                return float("nan")
            return mcs_similarity_smiles(sa, sb)

    def max_mcs_for_luxr(
        luxr: str, true_ahl: str | None, topk_df: pd.DataFrame
    ) -> float:
        if true_ahl is None:
            return float("nan")
        scores: list[float] = []
        for pred in topk_df[topk_df["luxr"] == luxr]["ahl"].tolist():
            score = sim_score(normalize_token(pred), true_ahl)
            if pd.notna(score):
                scores.append(float(score))
        return float(max(scores)) if scores else float("nan")

    recs = []
    for row in true_by_luxr.itertuples(index=False):
        recs.append(
            {
                "LuxR_name": row.LuxR_name,
                "Top 1": max_mcs_for_luxr(row.LuxR_name, row.true_ahl_id, top1),
                "Top 3": max_mcs_for_luxr(row.LuxR_name, row.true_ahl_id, top3),
                "Top 5": max_mcs_for_luxr(row.LuxR_name, row.true_ahl_id, top5),
                "Top 6": max_mcs_for_luxr(row.LuxR_name, row.true_ahl_id, top6),
            }
        )
    return pd.DataFrame(
        recs, columns=["LuxR_name", "Top 1", "Top 3", "Top 5", "Top 6"]
    ).sort_values("LuxR_name").reset_index(drop=True)


def build_mpkt(
    subset_labels: pd.DataFrame,
    rankings_df: pd.DataFrame,
    ensemble_true_rank: pd.DataFrame,
) -> pd.DataFrame:
    """Mean pairwise Kendall tau across models and ensemble true AHL rank per LuxR."""
    rank_pivot = (
        rankings_df.pivot_table(
            index=["luxr", "ahl"], columns="model", values="rank", aggfunc="first"
        )
        .reset_index()
        .copy()
    )
    canonical_cols = [m for m in MODEL_NAME_MAP if m in rank_pivot.columns]
    extra_cols = [
        c for c in rank_pivot.columns if c not in {"luxr", "ahl", *MODEL_NAME_MAP}
    ]
    model_rank_cols = canonical_cols + extra_cols
    recs = []
    for luxr, group in rank_pivot.groupby("luxr"):
        mpkt = compute_avg_agreement_all(group, model_rank_cols)
        recs.append({"LuxR_name": luxr, "mpKT": mpkt})
    mpkt_df = pd.DataFrame(recs, columns=["LuxR_name", "mpKT"])
    mpkt_df = subset_labels[["LuxR_name"]].drop_duplicates().merge(
        mpkt_df, on="LuxR_name", how="left"
    )
    out = mpkt_df.merge(ensemble_true_rank, on="LuxR_name", how="left")
    out = out.rename(columns={"true_rank": "Ensemble True AHL Ranking"})
    return out[
        ["LuxR_name", "mpKT", "Ensemble True AHL Ranking"]
    ].sort_values("LuxR_name").reset_index(drop=True)


def build_full_rankings(
    labels_df: pd.DataFrame,
    rankings_df: pd.DataFrame,
    ensemble_df: pd.DataFrame,
    ligands_df: pd.DataFrame,
) -> pd.DataFrame:
    """Full pivot: LuxR x model x AHL rank, with metadata (split, confidence, true AHL info)."""
    ligand_order = ligands_df["AHLid"].dropna().astype(str).tolist()

    single = rankings_df[["luxr", "model", "ahl", "rank"]].copy()
    single["model_name"] = single["model"].map(display_name_for_model)
    single = single[single["model_name"].notna()][
        ["luxr", "model_name", "ahl", "rank"]
    ]

    ensemble_part = ensemble_df[["luxr", "ahl", "ensemble_rank"]].copy()
    ensemble_part["model_name"] = "Ensemble"
    ensemble_part = ensemble_part.rename(columns={"ensemble_rank": "rank"})[
        ["luxr", "model_name", "ahl", "rank"]
    ]

    stacked = pd.concat([single, ensemble_part], ignore_index=True)
    pivot = (
        stacked.pivot_table(
            index=["luxr", "model_name"], columns="ahl", values="rank", aggfunc="first"
        )
        .reset_index()
        .rename(columns={"luxr": "LuxR_name"})
    )

    meta = labels_df.merge(
        ligands_df[["AHLid", "abbreviation", "subcategory"]],
        left_on="true_ahl_id",
        right_on="AHLid",
        how="left",
    )
    # Coalesce ligand-table abbreviation with label-table true_ahl_abbrev so
    # full_rankings.csv has a single unambiguous `true_ahl_abbrev` column.
    if "true_ahl_abbrev" in meta.columns:
        meta["true_ahl_abbrev"] = meta["abbreviation"].combine_first(meta["true_ahl_abbrev"])
    else:
        meta["true_ahl_abbrev"] = meta["abbreviation"]
    meta = meta.rename(columns={"subcategory": "true_ahl_subcategory"})
    meta = meta[
        [
            "LuxR_name",
            "split",
            "confidence",
            "true_ahl_id",
            "true_ahl_abbrev",
            "true_ahl_subcategory",
        ]
    ].drop_duplicates()

    out = meta.merge(pivot, on="LuxR_name", how="inner")
    for lig in ligand_order:
        if lig not in out.columns:
            out[lig] = np.nan

    model_order_map = {name: i for i, name in enumerate(RANKING_MODELS_ORDER)}
    out["__model_order"] = out["model_name"].map(model_order_map).fillna(999)
    out = out.sort_values(
        ["LuxR_name", "split", "confidence", "__model_order", "model_name"]
    ).drop(columns="__model_order")

    ordered_cols = [
        "LuxR_name",
        "split",
        "confidence",
        "model_name",
        "true_ahl_id",
        "true_ahl_abbrev",
        "true_ahl_subcategory",
    ] + ligand_order
    return out[ordered_cols].reset_index(drop=True)


def _resolve_score_col(model_df: pd.DataFrame, model_key: str) -> str:
    """Choose the numeric score column for a per-model DataFrame."""
    if "score" in model_df.columns and model_df["score"].notna().any():
        return "score"
    legacy = "iptm" if model_key != "boltz2affinity" else "affinity_probability_binary"
    if legacy in model_df.columns:
        return legacy
    raise KeyError(
        f"Could not find 'score' or {legacy!r} column for model {model_key!r}."
    )


def build_ranked_excel(
    model_key: str | None,
    rankings_df: pd.DataFrame,
    ensemble_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    ligands_df: pd.DataFrame,
    mpkt_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """
    Write a per-model ranked Excel file with 3 rows per LuxR:
      Row 1: rank_K = AHLid at position K (sorted by tie-aware rank, then AHLid)
      Row 2: rank_K = abbreviation of AHLid at position K
      Row 3: rank_K = score of AHLid at position K
    Cells in the column matching the true AHL are highlighted yellow.
    `true_ahl_id_ranking` records the tie-aware rank (matching per_model_rankings /
    ensemble_rankings), while `n_ranks` adapts dynamically to the ligand pool size.

    model_key: lowercase model name ("af3", "boltz2", etc.) or None for Ensemble.
    """
    openpyxl, PatternFill = get_openpyxl()
    yellow_fill = PatternFill(start_color="FFFF00", end_color="FFFF00", fill_type="solid")
    mpkt_orange_fill = PatternFill(start_color="FFA500", end_color="FFA500", fill_type="solid")
    mpkt_green_fill = PatternFill(start_color="92D050", end_color="92D050", fill_type="solid")

    ahl_to_abbrev = dict(zip(ligands_df["AHLid"], ligands_df["abbreviation"], strict=True))

    if model_key is None:
        score_col = "ensemble_score"
        rank_col = "ensemble_rank"
        model_df = ensemble_df.copy()
        model_df["luxr"] = model_df["luxr"].apply(normalize_token)
        model_df["ahl"] = model_df["ahl"].apply(normalize_token)
    else:
        rank_col = "rank"
        model_df = rankings_df[rankings_df["model"] == model_key].copy()
        score_col = _resolve_score_col(model_df, model_key)

    mpkt_lookup = dict(zip(mpkt_df["LuxR_name"], mpkt_df["mpKT"], strict=True))

    labels_meta = labels_df[
        ["LuxR_name", "split", "confidence", "true_ahl_id", "true_ahl_abbrev"]
    ].drop_duplicates(subset=["LuxR_name"]).copy()
    labels_meta = labels_meta.merge(
        ligands_df[["AHLid", "subcategory"]],
        left_on="true_ahl_id",
        right_on="AHLid",
        how="left",
    ).rename(columns={"subcategory": "true_ahl_subcategory"})
    labels_meta = labels_meta.sort_values("LuxR_name").reset_index(drop=True)

    max_per_luxr = int(model_df.groupby("luxr")["ahl"].nunique().max()) if not model_df.empty else 0
    n_ranks = max(len(ligands_df), max_per_luxr)

    meta_cols = [
        "LuxR_name", "split", "confidence", "true_ahl_id",
        "true_ahl_abbrev", "true_ahl_subcategory", "mpKT",
        "true_ahl_id_ranking",
    ]
    rank_cols = [f"rank_{k}" for k in range(1, n_ranks + 1)]
    all_cols = meta_cols + rank_cols

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(all_cols)

    for _, lrow in labels_meta.iterrows():
        luxr = lrow["LuxR_name"]
        true_ahl = lrow["true_ahl_id"]
        if pd.isna(true_ahl):
            true_ahl = None
        mpkt_val = mpkt_lookup.get(luxr, float("nan"))
        # Deterministic tie ordering: sort by rank, then AHLid.
        ldf = model_df[model_df["luxr"] == luxr].sort_values([rank_col, "ahl"])
        sorted_ahls = ldf["ahl"].tolist()[:n_ranks]
        sorted_scores = ldf[score_col].tolist()[:n_ranks]
        sorted_ranks = ldf[rank_col].tolist()[:n_ranks]

        while len(sorted_ahls) < n_ranks:
            sorted_ahls.append(None)
            sorted_scores.append(None)
            sorted_ranks.append(None)

        true_col_pos: int | None = None
        true_rank_val: float | int | None = None
        if true_ahl is not None:
            try:
                idx = sorted_ahls.index(true_ahl)
                true_col_pos = idx + 1  # 1-indexed column offset
                raw_rank = sorted_ranks[idx]
                if raw_rank is not None and not (isinstance(raw_rank, float) and math.isnan(raw_rank)):
                    true_rank_val = int(raw_rank) if float(raw_rank).is_integer() else float(raw_rank)
            except ValueError:
                true_col_pos = None

        meta_vals = [
            luxr,
            lrow["split"],
            lrow["confidence"],
            true_ahl,
            lrow["true_ahl_abbrev"],
            lrow.get("true_ahl_subcategory", None),
            mpkt_val,
            true_rank_val,
        ]

        row1 = meta_vals + sorted_ahls
        row2 = meta_vals + [
            ahl_to_abbrev.get(a, "") if a is not None else None for a in sorted_ahls
        ]
        row3 = meta_vals + sorted_scores

        for row_vals in [row1, row2, row3]:
            ws.append(row_vals)

        current_row = ws.max_row
        mpkt_col_idx = meta_cols.index("mpKT") + 1
        if mpkt_val is not None and not (isinstance(mpkt_val, float) and math.isnan(mpkt_val)):
            fill = mpkt_orange_fill if mpkt_val < 0.3 else mpkt_green_fill
            for r in [current_row - 2, current_row - 1, current_row]:
                ws.cell(row=r, column=mpkt_col_idx).fill = fill

        if true_col_pos is not None:
            col_idx = len(meta_cols) + true_col_pos
            for r in [current_row - 2, current_row - 1, current_row]:
                ws.cell(row=r, column=col_idx).fill = yellow_fill

        ws.append([])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    print(f"Wrote {out_path}")


def build_mpkt_correlation_test(mpkt_df: pd.DataFrame, out_path: Path) -> None:
    """Compute Spearman, Pearson, and Kendall correlations between mpKT and ensemble ranking."""
    df = mpkt_df.dropna(subset=["mpKT", "Ensemble True AHL Ranking"]).copy()
    if len(df) < 3:
        return
    x = df["mpKT"].values
    y = df["Ensemble True AHL Ranking"].values
    sp_r, sp_p = spearmanr(x, y)
    pe_r, pe_p = pearsonr(x, y)
    kt_tau, kt_p = kendalltau(x, y)
    results = pd.DataFrame([
        {"test": "spearman", "statistic": sp_r, "pvalue": sp_p, "n": len(df)},
        {"test": "pearson", "statistic": pe_r, "pvalue": pe_p, "n": len(df)},
        {"test": "kendall_tau", "statistic": kt_tau, "pvalue": kt_p, "n": len(df)},
    ])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_path, index=False)
    print(f"Wrote {out_path}")


def build_mpkt_quartile_top6_success(mpkt_df: pd.DataFrame) -> pd.DataFrame:
    """Per mpKT quartile: n, top1/top3/top5/top6 success rates."""
    cols = [
        "mpkt_quartile", "quartile_min", "quartile_max", "quartile_center", "n",
        "top1_success_rate", "top3_success_rate", "top5_success_rate", "top6_success_rate",
    ]
    df = mpkt_df.dropna(subset=["mpKT", "Ensemble True AHL Ranking"]).copy()
    if df.empty:
        return pd.DataFrame(columns=cols)
    labels = ["Q1", "Q2", "Q3", "Q4"]
    try:
        df["mpkt_quartile"] = pd.qcut(
            df["mpKT"], q=4, labels=labels, duplicates="drop"
        )
    except ValueError:
        return pd.DataFrame(columns=cols)

    recs = []
    for quartile in df["mpkt_quartile"].dropna().unique():
        qdf = df[df["mpkt_quartile"] == quartile]
        recs.append(
            {
                "mpkt_quartile": str(quartile),
                "quartile_min": qdf["mpKT"].min(),
                "quartile_max": qdf["mpKT"].max(),
                "quartile_center": (qdf["mpKT"].min() + qdf["mpKT"].max()) / 2,
                "n": int(len(qdf)),
                "top1_success_rate": float(
                    (qdf["Ensemble True AHL Ranking"] <= 1).mean()
                ),
                "top3_success_rate": float(
                    (qdf["Ensemble True AHL Ranking"] <= 3).mean()
                ),
                "top5_success_rate": float(
                    (qdf["Ensemble True AHL Ranking"] <= 5).mean()
                ),
                "top6_success_rate": float(
                    (qdf["Ensemble True AHL Ranking"] <= 6).mean()
                ),
            }
        )
    return pd.DataFrame(recs).sort_values("mpkt_quartile").reset_index(drop=True)


SCORE_COL_BY_MODEL: dict[str, str] = {
    "AF3": "iptm",
    "Boltz2": "iptm",
    "Boltz2Affinity": "affinity_probability_binary",
    "RF3": "iptm",
}


def build_score_vs_true_rank(
    subset_labels: pd.DataFrame,
    rankings_df: pd.DataFrame,
    model_name: str,
) -> pd.DataFrame:
    """Per-LuxR (mean model score over the top-6 AHLs, rank of true AHL) for one model."""
    inv = {v: k for k, v in MODEL_NAME_MAP.items()}
    model_key = inv.get(model_name, model_name.lower())
    model_rows = rankings_df[rankings_df["model"] == model_key]

    default_label = SCORE_COL_BY_MODEL.get(model_name, "score")
    if default_label in model_rows.columns and model_rows[default_label].notna().any():
        source_col = default_label
    elif "score" in model_rows.columns:
        source_col = "score"
    else:
        source_col = default_label
    mean_col = f"mean_top6_{default_label}"

    means = (
        model_rows[model_rows["rank"] <= 6]
        .groupby("luxr")[source_col]
        .mean()
        .rename(mean_col)
        .reset_index()
        .rename(columns={"luxr": "LuxR_name"})
    )

    valid = subset_labels[subset_labels["true_ahl_id"].notna()][
        ["LuxR_name", "true_ahl_id"]
    ].drop_duplicates().copy()
    valid["luxr_ahl"] = valid["LuxR_name"] + "_" + valid["true_ahl_id"]
    true_rank = (
        model_rows[["luxr_ahl", "rank"]]
        .merge(valid[["LuxR_name", "luxr_ahl"]], on="luxr_ahl", how="inner")
        [["LuxR_name", "rank"]]
        .rename(columns={"rank": "True AHL Ranking"})
    )

    all_luxrs = subset_labels[["LuxR_name"]].drop_duplicates()
    out = (
        all_luxrs
        .merge(means, on="LuxR_name", how="left")
        .merge(true_rank, on="LuxR_name", how="left")
    )
    return out[["LuxR_name", mean_col, "True AHL Ranking"]].sort_values(
        "LuxR_name"
    ).reset_index(drop=True)


def build_score_vs_rank_correlation(
    tables: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Per-model Spearman / Pearson / Kendall between mean-top6 score and True AHL Ranking."""
    recs = []
    for model_name, df in tables.items():
        mean_col = f"mean_top6_{SCORE_COL_BY_MODEL.get(model_name, 'score')}"
        sub = df.dropna(subset=[mean_col, "True AHL Ranking"])
        n = len(sub)
        rec = {
            "model": model_name, "score_col": mean_col, "n": n,
            "spearman_r": float("nan"), "spearman_p": float("nan"),
            "pearson_r": float("nan"), "pearson_p": float("nan"),
            "kendall_tau": float("nan"), "kendall_p": float("nan"),
        }
        if n >= 3:
            x = sub[mean_col].astype(float).values
            y = sub["True AHL Ranking"].astype(float).values
            sp_r, sp_p = spearmanr(x, y)
            pe_r, pe_p = pearsonr(x, y)
            kt_tau, kt_p = kendalltau(x, y)
            rec.update({
                "spearman_r": float(sp_r), "spearman_p": float(sp_p),
                "pearson_r": float(pe_r), "pearson_p": float(pe_p),
                "kendall_tau": float(kt_tau), "kendall_p": float(kt_p),
            })
        recs.append(rec)
    return pd.DataFrame(recs)


def build_ablation_summary(ablation_table: pd.DataFrame) -> pd.DataFrame:
    """Summarize ablation by num_models: mean/std/min/max of top-1/3/5/6 success rate, N."""
    df = ablation_table.copy()
    if df.empty:
        return pd.DataFrame()
    included_cols = [c for c in df.columns if c.endswith(" included")]
    df["num_models"] = df[included_cols].astype(int).sum(axis=1)
    recs = []
    for num_models, mdf in df.groupby("num_models"):
        recs.append(
            {
                "num_models": num_models,
                "top 6 success rate": mdf["top 6 success rate"].mean(),
                "top 6 success rate std": mdf["top 6 success rate"].std(),
                "top 6 success rate min": mdf["top 6 success rate"].min(),
                "top 6 success rate max": mdf["top 6 success rate"].max(),
                "top 5 success rate": mdf["top 5 success rate"].mean(),
                "top 5 success rate std": mdf["top 5 success rate"].std(),
                "top 5 success rate min": mdf["top 5 success rate"].min(),
                "top 5 success rate max": mdf["top 5 success rate"].max(),
                "top 3 success rate":     mdf["top 3 success rate"].mean(),
                "top 3 success rate std": mdf["top 3 success rate"].std(),
                "top 3 success rate min": mdf["top 3 success rate"].min(),
                "top 3 success rate max": mdf["top 3 success rate"].max(),
                "top 1 success rate":     mdf["top 1 success rate"].mean(),
                "top 1 success rate std": mdf["top 1 success rate"].std(),
                "top 1 success rate min": mdf["top 1 success rate"].min(),
                "top 1 success rate max": mdf["top 1 success rate"].max(),
                "N": int(mdf.shape[0]),
            }
        )
    return pd.DataFrame(recs).sort_values("num_models").reset_index(drop=True)


def write_results_csv(df: pd.DataFrame, out_path: Path) -> None:
    """Write df to out_path, creating parent dirs as needed."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
