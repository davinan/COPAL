"""Coordinate COPAL benchmark and label-free reporting."""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from copal.analysis.normalization import (
    _normalize_ensemble,
    _normalize_rankings,
    apply_global_suffix_exclusion,
    load_no_leakage_names,
    normalize_inputs,
)
from copal.analysis.ranking import (
    DEFAULT_AGGREGATION,
    DEFAULT_RRF_K,
    ENSEMBLE_CSV_NAME,
    MODEL_NAME_MAP,
    RANKINGS_CSV_NAME,
    build_ablation_table,
    make_ensemble_ranking,
)
from copal.analysis.reports import (
    SCORE_COL_BY_MODEL,
    build_ablation_summary,
    build_acyl_moiety,
    build_chemical_similarity,
    build_full_rankings,
    build_mpkt,
    build_mpkt_correlation_test,
    build_mpkt_quartile_top6_success,
    build_ranked_excel,
    build_ranking_performance,
    build_score_vs_rank_correlation,
    build_score_vs_true_rank,
    build_true_rank_lookup,
    compute_avg_agreement_all,
    write_results_csv,
)
from copal.analysis.sets import BenchmarkSet

log = logging.getLogger(__name__)


def load_inputs(
    input_dir: Path,
    ligands_path: Path,
    ablation_path: Path,
    labels_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load labels, rankings, ensemble, ligands, ablation from paths."""
    labels = pd.read_csv(labels_path)
    rankings = pd.read_csv(input_dir / RANKINGS_CSV_NAME)
    ensemble = pd.read_csv(input_dir / ENSEMBLE_CSV_NAME)
    ligands = pd.read_csv(ligands_path)
    print("Loading ablation table from", ablation_path)
    ablation = pd.read_csv(ablation_path)
    return labels, rankings, ensemble, ligands, ablation


def _derive_ensemble(
    rankings: pd.DataFrame,
    aggregation: str,
    rrf_k: int,
) -> pd.DataFrame:
    """Re-derive the ensemble ranking from per-model rankings with a custom aggregation."""
    models = sorted(set(rankings["model"]).intersection(MODEL_NAME_MAP.keys()))
    if not models:
        raise ValueError("rankings contains no recognized model names; cannot derive ensemble.")
    ensemble = make_ensemble_ranking(rankings, models, aggregation=aggregation, rrf_k=rrf_k)
    return _normalize_ensemble(ensemble)


def _load_workflow_rankings(
    workflow_dir: Path, aggregation: str, rrf_k: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the canonical ranking tables and apply the requested aggregation."""
    rankings_csv = workflow_dir / RANKINGS_CSV_NAME
    ensemble_csv = workflow_dir / ENSEMBLE_CSV_NAME
    if not rankings_csv.exists():
        raise FileNotFoundError(f"Required rankings CSV missing: {rankings_csv}")
    if not ensemble_csv.exists():
        raise FileNotFoundError(f"Required ensemble CSV missing: {ensemble_csv}")

    rankings = _normalize_rankings(pd.read_csv(rankings_csv))
    ensemble = _normalize_ensemble(pd.read_csv(ensemble_csv))

    if aggregation != DEFAULT_AGGREGATION:
        log.info(
            "Aggregation %r differs from cached default %r; re-deriving ensemble in memory.",
            aggregation, DEFAULT_AGGREGATION,
        )
        ensemble = _derive_ensemble(rankings, aggregation, rrf_k)
    return rankings, ensemble


def run_analysis_for_set(
    bset: BenchmarkSet,
    workflow_dir: Path,
    output_root: Path,
    aggregation: str = DEFAULT_AGGREGATION,
    rrf_k: int = DEFAULT_RRF_K,
    per_model_split: tuple[str, ...] = ("AF3", "Boltz2", "Boltz2Affinity", "RF3"),
    skip_ablation: bool = False,
    chem_sim_matrix_path: Path | None = None,
) -> None:
    """Produce every analysis artifact for ONE resolved benchmark set.

    `bset` is a `copal.analysis.sets.BenchmarkSet` — already filtered by split,
    confidence, leakage, and suffix. No internal looping over conf or leakage.
    Outputs land under ``output_root / bset.name / <artifact_kind> / <file>.csv``.
    """


    if bset.is_empty():
        log.error("Benchmark set %r is empty; nothing to write.", bset.name)
        raise SystemExit(2)

    workflow_dir = Path(workflow_dir)
    output_root = Path(output_root)

    rankings, ensemble = _load_workflow_rankings(workflow_dir, aggregation, rrf_k)

    base = output_root / bset.name
    dirs = {
        "ranking_performance": base / "ranking_performance",
        "acyl_moiety": base / "acyl_moiety",
        "chemical_similarity": base / "chemical_similarity",
        "mpkt": base / "mpkt",
        "score_vs_rank": base / "score_vs_rank",
        "full_rankings": base / "full_rankings",
        "ablation": base / "ablation",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    labels = bset.labels
    ligands = bset.ligands

    lookup = build_true_rank_lookup(labels, rankings, ensemble)

    write_results_csv(
        build_ranking_performance(labels, lookup),
        dirs["ranking_performance"] / "ranking_performance.csv",
    )

    write_results_csv(
        build_acyl_moiety(labels, ligands, lookup),
        dirs["acyl_moiety"] / "acyl_moiety.csv",
    )
    for model_name in per_model_split:
        write_results_csv(
            build_acyl_moiety(labels, ligands, lookup, rank_model_name=model_name),
            dirs["acyl_moiety"] / f"acyl_moiety_{model_name}.csv",
        )

    sim_table = None
    if chem_sim_matrix_path is not None:
        sim_path = Path(chem_sim_matrix_path)
        if not sim_path.exists():
            raise FileNotFoundError(
                f"chem_sim_matrix path does not exist: {sim_path}. "
                "Generate one with `copal sim-matrix method=<m>`."
            )
        sim_table = pd.read_csv(sim_path, index_col=0)
        log.info("Loaded chem-sim matrix %s (shape=%s)", sim_path, sim_table.shape)

    write_results_csv(
        build_chemical_similarity(labels, ensemble, ligands, sim_table=sim_table),
        dirs["chemical_similarity"] / "chemical_similarity.csv",
    )

    ensemble_true = (
        lookup[lookup["model_name"] == "Ensemble"][["LuxR_name", "true_rank"]]
        .drop_duplicates()
    )
    mpkt_df = build_mpkt(labels, rankings, ensemble_true)
    write_results_csv(mpkt_df, dirs["mpkt"] / "mpkt.csv")

    valid_rows = mpkt_df.dropna(subset=["mpKT", "Ensemble True AHL Ranking"])
    if len(valid_rows) >= 4:
        quartile_df = build_mpkt_quartile_top6_success(mpkt_df)
        quartile_df.to_csv(dirs["mpkt"] / "mpkt_quartile_top6.csv", index=False)
    else:
        log.warning(
            "Set %r has %d rows with both mpKT and ensemble rank; skipping mpkt_quartile_top6.csv.",
            bset.name, len(valid_rows),
        )
    if len(valid_rows) >= 3:
        build_mpkt_correlation_test(mpkt_df, dirs["mpkt"] / "mpkt_correlation.csv")
    else:
        log.warning(
            "Set %r has %d rows for correlation; skipping mpkt_correlation.csv.",
            bset.name, len(valid_rows),
        )

    sr_tables: dict[str, pd.DataFrame] = {}
    for model_name in per_model_split:
        if model_name not in SCORE_COL_BY_MODEL:
            continue
        df = build_score_vs_true_rank(labels, rankings, model_name)
        write_results_csv(df, dirs["score_vs_rank"] / f"{model_name}.csv")
        sr_tables[model_name] = df
    if sr_tables:
        corr = build_score_vs_rank_correlation(sr_tables)
        corr.to_csv(dirs["score_vs_rank"] / "correlation.csv", index=False)

    write_results_csv(
        build_full_rankings(labels, rankings, ensemble, ligands),
        dirs["full_rankings"] / "full_rankings.csv",
    )

    available_models = sorted(set(rankings["model"]).intersection(MODEL_NAME_MAP.keys()))
    if skip_ablation:
        log.info("skip_ablation set; skipping ablation for set %r.", bset.name)
    elif len(available_models) < 2:
        log.warning(
            "Set %r has only %d model(s) in rankings (%r); skipping ablation.",
            bset.name, len(available_models), available_models,
        )
    else:
        abl_pool = labels[labels["true_ahl_id"].notna()].copy()
        abl_pool["luxr"] = abl_pool["LuxR_name"]
        abl_table = build_ablation_table(
            rankings, abl_pool, aggregation=aggregation, rrf_k=rrf_k,
        )
        abl_table.to_csv(dirs["ablation"] / "ablation_table_raw.csv", index=False)
        abl_summary = build_ablation_summary(abl_table)
        abl_summary.to_csv(dirs["ablation"] / "ablation_table.csv", index=False)

    log.info(
        "run_analysis_for_set complete: set=%r n_luxrs=%d out=%s",
        bset.name, bset.n_luxrs(), base,
    )


def run_full_ranking_for_set(
    bset: BenchmarkSet,
    workflow_dir: Path,
    output_root: Path,
    aggregation: str = DEFAULT_AGGREGATION,
    rrf_k: int = DEFAULT_RRF_K,
    per_model_split: tuple[str, ...] = ("AF3", "Boltz2", "Boltz2Affinity", "RF3"),
) -> None:
    """Emit stylized per-model + ensemble ranking .xlsx files (and full_rankings.csv).

    Reads the canonical per_model/ensemble CSVs from ``workflow_dir`` and writes:
        output_root/<bset.name>/full_rankings/full_rankings.csv
        output_root/<bset.name>/full_rankings/{AF3,Boltz2,Boltz2Affinity,RF3,ENSEMBLE}.xlsx

    Works in benchmark mode (bset.labels / bset.ligands populated) and inference
    mode (both empty — synthesized from rankings; yellow-fill on true AHL is
    naturally skipped, mpKT-based orange/green coloring still renders).
    """

    workflow_dir = Path(workflow_dir)
    output_root = Path(output_root)
    rankings, ensemble = _load_workflow_rankings(workflow_dir, aggregation, rrf_k)

    if bset.labels.empty:
        log.info("Inference mode: synthesizing labels from rankings (no true_ahl_id).")
        labels = pd.DataFrame({
            "LuxR_name": sorted(rankings["luxr"].astype(str).unique()),
        })
        labels["split"] = pd.NA
        labels["confidence"] = pd.NA
        labels["true_ahl_id"] = pd.NA
        labels["true_ahl_abbrev"] = pd.NA
    else:
        labels = bset.labels

    if bset.ligands.empty:
        log.info("Inference mode: synthesizing ligands from rankings (abbreviation=AHLid).")
        ahls = sorted(rankings["ahl"].astype(str).unique())
        ligands = pd.DataFrame({
            "AHLid": ahls,
            "abbreviation": ahls,
            "subcategory": pd.NA,
        })
    else:
        ligands = bset.ligands

    if labels.empty:
        log.error("Set %r is empty after loading; nothing to write.", bset.name)
        raise SystemExit(2)

    full_dir = output_root / bset.name / "full_rankings"
    full_dir.mkdir(parents=True, exist_ok=True)

    # mpKT per LuxR (drives orange/green fill in the .xlsx). In inference mode
    # ensemble_true is empty -> "Ensemble True AHL Ranking" column is all NaN.
    lookup = build_true_rank_lookup(labels, rankings, ensemble)
    ensemble_true = (
        lookup[lookup["model_name"] == "Ensemble"][["LuxR_name", "true_rank"]]
        .drop_duplicates()
    )
    mpkt_df = build_mpkt(labels, rankings, ensemble_true)

    write_results_csv(
        build_full_rankings(labels, rankings, ensemble, ligands),
        full_dir / "full_rankings.csv",
    )

    excel_models: list[tuple[str, str | None]] = [
        *((m, m.lower()) for m in per_model_split),
        ("ENSEMBLE", None),
    ]
    for display_name, model_key in excel_models:
        build_ranked_excel(
            model_key, rankings, ensemble, labels, ligands, mpkt_df,
            full_dir / f"{display_name}.xlsx",
        )

    log.info(
        "run_full_ranking_for_set complete: set=%r n_luxrs=%d out=%s",
        bset.name, int(labels["LuxR_name"].nunique()), full_dir,
    )


def run_generate(
    workflow_dir: Path,
    output_root: Path,
    labels_path: Path,
    ligands_path: Path,
    ablation_path: Path | None = None,
    no_leakage_path: Path | None = None,
    aggregation: str = DEFAULT_AGGREGATION,
    rrf_k: int = DEFAULT_RRF_K,
) -> None:
    """
    Read rankings, ensemble, ablation, labels, ligands from workflow_dir (and ablation_path);
    write analysis CSVs under output_root.
    """
    if ablation_path is None:
        ablation_path = workflow_dir / "ablation_table.csv"

    no_leakage_names: set[str] | None = None
    if no_leakage_path is not None and no_leakage_path.exists():
        no_leakage_names = load_no_leakage_names(no_leakage_path)
        print(f"Loaded {len(no_leakage_names)} no-leakage LuxR names from {no_leakage_path}")

    labels_raw, rankings_raw, ensemble_raw, ligands_raw, ablation_raw = load_inputs(
        workflow_dir,
        ligands_path,
        ablation_path,
        labels_path,
    )
    labels, rankings, ensemble, ligands = normalize_inputs(
        labels_raw, rankings_raw, ensemble_raw, ligands_raw
    )
    labels = apply_global_suffix_exclusion(labels)

    ranking_dir = output_root / "ranking_performance"
    acyl_dir = output_root / "acyl_moiety"
    mcs_dir = output_root / "chemical_similarity"
    mpkt_dir = output_root / "mpkt"
    full_dir = output_root / "full_rankings"
    ablation_dir = output_root / "ablation"
    for d in [ranking_dir, acyl_dir, mcs_dir, mpkt_dir, full_dir, ablation_dir]:
        d.mkdir(parents=True, exist_ok=True)

    for conf in [1, 2, 3]:
        subset = labels[
            (labels["split"].str.upper() == "REFAHL") & (labels["confidence"] == conf)
        ].copy()
        subset = subset.drop_duplicates(
            subset=["LuxR_name", "split", "confidence"]
        )
        true_rank_lookup = build_true_rank_lookup(subset, rankings, ensemble)

        perf_df = build_ranking_performance(subset, true_rank_lookup)
        perf_path = ranking_dir / f"ranking_performance_conf{conf}.csv"
        write_results_csv(perf_df, perf_path)

        chem_df = build_acyl_moiety(subset, ligands, true_rank_lookup)
        chem_path = acyl_dir / f"acyl_moiety_conf{conf}.csv"
        write_results_csv(chem_df, chem_path)
        if conf == 1:
            for model_name in ["AF3", "Boltz2", "Boltz2Affinity", "RF3"]:
                model_chem_df = build_acyl_moiety(
                    subset,
                    ligands,
                    true_rank_lookup,
                    rank_model_name=model_name,
                )
                model_chem_path = acyl_dir / f"acyl_moiety_conf1_{model_name}.csv"
                write_results_csv(model_chem_df, model_chem_path)

        mcs_df = build_chemical_similarity(subset, ensemble, ligands)
        mcs_path = mcs_dir / f"chemical_similarity_conf{conf}.csv"
        write_results_csv(mcs_df, mcs_path)

        # No-leakage subset for conf=1
        if conf == 1 and no_leakage_names is not None:
            nl_subset = subset[subset["LuxR_name"].isin(no_leakage_names)].copy()
            nl_true_rank_lookup = build_true_rank_lookup(nl_subset, rankings, ensemble)

            nl_perf_df = build_ranking_performance(nl_subset, nl_true_rank_lookup)
            write_results_csv(
                nl_perf_df,
                ranking_dir / "ranking_performance_conf1_no_leakage.csv",
            )

            nl_chem_df = build_acyl_moiety(nl_subset, ligands, nl_true_rank_lookup)
            write_results_csv(
                nl_chem_df,
                acyl_dir / "acyl_moiety_conf1_no_leakage.csv",
            )
            for model_name in ["AF3", "Boltz2", "Boltz2Affinity", "RF3"]:
                nl_model_chem_df = build_acyl_moiety(
                    nl_subset, ligands, nl_true_rank_lookup,
                    rank_model_name=model_name,
                )
                write_results_csv(
                    nl_model_chem_df,
                    acyl_dir / f"acyl_moiety_conf1_{model_name}_no_leakage.csv",
                )

            nl_mcs_df = build_chemical_similarity(nl_subset, ensemble, ligands)
            write_results_csv(
                nl_mcs_df,
                mcs_dir / "chemical_similarity_conf1_no_leakage.csv",
            )
            print(f"Wrote no-leakage conf=1 outputs ({len(nl_subset)} LuxRs)")

    mpkt_subset = labels[
        (labels["split"].str.upper() == "REFAHL") & (labels["confidence"] == 1)
    ].copy()
    mpkt_subset = mpkt_subset.drop_duplicates(
        subset=["LuxR_name", "split", "confidence"]
    )
    mpkt_true_lookup = build_true_rank_lookup(mpkt_subset, rankings, ensemble)
    ensemble_true = mpkt_true_lookup[
        mpkt_true_lookup["model_name"] == "Ensemble"
    ][["LuxR_name", "true_rank"]].drop_duplicates()
    mpkt_df = build_mpkt(mpkt_subset, rankings, ensemble_true)
    mpkt_path = mpkt_dir / "mpkt.csv"
    write_results_csv(mpkt_df, mpkt_path)
    mpkt_quartile_df = build_mpkt_quartile_top6_success(mpkt_df)
    mpkt_quartile_path = mpkt_dir / "mpkt_quartile_top6.csv"
    mpkt_quartile_df.to_csv(mpkt_quartile_path, index=False)
    build_mpkt_correlation_test(mpkt_df, mpkt_dir / "mpkt_correlation.csv")

    if no_leakage_names is not None:
        nl_mpkt_subset = mpkt_subset[mpkt_subset["LuxR_name"].isin(no_leakage_names)].copy()
        nl_mpkt_true_lookup = build_true_rank_lookup(nl_mpkt_subset, rankings, ensemble)
        nl_ensemble_true = nl_mpkt_true_lookup[
            nl_mpkt_true_lookup["model_name"] == "Ensemble"
        ][["LuxR_name", "true_rank"]].drop_duplicates()
        nl_mpkt_df = build_mpkt(nl_mpkt_subset, rankings, nl_ensemble_true)
        write_results_csv(nl_mpkt_df, mpkt_dir / "mpkt_no_leakage.csv")
        nl_mpkt_quartile_df = build_mpkt_quartile_top6_success(nl_mpkt_df)
        nl_mpkt_quartile_df.to_csv(
            mpkt_dir / "mpkt_quartile_top6_no_leakage.csv", index=False
        )
        build_mpkt_correlation_test(
            nl_mpkt_df, mpkt_dir / "mpkt_correlation_no_leakage.csv"
        )
        print(f"Wrote no-leakage mpkt outputs ({len(nl_mpkt_subset)} LuxRs)")

    ablation_summary_df = build_ablation_summary(ablation_raw)
    ablation_summary_path = ablation_dir / "ablation_table.csv"
    ablation_summary_df.to_csv(ablation_summary_path, index=False)

    if no_leakage_names is not None:
        nl_labels_with_true = labels[
            labels["true_ahl_id"].notna()
            & (labels["split"].str.upper() == "REFAHL")
            & (labels["confidence"] == 1)
            & labels["LuxR_name"].isin(no_leakage_names)
        ].copy()
        nl_labels_with_true = nl_labels_with_true[
            ~nl_labels_with_true["LuxR_name"].str.endswith(("SHORT", "MED", "LONG", "CORRECT"))
        ]
        nl_abl_df = nl_labels_with_true.copy()
        nl_abl_df["luxr"] = nl_abl_df["LuxR_name"]
        nl_ablation_table = build_ablation_table(
            rankings, nl_abl_df, aggregation=aggregation, rrf_k=rrf_k,
        )
        nl_ablation_table.to_csv(ablation_dir / "ablation_table_raw_no_leakage.csv", index=False)
        nl_ablation_summary = build_ablation_summary(nl_ablation_table)
        nl_ablation_summary.to_csv(ablation_dir / "ablation_table_no_leakage.csv", index=False)
        # Sorted: most models first, within group by AF3 > Boltz2 > B2A > RF3
        sorted_cols = [
            "top 5 success rate", "top 6 success rate", "top 3 success rate",
            "top 1 success rate", "af3 included", "boltz2 included",
            "boltz2 affinity included", "rf3 included",
        ]
        nl_sorted = nl_ablation_table.copy()
        nl_sorted["_n"] = (
            nl_sorted["af3 included"].astype(int)
            + nl_sorted["boltz2 included"].astype(int)
            + nl_sorted["boltz2 affinity included"].astype(int)
            + nl_sorted["rf3 included"].astype(int)
        )
        nl_sorted = nl_sorted.sort_values(
            ["_n", "af3 included", "boltz2 included", "boltz2 affinity included", "rf3 included"],
            ascending=[False, False, False, False, False],
        ).reset_index(drop=True)
        nl_sorted[sorted_cols].to_csv(
            ablation_dir / "sorted_ablation_full_no_leakage.csv", index=False
        )
        print(f"Wrote no-leakage ablation outputs ({len(nl_labels_with_true)} LuxRs)")

    full_rankings_df = build_full_rankings(
        labels, rankings, ensemble, ligands
    )
    full_path = full_dir / "all_splits.csv"
    write_results_csv(full_rankings_df, full_path)

    # Compute mpKT for ALL LuxRs in rankings (not filtered to RefAHL conf1 subset)
    rank_pivot_all = (
        rankings.pivot_table(
            index=["luxr", "ahl"], columns="model", values="rank", aggfunc="first"
        )
        .reset_index()
    )
    model_rank_cols_all = [m for m in MODEL_NAME_MAP if m in rank_pivot_all.columns]
    mpkt_all_recs = []
    for luxr, group in rank_pivot_all.groupby("luxr"):
        mpkt_all_recs.append({
            "LuxR_name": luxr,
            "mpKT": compute_avg_agreement_all(group, model_rank_cols_all),
        })
    mpkt_all_df = pd.DataFrame(mpkt_all_recs)

    excel_models = [
        ("AF3", "af3"),
        ("Boltz2", "boltz2"),
        ("Boltz2Affinity", "boltz2affinity"),
        ("RF3", "rf3"),
        ("ENSEMBLE", None),
    ]
    for display_name, model_key in excel_models:
        excel_path = full_dir / f"{display_name}.xlsx"
        build_ranked_excel(
            model_key, rankings, ensemble, labels, ligands, mpkt_all_df, excel_path
        )
