"""Coordinate COPAL score collection, benchmark analysis, and label-free reporting."""
from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import pandas as pd

from copal.analysis.collection import collect_records
from copal.analysis.metrics import (
    DEFAULT_AGGREGATION,
    DEFAULT_RRF_K,
    RankingConfig,
)
from copal.analysis.normalization import (
    _normalize_ensemble,
    _normalize_rankings,
)
from copal.analysis.ranking import (
    ENSEMBLE_CSV_NAME,
    MODEL_NAME_MAP,
    PROCESSED_CSV_NAME,
    RANKINGS_CSV_NAME,
    build_ablation_table,
    make_ensemble_ranking,
    run_postprocess,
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
    write_results_csv,
)
from copal.analysis.sets import BenchmarkSet

log = logging.getLogger(__name__)


def collect_and_postprocess(
    *,
    workflow_dir: Path,
    basepath: Path | None = None,
    input_csv: Path | None = None,
    af3_basepath: Path | None = None,
    af3_iptm_source: Literal["base", "json"] = "json",
    processed_name: str = PROCESSED_CSV_NAME,
    ligands_path: Path | None = None,
    labels_path: Path | None = None,
    expected_ligand_count: int | None = None,
    ranking_config: RankingConfig | None = None,
    aggregation: str = DEFAULT_AGGREGATION,
    rrf_k: int = DEFAULT_RRF_K,
    skip_rankings: bool = False,
    skip_ensemble: bool = False,
    skip_ablation: bool = False,
    skip_done_json: bool = False,
) -> Path:
    """Collect raw model scores (unless `input_csv` is supplied) and write ranking tables."""
    workflow_dir = Path(workflow_dir)
    workflow_dir.mkdir(parents=True, exist_ok=True)

    if input_csv is not None:
        processed_csv = Path(input_csv)
        if not processed_csv.exists():
            raise FileNotFoundError(f"Pre-collected CSV not found: {processed_csv}")
        print(f"Skipping collection; using pre-collected CSV: {processed_csv}")
    else:
        if basepath is None:
            raise ValueError("Provide either --basepath (organized store) or --input-csv.")
        all_df = collect_records(
            Path(basepath),
            af3_basepath=Path(af3_basepath) if af3_basepath is not None else None,
            af3_iptm_source=af3_iptm_source,
        )
        processed_csv = workflow_dir / processed_name
        all_df.to_csv(processed_csv, index=False)
        print(f"Wrote {processed_csv} ({len(all_df)} rows)")

    if expected_ligand_count is not None:
        resolved_count = expected_ligand_count
    elif ligands_path is not None:
        resolved_count = len(pd.read_csv(ligands_path))
        print(f"expected_ligand_count = {resolved_count} (from {Path(ligands_path).name})")
    else:
        resolved_count = 58

    run_postprocess(
        processed_csv,
        workflow_dir,
        labels_path=Path(labels_path) if labels_path is not None else None,
        skip_rankings=skip_rankings,
        skip_ensemble=skip_ensemble,
        skip_ablation=skip_ablation,
        skip_done_json=skip_done_json,
        expected_ligand_count=resolved_count,
        aggregation=aggregation,
        rrf_k=rrf_k,
        ranking_config=ranking_config,
    )
    return processed_csv


def _derive_ensemble(
    rankings: pd.DataFrame,
    aggregation: str,
    rrf_k: int,
    *,
    include_models: tuple[str, ...] | list[str] | None = None,
    weights: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Re-derive the ensemble ranking from per-model rankings with custom aggregation/weights."""
    present = sorted(set(rankings["model"].astype(str).str.lower().unique()))
    if include_models is not None:
        wanted = {m.strip().lower() for m in include_models}
        models = [m for m in present if m in wanted]
    else:
        models = [m for m in present if m in MODEL_NAME_MAP] or present
    if not models:
        raise ValueError("rankings contains no matching model names; cannot derive ensemble.")
    ensemble = make_ensemble_ranking(
        rankings, models, aggregation=aggregation, rrf_k=rrf_k, weights=weights
    )
    return _normalize_ensemble(ensemble)


def _load_workflow_rankings(
    workflow_dir: Path,
    aggregation: str,
    rrf_k: int,
    *,
    include_models: tuple[str, ...] | list[str] | None = None,
    weights: Mapping[str, float] | None = None,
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

    needs_rederive = (
        aggregation != DEFAULT_AGGREGATION
        or bool(weights)
        or (
            include_models is not None
            and set(m.lower() for m in include_models)
            != set(rankings["model"].astype(str).str.lower().unique())
        )
    )
    if needs_rederive:
        log.info(
            "Re-deriving ensemble in memory (aggregation=%r, weights=%r, include=%r).",
            aggregation,
            dict(weights or {}),
            include_models,
        )
        ensemble = _derive_ensemble(
            rankings,
            aggregation,
            rrf_k,
            include_models=include_models,
            weights=weights,
        )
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
    include_models: tuple[str, ...] | None = None,
    weights: Mapping[str, float] | None = None,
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

    rankings, ensemble = _load_workflow_rankings(
        workflow_dir,
        aggregation,
        rrf_k,
        include_models=include_models,
        weights=weights,
    )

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
                "Generate one with `copal sim-matrix sim_matrix.method=<m>`."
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
        if model_name not in SCORE_COL_BY_MODEL and "score" not in rankings.columns:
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

    available_models = sorted(set(rankings["model"].astype(str).str.lower().unique()))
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
            rankings,
            abl_pool,
            aggregation=aggregation,
            rrf_k=rrf_k,
            weights=weights,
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
    include_models: tuple[str, ...] | None = None,
    weights: Mapping[str, float] | None = None,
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
    rankings, ensemble = _load_workflow_rankings(
        workflow_dir,
        aggregation,
        rrf_k,
        include_models=include_models,
        weights=weights,
    )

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
