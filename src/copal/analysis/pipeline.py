#!/usr/bin/env python3
"""Legacy argparse entrypoint and backwards-compatible import shim.

Prefer the modern CLI subcommands:
    copal collect       — collect raw model scores and build ranking tables
    copal analyze       — Hydra-driven benchmark analysis
    copal full-ranking  — stylized ranking workbooks (label-free or benchmark)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# Preserve historical Python imports for downstream paper scripts.
from copal.analysis.chem_sim import get_rdkit, mcs_similarity_smiles  # noqa: F401
from copal.analysis.collection import (  # noqa: F401
    collect_all_from_basepath,
    collect_records,
    compute_af3_iptm,
    load_af3_iptm_from_json,
    records_from_model_dir,
)
from copal.analysis.normalization import (  # noqa: F401
    EXCLUDE_SUFFIXES,
    SMILES_COL,
    _normalize_ensemble,
    _normalize_rankings,
    apply_global_suffix_exclusion,
    load_no_leakage_names,
    normalize_inputs,
    normalize_optional_token,
    normalize_token,
)
from copal.analysis.ranking import (  # noqa: F401
    AGGREGATIONS,
    DEFAULT_AGGREGATION,
    DEFAULT_RRF_K,
    DONE_PAIRS_NAME,
    ENSEMBLE_CSV_NAME,
    MODEL_NAME_MAP,
    PROCESSED_CSV_NAME,
    RANKING_MODELS_ORDER,
    RANKINGS_CSV_NAME,
    build_ablation_table,
    build_done_dict,
    compute_all_rankings,
    get_true_ahl_ranking,
    load_labels_with_true,
    make_ensemble_ranking,
    make_ranking,
    run_postprocess,
)
from copal.analysis.reports import (  # noqa: F401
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
    get_openpyxl,
    write_results_csv,
)
from copal.analysis.workflow import (  # noqa: F401
    _derive_ensemble,
    collect_and_postprocess,
    run_analysis_for_set,
    run_full_ranking_for_set,
)


def load_inputs(
    input_dir: Path,
    ligands_path: Path,
    ablation_path: Path,
    labels_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Legacy loader: labels, rankings, ensemble, ligands, ablation from paths."""
    labels = pd.read_csv(labels_path)
    rankings = pd.read_csv(input_dir / RANKINGS_CSV_NAME)
    ensemble = pd.read_csv(input_dir / ENSEMBLE_CSV_NAME)
    ligands = pd.read_csv(ligands_path)
    print("Loading ablation table from", ablation_path)
    ablation = pd.read_csv(ablation_path)
    return labels, rankings, ensemble, ligands, ablation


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
    """Legacy multi-cohort report generator (superseded by `copal analyze`)."""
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

        write_results_csv(
            build_ranking_performance(subset, true_rank_lookup),
            ranking_dir / f"ranking_performance_conf{conf}.csv",
        )
        write_results_csv(
            build_acyl_moiety(subset, ligands, true_rank_lookup),
            acyl_dir / f"acyl_moiety_conf{conf}.csv",
        )
        if conf == 1:
            for model_name in ["AF3", "Boltz2", "Boltz2Affinity", "RF3"]:
                write_results_csv(
                    build_acyl_moiety(
                        subset, ligands, true_rank_lookup, rank_model_name=model_name
                    ),
                    acyl_dir / f"acyl_moiety_conf1_{model_name}.csv",
                )

        write_results_csv(
            build_chemical_similarity(subset, ensemble, ligands),
            mcs_dir / f"chemical_similarity_conf{conf}.csv",
        )

        if conf == 1 and no_leakage_names is not None:
            nl_subset = subset[subset["LuxR_name"].isin(no_leakage_names)].copy()
            nl_true_rank_lookup = build_true_rank_lookup(nl_subset, rankings, ensemble)
            write_results_csv(
                build_ranking_performance(nl_subset, nl_true_rank_lookup),
                ranking_dir / "ranking_performance_conf1_no_leakage.csv",
            )
            write_results_csv(
                build_acyl_moiety(nl_subset, ligands, nl_true_rank_lookup),
                acyl_dir / "acyl_moiety_conf1_no_leakage.csv",
            )
            for model_name in ["AF3", "Boltz2", "Boltz2Affinity", "RF3"]:
                write_results_csv(
                    build_acyl_moiety(
                        nl_subset, ligands, nl_true_rank_lookup, rank_model_name=model_name
                    ),
                    acyl_dir / f"acyl_moiety_conf1_{model_name}_no_leakage.csv",
                )
            write_results_csv(
                build_chemical_similarity(nl_subset, ensemble, ligands),
                mcs_dir / "chemical_similarity_conf1_no_leakage.csv",
            )
            print(f"Wrote no-leakage conf=1 outputs ({len(nl_subset)} LuxRs)")

    mpkt_subset = labels[
        (labels["split"].str.upper() == "REFAHL") & (labels["confidence"] == 1)
    ].copy().drop_duplicates(subset=["LuxR_name", "split", "confidence"])
    mpkt_true_lookup = build_true_rank_lookup(mpkt_subset, rankings, ensemble)
    ensemble_true = mpkt_true_lookup[
        mpkt_true_lookup["model_name"] == "Ensemble"
    ][["LuxR_name", "true_rank"]].drop_duplicates()
    mpkt_df = build_mpkt(mpkt_subset, rankings, ensemble_true)
    write_results_csv(mpkt_df, mpkt_dir / "mpkt.csv")
    build_mpkt_quartile_top6_success(mpkt_df).to_csv(
        mpkt_dir / "mpkt_quartile_top6.csv", index=False
    )
    build_mpkt_correlation_test(mpkt_df, mpkt_dir / "mpkt_correlation.csv")

    if no_leakage_names is not None:
        nl_mpkt_subset = mpkt_subset[mpkt_subset["LuxR_name"].isin(no_leakage_names)].copy()
        nl_mpkt_true_lookup = build_true_rank_lookup(nl_mpkt_subset, rankings, ensemble)
        nl_ensemble_true = nl_mpkt_true_lookup[
            nl_mpkt_true_lookup["model_name"] == "Ensemble"
        ][["LuxR_name", "true_rank"]].drop_duplicates()
        nl_mpkt_df = build_mpkt(nl_mpkt_subset, rankings, nl_ensemble_true)
        write_results_csv(nl_mpkt_df, mpkt_dir / "mpkt_no_leakage.csv")
        build_mpkt_quartile_top6_success(nl_mpkt_df).to_csv(
            mpkt_dir / "mpkt_quartile_top6_no_leakage.csv", index=False
        )
        build_mpkt_correlation_test(
            nl_mpkt_df, mpkt_dir / "mpkt_correlation_no_leakage.csv"
        )
        print(f"Wrote no-leakage mpkt outputs ({len(nl_mpkt_subset)} LuxRs)")

    build_ablation_summary(ablation_raw).to_csv(
        ablation_dir / "ablation_table.csv", index=False
    )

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
        build_ablation_summary(nl_ablation_table).to_csv(
            ablation_dir / "ablation_table_no_leakage.csv", index=False
        )
        print(f"Wrote no-leakage ablation outputs ({len(nl_labels_with_true)} LuxRs)")

    write_results_csv(
        build_full_rankings(labels, rankings, ensemble, ligands),
        full_dir / "all_splits.csv",
    )

    rank_pivot_all = (
        rankings.pivot_table(
            index=["luxr", "ahl"], columns="model", values="rank", aggfunc="first"
        )
        .reset_index()
    )
    model_rank_cols_all = [m for m in MODEL_NAME_MAP if m in rank_pivot_all.columns]
    mpkt_all_df = pd.DataFrame([
        {
            "LuxR_name": luxr,
            "mpKT": compute_avg_agreement_all(group, model_rank_cols_all),
        }
        for luxr, group in rank_pivot_all.groupby("luxr")
    ])

    for display_name, model_key in [
        ("AF3", "af3"),
        ("Boltz2", "boltz2"),
        ("Boltz2Affinity", "boltz2affinity"),
        ("RF3", "rf3"),
        ("ENSEMBLE", None),
    ]:
        build_ranked_excel(
            model_key, rankings, ensemble, labels, ligands, mpkt_all_df,
            full_dir / f"{display_name}.xlsx",
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LuxR benchmark analysis: collect (optional), postprocess, generate CSVs.",
        epilog="If --input-csv is provided, collection is skipped and that file is used for postprocess.",
    )
    parser.add_argument("--input-csv", type=Path, default=None)
    parser.add_argument("--basepath", type=Path, default=None)
    parser.add_argument("--af3-basepath", type=Path, default=None)
    parser.add_argument("--af3-iptm-source", choices=("base", "json"), default="json")
    parser.add_argument("--workflow-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--processed-name", default=PROCESSED_CSV_NAME)
    parser.add_argument("--labels-path", type=Path, required=True)
    parser.add_argument("--ligands-path", type=Path, required=True)
    parser.add_argument("--ablation-path", type=Path, default=None)
    parser.add_argument("--no-leakage-csv", type=Path, default=None)
    parser.add_argument("--skip-rankings", action="store_true")
    parser.add_argument("--skip-ensemble", action="store_true")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--skip-done-json", action="store_true")
    parser.add_argument("--skip-generate", action="store_true")
    parser.add_argument("--expected-ligand-count", type=int, default=None)
    parser.add_argument("--aggregation", type=str, default=DEFAULT_AGGREGATION, choices=AGGREGATIONS)
    parser.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K)
    return parser.parse_args()


def main() -> None:
    import warnings

    warnings.warn(
        "copal.analysis.pipeline.main() is deprecated; "
        "use 'copal collect' and 'copal analyze' instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    args = parse_args()
    workflow_dir = args.workflow_dir

    collect_and_postprocess(
        workflow_dir=workflow_dir,
        basepath=args.basepath,
        input_csv=args.input_csv,
        af3_basepath=args.af3_basepath,
        af3_iptm_source=args.af3_iptm_source,
        processed_name=args.processed_name,
        ligands_path=args.ligands_path,
        labels_path=args.labels_path,
        expected_ligand_count=args.expected_ligand_count,
        aggregation=args.aggregation,
        rrf_k=args.rrf_k,
        skip_rankings=args.skip_rankings,
        skip_ensemble=args.skip_ensemble,
        skip_ablation=args.skip_ablation,
        skip_done_json=args.skip_done_json,
    )

    if args.skip_generate:
        print("skip-generate set; stopping after postprocess.")
        return

    rankings_csv = workflow_dir / RANKINGS_CSV_NAME
    ensemble_csv = workflow_dir / ENSEMBLE_CSV_NAME
    if not rankings_csv.exists() or not ensemble_csv.exists():
        missing = [p.name for p in (rankings_csv, ensemble_csv) if not p.exists()]
        print(
            f"Skipping generate: required workflow CSV(s) missing ({', '.join(missing)})."
        )
        return

    run_generate(
        workflow_dir,
        args.output_root,
        args.labels_path,
        args.ligands_path,
        ablation_path=args.ablation_path,
        no_leakage_path=args.no_leakage_csv,
        aggregation=args.aggregation,
        rrf_k=args.rrf_k,
    )


if __name__ == "__main__":
    main()
