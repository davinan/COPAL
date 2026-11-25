#!/usr/bin/env python3
"""
LuxR benchmark analysis pipeline.

Runs three phases in order:

  1. Collect (optional): Gather raw benchmark records from basepath (and optionally
     af3_basepath), optionally computing AF3 ipTM from JSON or using base-folder CSV
     columns. Writes predictions.csv to the workflow directory.
     Skipped if --input-csv is provided (use pre-collected CSV instead).

  2. Postprocess: Read the processed CSV and labels; produce per_model_rankings.csv,
     ensemble_rankings.csv, ablation_table.csv, and done_pairs.json in the workflow directory.

  3. Generate: Read workflow outputs plus labels and ligands; write analysis CSVs
     (ranking_performance, acyl_moiety, chemical_similarity, mpkt, full_rankings,
     ablation) under --output-root.

Main CLI options:
  --input-csv       If provided, skip collection and use this file as the processed
                    benchmark CSV for postprocessing.
  --af3-iptm-source For collection: "base" = use AF3 ipTM from base-folder CSV columns;
                    "json" = compute ipTM from *_confidences.json (default).
  --workflow-dir    Directory for processed CSV (when collecting) and postprocess
                    outputs (rankings, ensemble, ablation, done.json).
  --output-root     Directory for generate outputs (ranking_performance, etc.).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# Preserve the historical Python imports as well as the module CLI.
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
    load_inputs,
    run_analysis_for_set,
    run_full_ranking_for_set,
    run_generate,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LuxR benchmark analysis: collect (optional), postprocess, generate CSVs.",
        epilog="If --input-csv is provided, collection is skipped and that file is used for postprocess.",
    )
    # Collection (optional when --input-csv is set)
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="Pre-collected processed CSV; if set, skip collection and use this for postprocess.",
    )
    parser.add_argument(
        "--basepath",
        type=Path,
        default=None,
        help="Base directory for benchmark runs (required only when collection runs).",
    )
    parser.add_argument(
        "--af3-basepath",
        type=Path,
        default=None,
        help="Optional base directory for AF3 results (used only when collection runs).",
    )
    parser.add_argument(
        "--af3-iptm-source",
        choices=("base", "json"),
        default="json",
        help="For collection: use AF3 ipTM from base-folder CSV (base) or compute from JSON (json, default).",
    )
    # Workflow and output paths
    parser.add_argument(
        "--workflow-dir",
        type=Path,
        required=True,
        help="Directory for processed CSV (when collecting) and postprocess outputs.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Root directory for generate outputs (ranking_performance, etc.).",
    )
    parser.add_argument(
        "--processed-name",
        default=PROCESSED_CSV_NAME,
        help="Filename for processed benchmark CSV under workflow-dir (when collecting).",
    )
    # Data paths
    parser.add_argument(
        "--labels-path",
        type=Path,
        required=True,
        help="Path to labels CSV (used by postprocess and generate).",
    )
    parser.add_argument(
        "--ligands-path",
        type=Path,
        required=True,
        help="Path to ligands CSV (used by generate).",
    )
    parser.add_argument(
        "--ablation-path",
        type=Path,
        default=None,
        help="Override ablation table path for generate (default: workflow-dir/ablation_table.csv).",
    )
    parser.add_argument(
        "--no-leakage-csv",
        type=Path,
        default=None,
        help="CSV with no-leakage LuxR subset (refahl_id column). "
             "When provided, conf=1 outputs get additional _no_leakage variants.",
    )
    # Postprocess skip flags
    parser.add_argument("--skip-rankings", action="store_true")
    parser.add_argument("--skip-ensemble", action="store_true")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--skip-done-json", action="store_true")
    parser.add_argument(
        "--skip-generate",
        action="store_true",
        help="Stop after postprocess; don't read rankings/ensemble CSVs or emit results/.",
    )
    parser.add_argument(
        "--expected-ligand-count",
        type=int,
        default=None,
        help="Override the 'all predictions present' guard in compute_all_rankings. "
             "Defaults to the number of rows in the ligands CSV (58 for the paper benchmark).",
    )
    parser.add_argument(
        "--aggregation",
        type=str,
        default=DEFAULT_AGGREGATION,
        choices=AGGREGATIONS,
        help=(
            "How to aggregate per-model ranks into the ensemble score. "
            f"The default is '{DEFAULT_AGGREGATION}'. 'rrf' is Reciprocal Rank Fusion, robust to one bad "
            "model and aligned with top-k success. 'sum'/'mean'/'median'/"
            "'min'/'max' are simple reductions over per-model ranks."
        ),
    )
    parser.add_argument(
        "--rrf-k",
        type=int,
        default=DEFAULT_RRF_K,
        help=f"RRF damping constant (default {DEFAULT_RRF_K}; only used when --aggregation=rrf).",
    )
    return parser.parse_args()


def main() -> None:
    import warnings

    warnings.warn(
        "copal.analysis.pipeline.main() is deprecated; "
        "use 'copal analyze' (Hydra-backed) instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    args = parse_args()
    workflow_dir = args.workflow_dir

    if args.input_csv is not None:
        processed_csv = Path(args.input_csv)
        if not processed_csv.exists():
            raise FileNotFoundError(f"Pre-collected CSV not found: {processed_csv}")
        print(f"Skipping collection; using pre-collected CSV: {processed_csv}")
    else:
        workflow_dir.mkdir(parents=True, exist_ok=True)
        all_df = collect_records(
            args.basepath,
            af3_basepath=args.af3_basepath,
            af3_iptm_source=args.af3_iptm_source,
        )
        processed_csv = workflow_dir / args.processed_name
        all_df.to_csv(processed_csv, index=False)
        print(f"Wrote {processed_csv} ({len(all_df)} rows)")

    if args.expected_ligand_count is not None:
        expected_ligand_count = args.expected_ligand_count
    else:
        expected_ligand_count = len(pd.read_csv(args.ligands_path))
        print(
            f"expected_ligand_count = {expected_ligand_count} (from {args.ligands_path.name})"
        )

    run_postprocess(
        processed_csv,
        workflow_dir,
        args.labels_path,
        skip_rankings=args.skip_rankings,
        skip_ensemble=args.skip_ensemble,
        skip_ablation=args.skip_ablation,
        skip_done_json=args.skip_done_json,
        expected_ligand_count=expected_ligand_count,
        aggregation=args.aggregation,
        rrf_k=args.rrf_k,
    )

    if args.skip_generate:
        print("skip-generate set; stopping after postprocess.")
        return

    rankings_csv = workflow_dir / RANKINGS_CSV_NAME
    ensemble_csv = workflow_dir / ENSEMBLE_CSV_NAME
    if not rankings_csv.exists() or not ensemble_csv.exists():
        missing = [p.name for p in (rankings_csv, ensemble_csv) if not p.exists()]
        print(
            f"Skipping generate: required workflow CSV(s) missing ({', '.join(missing)}). "
            "This typically means --skip-rankings/--skip-ensemble was set, or the "
            "benchmark has fewer than 58 luxr_ahl pairs per receptor."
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
