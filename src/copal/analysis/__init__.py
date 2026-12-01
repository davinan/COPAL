"""Analysis pipeline for COPAL benchmark and inference workflows.

Modules:
    collection     — read per-model confidence files into tabular records
    metrics        — safe AST metric expressions & ranking configuration
    ranking        — per-model and rank-based COPAL ensemble rankings
    reports        — benchmark tables and stylized Excel workbooks
    sets           — BenchmarkSet abstraction and cohort filters
    workflow       — collect, benchmark analysis, and label-free reporting
    run            — Hydra-driven entry points
    chem_sim       — MCS ligand similarity and pairwise matrices
    compute_seqid  — sequence-identity leakage filter (BLAST + global align)
    pipeline       — legacy argparse entrypoint and backwards-compatible imports
"""

from copal.analysis.metrics import (
    EnsembleSpec,
    ModelMetricSpec,
    RankingConfig,
    default_ranking_config,
    evaluate_metric_expression,
)
from copal.analysis.sets import BenchmarkSet, BenchmarkSetSpec, load_set
from copal.analysis.workflow import collect_and_postprocess, run_analysis_for_set

__all__ = [
    "BenchmarkSet",
    "BenchmarkSetSpec",
    "EnsembleSpec",
    "ModelMetricSpec",
    "RankingConfig",
    "collect_and_postprocess",
    "default_ranking_config",
    "evaluate_metric_expression",
    "load_set",
    "run_analysis_for_set",
]
