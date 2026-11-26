"""Top-level COPAL command-line entry point.

Subcommands:
    predict       — schedule + emit AF3/Boltz2/RF3 inputs and SLURM/local run
    organize      — move raw model outputs into a hierarchical store
    collect       — collect confidence scores and compute per-model + ensemble rankings
    analyze       — Hydra-driven benchmark evaluation (top-K, mpKT, ablation, …)
    full-ranking  — emit stylized per-model + ensemble .xlsx files
    sim-matrix    — precompute pairwise ligand chemical-similarity matrix
    seqid-filter  — sequence-identity / leakage filter (BLAST + global align)
"""
from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="COPAL — co-folding ranking of protein-ligand pairs.",
)


def _parse_kv_pairs(items: list[str] | None, *, flag: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise typer.BadParameter(f"{flag} expects KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        parsed[key.strip()] = value.strip()
    return parsed


@app.command()
def predict(
    receptors: Annotated[
        Path,
        typer.Option(
            "--receptors",
            "-r",
            exists=True,
            dir_okay=False,
            help="CSV with at least columns: receptor_id, seq (optional: msa_path, chain_count).",
        ),
    ],
    ligands: Annotated[
        Path,
        typer.Option(
            "--ligands",
            "-l",
            exists=True,
            dir_okay=False,
            help="CSV with at least columns: ligand_id, smiles (optional: chain_count).",
        ),
    ],
    out_dir: Annotated[
        Path,
        typer.Option(
            "--out-dir",
            "-o",
            file_okay=False,
            help="Working directory for inputs/, sarray/, outs/.",
        ),
    ],
    models: Annotated[
        str,
        typer.Option("--models", help="Comma-separated models to run."),
    ] = "af3,boltz2,rf3",
    batch_size: Annotated[
        int,
        typer.Option(
            "--batch-size",
            help="Predictions per chunk (= per SLURM task / per local command).",
        ),
    ] = 20,
    run_name: Annotated[str, typer.Option("--run-name")] = "copal",
    protein_copies: Annotated[
        int | None,
        typer.Option(
            "--protein-copies",
            min=1,
            help="Override receptor chain copy count for all pairs (default: CSV chain_count or 1).",
        ),
    ] = None,
    ligand_copies: Annotated[
        int | None,
        typer.Option(
            "--ligand-copies",
            min=1,
            help="Override ligand copy count for all pairs (default: CSV chain_count or 1).",
        ),
    ] = None,
    boltz2_affinity_binder: Annotated[
        str | None,
        typer.Option(
            "--boltz2-affinity-binder",
            help="Chain ID passed to Boltz2 affinity binder property (default: first ligand chain).",
        ),
    ] = None,
    done_lookup: Annotated[
        Path | None,
        typer.Option("--done-lookup", exists=True, dir_okay=False),
    ] = None,
    redo_schedule: Annotated[bool, typer.Option("--redo-schedule")] = False,
    skip_done_check: Annotated[bool, typer.Option("--skip-done-check")] = False,
    executor: Annotated[
        str,
        typer.Option("--executor", help="How to run the model commands: 'slurm' or 'local'."),
    ] = "slurm",
    workers: Annotated[
        int,
        typer.Option("--workers", help="Parallel workers when --executor local (serial if 1)."),
    ] = 1,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Write inputs + .cmds file but skip execution."),
    ] = False,
    submit: Annotated[
        bool,
        typer.Option("--submit", help="Auto-submit the sbatch (slurm executor only)."),
    ] = False,
    sbatch_partition: Annotated[
        str,
        typer.Option("--sbatch-partition", help="SLURM partition for the array job."),
    ] = "gpu",
    sbatch_gres: Annotated[
        str,
        typer.Option(
            "--sbatch-gres",
            help="SLURM --gres value; clusters requiring a GPU type need e.g. 'gpu:a4000:1'.",
        ),
    ] = "gpu",
    sbatch_constraint: Annotated[
        str,
        typer.Option("--sbatch-constraint", help="SLURM --constraint for the array job."),
    ] = "[A100|H200|L40|A4000|A5000|A6000]",
) -> None:
    """Schedule + emit per-model inputs, then dispatch via SLURM or run locally."""
    from copal.pipeline import run_pipeline

    run_pipeline(
        receptors_csv=receptors,
        ligands_csv=ligands,
        out_dir=out_dir,
        model_names=[m.strip() for m in models.split(",") if m.strip()],
        batch_size=batch_size,
        run_name=run_name,
        protein_copies=protein_copies,
        ligand_copies=ligand_copies,
        boltz2_affinity_binder=boltz2_affinity_binder,
        done_lookup_path=done_lookup,
        redo_schedule=redo_schedule,
        skip_done_check=skip_done_check,
        executor=executor,
        workers=workers,
        dry_run=dry_run,
        submit=submit,
        sbatch_partition=sbatch_partition,
        sbatch_gres=sbatch_gres,
        sbatch_constraint=sbatch_constraint,
    )


@app.command()
def organize(
    pred_dir: Annotated[
        Path,
        typer.Option("--pred-dir", exists=True, file_okay=False),
    ],
    dst_dir: Annotated[
        Path,
        typer.Option("--dst-dir", file_okay=False),
    ],
    log_path: Annotated[
        Path | None,
        typer.Option("--log-path"),
    ] = None,
    models: Annotated[str, typer.Option("--models")] = "boltz2,af3,rf3",
    layout: Annotated[
        str,
        typer.Option(
            "--layout",
            help="Store layout: 'flat' (under all/, default) or 'chunked' (numeric buckets).",
        ),
    ] = "flat",
    chunk_size: Annotated[
        int,
        typer.Option("--chunk-size", min=1, help="Bucket size when --layout=chunked."),
    ] = 200,
    stage_only: Annotated[bool, typer.Option("--stage-only")] = False,
) -> None:
    """Move raw model outputs into a hierarchical predictions store."""
    from copal.organizer import main as organizer_main

    cli_args = [
        "--pred-dir", str(pred_dir),
        "--dst-dir", str(dst_dir),
        "--models", models,
        "--layout", layout,
        "--chunk-size", str(chunk_size),
    ]
    if log_path is not None:
        cli_args += ["--log-path", str(log_path)]
    if stage_only:
        cli_args.append("--stage-only")

    organizer_main(cli_args)


@app.command()
def collect(
    workflow_dir: Annotated[
        Path,
        typer.Option(
            "--workflow-dir",
            file_okay=False,
            help="Output directory for predictions.csv, per_model_rankings.csv, ensemble_rankings.csv.",
        ),
    ],
    basepath: Annotated[
        Path | None,
        typer.Option(
            "--basepath",
            exists=True,
            file_okay=False,
            help="Organized store directory (e.g. ./run/store/all). Mutually exclusive with --input-csv.",
        ),
    ] = None,
    input_csv: Annotated[
        Path | None,
        typer.Option(
            "--input-csv",
            exists=True,
            dir_okay=False,
            help="Pre-collected predictions.csv; skips raw directory scanning.",
        ),
    ] = None,
    ligands: Annotated[
        Path | None,
        typer.Option(
            "--ligands",
            exists=True,
            dir_okay=False,
            help="Ligands CSV used to infer --expected-ligand-count when not set explicitly.",
        ),
    ] = None,
    labels: Annotated[
        Path | None,
        typer.Option(
            "--labels",
            dir_okay=False,
            help="Optional labels CSV for workflow-level ablation metrics.",
        ),
    ] = None,
    expected_ligand_count: Annotated[
        int | None,
        typer.Option(
            "--expected-ligand-count",
            min=1,
            help="Exact number of ligands required per receptor (defaults to len(--ligands) or 58).",
        ),
    ] = None,
    af3_basepath: Annotated[
        Path | None,
        typer.Option("--af3-basepath", exists=True, file_okay=False),
    ] = None,
    af3_iptm_source: Annotated[
        str,
        typer.Option(
            "--af3-iptm-source",
            help="AF3 ipTM source: 'json' (*_summary_confidences.json, default) or 'base' (CSV).",
        ),
    ] = "json",
    ranking_config: Annotated[
        Path | None,
        typer.Option(
            "--ranking-config",
            exists=True,
            dir_okay=False,
            help="YAML file specifying per-model metric expressions, pooling, and ensemble aggregation.",
        ),
    ] = None,
    metric: Annotated[
        list[str] | None,
        typer.Option(
            "--metric",
            help="Repeatable per-model metric expression: MODEL=EXPR (e.g. 'af3=AF3.iptm[A,B] + AF3.iptm[C,D]').",
        ),
    ] = None,
    pool: Annotated[
        list[str] | None,
        typer.Option(
            "--pool",
            help="Repeatable per-model sample pooling override: MODEL=max|mean|median|min.",
        ),
    ] = None,
    include_models: Annotated[
        str | None,
        typer.Option(
            "--include-models",
            help="Comma-separated ranked model tracks to include in the COPAL ensemble.",
        ),
    ] = None,
    aggregation: Annotated[
        str | None,
        typer.Option(
            "--aggregation",
            help="Ensemble rank aggregation: sum|mean|median|min|max|rrf|weighted_sum|weighted_rrf.",
        ),
    ] = None,
    rrf_k: Annotated[
        int | None,
        typer.Option("--rrf-k", min=0, help="RRF damping constant (default 60)."),
    ] = None,
    weight: Annotated[
        list[str] | None,
        typer.Option(
            "--weight",
            help="Repeatable ensemble model weight: MODEL=FLOAT (for weighted_sum / weighted_rrf).",
        ),
    ] = None,
    skip_ablation: Annotated[bool, typer.Option("--skip-ablation")] = False,
    skip_done_json: Annotated[bool, typer.Option("--skip-done-json")] = False,
) -> None:
    """Collect model scores and build per-model and COPAL ensemble ranking tables."""
    from copal.analysis.metrics import default_ranking_config, load_ranking_config
    from copal.analysis.workflow import collect_and_postprocess

    if (basepath is None) == (input_csv is None):
        raise typer.BadParameter("Provide exactly one of --basepath or --input-csv.")

    cfg = load_ranking_config(ranking_config) if ranking_config is not None else default_ranking_config()
    metric_overrides = _parse_kv_pairs(metric, flag="--metric")
    pool_overrides = _parse_kv_pairs(pool, flag="--pool")
    weight_overrides = {
        k: float(v) for k, v in _parse_kv_pairs(weight, flag="--weight").items()
    }
    include_list = (
        [m.strip() for m in include_models.split(",") if m.strip()]
        if include_models is not None
        else None
    )
    cfg = cfg.with_overrides(
        metric_overrides=metric_overrides or None,
        pool_overrides=pool_overrides or None,
        aggregation=aggregation,
        rrf_k=rrf_k,
        include=include_list,
        weights=weight_overrides or None,
    )

    collect_and_postprocess(
        workflow_dir=workflow_dir,
        basepath=basepath,
        input_csv=input_csv,
        af3_basepath=af3_basepath,
        af3_iptm_source=af3_iptm_source,  # type: ignore[arg-type]
        ligands_path=ligands,
        labels_path=labels,
        expected_ligand_count=expected_ligand_count,
        ranking_config=cfg,
        skip_ablation=skip_ablation,
        skip_done_json=skip_done_json,
    )


@app.command(
    context_settings={
        "allow_extra_args": True,
        "ignore_unknown_options": True,
    },
)
def analyze(ctx: typer.Context) -> None:
    """Run the Hydra-driven single-set analysis.

    Defaults to ``set=refAHL_all_conf_no_leakage``. Override any config group or
    leaf via standard Hydra syntax, for example:

        copal analyze
        copal analyze set=refAHL_conf1
        copal analyze analysis.aggregation=rrf paths.output_root=/tmp/sweep
        copal analyze 'set.filter.confidences=[1,2]'
    """
    from copal.analysis.run import run_with_overrides

    run_with_overrides(ctx.args)


@app.command(
    "sim-matrix",
    context_settings={
        "allow_extra_args": True,
        "ignore_unknown_options": True,
    },
)
def sim_matrix(ctx: typer.Context) -> None:
    """Precompute a pairwise ligand-similarity matrix for the configured pool.

    Methods are defined in src/copal/analysis/chem_sim.py:METHODS:

        copal sim-matrix sim_matrix.method=mcs_order
        copal sim-matrix sim_matrix.method=mcs_any
        copal sim-matrix sim_matrix.method=mcs_penalized

    By default writes to ${paths.data_root}/chem_sim_matrices/<method>.csv;
    override with sim_matrix.out=/path/to/your.csv. The set's ligand pool
    (set.ligands_path) defines the rows/columns.
    """
    from copal.analysis.run import run_sim_matrix_with_overrides

    run_sim_matrix_with_overrides(ctx.args)


@app.command(
    "full-ranking",
    context_settings={
        "allow_extra_args": True,
        "ignore_unknown_options": True,
    },
)
def full_ranking(ctx: typer.Context) -> None:
    """Emit stylized per-model + ensemble ranking .xlsx files (+ full_rankings.csv).

    Reads per_model_rankings.csv + ensemble_rankings.csv from ``workflow_dir``
    and writes ``results/<set.name>/full_rankings/``. Two modes:

        copal full-ranking set=final_n96    # benchmark: uses labels + ligands
        copal full-ranking set=inference    # inference: no labels needed

    Same Hydra override syntax as ``copal analyze``. In benchmark mode, the
    yellow fill highlights each row's true-AHL rank cell; in inference mode
    no yellow fill fires (no true_ahl_id), but mpKT-based orange/green
    coloring still renders.
    """
    from copal.analysis.run import run_full_ranking_with_overrides

    run_full_ranking_with_overrides(ctx.args)


@app.command("seqid-filter")
def seqid_filter(
    queries: Annotated[
        Path,
        typer.Option("--queries", exists=True, dir_okay=False),
    ],
    references: Annotated[
        Path,
        typer.Option("--references", exists=True, dir_okay=False),
    ],
    out_table: Annotated[Path, typer.Option("--out-table")],
    out_leakage: Annotated[Path | None, typer.Option("--out-leakage")] = None,
    threshold: Annotated[float, typer.Option("--threshold")] = 0.40,
    blast_bin: Annotated[
        Path | None,
        typer.Option("--blast-bin", file_okay=False),
    ] = None,
) -> None:
    """BLAST + global-alignment leakage filter between query and reference sequences."""
    from copal.analysis.compute_seqid import main as seqid_main

    cli_args = [
        "--queries", str(queries),
        "--references", str(references),
        "--out-table", str(out_table),
        "--threshold", str(threshold),
    ]
    if out_leakage is not None:
        cli_args += ["--out-leakage", str(out_leakage)]
    if blast_bin is not None:
        cli_args += ["--blast-bin", str(blast_bin)]

    seqid_main(cli_args)


if __name__ == "__main__":
    app()
