"""Exercise input generation, chunk dispatch, and both public CLI wrappers on CPU."""

import csv
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from copal import organizer
from copal.analysis import compute_seqid
from copal.cli import app

QUICKSTART = Path(__file__).resolve().parents[1] / "examples" / "quickstart"


@pytest.mark.parametrize("executor", ["local", "slurm"])
def test_predict_chunk_dispatch(executor, tmp_path, monkeypatch):
    run_dir = tmp_path / "copal run"
    wrapper = tmp_path / "test wrapper.sh"
    wrapper.write_text('#!/bin/sh\nset -eu\ntest "$#" = 2\nprintf "%s" "$1" > "$2/input-path"\n')
    wrapper.chmod(0o755)
    for model in ("AF3", "BOLTZ2", "RF3"):
        monkeypatch.setenv(f"COPAL_{model}_SCRIPT", str(wrapper))

    result = CliRunner().invoke(app, [
        "predict", "--receptors", str(QUICKSTART / "receptors.csv"),
        "--ligands", str(QUICKSTART / "ligands.csv"), "--out-dir", str(run_dir),
        "--batch-size", "6", "--executor", executor, "--skip-done-check",
    ])
    assert result.exit_code == 0, result.exception

    commands = (run_dir / "copal.cmds").read_text().splitlines()
    assert len(commands) == 3
    for index, model in enumerate(("AF3", "Boltz2", "RF3"), start=1):
        chunk_dir = run_dir / "inputs" / model / "0"
        output = run_dir / "outs" / model / "0"
        assert shlex.split(commands[index - 1]) == [str(wrapper), str(chunk_dir), str(output)]
        if executor == "slurm":
            # Run the generated task script with the fixture wrapper on the local CPU.
            subprocess.run(
                ["bash", str(run_dir / "copal.sbatch")],
                env={**os.environ, "SLURM_ARRAY_TASK_ID": str(index)},
                check=True,
            )
        assert (output / "input-path").read_text() == str(chunk_dir)
        assert {path.stem for path in chunk_dir.iterdir()} == {
            f"{receptor}_{ligand}" for receptor in ("LasR_demo", "SdiA_demo")
            for ligand in ("3OC8", "3OC12", "C4")
        }

    inputs = run_dir / "inputs"
    af3 = json.loads((inputs / "AF3/0/LasR_demo_C4.json").read_text())
    boltz = yaml.safe_load((inputs / "Boltz2/0/LasR_demo_C4.yaml").read_text())
    rf3 = json.loads((inputs / "RF3/0/LasR_demo_C4.json").read_text())
    smiles = "CCCC(=O)N[C@H]1CCOC1=O"
    assert af3["sequences"][1]["ligand"]["smiles"] == smiles
    assert boltz["sequences"][1]["ligand"]["smiles"] == smiles
    assert rf3["components"][1]["smiles"] == smiles


@pytest.mark.parametrize("cli", ["typer", "module"])
def test_organize_entry_points(cli, tmp_path, monkeypatch):
    (tmp_path / "AF3").mkdir()
    log = tmp_path / "log.json"
    args = [
        "--pred-dir", str(tmp_path), "--dst-dir", str(tmp_path / "store"),
        "--log-path", str(log), "--models", "af3", "--stage-only",
    ]
    if cli == "typer":
        result = CliRunner().invoke(app, ["organize", *args])
        assert result.exit_code == 0, result.exception
    else:
        monkeypatch.setattr(sys, "argv", ["copal.organizer", *args])
        organizer.main()
    [record] = json.loads(log.read_text()).values()
    assert set(record) == {"af3"}
    assert record["af3"]["processed"] == 0


@pytest.mark.parametrize("cli", ["typer", "module"])
def test_seqid_filter_entry_points(cli, tmp_path, monkeypatch):
    queries = tmp_path / "queries.csv"
    refs = tmp_path / "references.csv"
    table = tmp_path / "pairwise.csv"
    queries.write_text("receptor_id,seq\nquery,ACDE\n")
    refs.write_text("receptor_id,seq\nref,ACDE\n")
    monkeypatch.setattr(compute_seqid, "run_blast", lambda *_: {})
    args = [
        "--queries", str(queries), "--references", str(refs), "--out-table", str(table),
        "--blast-bin", str(tmp_path),
    ]
    if cli == "typer":
        result = CliRunner().invoke(app, ["seqid-filter", *args])
        assert result.exit_code == 0, result.exception
    else:
        monkeypatch.setattr(sys, "argv", ["copal.analysis.compute_seqid", *args])
        compute_seqid.main()
    with table.open() as stream:
        [row] = csv.DictReader(stream)
    assert row["query_id"] == "query"
    assert float(row["ref_seq_id"]) == 1.0
    assert float(row["ref_aln_coverage"]) == 1.0
