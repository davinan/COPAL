"""CPU workflow regression outputs captured from COPAL commit 36d7359."""

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from openpyxl import load_workbook

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cpu-ranking"
BASELINE = Path(__file__).with_name("test_workflow_data")


def assert_csv_matches(output, baseline):
    pd.testing.assert_frame_equal(pd.read_csv(output), pd.read_csv(BASELINE / baseline))


@pytest.fixture(scope="module")
def cpu_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("cpu-workflow")
    output = root / "run"
    # Use the CLI and interpreter installed alongside the running pytest.
    env = {**os.environ, "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"}
    subprocess.run(["bash", EXAMPLE / "run.sh", output], cwd=root, env=env, check=True)
    return output


def test_cpu_example(cpu_run):
    workflow = cpu_run / "workflow"
    predictions = pd.read_csv(workflow / "predictions.csv")
    expected = pd.read_csv(BASELINE / "collected.csv")
    # Collection traverses model directories in filesystem order.
    key = ["model", "ahl", "batch_idx"]
    pd.testing.assert_frame_equal(
        predictions.sort_values(key, ignore_index=True),
        expected.sort_values(key, ignore_index=True),
    )
    assert_csv_matches(workflow / "per_model_rankings.csv", "per_model_rankings.csv")
    assert_csv_matches(workflow / "ensemble_rankings.csv", "ensemble_rankings.csv")

    reports = cpu_run / "results" / "inference" / "full_rankings"
    assert_csv_matches(reports / "full_rankings.csv", "inference.csv")
    book = load_workbook(reports / "ENSEMBLE.xlsx")
    sheet = book.active
    assert [c.value for c in sheet["I2":"L2"][0]] == ["AHL02", "AHL03", "AHL01", "AHL04"]
    assert [c.value for c in sheet["I4":"L4"][0]] == [4, 4, 5, 7]
    assert sheet["G2"].fill.fgColor.rgb == "00FFA500"
    book.close()


def test_labeled_benchmark_recomputes_ensemble(cpu_run, tmp_path):
    labels = tmp_path / "labels.csv"
    labels.write_text(
        "refahl_id,split,refahl_confidence_rating,true_ahl_id,true_ahl_abbrev\n"
        "demo,RefAHL,1,ahl03,3OC8\n"
    )
    subprocess.run(
        [
            Path(sys.executable).with_name("copal"), "analyze", "set=all_data",
            f"set.labels_path={labels}", f"set.ligands_path={EXAMPLE / 'scores.csv'}",
            f"paths.workflow_dir={cpu_run / 'workflow'}", f"paths.output_root={tmp_path}",
            "analysis.per_model_split=[AF3,RF3]", "analysis.aggregation=max",
        ],
        cwd=tmp_path,
        check=True,
    )
    reports = tmp_path / "all_data"
    assert_csv_matches(reports / "full_rankings/full_rankings.csv", "labeled_max.csv")
    performance = pd.read_csv(reports / "ranking_performance/ranking_performance.csv")
    assert performance[["LuxR_name", "AF3", "RF3", "Ensemble"]].values.tolist() == [
        ["DEMO", 3, 1, 2]
    ]
