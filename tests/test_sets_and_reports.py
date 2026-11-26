"""Unit tests for BenchmarkSet filtering and report builders (CSV + Excel + mpKT)."""

import pandas as pd
import pytest
from openpyxl import load_workbook

from copal.analysis.reports import (
    build_full_rankings,
    build_mpkt,
    build_ranked_excel,
)
from copal.analysis.sets import BenchmarkSetSpec, load_set


def test_benchmark_set_all_five_filter_axes(tmp_path):
    labels_csv = tmp_path / "labels.csv"
    labels_csv.write_text(
        "refahl_id,split,refahl_confidence_rating,true_ahl_id,true_ahl_abbrev\n"
        "R1,RefAHL,1,AHL01,3OC4\n"
        "R2,RefAHL,2,AHL02,3OC6\n"
        "R3_SHORT,RefAHL,1,AHL01,3OC4\n"
        "R4,wetlabexp,1,AHL01,3OC4\n"
        "R5,RefAHL,1,AHL03,3OC8\n"
    )
    nl_csv = tmp_path / "no_leakage.csv"
    nl_csv.write_text("refahl_id\nR1\nR2\nR3_SHORT\nR4\n")
    ligands_csv = tmp_path / "ligands.csv"
    ligands_csv.write_text("AHLid,abbreviation,subcategory,smi\nAHL01,3OC4,Short,CCCC\n")

    spec = BenchmarkSetSpec(
        name="filtered",
        splits=("RefAHL",),
        confidences=(1,),
        no_leakage_csvs=(nl_csv,),
        exclude_suffixes=("SHORT",),
        include_names=("R1", "R5"),
    )
    bset = load_set(spec, labels_csv, ligands_csv)
    assert bset.n_luxrs() == 1
    assert bset.labels["LuxR_name"].tolist() == ["R1"]

    # Inference mode allows None paths without failing.
    inf_set = load_set(BenchmarkSetSpec(name="inference"), None, None)
    assert inf_set.is_empty()
    assert inf_set.ligands.empty


def test_build_full_rankings_has_unique_columns():
    labels = pd.DataFrame([{
        "LuxR_name": "R1",
        "split": "RefAHL",
        "confidence": 1,
        "true_ahl_id": "AHL01",
        "true_ahl_abbrev": "3OC4",
    }])
    ligands = pd.DataFrame([
        {"AHLid": "AHL01", "abbreviation": "3OC4", "subcategory": "Short"},
        {"AHLid": "AHL02", "abbreviation": "3OC6", "subcategory": "Short"},
    ])
    rankings = pd.DataFrame([
        {"luxr": "R1", "ahl": "AHL01", "model": "af3", "rank": 1.0},
        {"luxr": "R1", "ahl": "AHL02", "model": "af3", "rank": 2.0},
    ])
    ensemble = pd.DataFrame([
        {"luxr": "R1", "ahl": "AHL01", "ensemble_rank": 1.0},
        {"luxr": "R1", "ahl": "AHL02", "ensemble_rank": 2.0},
    ])
    out = build_full_rankings(labels, rankings, ensemble, ligands)
    assert len(out.columns) == len(set(out.columns))
    assert list(out.columns).count("true_ahl_abbrev") == 1


def test_build_ranked_excel_dynamic_columns_and_tie_aware_rank(tmp_path):
    # Create 65 ligands (> 58) with a tie at rank 1 for AHL01 and AHL02 (true AHL = AHL02).
    n = 65
    ahls = [f"AHL{i:02d}" for i in range(1, n + 1)]
    ligands = pd.DataFrame({
        "AHLid": ahls,
        "abbreviation": [f"L{i}" for i in range(1, n + 1)],
        "subcategory": ["Short"] * n,
    })
    labels = pd.DataFrame([{
        "LuxR_name": "R1",
        "split": "RefAHL",
        "confidence": 1,
        "true_ahl_id": "AHL02",
        "true_ahl_abbrev": "L2",
    }])
    ranks = [1.0, 1.0] + [float(i) for i in range(3, n + 1)]
    scores = [0.95, 0.95] + [round(0.90 - i * 0.005, 4) for i in range(n - 2)]
    rankings = pd.DataFrame({
        "luxr": ["R1"] * n,
        "ahl": ahls,
        "model": ["af3"] * n,
        "rank": ranks,
        "score": scores,
    })
    ensemble = pd.DataFrame({
        "luxr": ["R1"] * n,
        "ahl": ahls,
        "ensemble_rank": ranks,
        "ensemble_score": scores,
    })
    mpkt = pd.DataFrame([{"LuxR_name": "R1", "mpKT": 0.75}])

    out_xlsx = tmp_path / "AF3.xlsx"
    build_ranked_excel("af3", rankings, ensemble, labels, ligands, mpkt, out_xlsx)

    wb = load_workbook(out_xlsx)
    ws = wb.active
    headers = [c.value for c in ws[1]]
    assert headers[-1] == "rank_65"
    assert len(headers) == 8 + 65
    # Deterministic tie order: AHL01 in rank_1 column, AHL02 in rank_2 column,
    # and true_ahl_id_ranking reports the tie-aware rank (1), not column position (2).
    assert ws["I2"].value == "AHL01"
    assert ws["J2"].value == "AHL02"
    assert ws["H2"].value == 1
    assert ws["J2"].fill.fgColor.rgb == "00FFFF00"
    assert ws["G2"].fill.fgColor.rgb == "0092D050"
    wb.close()


def test_build_mpkt_perfect_and_reversed_agreement():
    labels = pd.DataFrame([{"LuxR_name": "R_AGREE"}, {"LuxR_name": "R_REVERSE"}])
    rankings = pd.DataFrame([
        {"luxr": "R_AGREE", "ahl": "L1", "model": "af3", "rank": 1.0},
        {"luxr": "R_AGREE", "ahl": "L2", "model": "af3", "rank": 2.0},
        {"luxr": "R_AGREE", "ahl": "L3", "model": "af3", "rank": 3.0},
        {"luxr": "R_AGREE", "ahl": "L1", "model": "rf3", "rank": 1.0},
        {"luxr": "R_AGREE", "ahl": "L2", "model": "rf3", "rank": 2.0},
        {"luxr": "R_AGREE", "ahl": "L3", "model": "rf3", "rank": 3.0},
        {"luxr": "R_REVERSE", "ahl": "L1", "model": "af3", "rank": 1.0},
        {"luxr": "R_REVERSE", "ahl": "L2", "model": "af3", "rank": 2.0},
        {"luxr": "R_REVERSE", "ahl": "L3", "model": "af3", "rank": 3.0},
        {"luxr": "R_REVERSE", "ahl": "L1", "model": "rf3", "rank": 3.0},
        {"luxr": "R_REVERSE", "ahl": "L2", "model": "rf3", "rank": 2.0},
        {"luxr": "R_REVERSE", "ahl": "L3", "model": "rf3", "rank": 1.0},
    ])
    ens_true = pd.DataFrame([
        {"LuxR_name": "R_AGREE", "true_rank": 1.0},
        {"LuxR_name": "R_REVERSE", "true_rank": 2.0},
    ])
    mpkt = build_mpkt(labels, rankings, ens_true).set_index("LuxR_name")["mpKT"].to_dict()
    assert mpkt["R_AGREE"] == pytest.approx(1.0)
    assert mpkt["R_REVERSE"] == pytest.approx(-1.0)
