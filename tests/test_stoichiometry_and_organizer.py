"""Unit tests for variable stoichiometry, schema validation, PAE masks, and organizer layouts."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from copal.analysis.collection import records_from_model_dir
from copal.cli import app
from copal.io.schema import load_ligands_csv, load_receptors_csv
from copal.organizer import Organizer, split_pair_name
from copal.prediction_path_managers import (
    AF3PathManager,
    _extract_matrix_pair_metrics,
    _interface_mask,
)
from copal.runner.ensemble import EnsembleManager
from copal.runner.sbatch import make_sbatch_file


def test_schema_aliases_chain_count_and_validation(tmp_path):
    rec = tmp_path / "receptors.csv"
    rec.write_text("receptor_id,LuxR_name,sequence,chain_count\nR1,legacy_R1,ACDE,2\nR2,legacy_R2,FGHI,\n")
    rdf = load_receptors_csv(rec)
    assert list(rdf["receptor_id"]) == ["R1", "R2"]
    assert list(rdf["chain_count"]) == [2, 1]

    rec_alias = tmp_path / "receptors_alias.csv"
    rec_alias.write_text("refahl_id,sequence\nA1,ACDE\n")
    assert list(load_receptors_csv(rec_alias)["receptor_id"]) == ["A1"]

    lig = tmp_path / "ligands.csv"
    lig.write_text("AHLid,smi,copies\nL1,CCCC,2\n")
    ldf = load_ligands_csv(lig)
    assert list(ldf["ligand_id"]) == ["L1"]
    assert list(ldf["chain_count"]) == [2]

    bad = tmp_path / "bad.csv"
    bad.write_text("receptor_id,seq,chain_count\nR1,ACDE,0\n")
    with pytest.raises(ValueError, match="chain_count"):
        load_receptors_csv(bad)


def test_variable_stoichiometry_predict_inputs_and_boltz2_binder(tmp_path):
    rec = tmp_path / "receptors.csv"
    rec.write_text("receptor_id,seq,chain_count\nDimerR,ACDEFG,2\n")
    lig = tmp_path / "ligands.csv"
    lig.write_text("ligand_id,smiles,chain_count\nC4,CCCC(=O)N[C@H]1CCOC1=O,2\n")
    out_dir = tmp_path / "run"

    res = CliRunner().invoke(app, [
        "predict",
        "--receptors", str(rec),
        "--ligands", str(lig),
        "--out-dir", str(out_dir),
        "--executor", "local",
        "--dry-run",
        "--skip-done-check",
    ])
    assert res.exit_code == 0, res.exception

    af3 = json.loads((out_dir / "inputs/AF3/0/DimerR_C4.json").read_text())
    assert af3["sequences"][0]["protein"]["id"] == ["A", "B"]
    assert af3["sequences"][1]["ligand"]["id"] == ["C", "D"]

    boltz = yaml.safe_load((out_dir / "inputs/Boltz2/0/DimerR_C4.yaml").read_text())
    assert [next(iter(s.values()))["id"] for s in boltz["sequences"]] == ["A", "B", "C", "D"]
    assert boltz["properties"] == [{"affinity": {"binder": "C"}}]

    rf3 = json.loads((out_dir / "inputs/RF3/0/DimerR_C4.json").read_text())
    assert [c["chain_id"] for c in rf3["components"]] == ["A", "B", "C", "D"]


def test_ensemble_empty_list_override_emits_zero_inputs(tmp_path):
    rec = tmp_path / "receptors.csv"
    rec.write_text("receptor_id,seq\nR1,ACDE\n")
    lig = tmp_path / "ligands.csv"
    lig.write_text("ligand_id,smiles\nL1,CCCC\n")

    em = EnsembleManager(models=["af3"], run_name="test", working_dir=tmp_path / "work")
    em.make_inputs(
        components=[{"R1_L1": ([("protein", "R1", 1), ("ligand", "L1", 1)], None)}],
        model_list_override={"af3": set()},
        protein_csv=rec,
        protein_name_col="receptor_id",
        ligand_csv=lig,
        ligand_name_col="ligand_id",
    )
    assert list((tmp_path / "work/inputs/AF3").rglob("*.json")) == []


def test_empty_sbatch_writes_zero_lines(tmp_path):
    make_sbatch_file([], tmp_path, job_name="empty")
    assert (tmp_path / "empty.cmds").read_text() == ""


def test_interface_mask_excludes_third_chain():
    chain_ids = np.array(["A", "A", "B", "C"])
    mask = _interface_mask(chain_ids, "A", "B")
    # Indices (0,2), (1,2), (2,0), (2,1) only — chain C (index 3) must never be selected.
    assert mask[:, 3].sum() == 0
    assert mask[3, :].sum() == 0
    assert mask.sum() == 4


def test_multichain_af3_extraction_and_boltz2_dict_flattening(tmp_path):
    pred_dir = tmp_path / "AF3" / "chunk0" / "dimer_c4"
    for idx in range(5):
        sdir = pred_dir / f"seed-1_sample-{idx}"
        sdir.mkdir(parents=True)
        (sdir / f"dimer_c4_seed-1_sample-{idx}_model.cif").write_text("data_x\n")
        conf = {
            "pae": [
                [0, 1, 2, 3],
                [1, 0, 4, 5],
                [2, 4, 0, 6],
                [3, 5, 6, 0],
            ],
            "token_chain_ids": ["A", "B", "C", "D"],
        }
        summ = {
            "chain_pair_iptm": [
                [1.0, 0.80, 0.70, 0.20],
                [0.80, 1.0, 0.30, 0.75],
                [0.70, 0.30, 1.0, 0.65],
                [0.20, 0.75, 0.65, 1.0],
            ],
            "chain_pair_pae_min": [[0, 1, 2, 3], [1, 0, 4, 5], [2, 4, 0, 6], [3, 5, 6, 0]],
        }
        (sdir / f"dimer_c4_seed-1_sample-{idx}_confidences.json").write_text(json.dumps(conf))
        (sdir / f"dimer_c4_seed-1_sample-{idx}_summary_confidences.json").write_text(json.dumps(summ))

    mgr = AF3PathManager(tmp_path / "AF3")
    store = tmp_path / "store"
    Organizer({"af3": mgr}, store, layout="flat").organize()

    af3_conf_dir = store / "all" / "DIMER" / "confidences" / "dimer_c4" / "af3"
    recs = records_from_model_dir("DIMER", "C4", af3_conf_dir)
    assert len(recs) == 5
    assert recs[0]["iptm__A_B"] == pytest.approx(0.80)
    assert recs[0]["iptm__C_D"] == pytest.approx(0.65)
    assert recs[0]["pae_interface__A_C"] == pytest.approx(2.0)

    # Boltz2 asymmetric pair_chains_iptm nested dict
    boltz_pairs = _extract_matrix_pair_metrics(
        {"0": {"0": 1.0, "1": 0.72}, "1": {"0": 0.84, "1": 1.0}},
        "iptm",
        chains=["A", "B"],
    )
    assert boltz_pairs == {"iptm__A_B": pytest.approx(0.72), "iptm__B_A": pytest.approx(0.84)}


def test_organizer_layouts_and_pair_splitting(tmp_path):
    flat = Organizer({}, tmp_path, layout="flat")
    chunked = Organizer({}, tmp_path, layout="chunked", chunk_size=200)
    assert flat.get_range_string("prot_1") == "all"
    assert flat.get_range_string("RALPH0250") == "all"
    assert chunked.get_range_string("RALPH0250") == "200_to_399"
    assert chunked.get_range_string("LasR_demo") == "all"

    assert split_pair_name("metha_001a_ahl03") == ("metha_001a", "ahl03")
    assert split_pair_name("LasR_demo_3OC8") == ("LasR_demo", "3OC8")
    assert split_pair_name("METHA_001A_HEHEAA_V2") == ("METHA_001A", "V2")
    assert Path(tmp_path).exists()
