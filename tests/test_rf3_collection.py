import pytest

from copal.analysis.collection import collect_all_from_basepath, records_from_model_dir


def test_rf3_interface_csv_identifies_missing_score_file(tmp_path):
    model = tmp_path / "rf3"
    model.mkdir()
    (model / "confidences.csv").write_text(
        "chain_i_interface,chain_j_interface,pae_interface\nA_1,B_1,1.0\n"
    )

    with pytest.raises(FileNotFoundError) as error:
        records_from_model_dir("R", "L", model)
    assert str(model) in str(error.value)
    assert ".score" in str(error.value)


def test_collect_pair_ids_for_quickstart_and_paper_inputs(tmp_path):
    pairs = [
        ("lasr_demo_3oc8", "LASR_DEMO", "3OC8"),
        ("lasr_demo_c4", "LASR_DEMO", "C4"),
        ("metha_001a_ahl03", "METHA_001A", "AHL03"),
        ("metha_001a_heheaa_v2", "METHA_001A", "V2"),
    ]
    for dirname, _, _ in pairs:
        (tmp_path / "confidences" / dirname / "af3").mkdir(parents=True)

    grouped = collect_all_from_basepath(tmp_path)
    assert {(name, lig) for name, by_lig in grouped.items() for lig in by_lig} == {
        (name, lig) for _, name, lig in pairs
    }


def test_rf3_interface_score_uses_companion_metrics(tmp_path):
    model = tmp_path / "rf3"
    model.mkdir()
    (model / "sample.score").write_text(
        "chain_i_interface,chain_j_interface,batch_idx,pae_interface,iptm\n"
        "A_1,B_1,2,0.4,0.1\nB_1,A_1,2,0.3,0.2\n"
    )
    columns = ",".join(f"iptm.iptm_protein_ligand_{i}" for i in range(5))
    (model / "sample_metrics.csv").write_text(f"{columns}\n0.8,0.6,0.7,0.9,0.5\n")

    records = records_from_model_dir("R", "L", model)
    assert [(row["batch_idx"], row["pae_interface"], row["iptm"]) for row in records] == [
        (2, 0.4, 0.7)
    ]
