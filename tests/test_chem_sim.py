"""Unit tests for RDKit MCS chemical similarity invariants."""

import math

import pandas as pd
import pytest

from copal.analysis.chem_sim import (
    compute_pairwise_matrix,
    get_rdkit,
    mcs_similarity,
    mcs_similarity_penalized,
    mcs_similarity_smiles,
)


def test_mcs_bond_order_invariants_on_ahl_pair():
    Chem, _ = get_rdkit()
    # Saturated C8-HSL vs mono-unsaturated C8:1-HSL (single C=C bond difference)
    sat = "CCCCCCCC(=O)N[C@H]1CCOC1=O"
    unsat = "CCC/C=C/CCC(=O)N[C@H]1CCOC1=O"
    mol_a = Chem.MolFromSmiles(sat)
    mol_b = Chem.MolFromSmiles(unsat)

    s_order = mcs_similarity(mol_a, mol_b, bond_mode="order")
    s_pen = mcs_similarity_penalized(mol_a, mol_b)
    s_any = mcs_similarity(mol_a, mol_b, bond_mode="any")

    assert s_order == pytest.approx(mcs_similarity_smiles(sat, unsat))
    assert s_order < s_pen < s_any
    assert s_any == pytest.approx(1.0)
    assert mcs_similarity_penalized(mol_a, mol_a) == pytest.approx(1.0)
    assert math.isnan(mcs_similarity_smiles("not-a-smiles", sat))


def test_pairwise_matrix_symmetric_with_unit_diagonal():
    ligands = pd.DataFrame([
        {"AHLid": "AHL01", "smi": "CCCC(=O)N[C@H]1CCOC1=O"},
        {"AHLid": "AHL02", "smi": "CCCCCC(=O)N[C@H]1CCOC1=O"},
        {"AHLid": "AHL03", "smi": "CCCCCCCC(=O)N[C@H]1CCOC1=O"},
    ])
    mat = compute_pairwise_matrix(ligands, "mcs_penalized")
    assert list(mat.index) == ["AHL01", "AHL02", "AHL03"]
    assert list(mat.columns) == ["AHL01", "AHL02", "AHL03"]
    for cid in mat.index:
        assert mat.loc[cid, cid] == pytest.approx(1.0)
    assert mat.loc["AHL01", "AHL02"] == pytest.approx(mat.loc["AHL02", "AHL01"])
    assert mat.loc["AHL01", "AHL02"] > mat.loc["AHL01", "AHL03"]
