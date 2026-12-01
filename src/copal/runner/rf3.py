"""RosettaFold3 (Foundry) manager — writes RF3 JSON and emits the per-chunk shell command."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from copal.runner.base import Manager


class RF3Manager(Manager):
    MODEL_ID = "rf3"
    SCRIPT_ENV_VAR = "COPAL_RF3_SCRIPT"
    SCRIPT_DEFAULT = "rf3.sh"

    def __init__(self, run_name: str, out_dir: Path, in_dir: Path):
        super().__init__(run_name, "RF3", datetime.now().strftime("%Y-%m-%d"), out_dir, in_dir)

    def check_done(self, name: str, chunk: str) -> bool:
        return (self.out_dir / chunk / f"{name}.score").exists() or any(
            (self.out_dir / chunk / name).glob("seed-*_sample-*/*_model.cif")
        )

    # -- input construction --------------------------------------------

    def make_protein_input(self, ids, prot_info: dict):
        return [
            {"chain_id": i, "seq": prot_info["sequence"], "msa_path": prot_info["msa_path"]}
            for i in ids
        ]

    def make_ligand_input(self, ids, lig_info):
        return [{"chain_id": i, "smiles": lig_info} for i in ids]

    def make_dna_input(self, ids, dna_info: dict):
        return [{"chain_id": i, "seq": dna_info["sequence"]} for i in ids]

    def make_rna_input(self, ids, rna_info: dict):
        return [
            {"chain_id": i, "seq": rna_info["sequence"], "msa_path": rna_info["msa_path"]}
            for i in ids
        ]

    def assemble_component_inputs(self, single_input_components, complex_name: str, extra=None):
        return (complex_name, {"name": complex_name, "components": single_input_components})

    # -- IO --------------------------------------------------------------

    def save_inputs(self, inputs):
        for pair in inputs:
            self.save_single_input(pair)

    def save_single_input(self, pair):
        chunk_id, (complex_name, payload) = pair
        (self.in_dir / str(chunk_id)).mkdir(exist_ok=True)
        with open(self.in_dir / str(chunk_id) / f"{complex_name}.json", "w") as fh:
            json.dump(payload, fh)

    def get_input_path(self, complex_name: str, chunk: str) -> Path:
        return self.in_dir / chunk / f"{complex_name}.json"
