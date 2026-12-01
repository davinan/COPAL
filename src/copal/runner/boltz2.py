"""Boltz2 manager — writes Boltz2 YAML and emits the per-chunk shell command."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import yaml

from copal.runner.base import Manager


class Boltz2Manager(Manager):
    MODEL_ID = "boltz2"
    SCRIPT_ENV_VAR = "COPAL_BOLTZ2_SCRIPT"
    SCRIPT_DEFAULT = "boltz2.sh"

    def __init__(self, run_name: str, out_dir: Path, in_dir: Path, num_models: int = 5):
        super().__init__(run_name, "Boltz2", datetime.now().strftime("%Y-%m-%d"), out_dir, in_dir)
        self.num_models = num_models

    def check_done(self, name: str, chunk: str) -> bool:
        return (
            self.out_dir / chunk / f"boltz_results_{chunk}"
            / "predictions" / name / f"{name}_model_0.cif"
        ).exists()

    # -- input construction --------------------------------------------

    def make_protein_input(self, ids, prot_info: dict):
        return [
            {"protein": {"id": i, "sequence": prot_info["sequence"], "msa": prot_info["msa_path"]}}
            for i in ids
        ]

    def make_ligand_input(self, ids, lig_info):
        return [{"ligand": {"id": i, "smiles": lig_info}} for i in ids]

    def make_dna_input(self, ids, dna_info: dict):
        return [{"dna": {"id": i, "sequence": dna_info["sequence"]}} for i in ids]

    def make_rna_input(self, ids, rna_info: dict):
        return [{"rna": {"id": i, "sequence": rna_info["sequence"]}} for i in ids]

    def assemble_component_inputs(self, single_input_components, complex_name: str, extra=None):
        payload = {"sequences": single_input_components}
        if extra is not None:
            payload.update(extra)
        return (complex_name, payload)

    # -- IO --------------------------------------------------------------

    def save_inputs(self, inputs):
        for pair in inputs:
            self.save_single_input(pair)

    def save_single_input(self, pair):
        chunk_id, (complex_name, payload) = pair
        (self.in_dir / str(chunk_id)).mkdir(exist_ok=True)
        with open(self.in_dir / str(chunk_id) / f"{complex_name}.yaml", "w") as fh:
            yaml.dump(payload, fh)

    def get_input_path(self, complex_name: str, chunk: str) -> Path:
        return self.in_dir / chunk / f"{complex_name}.yaml"
