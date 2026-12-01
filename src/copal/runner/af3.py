"""AlphaFold 3 manager — writes AF3 JSON and emits the per-chunk shell command."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from copal.runner.base import Manager


def _abs_msa_path(msa_path):
    """Absolutize an MSA path for the AF3 JSON.

    AF3 resolves ``unpairedMsaPath`` relative to the input JSON's own
    directory, not the CWD — so a repo-root-relative path (e.g.
    ``data/benchmark_msas/N.a3m``) would not be found. Pass-through when
    falsy (no MSA configured).
    """
    if not msa_path:
        return msa_path
    return str(Path(msa_path).expanduser().resolve())


class AF3Manager(Manager):
    MODEL_ID = "af3"
    SCRIPT_ENV_VAR = "COPAL_AF3_SCRIPT"
    SCRIPT_DEFAULT = "af3.sh"

    def __init__(self, run_name: str, out_dir: Path, in_dir: Path):
        super().__init__(run_name, "AF3", datetime.now().strftime("%Y-%m-%d"), out_dir, in_dir)

    def check_done(self, name: str, chunk: str) -> bool:
        return (self.out_dir / chunk / name.lower() / f"{name.lower()}_model.cif").exists()

    # -- input construction --------------------------------------------

    def make_protein_input(self, ids, prot_info: dict):
        return [{
            "protein": {
                "id": ids,
                "sequence": prot_info["sequence"],
                "unpairedMsaPath": _abs_msa_path(prot_info["msa_path"]),
                "pairedMsa": "",
                "templates": [],
            }
        }]

    def make_ligand_input(self, ids, lig_info):
        return [{"ligand": {"id": ids, "smiles": lig_info}}]

    def make_dna_input(self, ids, dna_info: dict):
        return [{"dna": {"id": ids, "sequence": dna_info["sequence"]}}]

    def make_rna_input(self, ids, rna_info: dict):
        return [{
            "rna": {
                "id": ids,
                "sequence": rna_info["sequence"],
                "unpairedMsaPath": _abs_msa_path(rna_info["msa_path"]),
                "pairedMsa": "",
                "templates": [],
            }
        }]

    def assemble_component_inputs(self, single_input_components, complex_name: str, extra=None):
        return (
            complex_name,
            {
                "name": complex_name,
                "modelSeeds": [3],
                "sequences": single_input_components,
                "dialect": "alphafold3",
                "version": 3,
            },
        )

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
