# COPAL

Combining Ordered Predictions of Audited Ligands

![COPAL pipeline](docs/copal_image.png)

**Co-folding ranking of protein–ligand pairs across AlphaFold 3, Boltz2, and RosettaFold3.**

COPAL takes a CSV of protein receptors and a CSV of small-molecule ligands,
runs each receptor × ligand pair through a configurable subset of
{AlphaFold 3, Boltz2, RosettaFold3} on a SLURM cluster, and ranks the
ligands per receptor using an ensemble of confidence-derived scores.

[Read the preprint](https://www.biorxiv.org/content/10.64898/2026.09.04.749498v1) · [Cite us](#cite-us)

> **Try the RALPH-BLAST inference tool in your browser — no install:**
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/davinan/COPAL/blob/main/applications/RALPH_blastp_inference.ipynb)
> BLAST a LuxR sequence against the RALPH database (10,496 homologs + 153 RefAHL
> receptors) and read off per-model + COPAL ligand rankings. See
> [`applications/RALPH_blastp_inference.ipynb`](applications/RALPH_blastp_inference.ipynb).

```
                  receptors.csv         ligands.csv
                       │                     │
                       ▼                     ▼
                       └──────► copal predict ◄──────┐
                                  │                  │
              ┌───────────────────┼───────────────────┐
              ▼                   ▼                   ▼
            AF3 JSON          Boltz2 YAML         RF3 JSON
              │                   │                   │
              └─── SLURM array job (per chunk) ──────┘
                                  │
                                  ▼
                       inputs/, outs/ (predictions)
                                  │
                                  ▼
                          copal organize
                                  │
                                  ▼
                           copal collect
                     (per-model + COPAL rankings)
                                  │
                       ┌──────────┴──────────┐
                       ▼                     ▼
              copal full-ranking      copal analyze
              (stylized .xlsx;        (benchmark mode:
               label-free, works      top-K, Kendall τ,
               with set=inference)    ablation, etc.)
```

## Quickstart

Install the package with [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
```

Try COPAL ranking on a CPU with illustrative model outputs. From the repository
root, choose a new output directory and run:

```bash
uv run bash examples/cpu-ranking/run.sh ./copal-cpu-example
```

The example exercises organization, score collection, and ligand ranking.
See the [CPU example](examples/cpu-ranking/README.md) for the expected outputs.

To generate fresh predictions with installed model backends, run the toy example
(two receptors and three ligands):

```bash
cd examples/quickstart
./run.sh                # see examples/quickstart/README.md for prerequisites
```

To predict on **your own** data, just supply two CSVs:

```bash
# Cluster (SLURM) — default
uv run copal predict \
    --receptors my_proteins.csv \
    --ligands   my_ligands.csv \
    --out-dir   ./run \
    --models    af3,boltz2,rf3

# Workstation (no SLURM)
uv run copal predict \
    --receptors my_proteins.csv \
    --ligands   my_ligands.csv \
    --out-dir   ./run \
    --models    af3,boltz2,rf3 \
    --executor  local
```

CSV schemas are documented in [`docs/input_formats.md`](docs/input_formats.md).
The minimum is `receptor_id,seq` and `ligand_id,smiles`.

After the SLURM array completes, organize the raw outputs and rank them.
`copal analyze` is **Hydra-driven** — you pick a benchmark *set* and override
config leaves with `key=value` syntax (no `--flags`):

```bash
# 1. Build the hierarchical predictions store from raw outputs.
uv run copal organize --pred-dir ./run/outs --dst-dir ./run/store

# 2. Collect model scores and build the per-model and ensemble ranking tables.
uv run copal collect \
    --basepath ./run/store/all \
    --workflow-dir ./run/workflow \
    --ligands my_ligands.csv

# 3. Emit the wide CSV and stylized Excel ranking workbooks.
uv run copal full-ranking set=inference \
    paths.workflow_dir=./run/workflow paths.output_root=./run/results
```

`copal analyze` requires a *set* whose labels CSV carries cognate-AHL ground
truth; for arbitrary data with no labels, use `copal full-ranking set=inference`.
See [`USAGE.md`](USAGE.md) for the full CLI and [`docs/reproduce_paper.md`](docs/reproduce_paper.md)
for the canonical benchmark workflow.

## What you need installed

COPAL itself is pure Python (managed via `uv sync`). The structure
prediction models are external — the repository ships **documentation +
patches**, not the model source:

- **AlphaFold 3** — clone <https://github.com/google-deepmind/alphafold3>,
  apply the optional `third_party/alphafold3-patches/` patch (see
  [`INSTALLATION.md`](INSTALLATION.md)). CC-BY-NC-SA 4.0; non-commercial only.
- **Boltz2** — `pip install boltz` or clone <https://github.com/jwohlwend/boltz>.
  MIT licensed.
- **RosettaFold3 / Foundry** — clone the `production` branch of
  <https://github.com/RosettaCommons/foundry>. BSD-3-Clause.
- **BLAST+** — only required for the RALPH BLAST baseline and the
  `copal seqid-filter` leakage check.

Full setup (containers, weights, env vars) is in
[`INSTALLATION.md`](INSTALLATION.md).

## Reproducing the paper

The [reproduction instructions](REPRODUCE.md) cover benchmark analysis from
the paper's pre-collected `predictions.csv` and fresh inference with the three
model backends. The pre-collected table and raw model predictions require
external data. Archive links are pending. The CPU example above includes its
own illustrative inputs.

See the [paper workflow](docs/reproduce_paper.md) for the commands used to
generate the analysis artifacts and [artifact schemas](docs/artifacts.md) for
the output columns.

## Repository layout

```
copal/
├── src/copal/             # importable Python package
│   ├── pipeline.py        # `copal predict`: schedule + emit per-model inputs + SLURM script
│   ├── runner/            # in-tree AF3/Boltz2/RF3 managers + shell templates
│   ├── analysis/          # the analysis pipeline
│   │   ├── collection.py  #   model confidence files to per-sample records
│   │   ├── metrics.py     #   safe AST metric expressions & ranking config
│   │   ├── ranking.py     #   per-model and rank-based COPAL ensemble rankings
│   │   ├── reports.py     #   benchmark tables and ranking workbooks
│   │   ├── workflow.py    #   collect, benchmark, and full-ranking workflows
│   │   ├── pipeline.py    #   legacy CLI shim and compatible Python imports
│   │   ├── run.py         #   Hydra entrypoints for analyze / full-ranking / sim-matrix
│   │   ├── chem_sim.py    #   MCS ligand-similarity methods + pairwise matrix builder
│   │   └── sets.py        #   benchmark-set filtering (split/confidence/leakage/…)
│   ├── config/            # Hydra config tree (set/, analysis/, paths/, sim_matrix/)
│   ├── io/                # receptor & ligand CSV schema + validation
│   ├── prediction_path_managers.py
│   ├── organizer.py
│   └── cli.py             # `copal` entry point (Typer)
├── data/                  # small inputs shipped with the repo
├── examples/              # quickstart + benchmark pointers
├── baselines/ralph_blast/ # BLAST homology baseline
├── third_party/alphafold3-patches/  # 7-decimal AF3 confidence patch (CC-BY-NC-SA 4.0)
├── docs/                  # input formats, pipeline overview, artifacts, reproduction
├── pyproject.toml
└── README.md (this file)
```

The `copal` CLI has seven subcommands: `predict` (schedule + run inference),
`organize` (stage raw outputs), `collect` (collect scores and compute rankings),
`analyze` (benchmark analysis), `full-ranking` (stylized ranking workbooks),
`sim-matrix` (precompute ligand-similarity matrices), and `seqid-filter`
(sequence-identity leakage filter). Run `copal --help` or see [`USAGE.md`](USAGE.md).

## Cite us

If you use COPAL or RALPH, please cite our preprint.

Davi Nakajima An, Amy L. Schaefer, Szu-Min Chang, Bianxia Bai, Charlotte I. Mulligan, Yasuhiro Oda, E. Peter Greenberg, and Frank DiMaio.
**COPAL: An ensemble of protein-ligand co-folding models enriches preferred ligand predictions for the LuxR-family of quorum sensing receptors.**
bioRxiv (2026). [Read the preprint](https://www.biorxiv.org/content/10.64898/2026.09.04.749498v1).
DOI: [10.64898/2026.09.04.749498](https://doi.org/10.64898/2026.09.04.749498).

Davi Nakajima An and Amy L. Schaefer share first authorship.

```bibtex
@article{an2026copal,
  title = {COPAL: An ensemble of protein-ligand co-folding models enriches preferred ligand predictions for the LuxR-family of quorum sensing receptors},
  author = {An, Davi Nakajima and Schaefer, Amy L. and Chang, Szu-Min and Bai, Bianxia and Mulligan, Charlotte I. and Oda, Yasuhiro and Greenberg, E. Peter and DiMaio, Frank},
  journal = {bioRxiv},
  note = {Davi Nakajima An and Amy L. Schaefer share first authorship},
  year = {2026},
  doi = {10.64898/2026.09.04.749498},
  url = {https://www.biorxiv.org/content/10.64898/2026.09.04.749498v1}
}
```

## License

The COPAL source code is licensed under the **MIT License** (see
[`LICENSE`](LICENSE)). The AlphaFold 3 derivative file under
`third_party/alphafold3-patches/confidence_types.py` is **CC-BY-NC-SA 4.0**
(see that directory's `LICENSE` and `NOTICE`). External models invoked at
runtime carry their own licenses — see [`NOTICE`](NOTICE).
