# Try COPAL ranking on a CPU

From the repository root, run this command with a new output directory.

```sh
uv run bash examples/cpu-ranking/run.sh /tmp/copal-cpu-example
```

The example ranks four ligands for one illustrative receptor. In `scores.csv`, the AF3 and RF3 columns contain invented scores for exercising the workflow. The ligand annotations come from the bundled ligand table. The script expands each score into five sample files and adds placeholder CIFs. It runs the same organization, collection, and label-free ranking commands used after model inference.

Inspect `workflow/per_model_rankings.csv` and `workflow/ensemble_rankings.csv` in your output directory. AHL02 and AHL03 share first place with a rank sum of 4. The CSV and Excel reports are under `results/inference/full_rankings/`.
