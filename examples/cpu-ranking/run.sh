#!/usr/bin/env bash
# Run with "uv run bash examples/cpu-ranking/run.sh NEW_OUTPUT_DIRECTORY".
set -euo pipefail
example=$(cd "$(dirname "$0")" && pwd)
mkdir -- "${1:?Supply a new output directory}"
out=$(cd "$1" && pwd)
python "$example/make_fixture.py" "$out/raw"
copal organize --pred-dir "$out/raw" --dst-dir "$out/store" --models af3,rf3
python -m copal.analysis.pipeline \
    --basepath "$out/store/all" --workflow-dir "$out/workflow" --output-root "$out/results" \
    --labels-path "$out/no_labels.csv" --ligands-path "$example/scores.csv" --skip-generate
copal full-ranking set=inference 'analysis.per_model_split=[AF3,RF3]' \
    "paths.workflow_dir=$out/workflow" "paths.output_root=$out/results"
