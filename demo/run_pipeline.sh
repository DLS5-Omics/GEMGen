#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
dest="${RESULT_DIR:-results/pipeline}"
mkdir -p "$(dirname "$dest")"
mkdir "$dest"
export GENERATOR_OUTPUT="$dest/generated.json" EVALUATION_OUTPUT="$dest/evaluated.csv"
export SCORER_INPUT="$EVALUATION_OUTPUT" SCORER_OUTPUT="$dest/scores.csv"
export SAMPLE_COUNT="${SAMPLE_COUNT:-10}"
bash demo/run_generator.sh
bash demo/run_evaluation.sh
bash demo/run_scorer.sh
"${PYTHON:-python}" demo/check_pipeline.py "$dest"
echo "Completed $dest"
