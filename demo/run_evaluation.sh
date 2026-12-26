#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
args=()
if [[ -n "${GT_CSV:-}" ]]; then args+=(--evaluate_hit --gt_csv "$GT_CSV"); fi
"${PYTHON:-python}" -m gemgen.evaluation \
  --input_json "${GENERATOR_OUTPUT:-results/test_generator_output.json}" \
  --output_csv "${EVALUATION_OUTPUT:-results/test_evaluation_output.csv}" \
  --evaluate_properties --n_jobs "${N_JOBS:-2}" "${args[@]}" "$@"
