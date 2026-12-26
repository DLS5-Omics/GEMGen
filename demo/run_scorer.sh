#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ckpt="${SCORER_DIR:-models/scorer}"
LD_LIBRARY_PATH= "${PYTHON:-python}" -m gemgen.scorer \
  --model_path "$ckpt/model.safetensors" --variant "${SCORER_VARIANT:-auto}" \
  --data_path "${SCORER_INPUT:-data/scorer_test_demo.tsv}" \
  --output_path "${SCORER_OUTPUT:-results/scorer_test_demo_with_score.tsv}" \
  --batch_size "${BATCH_SIZE:-32}" --save_input_columns "$@"
