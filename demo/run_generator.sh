#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
ckpt="${GENERATOR_DIR:-$root/models/generator/checkpoint1}"
export VLLM_USE_V1=0
LD_LIBRARY_PATH= "${PYTHON:-python}" -m gemgen.generator \
  --tokenizer_path "$ckpt" --ckpt_path "$ckpt" \
  --input_file "${PROMPTS:-data/generator_prompts.txt}" \
  --output_file "${GENERATOR_OUTPUT:-results/test_generator_output.json}" \
  --sample_count "${SAMPLE_COUNT:-100}" --sample_batch_size "${SAMPLE_BATCH_SIZE:-10}" \
  --seed "${SEED:-0}" "$@"
