#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
adapter="$PWD/models/adapter"
if [ "$(wc -c < "$adapter/adapter_model.safetensors")" -lt 200000000 ]; then
  echo "Adapter missing. Run git lfs pull first." >&2
  exit 1
fi
exec vllm serve "${BASE_MODEL:-Qwen/Qwen3.8-27B-FP8}" \
  --served-model-name qwen3.8-27b-fp8 --host 127.0.0.1 --port 8008 \
  --max-model-len 131072 --gpu-memory-utilization 0.90 --max-num-seqs 4 \
  --enable-prefix-caching --reasoning-parser qwen3 --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --enable-lora --max-lora-rank 16 --lora-modules "cad-tools=$adapter"
