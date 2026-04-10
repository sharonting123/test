#!/usr/bin/env bash
# 全量 1200：data/ 下三套 JSON，结果 -> results/by_model/<模型名>/full1200/
# 用法：在任意目录执行  bash /path/to/eval/scripts/run_eval_full1200.sh
# 可选：export MODEL=...  USE_API=0  ZHEN_DEVICE=cuda  CUDA_VISIBLE_DEVICES=0
# 可选：export SKIP_BENCHMARK=1 跳过推理打桩

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MODEL="${MODEL:-qwen3-8b-instruct}"
MODEL_SAFE="${MODEL//\//_}"
BENCHMARK_JSON="${BENCHMARK_JSON:-results/by_model/${MODEL_SAFE}/benchmark_${MODEL_SAFE}.json}"

if [[ "${SKIP_BENCHMARK:-0}" != "1" ]]; then
  echo "▶ 先执行 benchmark：$MODEL -> $BENCHMARK_JSON"
  python scripts/benchmark_inference.py \
    --model "$MODEL" \
    --output "$BENCHMARK_JSON"
fi

exec python run_eval.py \
  --model "$MODEL" \
  --task all \
  --mode both \
  --data-dir data \
  --by-model-subdir full1200 \
  --benchmark-json "$BENCHMARK_JSON"
