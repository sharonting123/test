#!/usr/bin/env bash
# 完整流程（单模型）：① benchmark_inference → ② run_eval（含报告第四章推理效率）
#
# 抽样 seed42、每任务 100 条（数据目录 data/seed42n100），结果 ->
#   results/by_model/<模型名>/seed42n100/<run_id>.json
#   results/by_model/<模型名>/benchmark_<模型名>.json
#
# 用法（在 eval 根目录外也可）：
#   bash scripts/run_eval_seed42n100.sh
#   MODEL=glm-4-9b-chat bash scripts/run_eval_seed42n100.sh
#   MODEL=qwen3-8b-instruct USE_API=0 ZHEN_DEVICE=cuda bash scripts/run_eval_seed42n100.sh
#
# 可选环境变量：
#   SKIP_BENCHMARK=1              跳过①，仅跑评测（需已有 BENCHMARK_JSON 或接受报告里 benchmark 为空）
#   BENCHMARK_JSON=path/to.json   覆盖默认 results/by_model/<模型>/benchmark_<模型>.json
#   USE_API=0                     本地 HF；GLM-4 本地目录见 ZHEN_LOCAL_GLM4_9B / models/Zhipu/glm-4-9b-chat
#   ZHEN_DEEPSEEK_INT8=1          DeepSeek-V2-Lite 显存紧时 INT8
#
# 多模型合并 benchmark（可选，用于横向效率分）：
#   python scripts/merge_benchmark_json.py --by-model -o results/benchmark_bundle.json
#   python run_eval.py --model m1 m2 m3 --data-dir data/seed42n100 --by-model-subdir seed42n100 \
#     --benchmark-json results/benchmark_bundle.json

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MODEL="${MODEL:-deepseek-v2-lite}"
MODEL_SAFE="${MODEL//\//_}"
BENCHMARK_JSON="${BENCHMARK_JSON:-results/by_model/${MODEL_SAFE}/benchmark_${MODEL_SAFE}.json}"

if [[ "${SKIP_BENCHMARK:-0}" != "1" ]]; then
  echo "▶ 先执行 benchmark：$MODEL -> $BENCHMARK_JSON"
  mkdir -p "$(dirname "$BENCHMARK_JSON")"
  python scripts/benchmark_inference.py \
    --model "$MODEL" \
    --output "$BENCHMARK_JSON"
fi

exec python run_eval.py \
  --model "$MODEL" \
  --task all \
  --mode both \
  --data-dir data/seed42n100 \
  --by-model-subdir seed42n100 \
  --benchmark-json "$BENCHMARK_JSON"
