#!/usr/bin/env bash
# GLM-4-9B-Chat：seed42n100 全场景评测 + 推理 benchmark（报告第四章含 TTFT/Token/s/显存/效率分）
#
# 前置：
#   - 权重在默认目录或 export ZHEN_LOCAL_GLM4_9B=/path/to/glm-4-9b-chat
#   - 本地 GPU：export USE_API=0  ZHEN_DEVICE=cuda  （或依赖 config/env）
#
# 用法（在任意目录）：
#   bash /path/to/eval/scripts/run_eval_glm4_9b_seed42n100.sh
#
# 可选：
#   SKIP_BENCHMARK=1           跳过 benchmark，只跑评测
#   BENCHMARK_JSON=.../x.json  指定 benchmark 输出路径
#   MODEL=glm-4-9b-chat        一般无需改（本脚本默认即此）

set -euo pipefail
export MODEL="${MODEL:-glm-4-9b-chat}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/run_eval_seed42n100.sh"
