#!/usr/bin/env bash
# 本地 GPU（CUDA）跑评测：强制 USE_API=0，并加载 config/env 里的 CUDA 相关变量。
set -euo pipefail
EVAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$EVAL_ROOT"

if [[ -f config/env ]]; then
  set -a
  # shellcheck source=/dev/null
  source config/env
  set +a
fi

export USE_API=0
export ZHEN_DEVICE="${ZHEN_DEVICE:-cuda}"

exec python3 run_eval.py "$@"
