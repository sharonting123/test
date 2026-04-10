#!/usr/bin/env bash
# 云 API 跑评测：强制 USE_API=1，并加载 config/env（请在 env 里填 DASHSCOPE_API_KEY）
set -euo pipefail
EVAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$EVAL_ROOT"

if [[ -f config/env ]]; then
  set -a
  # shellcheck source=/dev/null
  source config/env
  set +a
fi

export USE_API=1
if [[ -z "${DASHSCOPE_API_KEY:-}" ]]; then
  echo "错误: 未设置 DASHSCOPE_API_KEY。请在 config/env 中填写 export DASHSCOPE_API_KEY=sk-..." >&2
  exit 1
fi

exec python3 run_eval.py "$@"
