#!/usr/bin/env bash
# 清空评测用到的向量库对象（旧名 policy_chunks + 新名按模型分集合）。
# 用法（在 eval 目录下）：
#   bash scripts/clear_vector_dbs_eval.sh
# 或：
#   /mnt/workspace/AIprojects/codes/eval/scripts/clear_vector_dbs_eval.sh

set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/_clear_vector_dbs_eval.py
