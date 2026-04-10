#!/usr/bin/env bash
# FAISS 无需 Docker；仅检查 policy.faiss 与 policy_chunks.json 是否存在（路径与 config/rag_retrieval.json 默认一致）。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CHUNKS="$ROOT/../../agents/vector_index_policy_unzipped/vector_index_policy/policy_chunks.json"
FAISS_IDX="$ROOT/../../agents/vector_index_policy_unzipped/vector_index_policy/policy.faiss"
for f in "$CHUNKS" "$FAISS_IDX"; do
  if [[ ! -f "$f" ]]; then
    echo "[err] 缺少文件: $f" >&2
    exit 1
  fi
done
echo "[ok] FAISS 索引与 chunks 已就绪"
echo "     配置 config/rag_retrieval.json 中 mode=faiss（faiss_index / chunks_json 指向上述路径）"
echo "     评测: python run_eval.py --task rag ..."
