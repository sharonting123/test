#!/usr/bin/env bash
# 启动 Chroma Server（HTTP 8000）。rag_eval 在 config/rag_retrieval.json 中设 mode=chroma 即可使用。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
docker compose -f docker-compose.chroma.yml up -d
echo "[ok] Chroma 已启动  http://localhost:8000  heartbeat: /api/v2/heartbeat"
echo "     pip install chromadb sentence-transformers torch"
echo "     python scripts/ingest_policy_chunks_to_chroma.py --recreate"
echo "     将 config/rag_retrieval.json 的 mode 设为 chroma（并核对 chroma_host / chroma_port / chroma_collection）"
