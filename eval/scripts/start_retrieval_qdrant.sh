#!/usr/bin/env bash
# 启动 Qdrant（docker-compose.qdrant.yml），便于 RAG 检索；需在 eval 目录的上一级执行或任意目录调用本脚本均可。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
docker compose -f docker-compose.qdrant.yml up -d
echo "[ok] Qdrant 已启动  REST http://localhost:6333  Dashboard :6334"
echo "     入库: python scripts/ingest_policy_chunks_to_qdrant.py --recreate"
echo "     配置 config/rag_retrieval.json 中 mode=qdrant"
echo "     验收: python scripts/smoke_qdrant_rag.py --health-only"
