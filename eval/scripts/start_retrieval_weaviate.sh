#!/usr/bin/env bash
# 启动 Weaviate（HTTP 8080 / gRPC 50051）
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
docker compose -f docker-compose.weaviate.yml up -d
echo "[ok] Weaviate 已启动  HTTP http://localhost:8080  gRPC :50051"
echo "     入库: pip install weaviate-client sentence-transformers torch"
echo "           python scripts/ingest_policy_chunks_to_weaviate.py --recreate"
echo "     配置 config/rag_retrieval.json 中 mode=weaviate"
