#!/usr/bin/env bash
# 启动 PostgreSQL + pgvector（默认端口 5432，库 eval_rag）
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
docker compose -f docker-compose.pgvector.yml up -d
echo "[ok] Postgres(pgvector) 已启动  postgresql://postgres:postgres@127.0.0.1:5432/eval_rag"
echo "     入库: pip install pgvector psycopg[binary] sentence-transformers torch"
echo "           python scripts/ingest_policy_chunks_to_pgvector.py --dsn postgresql://postgres:postgres@127.0.0.1:5432/eval_rag --recreate"
echo "     配置 config/rag_retrieval.json 中 mode=pgvector"
