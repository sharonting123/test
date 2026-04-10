#!/usr/bin/env bash
# 启动 Milvus standalone（etcd + minio），gRPC 19530；首次启动需等待就绪。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
docker compose -f docker-compose.milvus.yml up -d
echo "等待 Milvus 健康检查 http://127.0.0.1:9091/healthz ..."
ok=0
for _ in $(seq 1 90); do
  if curl -sf http://127.0.0.1:9091/healthz >/dev/null 2>&1; then
    echo "[ok] Milvus 已就绪  gRPC 127.0.0.1:19530"
    ok=1
    break
  fi
  sleep 2
done
if [[ "$ok" -ne 1 ]]; then
  echo "[warn] 健康检查超时，请执行: curl http://127.0.0.1:9091/healthz  或  docker compose -f docker-compose.milvus.yml logs standalone" >&2
fi
echo "     入库: pip install pymilvus sentence-transformers torch"
echo "           python scripts/ingest_policy_chunks_to_milvus.py --host 127.0.0.1 --port 19530 --collection policy_chunks --recreate"
echo "     配置 config/rag_retrieval.json 中 mode=milvus"
