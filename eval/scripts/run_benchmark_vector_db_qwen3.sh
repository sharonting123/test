#!/usr/bin/env bash
set -euo pipefail

cd /mnt/workspace/AIprojects/codes/eval

DATASET_TAG="${DATASET_TAG:-qwen3_v20260407}"
# 与 bge-m3 物理隔离：每模型独立集合/表名
MILVUS_COLLECTION="${MILVUS_COLLECTION:-policy_chunks_qwen3}"
QDRANT_COLLECTION="${QDRANT_COLLECTION:-policy_chunks_qwen3}"
WEAVIATE_CLASS="${WEAVIATE_CLASS:-PolicyChunkQwen3}"
PGVECTOR_TABLE="${PGVECTOR_TABLE:-policy_chunks_qwen3}"
CHROMA_COLLECTION="${CHROMA_COLLECTION:-policy_chunks_qwen3}"
TOP_K="${TOP_K:-10}"
DEVICE="${DEVICE:-cuda}"
PGVECTOR_DSN="${PGVECTOR_DSN:-postgresql://postgres:postgres@172.22.157.187:5432/postgres}"
RECREATE="${RECREATE:-0}"

RECREATE_FLAG=""
if [[ "${RECREATE}" == "1" ]]; then
  RECREATE_FLAG="--recreate"
fi

python scripts/benchmark_vector_db_perf.py \
  --backends all \
  --chunks-json /mnt/workspace/AIprojects/agents/vector_index_policy_unzipped/vector_index_policy/policy_chunks.json \
  --rag-json data/rag.json \
  --embedding-model /mnt/workspace/AIprojects/models/embedding/qwen3-embedding-0.6B \
  --dataset-tag "${DATASET_TAG}" \
  --milvus-collection "${MILVUS_COLLECTION}" \
  --qdrant-collection "${QDRANT_COLLECTION}" \
  --weaviate-class "${WEAVIATE_CLASS}" \
  --pgvector-table "${PGVECTOR_TABLE}" \
  --pgvector-dsn "${PGVECTOR_DSN}" \
  --chroma-collection "${CHROMA_COLLECTION}" \
  --device "${DEVICE}" \
  --top-k "${TOP_K}" \
  ${RECREATE_FLAG} \
  --out-json /mnt/workspace/AIprojects/codes/eval/results/vector_db_perf_qwen3.json

