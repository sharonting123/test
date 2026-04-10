#!/usr/bin/env bash
set -euo pipefail

cd /mnt/workspace/AIprojects/codes/eval

DATASET_TAG="${DATASET_TAG:-qwen3_v20260407}"
MILVUS_COLLECTION="${MILVUS_COLLECTION:-policy_chunks_qwen3}"
QDRANT_COLLECTION="${QDRANT_COLLECTION:-policy_chunks_qwen3}"
WEAVIATE_CLASS="${WEAVIATE_CLASS:-PolicyChunkQwen3}"
PGVECTOR_TABLE="${PGVECTOR_TABLE:-policy_chunks_qwen3}"
CHROMA_COLLECTION="${CHROMA_COLLECTION:-policy_chunks_qwen3}"
DEVICE="${DEVICE:-cuda}"
PGVECTOR_DSN="${PGVECTOR_DSN:-postgresql://postgres:postgres@172.22.157.187:5432/postgres}"

python scripts/benchmark_model_db_retrieval_matrix.py \
  --backends all \
  --rag-json data/rag.json \
  --chunks-json /mnt/workspace/AIprojects/agents/vector_index_policy_unzipped/vector_index_policy/policy_chunks.json \
  --faiss-index /mnt/workspace/AIprojects/agents/qwen3-embedding-0.6b/policy.faiss \
  --embedding-model /mnt/workspace/AIprojects/models/embedding/qwen3-embedding-0.6B \
  --dataset-tag "${DATASET_TAG}" \
  --milvus-collection "${MILVUS_COLLECTION}" \
  --qdrant-collection "${QDRANT_COLLECTION}" \
  --weaviate-class "${WEAVIATE_CLASS}" \
  --pgvector-table "${PGVECTOR_TABLE}" \
  --pgvector-dsn "${PGVECTOR_DSN}" \
  --chroma-collection "${CHROMA_COLLECTION}" \
  --k 1 5 10 \
  --search-top-k 10 \
  --device "${DEVICE}" \
  --continue-on-error \
  --out-json /mnt/workspace/AIprojects/codes/eval/results/retrieval_matrix_qwen3.json

