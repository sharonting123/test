#!/usr/bin/env python3
"""
将 ``policy_chunks.json`` 用指定句向量编码后写入 Qdrant（COSINE，与 FAISS 归一化 + IP 语义一致）。

前置：已启动 Qdrant（推荐 ``docker compose -f docker-compose.qdrant.yml up -d``，或 ``docker run -p 6333:6333 qdrant/qdrant``）。

用法（在 eval 目录下）：
    pip install qdrant-client sentence-transformers torch

    python scripts/ingest_policy_chunks_to_qdrant.py \\
      --url http://localhost:6333 \\
      --collection policy_chunks \\
      --chunks-json ../../agents/vector_index_policy_unzipped/vector_index_policy/policy_chunks.json \\
      --embedding-model ../../models/temp/text2vec-base-chinese

    # 覆盖已有集合
    python scripts/ingest_policy_chunks_to_qdrant.py --recreate ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(EVAL_ROOT))

from utils.rag_retrieval_config import load_rag_retrieval_config, resolve_path


def main() -> None:
    ap = argparse.ArgumentParser(description="policy_chunks.json → Qdrant")
    ap.add_argument("--url", default="http://172.22.157.187:6333", help="Qdrant HTTP 地址")
    ap.add_argument("--collection", default="policy_chunks", help="集合名")
    ap.add_argument("--api-key", default="", help="可选 API Key")
    ap.add_argument("--chunks-json", type=Path, default=None)
    ap.add_argument("--embedding-model", default=None)
    ap.add_argument("--dataset-tag", default="", help="可选数据分区标签，用于区分批次/租户")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument(
        "--recreate",
        action="store_true",
        help="删除同名集合后重建",
    )
    args = ap.parse_args()

    cfg = load_rag_retrieval_config()
    if args.chunks_json is not None:
        chunks_path = args.chunks_json.resolve()
    else:
        ch = cfg.get("chunks_json")
        if not ch:
            raise SystemExit("请指定 --chunks-json 或配置 rag_retrieval 中 chunks_json")
        chunks_path = resolve_path(EVAL_ROOT, str(ch))

    model_name = args.embedding_model or cfg.get("embedding_model")
    if not model_name:
        raise SystemExit("请指定 --embedding-model 或 rag_retrieval.embedding_model")
    dataset_tag = (args.dataset_tag or "").strip()

    if not chunks_path.is_file():
        raise SystemExit(f"chunks 不存在: {chunks_path}")

    raw = json.loads(chunks_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise SystemExit("chunks 须为非空 JSON 数组")

    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams
    from sentence_transformers import SentenceTransformer

    try:
        import torch

        dev = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
        if args.device == "cuda" and dev == "cpu":
            print("[warn] CUDA 不可用，改用 cpu")
    except Exception:
        dev = "cpu"

    def text_for_encode(rec):
        if isinstance(rec, str):
            return rec
        return (rec.get("text") or "").strip()

    texts = [text_for_encode(r) for r in raw]

    mn = str(model_name).strip()
    local = Path(mn).expanduser()
    st_id = str(local.resolve()) if local.is_dir() else mn
    st = SentenceTransformer(st_id, device=dev)
    dim = int(st.get_sentence_embedding_dimension())

    key = (args.api_key or "").strip() or None
    client = QdrantClient(url=args.url.strip(), api_key=key)

    if args.recreate:
        try:
            client.delete_collection(args.collection)
        except Exception:
            pass

    def _exists(name: str) -> bool:
        try:
            return client.collection_exists(name)
        except AttributeError:
            names = {c.name for c in client.get_collections().collections}
            return name in names

    if not _exists(args.collection):
        client.create_collection(
            collection_name=args.collection,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )

    emb = st.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
        batch_size=args.batch_size,
    )

    points: list[PointStruct] = []
    for i, rec in enumerate(raw):
        vec = emb[i].astype("float32").tolist()
        payload: dict = {"row": i}
        if isinstance(rec, dict):
            if rec.get("policy_id") is not None:
                payload["policy_id"] = rec["policy_id"]
            if rec.get("chunk_index") is not None:
                payload["chunk_index"] = rec["chunk_index"]
        if dataset_tag:
            payload["dataset_tag"] = dataset_tag
        points.append(PointStruct(id=i, vector=vec, payload=payload))

    batch = 128
    for off in range(0, len(points), batch):
        client.upsert(collection_name=args.collection, points=points[off : off + batch])

    n = client.get_collection(args.collection).points_count
    print(
        f"完成：集合={args.collection} 点数={n} 维度={dim} "
        f"dataset_tag={dataset_tag or '-'} chunks={chunks_path}"
    )


if __name__ == "__main__":
    main()
