#!/usr/bin/env python3
"""
将 ``policy_chunks.json`` 用指定句向量编码后写入 Milvus（**IP** 度量 + L2 归一化向量，与 FAISS IndexFlatIP 一致）。

前置：已启动 Milvus（推荐 ``docker compose -f docker-compose.milvus.yml up -d``，默认 gRPC **19530**；亦见官方 standalone 文档）。

用法（在 eval 目录下）：
    pip install pymilvus sentence-transformers torch

    python scripts/ingest_policy_chunks_to_milvus.py \\
      --host 127.0.0.1 --port 19530 \\
      --collection policy_chunks \\
      --chunks-json ../../agents/vector_index_policy_unzipped/vector_index_policy/policy_chunks.json \\
      --embedding-model ../../models/temp/text2vec-base-chinese

    python scripts/ingest_policy_chunks_to_milvus.py --recreate ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(EVAL_ROOT))

from utils.milvus_retriever import (
    CONN_ALIAS,
    FIELD_CIDX,
    FIELD_ID,
    FIELD_PID,
    FIELD_VEC,
)
from utils.rag_retrieval_config import load_rag_retrieval_config, resolve_path


def main() -> None:
    ap = argparse.ArgumentParser(description="policy_chunks.json → Milvus")
    ap.add_argument("--host", default="172.22.157.187")
    ap.add_argument("--port", default="19530")
    ap.add_argument("--user", default="")
    ap.add_argument("--password", default="")
    ap.add_argument("--collection", default="policy_chunks")
    ap.add_argument("--chunks-json", type=Path, default=None)
    ap.add_argument("--embedding-model", default=None)
    ap.add_argument("--dataset-tag", default="", help="可选数据分区标签，用于区分批次/租户")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--recreate", action="store_true")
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

    from pymilvus import (
        Collection,
        CollectionSchema,
        DataType,
        FieldSchema,
        connections,
        utility,
    )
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

    emb = st.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
        batch_size=args.batch_size,
    ).astype("float32")

    if connections.has_connection(CONN_ALIAS):
        connections.disconnect(CONN_ALIAS)

    kw: dict = {
        "alias": CONN_ALIAS,
        "host": args.host.strip(),
        "port": str(args.port).strip(),
    }
    u = (args.user or "").strip()
    p = (args.password or "").strip()
    if u:
        kw["user"] = u
    if p:
        kw["password"] = p
    connections.connect(**kw)

    name = args.collection.strip()
    if utility.has_collection(name, using=CONN_ALIAS):
        coll = Collection(name, using=CONN_ALIAS)
        if int(coll.num_entities) > 0 and not args.recreate:
            print(
                f"集合 {name} 已存在且非空；若需覆盖请加 --recreate",
                file=sys.stderr,
            )
            raise SystemExit(1)
        utility.drop_collection(name, using=CONN_ALIAS)

    fields = [
        FieldSchema(name=FIELD_ID, dtype=DataType.INT64, is_primary=True, auto_id=False),
        FieldSchema(name=FIELD_VEC, dtype=DataType.FLOAT_VECTOR, dim=dim),
        FieldSchema(name=FIELD_PID, dtype=DataType.INT64),
        FieldSchema(name=FIELD_CIDX, dtype=DataType.INT64),
        FieldSchema(name="dataset_tag", dtype=DataType.VARCHAR, max_length=128),
    ]
    schema = CollectionSchema(fields=fields, description="policy chunks (eval)")
    collection = Collection(name=name, schema=schema, using=CONN_ALIAS)

    n = len(raw)
    ids = list(range(n))
    policy_ids: list[int] = []
    chunk_indices: list[int] = []
    dataset_tags: list[str] = []
    for rec in raw:
        if isinstance(rec, dict):
            pid = rec.get("policy_id")
            policy_ids.append(int(pid) if pid is not None else -1)
            cix = rec.get("chunk_index")
            chunk_indices.append(int(cix) if cix is not None else -1)
            dataset_tags.append(dataset_tag)
        else:
            policy_ids.append(-1)
            chunk_indices.append(-1)
            dataset_tags.append(dataset_tag)

    vecs = [emb[i].tolist() for i in range(n)]

    batch = 500
    for off in range(0, n, batch):
        collection.insert(
            [
                ids[off : off + batch],
                vecs[off : off + batch],
                policy_ids[off : off + batch],
                chunk_indices[off : off + batch],
                dataset_tags[off : off + batch],
            ]
        )

    collection.flush()

    nlist = min(128, max(8, n // 4))
    collection.create_index(
        field_name=FIELD_VEC,
        index_params={
            "metric_type": "IP",
            "index_type": "IVF_FLAT",
            "params": {"nlist": nlist},
        },
    )

    collection.load()
    num = collection.num_entities
    print(
        f"完成：集合={name} 实体数={num} 维度={dim} dataset_tag={dataset_tag or '-'} "
        f"连接={args.host}:{args.port} chunks={chunks_path}"
    )


if __name__ == "__main__":
    main()
