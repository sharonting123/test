#!/usr/bin/env python3
"""
将 ``policy_chunks.json`` 用指定句向量编码后写入 Weaviate（**cosine** 距离 + L2 归一化向量，与 Qdrant COSINE 一致）。

前置：已启动 Weaviate（本地 Docker）：
    cd eval
    docker compose -f docker-compose.weaviate.yml up -d

用法（在 eval 目录下）：
    pip install weaviate-client sentence-transformers torch

    python scripts/ingest_policy_chunks_to_weaviate.py \\
      --host localhost --http-port 8080 --grpc-port 50051 \\
      --class-name PolicyChunk \\
      --chunks-json ../../agents/vector_index_policy_unzipped/vector_index_policy/policy_chunks.json \\
      --embedding-model ../../models/temp/text2vec-base-chinese

    python scripts/ingest_policy_chunks_to_weaviate.py --recreate ...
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
from utils.weaviate_retriever import DEFAULT_WEAVIATE_CLASS

# 与 Configure.Vectors.self_provided() 生成的 vectorConfig.default 一致；须用命名向量写入，否则仅对象上可见向量、HNSW 不索引 default，nearVector 恒为空。
WEAVIATE_NAMED_VECTOR = "default"


def main() -> None:
    ap = argparse.ArgumentParser(description="policy_chunks.json → Weaviate")
    ap.add_argument("--host", default="172.22.157.187")
    ap.add_argument("--http-port", type=int, default=8080)
    ap.add_argument("--grpc-port", type=int, default=50051)
    ap.add_argument("--api-key", default="", help="可选 API Key（匿名本地可空）")
    ap.add_argument("--class-name", default=DEFAULT_WEAVIATE_CLASS, help="Weaviate 类名（PascalCase）")
    ap.add_argument("--chunks-json", type=Path, default=None)
    ap.add_argument("--embedding-model", default=None)
    ap.add_argument("--dataset-tag", default="", help="可选数据分区标签，用于区分批次/租户")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument(
        "--recreate",
        action="store_true",
        help="删除同名类后重建",
    )
    ap.add_argument(
        "--insert-batch",
        type=int,
        default=200,
        help="insert_many 每批条数（过大可能单次请求过大）",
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

    import weaviate
    from weaviate.classes.config import Configure, DataType, Property, VectorDistances
    from weaviate.classes.data import DataObject
    from weaviate.classes.init import Auth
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

    h = args.host.strip()
    key = (args.api_key or "").strip() or None
    if key:
        client = weaviate.connect_to_custom(
            http_host=h,
            http_port=int(args.http_port),
            http_secure=False,
            grpc_host=h,
            grpc_port=int(args.grpc_port),
            grpc_secure=False,
            auth_credentials=Auth.api_key(key),
        )
    else:
        client = weaviate.connect_to_local(
            host=h,
            port=int(args.http_port),
            grpc_port=int(args.grpc_port),
        )

    class_name = args.class_name.strip()
    try:
        if client.collections.exists(class_name):
            coll = client.collections.get(class_name)
            n = coll.aggregate.over_all(total_count=True).total_count or 0
            if int(n) > 0 and not args.recreate:
                print(
                    f"类 {class_name} 已存在且非空（约 {n} 条）；若需覆盖请加 --recreate",
                    file=sys.stderr,
                )
                raise SystemExit(1)
            client.collections.delete(class_name)

        client.collections.create(
            name=class_name,
            vector_config=Configure.Vectors.self_provided(
                vector_index_config=Configure.VectorIndex.hnsw(
                    distance_metric=VectorDistances.COSINE),
            ),
            properties=[
                Property(name="row", data_type=DataType.INT),
                Property(name="policy_id", data_type=DataType.INT),
                Property(name="chunk_index", data_type=DataType.INT),
                Property(name="dataset_tag", data_type=DataType.TEXT),
            ],
        )

        collection = client.collections.get(class_name)
        n = len(raw)
        ib = max(1, int(args.insert_batch))

        for off in range(0, n, ib):
            batch_objs: list[DataObject] = []
            for j in range(off, min(off + ib, n)):
                rec = raw[j]
                vec = emb[j].tolist()
                pid = -1
                cix = -1
                if isinstance(rec, dict):
                    if rec.get("policy_id") is not None:
                        pid = int(rec["policy_id"])
                    if rec.get("chunk_index") is not None:
                        cix = int(rec["chunk_index"])
                properties = {"row": j, "policy_id": pid, "chunk_index": cix}
                if dataset_tag:
                    properties["dataset_tag"] = dataset_tag
                batch_objs.append(
                    DataObject(
                        properties=properties,
                        vector={WEAVIATE_NAMED_VECTOR: vec},
                    )
                )
            result = collection.data.insert_many(batch_objs)
            if result.has_errors:
                raise SystemExit(
                    f"insert_many 失败: errors={result.errors}"
                )

        total = collection.aggregate.over_all(total_count=True).total_count
        print(
            f"完成：类={class_name} 对象数={total} 维度={dim} dataset_tag={dataset_tag or '-'} "
            f"{h}:{args.http_port} gRPC={args.grpc_port} chunks={chunks_path}"
        )
    finally:
        client.close()


if __name__ == "__main__":
    main()
