#!/usr/bin/env python3
"""
将 ``policy_chunks.json`` 用指定句向量编码后写入 Chroma Server（**cosine** 空间，向量 **L2 归一化**）。

前置：已启动 Chroma（``docker compose -f docker-compose.chroma.yml up -d``，HTTP 8000）。

用法（在 eval 目录下）：
    pip install chromadb sentence-transformers torch

    python scripts/ingest_policy_chunks_to_chroma.py \\
      --host localhost --port 8000 \\
      --collection policy_chunks \\
      --chunks-json ../../agents/vector_index_policy_unzipped/vector_index_policy/policy_chunks.json \\
      --embedding-model ../../models/temp/text2vec-base-chinese

    python scripts/ingest_policy_chunks_to_chroma.py --recreate ...

若已装 chromadb 后出现 ``protobuf`` 版本错误（如 TensorFlow 报 gencode/runtime 不一致），多半是 chromadb 依赖把 protobuf 降到了 5.x，请执行::

    pip install "protobuf>=6.31.1,<7"

（与 TensorFlow 2.21+、weaviate-client 的约束兼顾；评测建议单独 venv。）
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
from utils.chroma_retriever import DEFAULT_CHROMA_COLLECTION


def main() -> None:
    ap = argparse.ArgumentParser(description="policy_chunks.json → Chroma Server")
    ap.add_argument("--host", default="172.22.157.187")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--collection", default=DEFAULT_CHROMA_COLLECTION)
    ap.add_argument("--chunks-json", type=Path, default=None)
    ap.add_argument("--embedding-model", default=None)
    ap.add_argument("--dataset-tag", default="", help="可选数据分区标签，用于区分批次/租户")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--batch-size", type=int, default=64, help="SentenceTransformer encode 批大小")
    ap.add_argument(
        "--insert-batch",
        type=int,
        default=200,
        help="collection.add 每批条数",
    )
    ap.add_argument("--recreate", action="store_true", help="删除同名 collection 后重建")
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

    try:
        import chromadb
    except ModuleNotFoundError:
        raise SystemExit(
            '未安装 chromadb。请执行: pip install "chromadb>=1.5,<2" sentence-transformers torch\n'
            "（pip 的 chromadb 大版本建议与 docker-compose.chroma.yml 中镜像一致；与其它项目隔离可用独立 venv。）"
        ) from None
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
        batch_size=max(1, int(args.batch_size)),
    ).astype("float32")

    client = chromadb.HttpClient(host=args.host.strip(), port=int(args.port))
    coll_name = args.collection.strip()

    if args.recreate:
        try:
            client.delete_collection(name=coll_name)
        except Exception:
            pass
        collection = client.create_collection(
            name=coll_name,
            metadata={"hnsw:space": "cosine"},
        )
    else:
        try:
            collection = client.get_collection(name=coll_name)
            n0 = int(collection.count())
            if n0 > 0:
                print(
                    f"collection {coll_name!r} 已存在且非空（{n0} 条）；若需覆盖请加 --recreate",
                    file=sys.stderr,
                )
                raise SystemExit(1)
        except SystemExit:
            raise
        except Exception:
            collection = client.create_collection(
                name=coll_name,
                metadata={"hnsw:space": "cosine"},
            )

    n = len(raw)
    ib = max(1, int(args.insert_batch))
    for off in range(0, n, ib):
        hi = min(off + ib, n)
        batch_ids = [str(j) for j in range(off, hi)]
        batch_emb = [emb[j].tolist() for j in range(off, hi)]
        batch_meta: list[dict[str, object]] = []
        for j in range(off, hi):
            rec = raw[j]
            pid = -1
            cix = -1
            if isinstance(rec, dict):
                if rec.get("policy_id") is not None:
                    pid = int(rec["policy_id"])
                if rec.get("chunk_index") is not None:
                    cix = int(rec["chunk_index"])
            meta = {"row": j, "policy_id": pid, "chunk_index": cix}
            if dataset_tag:
                meta["dataset_tag"] = dataset_tag
            batch_meta.append(meta)
        collection.add(ids=batch_ids, embeddings=batch_emb, metadatas=batch_meta)

    total = int(collection.count())
    print(
        f"完成：collection={coll_name} 条数={total} 维度={dim} dataset_tag={dataset_tag or '-'} "
        f"{args.host}:{args.port} chunks={chunks_path}"
    )


if __name__ == "__main__":
    main()
