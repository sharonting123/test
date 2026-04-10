#!/usr/bin/env python3
"""
Milvus 本地链路验收：连接 → 集合存在 → 实体数与 chunks 一致 →（可选）句向量 Top-K 检索。

前置：已启动 Milvus（如 ``docker-compose.milvus.yml``）且已执行 ``ingest_policy_chunks_to_milvus.py``。

用法（在 eval 目录下）：
    pip install pymilvus
    python scripts/smoke_milvus_rag.py --health-only

    pip install sentence-transformers torch
    python scripts/smoke_milvus_rag.py --query "采购政策"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(EVAL_ROOT))

from utils.rag_retrieval_config import load_rag_retrieval_config, resolve_path

SMOKE_ALIAS = "smoke_milvus_rag"


def _health(
    host: str,
    port: str,
    collection: str,
    user: str,
    password: str,
    chunks_path: Path,
    dataset_tag: str,
) -> int:
    from pymilvus import Collection, connections, utility
    from utils.milvus_retriever import FIELD_ID

    if connections.has_connection(SMOKE_ALIAS):
        connections.disconnect(SMOKE_ALIAS)

    kw: dict[str, Any] = {"alias": SMOKE_ALIAS, "host": host.strip(), "port": str(port).strip()}
    u = (user or "").strip()
    p = (password or "").strip()
    if u:
        kw["user"] = u
    if p:
        kw["password"] = p
    connections.connect(**kw)
    try:
        names = utility.list_collections(using=SMOKE_ALIAS)
        if collection not in names:
            raise SystemExit(
                f"集合 {collection!r} 不存在。已有: {names}。请先 ingest_policy_chunks_to_milvus.py"
            )
        coll = Collection(collection, using=SMOKE_ALIAS)
        coll.load()
        n = int(coll.num_entities)
        if dataset_tag:
            rows = coll.query(
                expr=f'dataset_tag == "{dataset_tag}"',
                output_fields=[FIELD_ID],
                limit=max(1, n),
            )
            n = len(rows)
            print(f"[ok] Milvus 集合 {collection!r} dataset_tag={dataset_tag!r} 实体数={n}")
        else:
            print(f"[ok] Milvus 集合 {collection!r} 实体数={n}")

        raw = json.loads(chunks_path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise SystemExit("chunks_json 根节点须为数组")
        if n != len(raw):
            raise SystemExit(
                f"实体数 {n} 与 chunks 条数 {len(raw)} 不一致，请重新 ingest"
            )
        print(f"[ok] 与 chunks 条数一致 ({len(raw)})")
        return n
    finally:
        connections.disconnect(SMOKE_ALIAS)


def main() -> None:
    ap = argparse.ArgumentParser(description="Milvus 健康 / 集合 / 检索 smoke")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", default=None)
    ap.add_argument("--collection", default=None)
    ap.add_argument("--user", default=None)
    ap.add_argument("--password", default=None)
    ap.add_argument("--chunks-json", type=Path, default=None)
    ap.add_argument("--embedding-model", default=None)
    ap.add_argument("--dataset-tag", default="", help="可选数据分区标签，仅校验/检索该标签")
    ap.add_argument("--query", default="政策", help="检索探针问题（非 --health-only 时使用）")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument(
        "--health-only",
        action="store_true",
        help="仅检查连接与集合行数，不加载 SentenceTransformer",
    )
    args = ap.parse_args()

    cfg = load_rag_retrieval_config()
    host = (args.host or cfg.get("milvus_host") or "172.22.157.187").strip()
    port = str(args.port or cfg.get("milvus_port") or "19530").strip()
    coll = (args.collection or cfg.get("milvus_collection") or "policy_chunks").strip()
    user = args.user if args.user is not None else str(cfg.get("milvus_user") or "")
    password = args.password if args.password is not None else str(cfg.get("milvus_password") or "")
    dataset_tag = (args.dataset_tag or "").strip()

    if args.chunks_json is not None:
        ch = args.chunks_json.resolve()
    else:
        cj = cfg.get("chunks_json")
        if not cj:
            raise SystemExit("请指定 --chunks-json 或配置 rag_retrieval.chunks_json")
        ch = resolve_path(EVAL_ROOT, str(cj))
    if not ch.is_file():
        raise SystemExit(f"chunks 文件不存在: {ch}")

    n = _health(host, port, coll, user, password, ch, dataset_tag)
    if args.health_only:
        print("[ok] smoke 完成（--health-only，未做向量检索）")
        return

    if n <= 0:
        raise SystemExit("实体数为 0，请先 ingest")

    model = args.embedding_model or cfg.get("embedding_model")
    if not model:
        raise SystemExit("请指定 --embedding-model 或 rag_retrieval.embedding_model")

    from utils.milvus_retriever import MilvusChunkRetriever

    retriever = MilvusChunkRetriever(
        ch,
        host=host,
        port=port,
        collection_name=coll,
        model_name=str(model).strip(),
        user=user,
        password=password,
        dataset_tag=dataset_tag,
    )
    chunks, meta = retriever.search(args.query, top_k=int(args.top_k))
    print(f"[ok] 检索 query={args.query!r} top_k={args.top_k}")
    for i, (c, m) in enumerate(zip(chunks, meta)):
        preview = (c[:120] + "…") if len(c) > 120 else c
        print(f"  [{i}] score={m.get('score')} policy_id={m.get('policy_id')} chunk={preview!r}")
    print("[ok] smoke 完成")


if __name__ == "__main__":
    main()
