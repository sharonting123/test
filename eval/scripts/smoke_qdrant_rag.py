#!/usr/bin/env python3
"""
Qdrant 本地链路验收：HTTP 健康 → 集合点数 →（可选）句向量 Top-K 检索。

前置：已 ``docker compose -f docker-compose.qdrant.yml up -d`` 且已执行 ``ingest_policy_chunks_to_qdrant.py``。

用法（在 eval 目录下）：
    pip install qdrant-client
    python scripts/smoke_qdrant_rag.py --health-only

    # 完整检索（需 sentence-transformers + 与 ingest 一致的 chunks / embedding）
    pip install sentence-transformers torch
    python scripts/smoke_qdrant_rag.py --query "采购政策"
"""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(EVAL_ROOT))

from utils.rag_retrieval_config import load_rag_retrieval_config, resolve_path


def _http_get(url: str, headers: dict[str, str] | None = None, timeout: float = 10.0) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.getcode() or 200, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def main() -> None:
    ap = argparse.ArgumentParser(description="Qdrant 健康 / 集合 / 检索 smoke")
    ap.add_argument("--url", default=None, help="默认 rag_retrieval 或 http://172.22.157.187:6333")
    ap.add_argument("--collection", default=None)
    ap.add_argument("--api-key", default=None, help="与 compose QDRANT_API_KEY / qdrant_api_key 一致")
    ap.add_argument("--dataset-tag", default="", help="可选数据分区标签，仅校验/检索该标签")
    ap.add_argument("--chunks-json", type=Path, default=None)
    ap.add_argument("--embedding-model", default=None)
    ap.add_argument("--query", default="政策", help="检索探针问题（非 --health-only 时使用）")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument(
        "--health-only",
        action="store_true",
        help="仅检查 /healthz + 集合点数，不加载 SentenceTransformer",
    )
    args = ap.parse_args()

    cfg = load_rag_retrieval_config()
    url = (args.url or cfg.get("qdrant_url") or "http://172.22.157.187:6333").strip().rstrip("/")
    coll = (args.collection or cfg.get("qdrant_collection") or "policy_chunks").strip()
    key = args.api_key if args.api_key is not None else (cfg.get("qdrant_api_key") or "")
    key = (key or "").strip()
    dataset_tag = (args.dataset_tag or "").strip()
    hdrs: dict[str, str] = {}
    if key:
        hdrs["api-key"] = key

    hz = f"{url}/healthz"
    code, body = _http_get(hz, hdrs)
    if code != 200:
        raise SystemExit(f"Qdrant /healthz 异常: HTTP {code} {body[:200]!r}")
    print(f"[ok] GET {hz} -> 200")

    from qdrant_client import QdrantClient

    client = QdrantClient(url=url, api_key=key or None)
    names = [c.name for c in client.get_collections().collections]
    if coll not in names:
        raise SystemExit(
            f"集合 {coll!r} 不存在。已有: {names}。请先: "
            f"python scripts/ingest_policy_chunks_to_qdrant.py --url {url} --collection {coll} --recreate"
        )
    info = client.get_collection(coll)
    if dataset_tag:
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        f = Filter(must=[FieldCondition(key="dataset_tag", match=MatchValue(value=dataset_tag))])
        n = int(client.count(collection_name=coll, count_filter=f, exact=True).count)
        print(f"[ok] 集合 {coll!r} dataset_tag={dataset_tag!r} 点数={n}")
    else:
        n = int(info.points_count)
        print(f"[ok] 集合 {coll!r} 点数={n}")

    if args.health_only:
        print("[ok] smoke 完成（--health-only，未做向量检索）")
        return

    if n <= 0:
        raise SystemExit("点数为 0，请先 ingest")

    chunks_path = args.chunks_json
    if chunks_path is not None:
        ch = chunks_path.resolve()
    else:
        cj = cfg.get("chunks_json")
        if not cj:
            raise SystemExit("请指定 --chunks-json 或配置 rag_retrieval.chunks_json")
        ch = resolve_path(EVAL_ROOT, str(cj))

    model = args.embedding_model or cfg.get("embedding_model")
    if not model:
        raise SystemExit("请指定 --embedding-model 或 rag_retrieval.embedding_model")

    from utils.qdrant_retriever import QdrantChunkRetriever

    retriever = QdrantChunkRetriever(
        ch,
        url=url,
        collection_name=coll,
        model_name=str(model).strip(),
        api_key=key or None,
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
