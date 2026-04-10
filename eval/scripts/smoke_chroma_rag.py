#!/usr/bin/env python3
"""
Chroma Server 链路验收：HTTP heartbeat → collection 条数与 chunks 一致 →（可选）句向量 Top-K 检索。

前置：已 ``docker compose -f docker-compose.chroma.yml up -d`` 且已执行 ``ingest_policy_chunks_to_chroma.py``。

用法（在 eval 目录下）：
    pip install chromadb
    python scripts/smoke_chroma_rag.py --health-only

    pip install sentence-transformers torch
    python scripts/smoke_chroma_rag.py --query "采购政策"
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(EVAL_ROOT))

from utils.chroma_retriever import DEFAULT_CHROMA_COLLECTION
from utils.rag_retrieval_config import load_rag_retrieval_config, resolve_path


def _http_get(url: str, timeout: float = 10.0) -> tuple[int, bytes]:
    req = urllib.request.Request(url)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.getcode() or 200, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def main() -> None:
    ap = argparse.ArgumentParser(description="Chroma 健康 / collection / 检索 smoke")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--collection", default=None)
    ap.add_argument("--chunks-json", type=Path, default=None)
    ap.add_argument("--embedding-model", default=None)
    ap.add_argument("--dataset-tag", default="", help="可选数据分区标签，仅校验/检索该标签")
    ap.add_argument("--query", default="政策")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--health-only", action="store_true")
    args = ap.parse_args()

    cfg = load_rag_retrieval_config()
    host = (args.host or cfg.get("chroma_host") or "172.22.157.187").strip()
    port = int(args.port if args.port is not None else cfg.get("chroma_port") or 8000)
    coll = (args.collection or cfg.get("chroma_collection") or DEFAULT_CHROMA_COLLECTION).strip()
    dataset_tag = (args.dataset_tag or "").strip()

    hb = f"http://{host}:{port}/api/v2/heartbeat"
    code, _body = _http_get(hb)
    if code != 200:
        raise SystemExit(f"Chroma heartbeat 异常: HTTP {code} {hb}")
    print(f"[ok] GET {hb} -> 200")

    try:
        import chromadb
    except ModuleNotFoundError:
        raise SystemExit(
            '未安装 chromadb。请执行: pip install "chromadb>=1.5,<2"'
        ) from None

    client = chromadb.HttpClient(host=host, port=port)
    try:
        collection = client.get_collection(name=coll)
    except Exception as e:
        raise SystemExit(
            f"collection {coll!r} 不可用：{e}。请先: "
            f"python scripts/ingest_policy_chunks_to_chroma.py --host {host} --port {port} --collection {coll} --recreate"
        ) from e
    if dataset_tag:
        got = collection.get(where={"dataset_tag": dataset_tag}, include=[])
        n = len(got.get("ids") or [])
        print(f"[ok] Chroma collection {coll!r} dataset_tag={dataset_tag!r} 条数={n}")
    else:
        n = int(collection.count())
        print(f"[ok] Chroma collection {coll!r} 条数={n}")

    if args.chunks_json is not None:
        ch = args.chunks_json.resolve()
    else:
        cj = cfg.get("chunks_json")
        if not cj:
            raise SystemExit("请指定 --chunks-json 或配置 rag_retrieval.chunks_json")
        ch = resolve_path(EVAL_ROOT, str(cj))
    if not ch.is_file():
        raise SystemExit(f"chunks 文件不存在: {ch}")

    raw = json.loads(ch.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise SystemExit("chunks_json 根节点须为数组")
    if n != len(raw):
        raise SystemExit(f"条数 {n} 与 chunks 条数 {len(raw)} 不一致，请重新 ingest")
    print(f"[ok] 与 chunks 条数一致 ({len(raw)})")

    if args.health_only:
        print("[ok] smoke 完成（--health-only，未做向量检索）")
        return

    if n <= 0:
        raise SystemExit("条数为 0，请先 ingest")

    model = args.embedding_model or cfg.get("embedding_model")
    if not model:
        raise SystemExit("请指定 --embedding-model 或 rag_retrieval.embedding_model")

    from utils.chroma_retriever import ChromaChunkRetriever

    retriever = ChromaChunkRetriever(
        ch,
        host=host,
        port=port,
        collection_name=coll,
        model_name=str(model).strip(),
        dataset_tag=dataset_tag,
    )
    chunks, meta = retriever.search(args.query, top_k=int(args.top_k))
    print(f"[ok] 检索 query={args.query!r} top_k={args.top_k}")
    if not chunks:
        print("[warn] 未得到任何命中，请检查 embedding 与 ingest 是否一致。")
    for i, (c, m) in enumerate(zip(chunks, meta)):
        preview = (c[:120] + "…") if len(c) > 120 else c
        print(f"  [{i}] score={m.get('score')} policy_id={m.get('policy_id')} chunk={preview!r}")
    print("[ok] smoke 完成")


if __name__ == "__main__":
    main()
