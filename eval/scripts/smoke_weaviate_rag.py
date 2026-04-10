#!/usr/bin/env python3
"""
Weaviate 本地链路验收：HTTP /v1/meta → 类存在且对象数与 chunks 一致 →（可选）句向量 Top-K 检索。

前置：已 ``docker compose -f docker-compose.weaviate.yml up -d`` 且已执行 ``ingest_policy_chunks_to_weaviate.py``。

用法（在 eval 目录下）：
    pip install weaviate-client
    python scripts/smoke_weaviate_rag.py --health-only

    pip install sentence-transformers torch
    python scripts/smoke_weaviate_rag.py --query "采购政策"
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

from utils.rag_retrieval_config import load_rag_retrieval_config, resolve_path


def _http_get(url: str, timeout: float = 10.0) -> tuple[int, bytes]:
    req = urllib.request.Request(url)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.getcode() or 200, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _health_meta(host: str, http_port: int) -> None:
    base = f"http://{host.strip()}:{int(http_port)}"
    meta_url = f"{base}/v1/meta"
    code, body = _http_get(meta_url)
    if code != 200:
        raise SystemExit(f"Weaviate /v1/meta 异常: HTTP {code} {body[:200]!r}")
    print(f"[ok] GET {meta_url} -> 200")


def _health_count(
    host: str,
    http_port: int,
    grpc_port: int,
    class_name: str,
    api_key: str,
    chunks_path: Path,
    dataset_tag: str,
) -> int:
    import weaviate
    from weaviate.classes.init import Auth

    h = host.strip()
    http_p = int(http_port)
    grpc_p = int(grpc_port)
    key = (api_key or "").strip() or None

    if key:
        client = weaviate.connect_to_custom(
            http_host=h,
            http_port=http_p,
            http_secure=False,
            grpc_host=h,
            grpc_port=grpc_p,
            grpc_secure=False,
            auth_credentials=Auth.api_key(key),
        )
    else:
        client = weaviate.connect_to_local(host=h, port=http_p, grpc_port=grpc_p)

    try:
        if not client.collections.exists(class_name):
            raise SystemExit(
                f"Weaviate 类 {class_name!r} 不存在，请先 ingest_policy_chunks_to_weaviate.py"
            )
        from weaviate.classes.query import Filter

        col = client.collections.get(class_name)
        if dataset_tag:
            total = col.aggregate.over_all(
                total_count=True,
                filters=Filter.by_property("dataset_tag").equal(dataset_tag),
            ).total_count
        else:
            total = col.aggregate.over_all(total_count=True).total_count
        n = int(total) if total is not None else 0
        if dataset_tag:
            print(f"[ok] Weaviate 类 {class_name!r} dataset_tag={dataset_tag!r} 对象数={n}")
        else:
            print(f"[ok] Weaviate 类 {class_name!r} 对象数={n}")

        raw = json.loads(chunks_path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise SystemExit("chunks_json 根节点须为数组")
        if n != len(raw):
            raise SystemExit(
                f"对象数 {n} 与 chunks 条数 {len(raw)} 不一致，请重新 ingest"
            )
        print(f"[ok] 与 chunks 条数一致 ({len(raw)})")
        return n
    finally:
        client.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Weaviate 健康 / 类 / 检索 smoke")
    ap.add_argument("--host", default=None)
    ap.add_argument("--http-port", type=int, default=None)
    ap.add_argument("--grpc-port", type=int, default=None)
    ap.add_argument("--class-name", default=None, dest="class_name")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--chunks-json", type=Path, default=None)
    ap.add_argument("--embedding-model", default=None)
    ap.add_argument("--dataset-tag", default="", help="可选数据分区标签，仅校验/检索该标签")
    ap.add_argument("--query", default="政策")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--health-only", action="store_true")
    args = ap.parse_args()

    cfg = load_rag_retrieval_config()
    host = (args.host or cfg.get("weaviate_host") or "172.22.157.187").strip()
    http_port = int(args.http_port if args.http_port is not None else cfg.get("weaviate_http_port") or 8080)
    grpc_port = int(args.grpc_port if args.grpc_port is not None else cfg.get("weaviate_grpc_port") or 50051)
    cls = (args.class_name or cfg.get("weaviate_class") or "PolicyChunk").strip()
    key = args.api_key if args.api_key is not None else str(cfg.get("weaviate_api_key") or "")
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

    _health_meta(host, http_port)
    n = _health_count(host, http_port, grpc_port, cls, key, ch, dataset_tag)

    if args.health_only:
        print("[ok] smoke 完成（--health-only，未做向量检索）")
        return

    if n <= 0:
        raise SystemExit("对象数为 0，请先 ingest")

    model = args.embedding_model or cfg.get("embedding_model")
    if not model:
        raise SystemExit("请指定 --embedding-model 或 rag_retrieval.embedding_model")

    from utils.weaviate_retriever import WeaviateChunkRetriever

    retriever = WeaviateChunkRetriever(
        ch,
        host=host,
        http_port=http_port,
        grpc_port=grpc_port,
        class_name=cls,
        model_name=str(model).strip(),
        api_key=key or None,
        dataset_tag=dataset_tag,
    )
    try:
        chunks, meta = retriever.search(args.query, top_k=int(args.top_k))
        print(f"[ok] 检索 query={args.query!r} top_k={args.top_k}")
        if not chunks:
            ge = getattr(retriever, "_last_graphql_errors", None)
            if ge:
                print(f"[warn] GraphQL nearVector 返回错误（节选）: {ge!r}")
            te = getattr(retriever, "_last_graphql_transport_error", None)
            if te:
                print(f"[warn] GraphQL HTTP/连接异常: {te!r}")
            try:
                dim = int(retriever.model.get_sentence_embedding_dimension())
                print(f"[info] 当前查询向量维度={dim}（须与 ingest 时一致；若曾换过模型请 --recreate）")
            except Exception:
                pass
            ic = getattr(retriever, "_last_graphql_item_count", None)
            if ic is not None:
                print(
                    f"[info] GraphQL nearVector 返回对象数={ic}（>0 但仍无命中表示条目里缺有效 row 或与 chunks 下标不一致）"
                )
            print(
                "[warn] 未得到任何命中：gRPC 与 HTTP GraphQL 均未得到可用 `row`（或 limit=0）。"
                "若 `curl` 无向量的 `Get{...limit:1){row}}` 有数据而检索无结果：检查向量维度与 `embedding_model` 是否一致；"
                "若曾用旧脚本以「未命名向量」入库导致 nearVector 恒为空，请用当前 "
                "`ingest_policy_chunks_to_weaviate.py`（写入 `default` 命名向量）后加 `--recreate` 重灌。"
            )
        for i, (c, m) in enumerate(zip(chunks, meta)):
            preview = (c[:120] + "…") if len(c) > 120 else c
            print(f"  [{i}] score={m.get('score')} policy_id={m.get('policy_id')} chunk={preview!r}")
    finally:
        retriever.close()
    print("[ok] smoke 完成")


if __name__ == "__main__":
    main()
