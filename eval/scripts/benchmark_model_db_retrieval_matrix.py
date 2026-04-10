#!/usr/bin/env python3
"""
模型 × 向量库 交叉检索质量评测：
- Hit@K（本任务下等价 Recall@K）
- Precision@K
- MRR

默认评测后端：faiss, milvus, qdrant, weaviate, pgvector, chroma
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(EVAL_ROOT))

from utils.rag_retrieval_config import load_rag_retrieval_config, resolve_path
from utils.retrieval_metrics import (
    gold_policy_id,
    load_rag_gold_items,
    mean_retrieval_metrics,
    metric_keys_for_ks,
    retrieval_row_metrics,
)

BACKENDS = ("faiss", "milvus", "qdrant", "weaviate", "pgvector", "chroma")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="模型 × 向量库 交叉检索质量评测")
    ap.add_argument("--backends", nargs="+", default=["all"], help="all 或具体后端名")
    ap.add_argument("--rag-json", type=Path, default=EVAL_ROOT / "data" / "rag.json")
    ap.add_argument("--chunks-json", type=Path, default=None)
    ap.add_argument("--faiss-index", type=Path, default=None, help="评测 faiss 时需要")
    ap.add_argument("--embedding-model", required=True, help="SentenceTransformer 本地目录或 HF id")
    ap.add_argument("--dataset-tag", default="", help="数据库过滤标签（faiss 忽略）")
    ap.add_argument("--k", type=int, nargs="+", default=[1, 5, 10])
    ap.add_argument("--search-top-k", type=int, default=10)
    ap.add_argument("--max-queries", type=int, default=None)
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--continue-on-error", action="store_true", help="某后端失败时继续其它后端")
    ap.add_argument("--out-json", type=Path, default=None)

    ap.add_argument("--milvus-host", default=None)
    ap.add_argument("--milvus-port", default=None)
    ap.add_argument("--milvus-user", default=None)
    ap.add_argument("--milvus-password", default=None)
    ap.add_argument("--milvus-collection", default=None)

    ap.add_argument("--qdrant-url", default=None)
    ap.add_argument("--qdrant-api-key", default=None)
    ap.add_argument("--qdrant-collection", default=None)

    ap.add_argument("--weaviate-host", default=None)
    ap.add_argument("--weaviate-http-port", type=int, default=None)
    ap.add_argument("--weaviate-grpc-port", type=int, default=None)
    ap.add_argument("--weaviate-api-key", default=None)
    ap.add_argument("--weaviate-class", default=None)

    ap.add_argument("--pgvector-dsn", default=None)
    ap.add_argument("--pgvector-table", default=None)

    ap.add_argument("--chroma-host", default=None)
    ap.add_argument("--chroma-port", type=int, default=None)
    ap.add_argument("--chroma-collection", default=None)
    return ap.parse_args()


def _norm_backends(req: list[str]) -> list[str]:
    vals = [x.lower() for x in req]
    if "all" in vals:
        return list(BACKENDS)
    bad = [x for x in vals if x not in BACKENDS]
    if bad:
        raise SystemExit(f"未知 backend: {bad}，可选: {BACKENDS} / all")
    return vals


def _queries_and_gold(rag_path: Path, max_queries: int | None) -> list[tuple[str, int]]:
    items = load_rag_gold_items(rag_path)
    out: list[tuple[str, int]] = []
    for it in items:
        q = (it.get("question") or "").strip()
        gid = gold_policy_id(it)
        if q and gid is not None:
            out.append((q, int(gid)))
    if max_queries is not None:
        out = out[: max(0, int(max_queries))]
    if not out:
        raise SystemExit(f"未从 {rag_path} 解析到有效 question+gold")
    return out


def _build_retriever(
    backend: str,
    args: argparse.Namespace,
    cfg: dict[str, Any],
    chunks_path: Path,
):
    if backend == "faiss":
        from utils.faiss_retriever import FaissChunkRetriever

        fi = args.faiss_index
        if fi is None:
            cfi = cfg.get("faiss_index")
            if not cfi:
                raise RuntimeError("faiss 后端需要 --faiss-index 或 config.rag_retrieval.faiss_index")
            fi = resolve_path(EVAL_ROOT, str(cfi))
        return FaissChunkRetriever(
            index_path=fi.resolve(),
            chunks_path=chunks_path,
            model_name=args.embedding_model,
            device=args.device,
        )

    if backend == "milvus":
        from utils.milvus_retriever import MilvusChunkRetriever

        return MilvusChunkRetriever(
            chunks_path=chunks_path,
            host=(args.milvus_host or cfg.get("milvus_host") or "127.0.0.1"),
            port=str(args.milvus_port or cfg.get("milvus_port") or "19530"),
            collection_name=(args.milvus_collection or cfg.get("milvus_collection") or "policy_chunks"),
            user=(args.milvus_user or cfg.get("milvus_user") or ""),
            password=(args.milvus_password or cfg.get("milvus_password") or ""),
            dataset_tag=args.dataset_tag,
            model_name=args.embedding_model,
            device=args.device,
        )

    if backend == "qdrant":
        from utils.qdrant_retriever import QdrantChunkRetriever

        return QdrantChunkRetriever(
            chunks_path=chunks_path,
            url=(args.qdrant_url or cfg.get("qdrant_url") or "http://127.0.0.1:6333"),
            collection_name=(args.qdrant_collection or cfg.get("qdrant_collection") or "policy_chunks"),
            api_key=(args.qdrant_api_key or cfg.get("qdrant_api_key") or ""),
            dataset_tag=args.dataset_tag,
            model_name=args.embedding_model,
            device=args.device,
        )

    if backend == "weaviate":
        from utils.weaviate_retriever import WeaviateChunkRetriever

        return WeaviateChunkRetriever(
            chunks_path=chunks_path,
            host=(args.weaviate_host or cfg.get("weaviate_host") or "127.0.0.1"),
            http_port=int(args.weaviate_http_port or cfg.get("weaviate_http_port") or 8080),
            grpc_port=int(args.weaviate_grpc_port or cfg.get("weaviate_grpc_port") or 50051),
            class_name=(args.weaviate_class or cfg.get("weaviate_class") or "PolicyChunk"),
            api_key=(args.weaviate_api_key or cfg.get("weaviate_api_key") or ""),
            dataset_tag=args.dataset_tag,
            model_name=args.embedding_model,
            device=args.device,
        )

    if backend == "pgvector":
        from utils.pgvector_retriever import PgvectorChunkRetriever

        dsn = (args.pgvector_dsn or cfg.get("pgvector_dsn") or "").strip()
        if not dsn:
            raise RuntimeError("pgvector 后端需要 --pgvector-dsn 或 config.rag_retrieval.pgvector_dsn")
        return PgvectorChunkRetriever(
            chunks_path=chunks_path,
            dsn=dsn,
            table_name=(args.pgvector_table or cfg.get("pgvector_table") or "policy_chunks"),
            dataset_tag=args.dataset_tag,
            model_name=args.embedding_model,
            device=args.device,
        )

    if backend == "chroma":
        from utils.chroma_retriever import ChromaChunkRetriever

        return ChromaChunkRetriever(
            chunks_path=chunks_path,
            host=(args.chroma_host or cfg.get("chroma_host") or "127.0.0.1"),
            port=int(args.chroma_port or cfg.get("chroma_port") or 8000),
            collection_name=(args.chroma_collection or cfg.get("chroma_collection") or "policy_chunks"),
            dataset_tag=args.dataset_tag,
            model_name=args.embedding_model,
            device=args.device,
        )

    raise RuntimeError(f"unsupported backend: {backend}")


def _close_retriever(obj: Any) -> None:
    if hasattr(obj, "close") and callable(getattr(obj, "close")):
        try:
            obj.close()
        except Exception:
            pass


def main() -> None:
    args = parse_args()
    cfg = load_rag_retrieval_config()
    backends = _norm_backends(args.backends)
    ks = sorted(set(int(k) for k in args.k))
    if any(k < 1 for k in ks):
        raise SystemExit("所有 K 必须 >= 1")
    search_top_k = max(int(args.search_top_k), max(ks))

    if args.chunks_json is not None:
        chunks_path = args.chunks_json.resolve()
    else:
        ch = cfg.get("chunks_json")
        if not ch:
            raise SystemExit("请指定 --chunks-json 或配置 rag_retrieval.chunks_json")
        chunks_path = resolve_path(EVAL_ROOT, str(ch))
    rag_path = args.rag_json.resolve()
    if not chunks_path.is_file() or not rag_path.is_file():
        raise SystemExit("chunks_json / rag_json 路径无效")

    qs = _queries_and_gold(rag_path, args.max_queries)
    keys = metric_keys_for_ks(ks)

    rows: list[dict[str, Any]] = []
    for backend in backends:
        print(f"[eval] backend={backend} ...")
        retriever = None
        try:
            retriever = _build_retriever(backend, args, cfg, chunks_path)
            metric_rows: list[dict[str, float]] = []
            t0 = time.perf_counter()
            for q, gid in qs:
                _chunks, meta = retriever.search(q, top_k=search_top_k)
                metric_rows.append(retrieval_row_metrics(gid, meta, ks))
            t1 = time.perf_counter()
            means = mean_retrieval_metrics(metric_rows, keys)
            row = {
                "backend": backend,
                "n_queries": len(qs),
                "search_top_k": search_top_k,
                "search_wall_s": round(float(t1 - t0), 4),
                "search_qps": round(len(qs) / max(1e-9, float(t1 - t0)), 2),
                "metrics": {k: round(float(means[k]), 6) for k in keys},
            }
            rows.append(row)
            print(f"[ok] {backend} hit@5={row['metrics'].get('hit@5')} mrr={row['metrics'].get('mrr')}")
        except Exception as e:
            if not args.continue_on_error:
                raise
            rows.append({"backend": backend, "error": str(e)})
            print(f"[warn] {backend} failed: {e}")
        finally:
            _close_retriever(retriever)

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "embedding_model": args.embedding_model,
        "dataset_tag": args.dataset_tag,
        "chunks_json": str(chunks_path),
        "rag_json": str(rag_path),
        "k_values": ks,
        "store_names": {
            "milvus_collection": (args.milvus_collection or cfg.get("milvus_collection") or "policy_chunks").strip(),
            "qdrant_collection": (args.qdrant_collection or cfg.get("qdrant_collection") or "policy_chunks").strip(),
            "weaviate_class": (args.weaviate_class or cfg.get("weaviate_class") or "PolicyChunk").strip(),
            "pgvector_table": (args.pgvector_table or cfg.get("pgvector_table") or "policy_chunks").strip(),
            "chroma_collection": (args.chroma_collection or cfg.get("chroma_collection") or "policy_chunks").strip(),
        },
        "results": rows,
    }
    text = json.dumps(out, ensure_ascii=False, indent=2)
    print("\n" + text)

    out_json = args.out_json
    if out_json is None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_json = EVAL_ROOT / "results" / f"retrieval_matrix_{ts}.json"
    out_json = out_json.resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(text + "\n", encoding="utf-8")
    print(f"\n写入 {out_json}")


if __name__ == "__main__":
    main()

