#!/usr/bin/env python3
"""
FAISS 本地文件链路验收：索引与 chunks 存在 → ntotal 与条数一致 →（可选）句向量 Top-K 检索。

前置：已按仓库约定生成 ``policy.faiss`` 与 ``policy_chunks.json``（或 ``build_faiss_index.py`` / agents 导出）。

用法（在 eval 目录下）：
    pip install faiss-cpu  # 或 faiss-gpu
    python scripts/smoke_faiss_rag.py --health-only

    pip install sentence-transformers torch
    python scripts/smoke_faiss_rag.py --query "采购政策"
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


def _health(index_path: Path, chunks_path: Path) -> int:
    import faiss

    if not index_path.is_file():
        raise SystemExit(f"FAISS 索引不存在: {index_path}")
    if not chunks_path.is_file():
        raise SystemExit(f"chunks 文件不存在: {chunks_path}")

    index = faiss.read_index(str(index_path))
    nvec = int(index.ntotal)
    print(f"[ok] FAISS 索引 ntotal={nvec}")

    raw = json.loads(chunks_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise SystemExit("chunks_json 根节点须为数组")
    if nvec != len(raw):
        raise SystemExit(
            f"ntotal {nvec} 与 chunks 条数 {len(raw)} 不一致，请重建索引"
        )
    print(f"[ok] 与 chunks 条数一致 ({len(raw)})")
    return nvec


def main() -> None:
    ap = argparse.ArgumentParser(description="FAISS 索引 / 检索 smoke")
    ap.add_argument("--faiss-index", type=Path, default=None)
    ap.add_argument("--chunks-json", type=Path, default=None)
    ap.add_argument("--embedding-model", default=None)
    ap.add_argument("--query", default="政策")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--health-only", action="store_true")
    args = ap.parse_args()

    cfg = load_rag_retrieval_config()

    if args.chunks_json is not None:
        ch = args.chunks_json.resolve()
    else:
        cj = cfg.get("chunks_json")
        if not cj:
            raise SystemExit("请指定 --chunks-json 或配置 rag_retrieval.chunks_json")
        ch = resolve_path(EVAL_ROOT, str(cj))

    if args.faiss_index is not None:
        idx = args.faiss_index.resolve()
    else:
        fi = cfg.get("faiss_index")
        if not fi:
            raise SystemExit("请指定 --faiss-index 或配置 rag_retrieval.faiss_index")
        idx = resolve_path(EVAL_ROOT, str(fi))

    n = _health(idx, ch)
    if args.health_only:
        print("[ok] smoke 完成（--health-only，未做向量检索）")
        return

    if n <= 0:
        raise SystemExit("向量为 0，无法检索")

    model = args.embedding_model or cfg.get("embedding_model")
    if not model:
        raise SystemExit("请指定 --embedding-model 或 rag_retrieval.embedding_model")

    from utils.faiss_retriever import FaissChunkRetriever

    retriever = FaissChunkRetriever(
        idx,
        ch,
        model_name=str(model).strip(),
    )
    chunks, meta = retriever.search(args.query, top_k=int(args.top_k))
    print(f"[ok] 检索 query={args.query!r} top_k={args.top_k}")
    for i, (c, m) in enumerate(zip(chunks, meta)):
        preview = (c[:120] + "…") if len(c) > 120 else c
        print(f"  [{i}] score={m.get('score')} policy_id={m.get('policy_id')} chunk={preview!r}")
    print("[ok] smoke 完成")


if __name__ == "__main__":
    main()
