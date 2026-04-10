#!/usr/bin/env python3
"""
PostgreSQL pgvector 链路验收：DSN 连通 → 表行数与 chunks 一致 →（可选）句向量 Top-K 检索。

前置：已 ``docker compose -f docker-compose.pgvector.yml up -d`` 且已执行 ``ingest_policy_chunks_to_pgvector.py``。

用法（在 eval 目录下）：
    pip install pgvector psycopg[binary]
    python scripts/smoke_pgvector_rag.py --health-only

    pip install sentence-transformers torch
    python scripts/smoke_pgvector_rag.py --query "采购政策"
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(EVAL_ROOT))

from utils.rag_retrieval_config import load_rag_retrieval_config, resolve_path

_TABLE_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


def _validate_table(name: str) -> str:
    n = (name or "").strip()
    if not n or not _TABLE_RE.match(n):
        raise SystemExit(f"非法表名（仅允许字母数字下划线）: {name!r}")
    return n


def _health(dsn: str, table: str, chunks_path: Path, dataset_tag: str) -> int:
    from psycopg import connect

    dsn_s = (dsn or "").strip()
    if not dsn_s:
        raise SystemExit("请指定 --dsn 或配置 rag_retrieval.pgvector_dsn")

    tbl = _validate_table(table)
    with connect(dsn_s, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
            if dataset_tag:
                cur.execute(f"SELECT COUNT(*) FROM {tbl} WHERE dataset_tag = %s", (dataset_tag,))
            else:
                cur.execute(f"SELECT COUNT(*) FROM {tbl}")
            row = cur.fetchone()
    n = int(row[0]) if row else 0
    print(f"[ok] pgvector 表 {tbl!r} 行数={n}")

    raw = json.loads(chunks_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise SystemExit("chunks_json 根节点须为数组")
    if n != len(raw):
        raise SystemExit(f"行数 {n} 与 chunks 条数 {len(raw)} 不一致，请重新 ingest")
    print(f"[ok] 与 chunks 条数一致 ({len(raw)})")
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description="pgvector 健康 / 表 / 检索 smoke")
    ap.add_argument("--dsn", default=None, help="postgresql://...（默认 rag_retrieval.pgvector_dsn）")
    ap.add_argument("--table", default=None, help="默认 rag_retrieval.pgvector_table")
    ap.add_argument("--chunks-json", type=Path, default=None)
    ap.add_argument("--embedding-model", default=None)
    ap.add_argument("--dataset-tag", default="", help="可选数据分区标签，仅校验/检索该标签")
    ap.add_argument("--query", default="政策")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--health-only", action="store_true")
    args = ap.parse_args()

    cfg = load_rag_retrieval_config()
    dsn = (args.dsn or cfg.get("pgvector_dsn") or "").strip()
    tbl = (args.table or cfg.get("pgvector_table") or "policy_chunks").strip()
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

    n = _health(dsn, tbl, ch, dataset_tag)
    if args.health_only:
        print("[ok] smoke 完成（--health-only，未做向量检索）")
        return

    if n <= 0:
        raise SystemExit("行数为 0，请先 ingest")

    model = args.embedding_model or cfg.get("embedding_model")
    if not model:
        raise SystemExit("请指定 --embedding-model 或 rag_retrieval.embedding_model")

    from utils.pgvector_retriever import PgvectorChunkRetriever

    retriever = PgvectorChunkRetriever(
        ch,
        dsn=dsn,
        table_name=tbl,
        model_name=str(model).strip(),
        dataset_tag=dataset_tag,
    )
    try:
        chunks, meta = retriever.search(args.query, top_k=int(args.top_k))
        print(f"[ok] 检索 query={args.query!r} top_k={args.top_k}")
        for i, (c, m) in enumerate(zip(chunks, meta)):
            preview = (c[:120] + "…") if len(c) > 120 else c
            print(f"  [{i}] score={m.get('score')} policy_id={m.get('policy_id')} chunk={preview!r}")
    finally:
        conn = getattr(retriever, "_conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    print("[ok] smoke 完成")


if __name__ == "__main__":
    main()
