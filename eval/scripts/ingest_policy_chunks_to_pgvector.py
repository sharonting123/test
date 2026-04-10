#!/usr/bin/env python3
"""
将 ``policy_chunks.json`` 用指定句向量编码后写入 PostgreSQL（pgvector，**cosine** / ``vector_cosine_ops``，向量 **L2 归一化**）。

前置：已启动带 pgvector 的 Postgres（本仓库 ``docker-compose.pgvector.yml``）。
脚本会先执行 ``CREATE EXTENSION IF NOT EXISTS vector``（需具备建扩展权限，默认 ``postgres`` 用户即可），再注册向量类型并建表。

用法（在 eval 目录下）：
    pip install pgvector psycopg[binary] sentence-transformers torch

    python scripts/ingest_policy_chunks_to_pgvector.py \\
      --dsn postgresql://postgres:postgres@172.22.157.187:5432/eval_rag \\
      --table policy_chunks \\
      --chunks-json ../../agents/vector_index_policy_unzipped/vector_index_policy/policy_chunks.json \\
      --embedding-model ../../models/temp/text2vec-base-chinese

    python scripts/ingest_policy_chunks_to_pgvector.py --recreate ...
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


def _validate_table_name(name: str) -> str:
    n = (name or "").strip()
    if not n or not _TABLE_RE.match(n):
        raise SystemExit(f"非法表名（仅允许字母数字下划线）: {name!r}")
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description="policy_chunks.json → PostgreSQL pgvector")
    ap.add_argument(
        "--dsn",
        default=None,
        help="psycopg 连接串，如 postgresql://postgres:postgres@172.22.157.187:5432/eval_rag",
    )
    ap.add_argument("--table", default="policy_chunks", help="表名（字母数字下划线）")
    ap.add_argument("--chunks-json", type=Path, default=None)
    ap.add_argument("--embedding-model", default=None)
    ap.add_argument("--dataset-tag", default="", help="可选数据分区标签，用于区分批次/租户")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument(
        "--recreate",
        action="store_true",
        help="DROP TABLE 后重建",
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

    dsn = (args.dsn or cfg.get("pgvector_dsn") or "").strip()
    if not dsn:
        raise SystemExit("请指定 --dsn 或配置 rag_retrieval.pgvector_dsn")

    if not chunks_path.is_file():
        raise SystemExit(f"chunks 不存在: {chunks_path}")

    raw = json.loads(chunks_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise SystemExit("chunks 须为非空 JSON 数组")

    from pgvector.psycopg import register_vector
    from psycopg import connect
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

    tbl = _validate_table_name(args.table)
    n = len(raw)

    conn = connect(dsn, autocommit=True)
    try:
        # 须先于 register_vector：扩展未启用时库中尚无 vector 类型
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)

        with conn.cursor() as cur:
            if args.recreate:
                cur.execute(f"DROP TABLE IF EXISTS {tbl}")

            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {tbl} (
                    id BIGINT PRIMARY KEY,
                    embedding vector({dim}),
                    policy_id BIGINT NOT NULL DEFAULT -1,
                    chunk_index BIGINT NOT NULL DEFAULT -1,
                    dataset_tag TEXT NOT NULL DEFAULT ''
                )
                """
            )
            cur.execute(f"SELECT COUNT(*) FROM {tbl}")
            cnt = int(cur.fetchone()[0])
            if cnt > 0 and not args.recreate:
                print(
                    f"表 {tbl} 已存在且非空（{cnt} 行）；若需覆盖请加 --recreate",
                    file=sys.stderr,
                )
                raise SystemExit(1)

            insert_sql = (
                f"INSERT INTO {tbl} (id, embedding, policy_id, chunk_index, dataset_tag) "
                f"VALUES (%s, %s, %s, %s, %s)"
            )
            for i in range(n):
                rec = raw[i]
                pid = -1
                cix = -1
                if isinstance(rec, dict):
                    if rec.get("policy_id") is not None:
                        pid = int(rec["policy_id"])
                    if rec.get("chunk_index") is not None:
                        cix = int(rec["chunk_index"])
                vec = emb[i].tolist()
                cur.execute(insert_sql, (i, vec, pid, cix, dataset_tag))

            cur.execute(
                f"CREATE INDEX IF NOT EXISTS {tbl}_embedding_hnsw ON {tbl} "
                f"USING hnsw (embedding vector_cosine_ops)"
            )
            cur.execute(f"ANALYZE {tbl}")

        with conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM {tbl}")
            total = int(cur.fetchone()[0])
        print(
            f"完成：表={tbl} 行数={total} 维度={dim} dataset_tag={dataset_tag or '-'} "
            f"dsn={dsn.split('@')[-1]} chunks={chunks_path}"
        )
    finally:
        conn.close()


if __name__ == "__main__":
    main()
