"""
PostgreSQL pgvector 检索 + SentenceTransformer 查询编码。

与 ``QdrantChunkRetriever`` 对齐：同一 ``policy_chunks.json``、同一 ``embedding_model``；
向量 **L2 归一化**，库内用 **cosine** 距离（``<=>``），``score`` 为 **1 - cosine_distance**（越大越相似）。

入库请使用 ``scripts/ingest_policy_chunks_to_pgvector.py``（Docker 见 ``docker-compose.pgvector.yml``）。

依赖：``pip install pgvector psycopg[binary]``（psycopg 3）。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional, Union

from utils.faiss_retriever import DEFAULT_TEXT2VEC_MODEL, _format_policy_chunk

Record = Union[str, dict[str, Any]]

_TABLE_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


def _validate_table_name(name: str) -> str:
    n = (name or "").strip()
    if not n or not _TABLE_RE.match(n):
        raise ValueError(f"非法表名（仅允许字母数字下划线）: {name!r}")
    return n


class PgvectorChunkRetriever:
    def __init__(
        self,
        chunks_path: Path,
        dsn: str,
        table_name: str = "policy_chunks",
        model_name: str = DEFAULT_TEXT2VEC_MODEL,
        dataset_tag: str = "",
        device: Optional[str] = None,
    ):
        from pgvector.psycopg import register_vector
        from psycopg import connect
        from sentence_transformers import SentenceTransformer

        if not chunks_path.is_file():
            raise FileNotFoundError(f"chunks 文件不存在: {chunks_path}")

        raw = json.loads(chunks_path.read_text(encoding="utf-8"))
        if not raw:
            raise ValueError("chunks 文件为空")

        self.chunks_path = chunks_path
        self.table_name = _validate_table_name(table_name)
        self.model_name = model_name
        self.dataset_tag = (dataset_tag or "").strip()
        self._records: list[Record] = raw
        if isinstance(raw[0], dict):
            self._encode_key = "text"
        else:
            self._encode_key = None

        dsn_s = (dsn or "").strip()
        if not dsn_s:
            raise ValueError("pgvector_dsn 不能为空")

        self._conn = connect(dsn_s, autocommit=True)
        register_vector(self._conn)

        dev = device or ("cuda" if self._try_cuda() else "cpu")
        self.model = SentenceTransformer(model_name, device=dev)

        tbl = self.table_name
        with self._conn.cursor() as cur:
            if self.dataset_tag:
                cur.execute(f"SELECT COUNT(*) FROM {tbl} WHERE dataset_tag = %s", (self.dataset_tag,))
            else:
                cur.execute(f"SELECT COUNT(*) FROM {tbl}")
            row = cur.fetchone()
            n = int(row[0]) if row else 0
        if (not self.dataset_tag) and n != len(self._records):
            self._conn.close()
            raise ValueError(
                f"表 {tbl} 行数={n} 与 chunks 条数 {len(self._records)} 不一致，请重新 ingest"
            )

    @staticmethod
    def _try_cuda() -> bool:
        try:
            import torch

            return torch.cuda.is_available()
        except Exception:
            return False

    def _to_prompt_chunk(self, rec: Record) -> str:
        if isinstance(rec, str):
            return rec
        return _format_policy_chunk(rec)

    def search(self, query: str, top_k: int = 5) -> tuple[list[str], list[dict[str, Any]]]:
        top_k = min(max(1, top_k), len(self._records))
        q = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")
        vec = q[0].tolist()
        tbl = self.table_name

        # cosine distance <=> ; 相似度用 1 - dist 与 Qdrant cosine 分数可比
        if self.dataset_tag:
            sql = (
                f"SELECT id, policy_id, chunk_index, "
                f"(1 - (embedding <=> %s::vector))::double precision AS score "
                f"FROM {tbl} WHERE dataset_tag = %s "
                f"ORDER BY embedding <=> %s::vector ASC LIMIT %s"
            )
            params = (vec, self.dataset_tag, vec, top_k)
        else:
            sql = (
                f"SELECT id, policy_id, chunk_index, "
                f"(1 - (embedding <=> %s::vector))::double precision AS score "
                f"FROM {tbl} ORDER BY embedding <=> %s::vector ASC LIMIT %s"
            )
            params = (vec, vec, top_k)

        with self._conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

        meta: list[dict[str, Any]] = []
        out_chunks: list[str] = []
        for rank, row in enumerate(rows):
            i = int(row[0])
            pl_pid = row[1]
            pl_cidx = row[2]
            score = float(row[3])
            if i < 0 or i >= len(self._records):
                continue
            rec = self._records[i]
            out_chunks.append(self._to_prompt_chunk(rec))
            m: dict[str, Any] = {
                "rank": rank,
                "faiss_index": i,
                "score": score,
            }
            if isinstance(rec, dict):
                m["policy_id"] = rec.get("policy_id", pl_pid)
                m["chunk_index"] = rec.get("chunk_index", pl_cidx)
            else:
                m["policy_id"] = pl_pid
                m["chunk_index"] = pl_cidx
            meta.append(m)
        return out_chunks, meta

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass
