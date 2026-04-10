"""
Chroma Server（HttpClient）向量检索 + SentenceTransformer 查询编码。

与 ``QdrantChunkRetriever`` 对齐：同一 ``policy_chunks.json``、同一 ``embedding_model``；
向量 **L2 归一化**；集合 metadata ``hnsw:space`` 为 **cosine**（与 ingest 一致）。
``score`` 取 **1 - distance**（Chroma 对 cosine 的 distance 定义）。

入库请使用 ``scripts/ingest_policy_chunks_to_chroma.py``（Docker 见 ``docker-compose.chroma.yml``）。

依赖：``pip install chromadb``（大版本建议与镜像一致，如 1.5.x）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Union

from utils.faiss_retriever import DEFAULT_TEXT2VEC_MODEL, _format_policy_chunk

Record = Union[str, dict[str, Any]]

DEFAULT_CHROMA_COLLECTION = "policy_chunks"


class ChromaChunkRetriever:
    def __init__(
        self,
        chunks_path: Path,
        host: str,
        port: int,
        collection_name: str,
        model_name: str = DEFAULT_TEXT2VEC_MODEL,
        dataset_tag: str = "",
        device: Optional[str] = None,
    ):
        import chromadb
        from sentence_transformers import SentenceTransformer

        if not chunks_path.is_file():
            raise FileNotFoundError(f"chunks 文件不存在: {chunks_path}")

        raw = json.loads(chunks_path.read_text(encoding="utf-8"))
        if not raw:
            raise ValueError("chunks 文件为空")

        self.chunks_path = chunks_path
        self.collection_name = collection_name
        self.model_name = model_name
        self.dataset_tag = (dataset_tag or "").strip()
        self._records: list[Record] = raw
        if isinstance(raw[0], dict):
            self._encode_key = "text"
        else:
            self._encode_key = None

        h = (host or "localhost").strip()
        p = int(port)
        self._client = chromadb.HttpClient(host=h, port=p)
        self._collection = self._client.get_collection(name=collection_name)

        dev = device or ("cuda" if self._try_cuda() else "cpu")
        self.model = SentenceTransformer(model_name, device=dev)

        n = int(self._collection.count())
        if not self.dataset_tag and n != len(self._records):
            raise ValueError(
                f"Chroma 集合 {collection_name} 条数={n} 与 chunks 条数 {len(self._records)} 不一致，请重新 ingest"
            )

    @staticmethod
    def _try_cuda() -> bool:
        try:
            import torch

            return torch.cuda.is_available()
        except Exception:
            return False

    def _text_for_encode(self, rec: Record) -> str:
        if isinstance(rec, str):
            return rec
        return (rec.get(self._encode_key) or "").strip()

    def _to_prompt_chunk(self, rec: Record) -> str:
        if isinstance(rec, str):
            return rec
        return _format_policy_chunk(rec)

    @staticmethod
    def _meta_int(m: dict[str, Any], key: str) -> int | None:
        v = m.get(key)
        if v is None:
            return None
        try:
            return int(v)
        except (TypeError, ValueError):
            try:
                return int(float(v))
            except (TypeError, ValueError):
                return None

    def search(self, query: str, top_k: int = 5) -> tuple[list[str], list[dict[str, Any]]]:
        top_k = min(max(1, top_k), len(self._records))
        q = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")
        vec = q[0].tolist()

        kw: dict[str, Any] = {
            "query_embeddings": [vec],
            "n_results": top_k,
            "include": ["metadatas", "distances"],
        }
        if self.dataset_tag:
            kw["where"] = {"dataset_tag": self.dataset_tag}
        res = self._collection.query(**kw)

        ids_batch = res.get("ids") or []
        dist_batch = res.get("distances") or []
        meta_batch = res.get("metadatas") or []
        ids = ids_batch[0] if ids_batch else []
        distances = dist_batch[0] if dist_batch else []
        metas = meta_batch[0] if meta_batch else []

        meta: list[dict[str, Any]] = []
        out_chunks: list[str] = []
        for rank, oid in enumerate(ids or []):
            md = metas[rank] if rank < len(metas) and metas[rank] is not None else {}
            if not isinstance(md, dict):
                md = {}

            i = self._meta_int(md, "row")
            if i is None:
                try:
                    i = int(oid) if not isinstance(oid, int) else int(oid)
                except (TypeError, ValueError):
                    try:
                        i = int(str(oid))
                    except (TypeError, ValueError):
                        continue

            if i < 0 or i >= len(self._records):
                continue

            rec = self._records[i]
            out_chunks.append(self._to_prompt_chunk(rec))

            d = distances[rank] if rank < len(distances) else None
            if d is not None:
                try:
                    score = float(1.0 - float(d))
                except (TypeError, ValueError):
                    score = 0.0
            else:
                score = 0.0

            pl_pid = self._meta_int(md, "policy_id")
            pl_cidx = self._meta_int(md, "chunk_index")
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
