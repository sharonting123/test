"""
Qdrant 向量检索 + SentenceTransformer 查询编码。

与 ``FaissChunkRetriever`` 对齐：同一 ``policy_chunks.json``、同一 ``embedding_model``、
``search(query, top_k)`` 返回 ``(context_chunks, meta)``；``meta`` 含 ``rank``、``faiss_index``（chunk 行号）、
``score``、``policy_id``、``chunk_index``。

入库请使用 ``scripts/ingest_policy_chunks_to_qdrant.py``。

检索在 **qdrant-client 1.x** 下使用 ``query_points``；旧版仍走 ``search``。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Union

from utils.faiss_retriever import DEFAULT_TEXT2VEC_MODEL, _format_policy_chunk

Record = Union[str, dict[str, Any]]


class QdrantChunkRetriever:
    def __init__(
        self,
        chunks_path: Path,
        url: str,
        collection_name: str,
        model_name: str = DEFAULT_TEXT2VEC_MODEL,
        api_key: Optional[str] = None,
        dataset_tag: str = "",
        device: Optional[str] = None,
    ):
        from qdrant_client import QdrantClient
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

        key = (api_key or "").strip() or None
        self._client = QdrantClient(url=url.strip(), api_key=key)

        dev = device or ("cuda" if self._try_cuda() else "cpu")
        self.model = SentenceTransformer(model_name, device=dev)

        info = self._client.get_collection(collection_name)
        n = int(info.points_count)
        if not self.dataset_tag and n != len(self._records):
            raise ValueError(
                f"Qdrant 集合 {collection_name} 点数={n} 与 chunks 条数 {len(self._records)} 不一致，请重新 ingest"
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

    def search(self, query: str, top_k: int = 5) -> tuple[list[str], list[dict[str, Any]]]:
        top_k = min(max(1, top_k), len(self._records))
        q = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")
        vec = q[0].tolist()

        # qdrant-client 1.x 使用 query_points；旧版为 search
        client = self._client
        qfilter = None
        if self.dataset_tag:
            from qdrant_client.models import FieldCondition, Filter, MatchValue

            qfilter = Filter(
                must=[
                    FieldCondition(
                        key="dataset_tag",
                        match=MatchValue(value=self.dataset_tag),
                    )
                ]
            )
        if hasattr(client, "query_points"):
            resp = client.query_points(
                collection_name=self.collection_name,
                query=vec,
                limit=top_k,
                with_payload=True,
                query_filter=qfilter,
            )
            hits = resp.points
        else:
            hits = client.search(
                collection_name=self.collection_name,
                query_vector=vec,
                limit=top_k,
                with_payload=True,
                query_filter=qfilter,
            )

        meta: list[dict[str, Any]] = []
        out_chunks: list[str] = []
        for rank, hit in enumerate(hits):
            pid = hit.id
            i = int(pid) if isinstance(pid, int) else int(str(pid))
            if i < 0 or i >= len(self._records):
                continue
            rec = self._records[i]
            out_chunks.append(self._to_prompt_chunk(rec))
            pl = hit.payload or {}
            m: dict[str, Any] = {
                "rank": rank,
                "faiss_index": i,
                "score": float(hit.score),
            }
            if isinstance(rec, dict):
                m["policy_id"] = rec.get("policy_id", pl.get("policy_id"))
                m["chunk_index"] = rec.get("chunk_index", pl.get("chunk_index"))
            else:
                m["policy_id"] = pl.get("policy_id")
                m["chunk_index"] = pl.get("chunk_index")
            meta.append(m)
        return out_chunks, meta
