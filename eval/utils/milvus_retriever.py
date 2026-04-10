"""
Milvus 向量检索 + SentenceTransformer 查询编码。

与 ``FaissChunkRetriever`` / ``QdrantChunkRetriever`` 对齐：同一 ``policy_chunks.json``、
同一 ``embedding_model``；``search(query, top_k)`` 返回 ``(context_chunks, meta)``。

入库请使用 ``scripts/ingest_policy_chunks_to_milvus.py``（索引 metric 为 **IP**，向量已 L2 归一化，与 FAISS IndexFlatIP 一致）。

连接使用独立 alias ``eval_rag_milvus``，避免与业务其它 pymilvus 连接冲突。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Union

from utils.faiss_retriever import DEFAULT_TEXT2VEC_MODEL, _format_policy_chunk

CONN_ALIAS = "eval_rag_milvus"
FIELD_ID = "id"
FIELD_VEC = "embedding"
FIELD_PID = "policy_id"
FIELD_CIDX = "chunk_index"

Record = Union[str, dict[str, Any]]


class MilvusChunkRetriever:
    def __init__(
        self,
        chunks_path: Path,
        host: str,
        port: str,
        collection_name: str,
        model_name: str = DEFAULT_TEXT2VEC_MODEL,
        user: str = "",
        password: str = "",
        dataset_tag: str = "",
        device: Optional[str] = None,
    ):
        from pymilvus import Collection, connections, utility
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

        if connections.has_connection(CONN_ALIAS):
            connections.disconnect(CONN_ALIAS)

        kw: dict[str, Any] = {
            "alias": CONN_ALIAS,
            "host": host.strip(),
            "port": str(port).strip(),
        }
        u = (user or "").strip()
        p = (password or "").strip()
        if u:
            kw["user"] = u
        if p:
            kw["password"] = p
        connections.connect(**kw)

        if not utility.has_collection(collection_name, using=CONN_ALIAS):
            raise ValueError(
                f"Milvus 集合不存在: {collection_name}，请先运行 ingest_policy_chunks_to_milvus.py"
            )

        self._collection = Collection(collection_name, using=CONN_ALIAS)
        self._collection.load()

        dev = device or ("cuda" if self._try_cuda() else "cpu")
        self.model = SentenceTransformer(model_name, device=dev)

        n = self._collection.num_entities
        if not self.dataset_tag and int(n) != len(self._records):
            raise ValueError(
                f"Milvus 集合 {collection_name} 实体数={n} 与 chunks 条数 {len(self._records)} 不一致，请重新 ingest"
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
    def _hit_scalar(hit: Any, key: str) -> Any:
        ent = getattr(hit, "entity", None)
        if isinstance(ent, dict) and key in ent:
            return ent.get(key)
        fd = getattr(hit, "fields", None)
        if isinstance(fd, dict) and key in fd:
            return fd.get(key)
        try:
            return hit.get(key)  # type: ignore[no-untyped-call]
        except Exception:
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

        # IVF_FLAT 索引需 nprobe（与 ingest 脚本一致）
        search_params = {"metric_type": "IP", "params": {"nprobe": 16}}
        kw: dict[str, Any] = {
            "data": [vec],
            "anns_field": FIELD_VEC,
            "param": search_params,
            "limit": top_k,
            "output_fields": [FIELD_PID, FIELD_CIDX],
        }
        if self.dataset_tag:
            kw["expr"] = f'dataset_tag == "{self.dataset_tag}"'
        res = self._collection.search(**kw)

        meta: list[dict[str, Any]] = []
        out_chunks: list[str] = []
        for rank, hit in enumerate(res[0]):
            i = int(hit.id)
            if i < 0 or i >= len(self._records):
                continue
            rec = self._records[i]
            out_chunks.append(self._to_prompt_chunk(rec))
            score = float(hit.distance)
            pl_pid = self._hit_scalar(hit, FIELD_PID)
            pl_cidx = self._hit_scalar(hit, FIELD_CIDX)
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
