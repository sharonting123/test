"""
FAISS + text2vec（与 agents 线上一致）：
- 索引：IndexFlatIP + L2 归一化向量（≈ 余弦）
- 配套 policy_chunks.json：可为纯字符串列表，或与线上一致的「对象列表」（含 text/title/detail_url）

建索引时句向量应对齐线上：对每条记录的 text 字段编码（与 agents 导出脚本一致）。
查询时对用户问题用同一模型、normalize_embeddings=True。

默认使用本仓库旁解压的 text2vec（离线）；也可在 rag_retrieval.json 里写 HuggingFace id（如 shibing624/...）走在线拉取。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional, Union


def _text2vec_weights_dir() -> Path:
    """RAG/FAISS 句向量默认目录。"""
    raw = os.environ.get("ZHEN_MODELS_HUB", "").strip()
    if raw:
        models_hub = Path(raw).expanduser().resolve()
    else:
        # 默认 <AIprojects>/models
        eval_root = Path(__file__).resolve().parent.parent
        ai_projects = eval_root.parent.parent
        models_hub = (ai_projects / "models").resolve()
    return models_hub / "temp" / "text2vec-base-chinese"


# 默认 <AIprojects>/models/temp/text2vec-base-chinese（768 维）；可用 ZHEN_MODELS_HUB 改根目录
TEXT2VEC_LOCAL_DIR = _text2vec_weights_dir()
DEFAULT_TEXT2VEC_MODEL = str(TEXT2VEC_LOCAL_DIR)


def _format_policy_chunk(rec: dict) -> str:
    """拼成给大模型看的参考片段（含标题、正文、原文链接）。"""
    title = (rec.get("title") or "").strip()
    body = (rec.get("text") or "").strip()
    url = (rec.get("detail_url") or "").strip()
    lines = []
    if title:
        lines.append(f"标题：{title}")
    lines.append(body)
    if url:
        lines.append(f"原文链接：{url}")
    return "\n".join(lines)


class FaissChunkRetriever:
    def __init__(
        self,
        index_path: Path,
        chunks_path: Path,
        model_name: str = DEFAULT_TEXT2VEC_MODEL,
        device: Optional[str] = None,
    ):
        import faiss
        from sentence_transformers import SentenceTransformer

        self.index_path = index_path
        self.chunks_path = chunks_path
        self.model_name = model_name
        if not index_path.is_file():
            raise FileNotFoundError(f"FAISS 索引不存在: {index_path}")
        if not chunks_path.is_file():
            raise FileNotFoundError(f"chunks 文件不存在: {chunks_path}")

        raw = json.loads(chunks_path.read_text(encoding="utf-8"))
        if not raw:
            raise ValueError("chunks 文件为空")

        self._records: list[Union[str, dict]] = raw
        if isinstance(raw[0], dict):
            self._encode_key = "text"
        else:
            self._encode_key = None

        self.index = faiss.read_index(str(index_path))
        if self.index.ntotal != len(self._records):
            raise ValueError(
                f"FAISS ntotal={self.index.ntotal} 与 chunks 条数 {len(self._records)} 不一致"
            )

        dev = device or ("cuda" if self._try_cuda() else "cpu")
        self.model = SentenceTransformer(model_name, device=dev)

    @staticmethod
    def _try_cuda() -> bool:
        try:
            import torch

            return torch.cuda.is_available()
        except Exception:
            return False

    def _text_for_encode(self, rec: Union[str, dict]) -> str:
        if isinstance(rec, str):
            return rec
        return (rec.get(self._encode_key) or "").strip()

    def _to_prompt_chunk(self, rec: Union[str, dict]) -> str:
        if isinstance(rec, str):
            return rec
        return _format_policy_chunk(rec)

    def search(self, query: str, top_k: int = 5) -> tuple[list[str], list[dict[str, Any]]]:
        top_k = min(max(1, top_k), self.index.ntotal)
        q = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")
        scores, idx = self.index.search(q, top_k)
        meta = []
        out_chunks = []
        for rank, (sc, i) in enumerate(zip(scores[0].tolist(), idx[0].tolist())):
            if i < 0 or i >= len(self._records):
                continue
            rec = self._records[i]
            out_chunks.append(self._to_prompt_chunk(rec))
            m: dict[str, Any] = {
                "rank": rank,
                "faiss_index": int(i),
                "score": float(sc),
            }
            if isinstance(rec, dict):
                m["policy_id"] = rec.get("policy_id")
                m["chunk_index"] = rec.get("chunk_index")
            meta.append(m)
        return out_chunks, meta
