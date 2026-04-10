"""RAG 上下文来源：由 config/rag_retrieval.json 的 mode 决定（faiss / qdrant / milvus / weaviate / pgvector / chroma 等）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

EVAL_ROOT = Path(__file__).resolve().parent.parent


def load_rag_retrieval_config() -> dict[str, Any]:
    for name in ("rag_retrieval.local.json", "rag_retrieval.json"):
        p = EVAL_ROOT / "config" / name
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    ex = EVAL_ROOT / "config" / "rag_retrieval.example.json"
    if ex.is_file():
        return json.loads(ex.read_text(encoding="utf-8"))
    return {"mode": "static", "top_k": 5}


def resolve_path(eval_root: Path, p: str) -> Path:
    path = Path(p)
    if path.is_absolute():
        return path
    return (eval_root / path).resolve()
