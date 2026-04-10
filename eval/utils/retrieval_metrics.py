"""RAG 检索层 Hit@K / Precision@K / MRR（policy_id 金标），供离线脚本复用。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def gold_policy_id(item: dict[str, Any]) -> int | None:
    if item.get("policy_id") is not None:
        try:
            return int(item["policy_id"])
        except (TypeError, ValueError):
            return None
    ids = item.get("policy_ids")
    if isinstance(ids, list) and ids:
        try:
            return int(ids[0])
        except (TypeError, ValueError):
            return None
    return None


def load_rag_gold_items(rag_path: Path) -> list[dict[str, Any]]:
    raw = json.loads(rag_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, dict)]
    if isinstance(raw, dict) and isinstance(raw.get("items"), list):
        return [x for x in raw["items"] if isinstance(x, dict)]
    raise ValueError(f"rag 数据应为 JSON 数组或 {{\"items\": [...]}}: {rag_path}")


def sorted_retrieval_meta(meta: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def _key(m: dict[str, Any]) -> tuple[int, float]:
        try:
            r = int(m.get("rank", 0))
        except (TypeError, ValueError):
            r = 0
        try:
            s = float(m.get("score", 0.0))
        except (TypeError, ValueError):
            s = 0.0
        return (r, -s)

    return sorted(meta, key=_key)


def retrieval_row_metrics(
    gold: int,
    meta: list[dict[str, Any]],
    ks: list[int],
) -> dict[str, float]:
    ordered = sorted_retrieval_meta(meta)
    out: dict[str, float] = {}
    for k in ks:
        topk = ordered[:k]
        rel = 0
        for m in topk:
            pid = m.get("policy_id")
            if pid is None:
                continue
            try:
                if int(pid) == gold:
                    rel += 1
            except (TypeError, ValueError):
                continue
        out[f"hit@{k}"] = 1.0 if rel > 0 else 0.0
        out[f"precision@{k}"] = rel / k if k > 0 else 0.0

    mrr = 0.0
    for pos, m in enumerate(ordered, start=1):
        pid = m.get("policy_id")
        if pid is None:
            continue
        try:
            if int(pid) == gold:
                mrr = 1.0 / pos
                break
        except (TypeError, ValueError):
            continue
    out["mrr"] = mrr
    return out


def mean_retrieval_metrics(rows: list[dict[str, float]], keys: list[str]) -> dict[str, float]:
    if not rows:
        return {k: 0.0 for k in keys}
    return {k: sum(r[k] for r in rows) / len(rows) for k in keys}


def metric_keys_for_ks(ks: list[int]) -> list[str]:
    keys = [f"hit@{k}" for k in ks] + [f"precision@{k}" for k in ks] + ["mrr"]
    return keys
