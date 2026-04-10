#!/usr/bin/env python3
"""
FAISS 性能评测（表 B 用）：写入耗时 / 写入吞吐 / 检索 QPS / P99 延迟。

说明：
- FAISS 为进程内库，无独立服务；本脚本测的是“同机、同模型”下的本地基线性能。
- 写入阶段按口径拆分：
  - encode：文本编码为向量（不计入写入耗时）
  - write：建索引 + add + （可选）落盘（计入写入耗时）
- 检索阶段默认按 query 逐条执行：query 编码 + index.search（更贴近在线调用）。

示例（在 eval 目录下）：
  python scripts/benchmark_faiss_perf.py \
    --chunks-json ../../agents/vector_index_policy_unzipped/vector_index_policy/policy_chunks.json \
    --rag-json data/rag.json \
    --embedding-model ../../models/embedding/qwen3-embedding-0.6B \
    --device cuda \
    --top-k 10 \
    --out-json results/faiss_perf_qwen3_v20260407.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(EVAL_ROOT))

from utils.rag_retrieval_config import load_rag_retrieval_config, resolve_path


def _pctl(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), pct))


def _qps(n: int, wall_s: float) -> float:
    if n <= 0 or wall_s <= 0:
        return 0.0
    return float(n / wall_s)


def _load_chunks(path: Path) -> list[dict[str, Any] | str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise SystemExit(f"chunks 须为非空 JSON 数组: {path}")
    return raw


def _chunk_text(rec: dict[str, Any] | str) -> str:
    if isinstance(rec, str):
        return rec
    return (rec.get("text") or "").strip()


def _load_queries(rag_path: Path, max_queries: int | None) -> list[str]:
    raw = json.loads(rag_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        items = raw.get("items") or []
    else:
        items = raw
    if not isinstance(items, list):
        raise SystemExit(f"rag_json 格式非法: {rag_path}")
    out: list[str] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        q = (it.get("question") or "").strip()
        if q:
            out.append(q)
    if max_queries is not None:
        out = out[: max(0, max_queries)]
    if not out:
        raise SystemExit(f"未在 rag_json 中解析到有效 question: {rag_path}")
    return out


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="FAISS 写入/检索性能评测")
    ap.add_argument("--chunks-json", type=Path, default=None)
    ap.add_argument("--rag-json", type=Path, default=EVAL_ROOT / "data" / "rag.json")
    ap.add_argument("--embedding-model", default=None)
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--max-queries", type=int, default=None, help="限制检索 query 数")
    ap.add_argument("--write-index", type=Path, default=None, help="可选：将索引写入该路径")
    ap.add_argument("--out-json", type=Path, default=None, help="输出 JSON 路径")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_rag_retrieval_config()

    if args.chunks_json is not None:
        chunks_path = args.chunks_json.resolve()
    else:
        ch = cfg.get("chunks_json")
        if not ch:
            raise SystemExit("请指定 --chunks-json 或在 rag_retrieval.json 中配置 chunks_json")
        chunks_path = resolve_path(EVAL_ROOT, str(ch))
    rag_path = args.rag_json.resolve()

    model_name = args.embedding_model or cfg.get("embedding_model")
    if not model_name:
        raise SystemExit("请指定 --embedding-model 或在 rag_retrieval.json 中配置 embedding_model")

    if not chunks_path.is_file():
        raise SystemExit(f"chunks 文件不存在: {chunks_path}")
    if not rag_path.is_file():
        raise SystemExit(f"rag 文件不存在: {rag_path}")

    records = _load_chunks(chunks_path)
    texts = [_chunk_text(r) for r in records]
    queries = _load_queries(rag_path, args.max_queries)

    import faiss
    from sentence_transformers import SentenceTransformer

    try:
        import torch

        dev = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
        if args.device == "cuda" and dev == "cpu":
            print("[warn] CUDA 不可用，改用 cpu")
    except Exception:
        dev = "cpu"

    mn = str(model_name).strip()
    local = Path(mn).expanduser()
    st_id = str(local.resolve()) if local.is_dir() else mn
    model = SentenceTransformer(st_id, device=dev)
    dim = int(model.get_sentence_embedding_dimension())

    # 编码阶段（不计入写入耗时）
    t_enc0 = time.perf_counter()
    emb = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
        batch_size=max(1, int(args.batch_size)),
    ).astype("float32")
    t_enc1 = time.perf_counter()

    # 写入阶段：建索引 + add + 可选落盘
    t_wr0 = time.perf_counter()
    index = faiss.IndexFlatIP(dim)
    index.add(emb)

    if args.write_index is not None:
        wp = args.write_index.resolve()
        wp.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(wp))
    t_wr1 = time.perf_counter()

    encode_wall_s = float(t_enc1 - t_enc0)
    write_wall_s = float(t_wr1 - t_wr0)

    # 检索阶段：逐条 query（编码 + search）
    top_k = min(max(1, int(args.top_k)), len(records))
    lat_ms: list[float] = []
    t_s0 = time.perf_counter()
    for q in queries:
        t0 = time.perf_counter()
        qv = model.encode(
            [q],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")
        _scores, _idx = index.search(qv, top_k)
        t1 = time.perf_counter()
        lat_ms.append((t1 - t0) * 1000.0)
    t_s1 = time.perf_counter()
    search_wall_s = float(t_s1 - t_s0)

    result = {
        "backend": "faiss",
        "index_type": "IndexFlatIP",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "chunks_json": str(chunks_path),
        "rag_json": str(rag_path),
        "embedding_model": st_id,
        "device": dev,
        "dimension": dim,
        "n_chunks": len(records),
        "n_queries": len(queries),
        "top_k": top_k,
        "encode_wall_s": round(encode_wall_s, 4),
        "write_wall_s": round(write_wall_s, 4),
        "write_throughput_chunk_per_s": round(_qps(len(records), write_wall_s), 2),
        "search_wall_s": round(search_wall_s, 4),
        "search_qps": round(_qps(len(queries), search_wall_s), 2),
        "latency_ms_p50": round(_pctl(lat_ms, 50), 3),
        "latency_ms_p95": round(_pctl(lat_ms, 95), 3),
        "latency_ms_p99": round(_pctl(lat_ms, 99), 3),
    }

    print(json.dumps(result, ensure_ascii=False, indent=2))

    out = args.out_json
    if out is None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out = EVAL_ROOT / "results" / f"faiss_perf_{ts}.json"
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n写入 {out}")


if __name__ == "__main__":
    main()

