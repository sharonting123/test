#!/usr/bin/env python3
"""
离线：对 embedding 根目录下各子文件夹（每文件夹一套 HuggingFace/SentenceTransformer 权重）
用**同一份** policy_chunks.json 批量建 FAISS（IndexFlatIP，向量 L2 归一化 ≈ 余弦），
再对 rag.json 中每条 ``question`` 检索，按 ``policy_id`` 金标计算 Hit@K / Precision@K / MRR。

**不加载 LLM**。固定生成模型做端到端 RAG 时，请 ``USE_API=0`` 后使用 ``run_eval.py``，
并把 ``config/rag_retrieval.json`` 的 ``embedding_model`` 指到某一 embedding 目录。

路径约定（与 ``utils/model_paths.py`` 一致；命令行与产出 JSON 均建议相对 **eval** 目录）：
  - 通用模型根：默认 ``../../models``（相对 eval），可用 **ZHEN_MODELS_HUB** 覆盖。
  - Embedding：``<models>/embedding/<模型名>/``（每目录含 ``config.json`` 等），可用 **ZHEN_EMBEDDING_HUB** 只改 embedding 根。
  - Llama3.1-8B-Instruct：``../../models/Llama/Llama-3.1-8B-Instruct``；其它路径用 **ZHEN_LOCAL_LLAMA31_8B**。

chunks_json 须为**对象列表**，且每条含 **policy_id**（与线上一致）；纯字符串列表无法算 policy 金标。

用法（在 eval 目录下）：
    pip install faiss-cpu sentence-transformers torch

    python scripts/benchmark_embedding_retrieval.py \\
      --rag-json data/seed42/rag.json --k 1 5 10

    python scripts/benchmark_embedding_retrieval.py \\
      --embedding-root ../../models/embedding \\
      --models bge-large-zh-v1.5 text2vec-base-chinese \\
      --out-dir results/embedding_benchmark_run1
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Union

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(EVAL_ROOT))

from utils.rag_retrieval_config import load_rag_retrieval_config, resolve_path
from utils.retrieval_metrics import (
    gold_policy_id,
    load_rag_gold_items,
    mean_retrieval_metrics,
    metric_keys_for_ks,
    retrieval_row_metrics,
)
from utils.eval_paths import relative_to_eval
from utils.model_paths import embedding_models_hub


Record = Union[str, dict[str, Any]]


def _slug(name: str) -> str:
    s = re.sub(r"[^\w.\-]+", "_", name.strip()).strip("_")
    return s or "model"


def _load_records(chunks_path: Path) -> list[Record]:
    raw = json.loads(chunks_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise SystemExit(f"chunks 须为非空 JSON 数组: {chunks_path}")
    return raw


def _text_for_encode(rec: Record) -> str:
    if isinstance(rec, str):
        return rec
    return (rec.get("text") or "").strip()


def _records_have_policy_id(records: list[Record]) -> bool:
    for rec in records:
        if isinstance(rec, dict) and rec.get("policy_id") is not None:
            return True
    return False


def _faiss_index_from_embeddings(emb: np.ndarray) -> Any:
    import faiss

    dim = emb.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(emb)
    return index


def _write_faiss_index(index: Any, out_path: Path) -> None:
    import faiss

    out_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out_path))


def _search_meta(
    model: Any,
    index: Any,
    records: list[Record],
    query: str,
    top_k: int,
) -> list[dict[str, Any]]:
    q = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)
    tk = min(max(1, top_k), int(index.ntotal))
    scores, idx = index.search(q, tk)
    meta: list[dict[str, Any]] = []
    for rank, (sc, i) in enumerate(zip(scores[0].tolist(), idx[0].tolist())):
        if i < 0 or i >= len(records):
            continue
        rec = records[i]
        m: dict[str, Any] = {
            "rank": rank,
            "faiss_index": int(i),
            "score": float(sc),
        }
        if isinstance(rec, dict):
            m["policy_id"] = rec.get("policy_id")
            m["chunk_index"] = rec.get("chunk_index")
        meta.append(m)
    return meta


def _discover_model_dirs(root: Path, only: list[str] | None) -> list[Path]:
    if not root.is_dir():
        raise SystemExit(f"embedding 根目录不存在: {root}")
    if only:
        dirs = []
        for name in only:
            p = root / name
            if not p.is_dir():
                raise SystemExit(f"未找到模型目录: {p}")
            dirs.append(p)
        return sorted(dirs, key=lambda x: x.name.lower())
    out: list[Path] = []
    for p in sorted(root.iterdir(), key=lambda x: x.name.lower()):
        if not p.is_dir():
            continue
        if (p / "config.json").is_file():
            out.append(p)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description="多 embedding 离线建 FAISS + rag.json 检索金标评测",
    )
    ap.add_argument(
        "--chunks-json",
        type=Path,
        default=None,
        help="policy_chunks.json；默认从 config/rag_retrieval*.json 的 chunks_json 解析",
    )
    ap.add_argument(
        "--rag-json",
        type=Path,
        default=EVAL_ROOT / "data" / "seed42" / "rag.json",
        help="评测 query + 金标 policy_id",
    )
    ap.add_argument(
        "--embedding-root",
        type=Path,
        default=None,
        help="各 embedding 子目录父路径；默认 embedding_models_hub()",
    )
    ap.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="仅评测这些子目录名；默认扫描根下所有含 config.json 的目录",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="输出目录；默认 results/embedding_retrieval_benchmark_<UTC时间戳>",
    )
    ap.add_argument("--k", type=int, nargs="+", default=[1, 5, 10], metavar="K")
    ap.add_argument(
        "--search-top-k",
        type=int,
        default=None,
        help="每次检索截断长度；默认 max(K)+5",
    )
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument(
        "--reuse-index",
        action="store_true",
        help="若 <out-dir>/<slug>/policy.faiss 已存在则跳过建索引（仍用该目录权重做 query 编码）",
    )
    args = ap.parse_args()

    ks = sorted(set(args.k))
    if any(k < 1 for k in ks):
        raise SystemExit("所有 K 须 >= 1")
    search_top = args.search_top_k if args.search_top_k is not None else max(ks) + 5

    rag_cfg = load_rag_retrieval_config()
    if args.chunks_json is not None:
        chunks_path = args.chunks_json.resolve()
    else:
        ch = rag_cfg.get("chunks_json")
        if not ch:
            raise SystemExit("未指定 --chunks-json 且 rag 配置中无 chunks_json")
        chunks_path = resolve_path(EVAL_ROOT, str(ch))

    if not chunks_path.is_file():
        raise SystemExit(f"chunks 文件不存在: {chunks_path}")

    records = _load_records(chunks_path)
    if not _records_have_policy_id(records):
        raise SystemExit(
            "chunks 中无带 policy_id 的条目，无法与 rag.json 的 policy 金标对齐；请使用对象列表格式的 policy_chunks.json。"
        )

    emb_root = (args.embedding_root or embedding_models_hub()).resolve()
    model_dirs = _discover_model_dirs(emb_root, args.models)
    if not model_dirs:
        raise SystemExit(f"在 {emb_root} 下未发现含 config.json 的 embedding 子目录")

    gold_items = load_rag_gold_items(args.rag_json)
    keys = metric_keys_for_ks(ks)

    out_dir = args.out_dir
    if out_dir is None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_dir = EVAL_ROOT / "results" / f"embedding_retrieval_benchmark_{ts}"
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    import faiss
    from sentence_transformers import SentenceTransformer

    try:
        import torch

        if args.device == "cuda" and not torch.cuda.is_available():
            print("[warn] CUDA 不可用，改用 cpu")
            dev = "cpu"
        else:
            dev = args.device
    except Exception:
        dev = "cpu"

    summary: dict[str, Any] = {
        "out_dir": relative_to_eval(out_dir),
        "chunks_json": relative_to_eval(chunks_path),
        "rag_json": relative_to_eval(args.rag_json),
        "embedding_root": relative_to_eval(emb_root),
        "n_chunks": len(records),
        "k_values": ks,
        "search_top_k": search_top,
        "device": dev,
        "models": [],
    }

    for model_dir in model_dirs:
        name = model_dir.name
        slug = _slug(name)
        sub = out_dir / slug
        sub.mkdir(parents=True, exist_ok=True)
        faiss_path = sub / "policy.faiss"
        model_dir_res = model_dir.resolve()
        model_id = str(model_dir_res)

        row: dict[str, Any] = {
            "name": name,
            "path": relative_to_eval(model_dir_res),
            "slug": slug,
        }

        import faiss

        st = SentenceTransformer(model_id, device=dev)
        row["embedding_dim"] = int(st.get_sentence_embedding_dimension())

        if args.reuse_index and faiss_path.is_file():
            index = faiss.read_index(str(faiss_path))
            if index.ntotal != len(records):
                raise SystemExit(
                    f"{name}: 已有索引 ntotal={index.ntotal} 与 chunks 条数 {len(records)} 不一致，请删索引后重跑"
                )
            row["index_reused"] = True
        else:
            texts = [_text_for_encode(r) for r in records]
            t0 = time.perf_counter()
            emb = st.encode(
                texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=True,
                batch_size=args.batch_size,
            ).astype(np.float32)
            row["encode_wall_s"] = round(time.perf_counter() - t0, 4)
            index = _faiss_index_from_embeddings(emb)
            _write_faiss_index(index, faiss_path)
            row["index_reused"] = False

        eligible: list[dict[str, float]] = []
        n_no_gold = 0
        t_search0 = time.perf_counter()
        for item in gold_items:
            q = (item.get("question") or "").strip()
            gid = gold_policy_id(item)
            if gid is None or not q:
                n_no_gold += 1
                continue
            meta = _search_meta(st, index, records, q, search_top)
            eligible.append(retrieval_row_metrics(gid, meta, ks))
        row["search_wall_s"] = round(time.perf_counter() - t_search0, 4)
        row["n_queries"] = len(gold_items)
        row["n_evaluated"] = len(eligible)
        row["n_skipped_no_question_or_gold"] = n_no_gold

        means = mean_retrieval_metrics(eligible, keys)
        row["metrics"] = {k: round(means[k], 6) for k in keys}

        (sub / "metrics.json").write_text(
            json.dumps(row, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        summary["models"].append(row)
        print(f"[ok] {name}  Hit@5={row['metrics'].get('hit@5')}  MRR={row['metrics'].get('mrr')}")

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n写入 {relative_to_eval(summary_path)}")


if __name__ == "__main__":
    main()
