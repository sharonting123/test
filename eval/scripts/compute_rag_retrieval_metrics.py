#!/usr/bin/env python3
"""
从已有评测 JSON 与数据侧 rag.json 离线计算检索指标（不重新跑模型）。

金标：每条样本的 policy 级标签，取数据项 `policy_id`；若无则取 `policy_ids` 的首个元素。
与 summary / generations 中 `metrics.details`（或 generations 的 `items`）按**行序**对齐；
若条数不一致，则按 `question` 文本匹配金标（便于 max_samples 子集）。

仅统计 ``context_source`` 为 ``faiss``、``qdrant``、``milvus``、``weaviate``、``pgvector`` 或 ``chroma`` 且 ``retrieval_meta`` 非空的行；``json`` / ``db`` 等跳过。

指标（对每个 K）：
  - Hit@K：top-K 中是否出现金标 policy_id（0/1 再平均）
  - Precision@K：top-K 中与金标一致的条目数 / K
  - MRR：按检索顺序第一个命中金标的倒数排名（1/pos，pos 从 1 起）；整列表无命中则为 0

用法示例（在 eval 目录下）：
  # 第一个参数必填：评测产物；金标默认 data/rag.json
  python scripts/compute_rag_retrieval_metrics.py results/.../xxx_summary.json

  python scripts/compute_rag_retrieval_metrics.py \\
    results/.../generations/rag.json --from-generations

  python scripts/compute_rag_retrieval_metrics.py summary.json --rag-json data/seed42/rag.json --mode both --k 1 5 10 20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(EVAL_ROOT))

from utils.eval_paths import relative_to_eval
from utils.retrieval_metrics import (
    gold_policy_id,
    load_rag_gold_items,
    mean_retrieval_metrics,
    metric_keys_for_ks,
    retrieval_row_metrics,
)


def _require_existing_file(path: Path, label: str) -> Path:
    p = path.expanduser()
    p = (Path.cwd() / p).resolve() if not p.is_absolute() else p.resolve()
    if not p.exists():
        raise SystemExit(
            f"{label} 不存在：{p}\n"
            "请传入真实路径（例如 results/.../某次_run_summary.json），不要用文档里的占位符。"
        )
    if not p.is_file():
        raise SystemExit(f"{label} 不是普通文件：{p}")
    return p


def _load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def _build_gold_by_question(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for it in items:
        q = (it.get("question") or "").strip()
        if q:
            out[q] = it
    return out


def _align_gold(
    detail: dict[str, Any],
    index: int,
    gold_list: list[dict[str, Any]],
    by_q: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    if index < len(gold_list):
        g = gold_list[index]
        dq = (detail.get("question") or "").strip()
        gq = (g.get("question") or "").strip()
        if dq == gq or not dq:
            return g
    dq = (detail.get("question") or "").strip()
    if dq and dq in by_q:
        return by_q[dq]
    return None


def _details_from_summary(data: dict[str, Any], mode: str) -> tuple[str, list[dict[str, Any]]]:
    for model_name, block in data.items():
        if not isinstance(block, dict):
            continue
        rag = block.get("rag")
        if not isinstance(rag, dict):
            continue
        mblock = rag.get(mode)
        if not isinstance(mblock, dict):
            continue
        metrics = mblock.get("metrics") or {}
        details = metrics.get("details") or []
        if isinstance(details, list):
            return str(model_name), [d for d in details if isinstance(d, dict)]
    raise SystemExit(f"summary JSON 中未找到 rag.{mode}.metrics.details")


def _details_from_generations(data: dict[str, Any]) -> list[dict[str, Any]]:
    items = data.get("items") or []
    if not isinstance(items, list):
        return []
    return [x for x in items if isinstance(x, dict)]


def _run_one_details(
    details: list[dict[str, Any]],
    gold_list: list[dict[str, Any]],
    ks: list[int],
    label: str,
) -> dict[str, Any]:
    by_q = _build_gold_by_question(gold_list)
    keys = metric_keys_for_ks(ks)

    eligible_rows: list[dict[str, float]] = []
    n_skip_source = 0
    n_skip_empty_meta = 0
    n_skip_no_gold = 0

    for i, d in enumerate(details):
        if (d.get("context_source") or "").lower() not in (
            "faiss",
            "qdrant",
            "milvus",
            "weaviate",
            "pgvector",
            "chroma",
        ):
            n_skip_source += 1
            continue
        meta = d.get("retrieval_meta") or []
        if not isinstance(meta, list) or not meta:
            n_skip_empty_meta += 1
            continue
        gold_item = _align_gold(d, i, gold_list, by_q)
        if not gold_item:
            n_skip_no_gold += 1
            continue
        gid = gold_policy_id(gold_item)
        if gid is None:
            n_skip_no_gold += 1
            continue
        eligible_rows.append(retrieval_row_metrics(gid, meta, ks))

    means = mean_retrieval_metrics(eligible_rows, keys)
    return {
        "label": label,
        "k_values": ks,
        "n_details": len(details),
        "n_eligible_faiss": len(eligible_rows),
        "n_skipped_non_faiss": n_skip_source,
        "n_skipped_empty_meta": n_skip_empty_meta,
        "n_skipped_no_gold": n_skip_no_gold,
        "metrics": {k: round(means[k], 6) for k in keys},
    }


def main() -> None:
    default_rag = EVAL_ROOT / "data" / "rag.json"
    ap = argparse.ArgumentParser(
        description="离线计算 RAG 向量检索 Hit@K / P@K / MRR（faiss/qdrant/milvus/weaviate/pgvector/chroma）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "必填第一个参数：评测产物（*_summary.json 或 generations/rag.json）。\n"
            f"金标 rag.json 默认 {default_rag}，可用 --rag-json 覆盖。\n\n"
            "示例：\n"
            "  python scripts/compute_rag_retrieval_metrics.py results/.../xxx_summary.json\n"
            "  python scripts/compute_rag_retrieval_metrics.py results/.../generations/rag.json --from-generations\n"
            "  python scripts/compute_rag_retrieval_metrics.py summary.json --rag-json data/seed42/rag.json --mode both\n"
        ),
    )
    ap.add_argument(
        "input_json",
        type=Path,
        help="*_summary.json 或 generations/rag.json（评测输出）",
    )
    ap.add_argument(
        "--rag-json",
        type=Path,
        default=default_rag,
        help=f"数据侧金标 rag.json（默认 {default_rag}）",
    )
    ap.add_argument(
        "--from-generations",
        action="store_true",
        help="输入为 generations/rag.json（默认按 summary 解析）",
    )
    ap.add_argument(
        "--mode",
        choices=("zeroshot", "fewshot", "both"),
        default="zeroshot",
        help="summary 时读取的模式；generations 时忽略（检索字段在 item 顶层）",
    )
    ap.add_argument(
        "--k",
        type=int,
        nargs="+",
        default=[1, 5, 10],
        metavar="K",
        help="多个 K，默认 1 5 10",
    )
    ap.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="写入 JSON 文件；默认只打印到 stdout",
    )
    args = ap.parse_args()
    ks = sorted(set(args.k))
    if any(k < 1 for k in ks):
        raise SystemExit("所有 K 须 >= 1")

    input_path = _require_existing_file(args.input_json, "输入 JSON（第一个参数）")
    rag_path = _require_existing_file(args.rag_json, "金标 --rag-json")

    gold_list = load_rag_gold_items(rag_path)
    data = _load_json(input_path)
    if not isinstance(data, dict):
        raise SystemExit("输入 JSON 根节点须为对象")

    out: dict[str, Any] = {
        "input_json": relative_to_eval(input_path),
        "rag_json": relative_to_eval(rag_path),
        "from_generations": args.from_generations,
    }

    if args.from_generations:
        details = _details_from_generations(data)
        out["runs"] = [_run_one_details(details, gold_list, ks, "generations")]
    else:
        modes = ["zeroshot", "fewshot"] if args.mode == "both" else [args.mode]
        runs = []
        for mode in modes:
            model_name, details = _details_from_summary(data, mode)
            out.setdefault("model", model_name)
            runs.append(_run_one_details(details, gold_list, ks, mode))
        out["runs"] = runs

    text = json.dumps(out, ensure_ascii=False, indent=2)
    print(text)
    if args.output_json:
        args.output_json.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
