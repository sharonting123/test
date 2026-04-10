#!/usr/bin/env python3
"""
从 benchmark_embedding_retrieval.py 产出的 summary.json 生成报告用 Markdown 表格。

示例（在 eval 目录下）：
  python scripts/export_embedding_retrieval_report.py
  python scripts/export_embedding_retrieval_report.py --glob "results/embedding_*_full_rag/summary.json" --out docs/embedding_table_generated.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(EVAL_ROOT))


def _load_summary(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _qps(n: int, wall_s: float) -> str:
    if not wall_s or wall_s <= 0:
        return "-"
    return str(round(n / wall_s, 1))


def _fmt(v: float | None, nd: int = 3) -> str:
    if v is None:
        return "-"
    return f"{v:.{nd}f}".rstrip("0").rstrip(".")


def _infer_dataset_tag(summary: dict, source_path: Path) -> str:
    # 优先使用 summary 内显式字段；无则从路径中兜底提取（如 v20260407）
    tag = str(summary.get("dataset_tag") or "").strip()
    if tag:
        return tag
    m = re.search(r"(v\d{8,})", source_path.as_posix())
    return m.group(1) if m else ""


def rows_from_summaries(paths: list[Path], dataset_tag: str = "") -> list[dict]:
    rows: list[dict] = []
    wanted_tag = (dataset_tag or "").strip()
    for p in paths:
        data = _load_summary(p)
        cur_tag = _infer_dataset_tag(data, p)
        if wanted_tag and cur_tag != wanted_tag:
            continue
        for m in data.get("models") or []:
            if not isinstance(m, dict):
                continue
            met = m.get("metrics") or {}
            n_ev = int(m.get("n_evaluated") or 0)
            sw = float(m.get("search_wall_s") or 0)
            ew = m.get("encode_wall_s")
            enc_s = float(ew) if ew is not None else None
            rows.append(
                {
                    "name": m.get("name", ""),
                    "dim": m.get("embedding_dim"),
                    "hit1": met.get("hit@1"),
                    "hit5": met.get("hit@5"),
                    "hit10": met.get("hit@10"),
                    "mrr": met.get("mrr"),
                    "p1": met.get("precision@1"),
                    "p5": met.get("precision@5"),
                    "p10": met.get("precision@10"),
                    "encode_s": enc_s,
                    "search_s": sw if sw else None,
                    "qps": _qps(n_ev, sw) if n_ev else "-",
                    "dataset_tag": cur_tag or "-",
                    "source": str(p.as_posix()),
                }
            )
    return rows


def markdown_table(rows: list[dict]) -> str:
    if not rows:
        return "_(no data)_\n"

    def line(cells: list[str]) -> str:
        return "| " + " | ".join(cells) + " |"

    header = [
        "模型目录名",
        "维度",
        "Hit@1",
        "Hit@5",
        "Hit@10",
        "MRR",
        "P@1",
        "P@5",
        "P@10",
        "encode(s)",
        "search(s)",
        "检索QPS",
        "dataset_tag",
    ]
    out = [
        line(header),
        line(["---"] * len(header)),
    ]
    for r in sorted(rows, key=lambda x: (x.get("mrr") is None, -(x.get("mrr") or 0))):
        out.append(
            line(
                [
                    r["name"],
                    str(r["dim"] or "-"),
                    _fmt(r["hit1"]),
                    _fmt(r["hit5"]),
                    _fmt(r["hit10"]),
                    _fmt(r["mrr"]),
                    _fmt(r["p1"]),
                    _fmt(r["p5"]),
                    _fmt(r["p10"]),
                    _fmt(r["encode_s"]) if r["encode_s"] is not None else "-",
                    _fmt(r["search_s"]) if r["search_s"] is not None else "-",
                    r["qps"],
                    r["dataset_tag"],
                ]
            )
        )
    return "\n".join(out) + "\n"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="从 embedding summary.json 导出 Markdown 表")
    ap.add_argument(
        "--glob",
        default="results/embedding_*_full_rag/summary.json",
        help="相对 eval 目录的 glob",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="输出文件（默认打印到 stdout）",
    )
    ap.add_argument(
        "--dataset-tag",
        default="",
        help="仅导出指定标签（如 v20260407）；为空则不过滤",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    from glob import glob

    pattern = str((EVAL_ROOT / args.glob).resolve()) if not Path(args.glob).is_absolute() else args.glob
    files = sorted(Path(p) for p in glob(pattern))
    files = [p for p in files if p.is_file()]
    if not files:
        print(f"未匹配到任何文件: {pattern}", file=sys.stderr)
        sys.exit(1)

    md = "## Embedding 检索质量表（自动生成）\n\n"
    md += f"_来源：{len(files)} 个 summary.json_\n\n"
    rows = rows_from_summaries(files, dataset_tag=args.dataset_tag)
    if args.dataset_tag:
        md += f"_过滤 dataset_tag：`{args.dataset_tag}`_\n\n"
    md += markdown_table(rows)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
        print(f"写入 {args.out.resolve()}")
    else:
        print(md, end="")


if __name__ == "__main__":
    main()
