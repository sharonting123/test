#!/usr/bin/env python3
"""
从已有 *_summary.json 重新生成 Markdown 报告（不调用模型）。

在 eval 目录下执行示例：

  python scripts/regenerate_report.py \\
    --summary-json results/by_model/llama3.1-8b-instruct/seed42/20260404_154441_summary.json \\
    --benchmark-json results/by_model/llama3.1-8b-instruct/benchmark_llama3.1-8b-instruct.json

默认输出：同目录下将 *_summary.json 替换为 *_report.md。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_DIR = SCRIPT_DIR.parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from utils.radar_plots import plot_radar_pngs_for_summary, summary_stem_from_path  # noqa: E402
from utils.report import generate_report  # noqa: E402


def _emit_radar_charts(
    data: dict[str, Any], out_path: Path, summary_path: Path, *, no_radar: bool
) -> None:
    if no_radar:
        return
    stem = summary_stem_from_path(summary_path)
    paths = plot_radar_pngs_for_summary(data, out_path.parent, stem)
    for key, p in paths.items():
        if p is not None:
            print(f"  雷达图 ({key}): {p.relative_to(EVAL_DIR)}")


def infer_benchmark_for_summary(eval_root: Path, data: dict[str, Any]) -> Path | None:
    """单模型 summary：results/by_model/<名>/benchmark_<名>.json"""
    for m in data.keys():
        safe = str(m).replace("/", "_")
        p = eval_root / "results" / "by_model" / m / f"benchmark_{safe}.json"
        if p.is_file():
            return p
    return None


def _resolve_eval_path(p: str) -> Path:
    path = Path(p)
    return path.resolve() if path.is_absolute() else (EVAL_DIR / path).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description="从 summary JSON 重新生成评测报告")
    parser.add_argument(
        "--summary-json",
        default="",
        metavar="PATH",
        help="run_eval 生成的 *_summary.json；与 --regenerate-all 二选一",
    )
    parser.add_argument(
        "--regenerate-all",
        action="store_true",
        help="扫描 results 下所有 *_summary.json 并重生成对应 *_report.md（自动匹配 by_model 下 benchmark）",
    )
    parser.add_argument(
        "--scan-root",
        default="results",
        metavar="PATH",
        help="配合 --regenerate-all：扫描根目录（相对 eval）",
    )
    parser.add_argument(
        "--benchmark-json",
        default="",
        metavar="PATH",
        help="可选；第四章 TTFT/Token/s/显存，同 run_eval --benchmark-json",
    )
    parser.add_argument(
        "--out",
        default="",
        metavar="PATH",
        help="报告输出路径；默认与 summary 同目录，* _summary.json → *_report.md",
    )
    parser.add_argument(
        "--no-radar",
        action="store_true",
        help="不生成与报告同级的 *_radar_zeroshot.png / *_radar_fewshot.png",
    )
    args = parser.parse_args()

    if args.regenerate_all:
        scan_root = _resolve_eval_path(args.scan_root)
        if not scan_root.is_dir():
            print(f"错误：扫描根目录不存在: {scan_root}", file=sys.stderr)
            sys.exit(1)
        paths = sorted(scan_root.rglob("*_summary.json"))
        if not paths:
            print(f"未找到 *_summary.json: {scan_root}", file=sys.stderr)
            sys.exit(1)
        for summary_path in paths:
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not data:
                print(f"[SKIP] 空或非法: {summary_path}", file=sys.stderr)
                continue
            name = summary_path.name
            out_path = (
                summary_path.with_name(name[: -len("_summary.json")] + "_report.md")
                if name.endswith("_summary.json")
                else summary_path.with_suffix(".md")
            )
            bench_path = infer_benchmark_for_summary(EVAL_DIR, data)
            if bench_path is None:
                print(
                    f"[WARN] 无 benchmark，第四章 TTFT 将为空: {summary_path.relative_to(EVAL_DIR)}",
                    file=sys.stderr,
                )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            generate_report(data, out_path, benchmark_json=bench_path)
            print(f"已写入: {out_path.relative_to(EVAL_DIR)}")
            _emit_radar_charts(data, out_path, summary_path, no_radar=args.no_radar)
        return

    if not (args.summary_json or "").strip():
        print("错误：请指定 --summary-json 或使用 --regenerate-all", file=sys.stderr)
        sys.exit(1)

    summary_path = _resolve_eval_path(args.summary_json)
    if not summary_path.is_file():
        print(f"错误：找不到 summary 文件: {summary_path}", file=sys.stderr)
        sys.exit(1)

    if args.out.strip():
        out_path = _resolve_eval_path(args.out)
    else:
        name = summary_path.name
        if name.endswith("_summary.json"):
            out_path = summary_path.with_name(
                name[: -len("_summary.json")] + "_report.md"
            )
        else:
            out_path = summary_path.with_suffix(".md")

    bench_path: Path | None = None
    bench_arg = (args.benchmark_json or "").strip()
    if bench_arg:
        bp = _resolve_eval_path(bench_arg)
        if not bp.is_file():
            print(f"[WARN] benchmark 文件不存在，忽略: {bp}", file=sys.stderr)
        else:
            bench_path = bp
    else:
        data_preview = json.loads(summary_path.read_text(encoding="utf-8"))
        if isinstance(data_preview, dict) and data_preview:
            auto_bench = infer_benchmark_for_summary(EVAL_DIR, data_preview)
            if auto_bench is not None:
                bench_path = auto_bench

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        print("错误：summary JSON 顶层应为非空对象（模型名 -> 结果）", file=sys.stderr)
        sys.exit(1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    generate_report(data, out_path, benchmark_json=bench_path)
    print(f"已写入: {out_path.relative_to(EVAL_DIR)}")
    _emit_radar_charts(data, out_path, summary_path, no_radar=args.no_radar)


if __name__ == "__main__":
    main()
