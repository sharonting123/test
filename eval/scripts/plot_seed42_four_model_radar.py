#!/usr/bin/env python3
"""
从各模型 results/by_model/<名>/seed42/ 下选取时间戳最新的一份 *_summary.json，
合并为一张图：qwen3-8b-instruct / llama3.1-8b-instruct / glm-4-9b-chat / chatglm2-6b。

输出目录（相对 eval 根）：results/seed42_4model_compare/
  {stem}_radar_zeroshot{png_suffix}.png
  {stem}_radar_fewshot{png_suffix}.png

默认 png_suffix=_v2（与 gen_report_charts 的 v2 图一致）；可用 --png-suffix \"\" 生成无后缀文件名。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_DIR = SCRIPT_DIR.parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from utils.radar_plots import plot_radar_pngs_for_summary  # noqa: E402

DEFAULT_MODELS = (
    "qwen3-8b-instruct",
    "llama3.1-8b-instruct",
    "glm-4-9b-chat",
    "chatglm2-6b",
)

DEFAULT_PNG_SUFFIX = "_v2"


def _latest_seed42_summary(eval_root: Path, model_folder: str) -> Path | None:
    d = eval_root / "results" / "by_model" / model_folder / "seed42"
    if not d.is_dir():
        return None
    cands = sorted(d.glob("*_summary.json"))
    if not cands:
        return None
    # 文件名前缀 YYYYMMDD_HHMMSS，字典序即时间序
    return max(cands, key=lambda p: p.name)


def main() -> None:
    parser = argparse.ArgumentParser(description="seed42 四模型最新 summary 合并雷达图")
    parser.add_argument(
        "--out-dir",
        default="results/seed42_4model_compare",
        help="输出目录（相对 eval 根）",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=list(DEFAULT_MODELS),
        help="by_model 子目录名，默认四模型",
    )
    parser.add_argument(
        "--png-suffix",
        default=DEFAULT_PNG_SUFFIX,
        help='输出 PNG 文件名后缀（默认 \"_v2\"）；传空字符串则与旧版文件名一致',
    )
    args = parser.parse_args()
    png_suffix = args.png_suffix if args.png_suffix is not None else ""

    out_dir = (EVAL_DIR / args.out_dir).resolve()
    merged: dict = {}
    picked: list[tuple[str, Path]] = []
    missing: list[str] = []

    for folder in args.models:
        p = _latest_seed42_summary(EVAL_DIR, folder)
        if p is None:
            missing.append(folder)
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not data:
            print(f"[SKIP] 空或非法: {p}", file=sys.stderr)
            continue
        for model_name, tasks in data.items():
            merged[str(model_name)] = tasks
        picked.append((folder, p))

    if missing:
        print(f"[WARN] 无 seed42 summary: {', '.join(missing)}", file=sys.stderr)

    if not merged:
        print("错误：没有可合并的 summary", file=sys.stderr)
        sys.exit(1)

    ts_tokens = []
    for _, path in picked:
        n = path.name
        if n.endswith("_summary.json"):
            ts_tokens.append(n[: -len("_summary.json")])
    stem_ts = max(ts_tokens) if ts_tokens else "merged"
    stem = f"seed42_4models_{stem_ts}"

    paths = plot_radar_pngs_for_summary(
        merged, out_dir, stem, png_suffix=png_suffix
    )
    rel_root = EVAL_DIR.parent.parent

    def _rel(p: Path) -> str:
        try:
            return p.resolve().relative_to(rel_root.resolve()).as_posix()
        except ValueError:
            return p.resolve().relative_to(EVAL_DIR.resolve()).as_posix()

    print("[OK] Picked seed42 latest summaries:")
    for folder, path in picked:
        print(f"  {folder}: {_rel(path)}")
    for k, p in paths.items():
        if p is not None:
            print(f"  [OK] radar {k}: {_rel(p)}")
        else:
            print(f"  [SKIP] radar {k}: (no data)", file=sys.stderr)


if __name__ == "__main__":
    main()
