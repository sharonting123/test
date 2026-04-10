#!/usr/bin/env python3
"""
将若干 benchmark_*.json 合并为一份 benchmark_bundle.json（顶层 models 合并）。

默认可从 results/by_model/<模型名>/benchmark_*.json 自动收集。
合并后对本次出现的模型写入 efficiency_score（benchmark 子分，与报告一致恒为 1.0）。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_ROOT = SCRIPT_DIR.parent
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))

from utils.report import _bench_efficiency_scores  # noqa: E402


def _load_models(path: Path) -> dict[str, dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        print(f"  [SKIP] 无法读取 {path}: {e}", file=sys.stderr)
        return {}
    m = data.get("models")
    if not isinstance(m, dict):
        print(f"  [SKIP] 无有效 models 字段: {path}", file=sys.stderr)
        return {}
    return {str(k): dict(v) if isinstance(v, dict) else v for k, v in m.items()}


def discover_by_model_benchmarks(roots: list[Path]) -> list[Path]:
    """在每个 roots（一般为 .../results/by_model）下找 <模型名>/benchmark_*.json。"""
    out: list[Path] = []
    for root in roots:
        if not root.is_dir():
            print(f"  [WARN] 目录不存在，跳过: {root}", file=sys.stderr)
            continue
        for p in sorted(root.glob("*/benchmark_*.json")):
            out.append(p)
    return out


def merge_benchmarks(
    input_paths: list[Path],
    *,
    on_duplicate: str = "overwrite",
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    merged: dict[str, dict[str, Any]] = {}
    sources: list[str] = []
    for path in input_paths:
        if not path.is_file():
            print(f"  [SKIP] 不是文件: {path}", file=sys.stderr)
            continue
        chunk = _load_models(path)
        if not chunk:
            continue
        sources.append(str(path.resolve()))
        for name, payload in chunk.items():
            if name in merged and on_duplicate == "skip":
                print(f"  [SKIP] 已存在模型 {name}，忽略 {path}", file=sys.stderr)
                continue
            if name in merged and on_duplicate == "overwrite":
                print(f"  [WARN] 模型 {name} 重复，后者覆盖: {path}", file=sys.stderr)
            merged[name] = payload
    return merged, sources


def attach_efficiency_scores(models: dict[str, dict[str, Any]]) -> None:
    names = sorted(models.keys())
    scores = _bench_efficiency_scores(names, models)
    for n in names:
        s = scores.get(n)
        models[n]["efficiency_score"] = None if s is None else round(float(s), 6)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="合并 benchmark JSON → benchmark_bundle.json，并写入 efficiency_score",
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        help="benchmark_*.json 路径（可多个）；为空则配合 --by-model",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=EVAL_ROOT / "results" / "benchmark_bundle.json",
        help="输出路径（默认 results/benchmark_bundle.json）",
    )
    parser.add_argument(
        "--by-model",
        action="store_true",
        help="从 <eval>/results/by_model/<模型名>/benchmark_*.json 自动收集",
    )
    parser.add_argument(
        "--seed42n100",
        action="store_true",
        help="[兼容旧用法] 同 --by-model（路径已为 by_model/<名>/benchmark_*.json，不再扫 seed42n100）",
    )
    parser.add_argument(
        "--base",
        type=Path,
        action="append",
        default=[],
        help="与 --by-model 联用：可多次指定，在 base/results/by_model/... 下收集（默认仅 EVAL_ROOT）",
    )
    parser.add_argument(
        "--on-duplicate",
        choices=("overwrite", "skip"),
        default="overwrite",
        help="不同文件中同名模型：覆盖或跳过（默认 overwrite）",
    )
    parser.add_argument(
        "--no-efficiency-score",
        action="store_true",
        help="不写入 efficiency_score（仅合并）",
    )
    args = parser.parse_args()

    paths: list[Path] = []
    if args.by_model or args.seed42n100:
        bases = [EVAL_ROOT]
        bases.extend(args.base)
        for b in bases:
            paths.extend(discover_by_model_benchmarks([b / "results" / "by_model"]))
    paths.extend(args.inputs)

    # 去重、保序
    seen: set[str] = set()
    unique: list[Path] = []
    for p in paths:
        key = str(p.resolve())
        if key in seen:
            continue
        seen.add(key)
        unique.append(p)

    if not unique:
        print("未找到任何输入文件。使用示例：", file=sys.stderr)
        print(
            f"  python {Path(__file__).name} --by-model -o results/benchmark_bundle.json",
            file=sys.stderr,
        )
        print(
            f"  python {Path(__file__).name} a/benchmark_x.json b/benchmark_y.json -o out.json",
            file=sys.stderr,
        )
        sys.exit(1)

    models, sources = merge_benchmarks(unique, on_duplicate=args.on_duplicate)
    if not models:
        print("合并后 models 为空。", file=sys.stderr)
        sys.exit(1)

    if not args.no_efficiency_score:
        attach_efficiency_scores(models)

    bundle: dict[str, Any] = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "merge_sources": sources,
        "efficiency_note": (
            "efficiency_score：benchmark 子分，恒为 1.0；报告中的效率分另含 50%×三任务生成耗时门控（见 report.py）。"
        ),
        "models": models,
    }

    out_path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已写入 {out_path} ，共 {len(models)} 个模型：{', '.join(sorted(models))}")
    print("合并来源：")
    for s in sources:
        print(f"  - {s}")


if __name__ == "__main__":
    main()
