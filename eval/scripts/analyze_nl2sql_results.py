#!/usr/bin/env python3
"""
从评测产出的 JSON 中解析 NL2SQL 的 details，重算各指标分子/分母，并列出错题（便于前后对比）。

支持：
  1) run_eval 完整结果：results/by_model/<模型>/<子目录>/<run_id>.json
  2) 导出的 generations：results/.../generations/nl2sql.json（需 --from-generations）

用法示例：
  cd eval
  python scripts/analyze_nl2sql_results.py results/by_model/qwen3-8b-instruct/seed42/20260404_152340.json
  python scripts/analyze_nl2sql_results.py a.json --compare b.json --mode zeroshot
  python scripts/analyze_nl2sql_results.py results/.../generations/nl2sql.json --from-generations --mode zeroshot
  python scripts/analyze_nl2sql_results.py run.json --wrong-json /tmp/wrong.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _load_json(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def _ref_ok(d: dict[str, Any]) -> bool:
    """与 nl2sql_eval 中 ref_ok 对齐（仅依据 details 里常见字段）。"""
    if d.get("gold_rows") is not None:
        return True
    gs = (d.get("gold_sql") or "").strip()
    if not gs:
        return False
    return d.get("ref_exec_error") is None


def _details_from_run(data: dict[str, Any], mode: str) -> tuple[list[dict], dict[str, Any]]:
    nl = data.get("results", {}).get("nl2sql") or {}
    block = nl.get(mode) or {}
    metrics = block.get("metrics") or {}
    details = metrics.get("details") or []
    return details, metrics


def _details_from_generations(data: dict[str, Any], mode: str) -> list[dict[str, Any]]:
    items = data.get("items") or []
    out: list[dict[str, Any]] = []
    for it in items:
        m = it.get(mode) or {}
        out.append(
            {
                "question": it.get("question"),
                "gold_sql": it.get("gold_sql"),
                "pred_sql": m.get("pred_sql", it.get("pred_sql")),
                "valid": m.get("valid", it.get("valid")),
                "exact_match": it.get("exact_match"),
                "exec_acc": m.get("exec_acc", it.get("exec_acc")),
                "ref_exec_error": it.get("ref_exec_error"),
                "pred_exec_error": m.get("pred_exec_error"),
            }
        )
    return out


def recompute_counts(details: list[dict[str, Any]], no_exec: bool) -> dict[str, Any]:
    n = len(details)
    n_valid = sum(1 for d in details if d.get("valid"))
    n_em = sum(1 for d in details if d.get("exact_match"))

    out: dict[str, Any] = {
        "n_samples": n,
        "numerator_valid_sql": n_valid,
        "denominator_valid_sql": n,
        "numerator_exact_match": n_em,
        "denominator_exact_match": n,
        "no_exec_mode": no_exec,
    }

    if no_exec:
        out["numerator_exec_accuracy"] = None
        out["denominator_exec_accuracy"] = None
        out["numerator_exec_accuracy_on_both_ok"] = None
        out["denominator_exec_accuracy_on_both_ok"] = None
        out["numerator_exec_pred_ok"] = None
        out["denominator_exec_pred_ok"] = None
        out["numerator_exec_ref_ok"] = None
        out["denominator_exec_ref_ok"] = None
        return out

    n_ref_ok = sum(1 for d in details if _ref_ok(d))
    n_pred_ok = 0
    n_both_ok = 0
    n_ex = 0
    for d in details:
        valid = bool(d.get("valid"))
        ref_ok = _ref_ok(d)
        pred_err = d.get("pred_exec_error")
        if valid and pred_err is None:
            n_pred_ok += 1
        if valid and pred_err is None and ref_ok:
            n_both_ok += 1
        if d.get("exec_acc") is True:
            n_ex += 1

    out["numerator_exec_ref_ok"] = n_ref_ok
    out["denominator_exec_ref_ok"] = n
    out["numerator_exec_pred_ok"] = n_pred_ok
    out["denominator_exec_pred_ok"] = n
    out["numerator_exec_accuracy"] = n_ex
    out["denominator_exec_accuracy"] = n
    # 与 nl2sql_eval 一致：分子同为「exec_acc 为 True」的条数 n_ex，分母为 n_both_ok（金标可用且预测执行成功）
    out["numerator_exec_accuracy_on_both_ok"] = n_ex
    out["denominator_exec_accuracy_on_both_ok"] = n_both_ok

    return out


def _rates(counts: dict[str, Any]) -> dict[str, float | None]:
    n = counts["n_samples"]
    def r(num: Any, den: Any) -> float | None:
        if num is None or den is None or den == 0:
            return None
        return round(num / den, 4)

    return {
        "valid_sql_rate": r(counts["numerator_valid_sql"], counts["denominator_valid_sql"]),
        "exact_match": r(counts["numerator_exact_match"], counts["denominator_exact_match"]),
        "exec_accuracy": r(counts["numerator_exec_accuracy"], counts["denominator_exec_accuracy"]),
        "exec_accuracy_on_both_ok": r(
            counts["numerator_exec_accuracy_on_both_ok"],
            counts["denominator_exec_accuracy_on_both_ok"],
        ),
        "exec_pred_ok_rate": r(counts["numerator_exec_pred_ok"], counts["denominator_exec_pred_ok"]),
        "exec_ref_ok_rate": r(counts["numerator_exec_ref_ok"], counts["denominator_exec_ref_ok"]),
    }


def _wrong_bucket(d: dict[str, Any], no_exec: bool) -> str:
    if not d.get("valid"):
        return "invalid_or_unparsed_sql"
    if no_exec:
        return "ok_syntax_only"
    if not _ref_ok(d):
        return "ref_exec_failed"
    if d.get("pred_exec_error") is not None:
        return "pred_exec_failed"
    if d.get("exec_acc") is not True:
        return "exec_result_mismatch"
    return "ok"


def build_wrong_report(details: list[dict[str, Any]], no_exec: bool) -> dict[str, Any]:
    buckets: dict[str, list[int]] = {}
    rows = []
    for i, d in enumerate(details):
        b = _wrong_bucket(d, no_exec)
        buckets.setdefault(b, []).append(i)
        if b != "ok":
            rows.append(
                {
                    "index": i,
                    "bucket": b,
                    "question": d.get("question"),
                    "gold_sql": (d.get("gold_sql") or "")[:500],
                    "pred_sql": (d.get("pred_sql") or "")[:800],
                    "exact_match": d.get("exact_match"),
                    "valid": d.get("valid"),
                    "exec_acc": d.get("exec_acc"),
                    "ref_exec_error": d.get("ref_exec_error"),
                    "pred_exec_error": (d.get("pred_exec_error") or "")[:400] if d.get("pred_exec_error") else None,
                }
            )
    return {"bucket_indices": buckets, "wrong_items": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description="NL2SQL 结果：分母/分子与错题分析")
    ap.add_argument("json_path", type=Path, help="run_eval 完整 JSON 或 generations/nl2sql.json")
    ap.add_argument(
        "--mode",
        default="zeroshot",
        choices=["zeroshot", "fewshot"],
        help="完整结果里取 nl2sql 的模式（默认 zeroshot）",
    )
    ap.add_argument(
        "--from-generations",
        action="store_true",
        help="输入为 generations/nl2sql.json（合并导出格式）",
    )
    ap.add_argument("--compare", type=Path, default=None, help="第二份 JSON，与第一份按题目顺序对比")
    ap.add_argument("--wrong-json", type=Path, default=None, help="将错题列表写入该 JSON 文件")
    args = ap.parse_args()

    data = _load_json(args.json_path.resolve())
    if args.from_generations:
        details = _details_from_generations(data, args.mode)
        metrics = {"no_exec_mode": False}
    else:
        details, metrics = _details_from_run(data, args.mode)

    no_exec = bool(metrics.get("no_exec_mode"))
    counts = recompute_counts(details, no_exec)
    rates = _rates(counts)

    print(f"文件: {args.json_path}")
    print(f"模式: {args.mode}  |  no_exec_mode={no_exec}")
    print(f"n_samples = {counts['n_samples']}")
    print()
    print("指标（分子 / 分母 = 重算 rate）")
    for key in [
        ("valid_sql_rate", "numerator_valid_sql", "denominator_valid_sql"),
        ("exact_match", "numerator_exact_match", "denominator_exact_match"),
        ("exec_ref_ok_rate", "numerator_exec_ref_ok", "denominator_exec_ref_ok"),
        ("exec_pred_ok_rate", "numerator_exec_pred_ok", "denominator_exec_pred_ok"),
        ("exec_accuracy", "numerator_exec_accuracy", "denominator_exec_accuracy"),
        (
            "exec_accuracy_on_both_ok",
            "numerator_exec_accuracy_on_both_ok",
            "denominator_exec_accuracy_on_both_ok",
        ),
    ]:
        name, nk, dk = key
        num, den = counts.get(nk), counts.get(dk)
        rt = rates.get(name)
        if num is None:
            print(f"  {name}: N/A (no_exec)")
        elif den == 0:
            print(f"  {name}: N/A (分母为 0)")
        else:
            print(f"  {name}: {num} / {den} = {rt}")

    if not args.from_generations and metrics:
        stored = {k: metrics.get(k) for k in rates if k in metrics}
        if stored:
            print()
            print("JSON 内嵌 metrics（对照）:", json.dumps(stored, ensure_ascii=False))

    wrong = build_wrong_report(details, no_exec)
    print()
    print("错题按原因分桶（index 为 details 下标）:")
    for b, idxs in sorted(wrong["bucket_indices"].items(), key=lambda x: x[0]):
        if b == "ok":
            print(f"  {b}: {len(idxs)}")
        else:
            print(f"  {b}: {len(idxs)}  -> indices {idxs[:20]}{'...' if len(idxs) > 20 else ''}")

    if args.wrong_json:
        args.wrong_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "source": str(args.json_path.resolve()),
            "mode": args.mode,
            "counts": counts,
            "rates_recomputed": rates,
            **wrong,
        }
        args.wrong_json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"\n已写入错题明细: {args.wrong_json}")

    if args.compare:
        data_b = _load_json(args.compare.resolve())
        if args.from_generations:
            details_b = _details_from_generations(data_b, args.mode)
            no_b = False
        else:
            details_b, met_b = _details_from_run(data_b, args.mode)
            no_b = bool(met_b.get("no_exec"))
        if len(details_b) != len(details):
            print(
                f"\n[WARN] 两份样本数不同: {len(details)} vs {len(details_b)}，对比仅对齐前 min 条",
                file=sys.stderr,
            )
        m = min(len(details), len(details_b))
        flipped = []
        for i in range(m):
            a_ok = _wrong_bucket(details[i], no_exec) == "ok"
            b_ok = _wrong_bucket(details_b, no_b) == "ok"
            if a_ok != b_ok or (details[i].get("exec_acc") != details_b[i].get("exec_acc")):
                flipped.append(
                    {
                        "index": i,
                        "question": details[i].get("question"),
                        "A_exec_acc": details[i].get("exec_acc"),
                        "B_exec_acc": details_b[i].get("exec_acc"),
                        "A_bucket": _wrong_bucket(details[i], no_exec),
                        "B_bucket": _wrong_bucket(details_b, no_b),
                    }
                )
        print(f"\n对比文件: {args.compare}")
        print(f"对齐条数: {m}  |  状态或 exec_acc 有差异的条目数: {len(flipped)}")
        for row in flipped[:30]:
            print(f"  [#{row['index']}] {row['A_bucket']} -> {row['B_bucket']} | exec {row['A_exec_acc']} -> {row['B_exec_acc']}")
            print(f"      Q: {row['question'][:120]}...")
        if len(flipped) > 30:
            print(f"  ... 另有 {len(flipped) - 30} 条，可用脚本自行过滤输出")


if __name__ == "__main__":
    main()
