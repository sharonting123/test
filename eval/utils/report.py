"""
汇总指标并生成 Markdown。分类主指标为严格解析；附 lenient 列供对照。
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

WEIGHTS = {
    "classification": 0.20,
    "nl2sql": 0.30,
    "rag": 0.25,
}

# 第四章综合 = CH4_COMBINED_MAX × (CH4_EFFICIENCY_WEIGHT×效率 + CH4_ENGINEERING_WEIGHT×工程)
# 效率分 = 50%×benchmark 子分（恒为 1）+ 50%×三任务 avg_gen_time_s 合计得分（≤CH4_TIME_SUM_GATE_S 为 1，否则/缺数据为 0）
CH4_EFFICIENCY_WEIGHT = 0.60
CH4_ENGINEERING_WEIGHT = 0.40
CH4_EFFICIENCY_SCORE_FIXED = 1.0  # 写入 benchmark JSON 的 efficiency_score，与效率分中的 benchmark 子分一致，恒为 1
CH4_ENGINEERING_SCORE_FIXED = 1.0
CH4_COMBINED_MAX = 0.15
CH4_TIME_SUM_GATE_S = 10.0


def _classification_score(metrics_zs: dict, metrics_fs: dict) -> tuple[float, float]:
    def _s(m):
        return (m.get("accuracy", 0) + m.get("macro_f1", 0)) / 2

    return _s(metrics_zs), _s(metrics_fs)


def _nl2sql_score(metrics_zs: dict, metrics_fs: dict) -> tuple[float, float]:
    def _s(m):
        ex = m.get("exec_accuracy") or 0
        vld = m.get("valid_sql_rate", 0)
        em = m.get("exact_match", 0)
        if m.get("exec_accuracy") is not None:
            return ex * 0.6 + vld * 0.3 + em * 0.1
        return vld * 0.7 + em * 0.3

    return _s(metrics_zs), _s(metrics_fs)


def _rag_score(metrics_zs: dict, metrics_fs: dict) -> tuple[float, float]:
    def _s(m):
        faith = m.get("faithfulness_avg", 0)
        relev = m.get("relevance_avg", 0)
        rouge = m.get("rouge_l_avg") or 0
        return faith * 0.5 + relev * 0.4 + rouge * 0.1

    return _s(metrics_zs), _s(metrics_fs)


def _prompt_plasticity(zs: float, fs: float) -> float:
    """Few-shot 相对 Zero-shot 的提升幅度，归一化到 [0,1]。"""
    return max(0.0, min(1.0, (fs - zs) / (1.0 - zs + 1e-9)))


def _effective_fs_metrics(zs_m: dict, fs_m: dict) -> dict:
    """未跑 Few-shot 时，用 Zero-shot 指标代替，避免汇总表把缺失当成 0 分。"""
    return fs_m if fs_m else zs_m


def _load_benchmark_models(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    m = data.get("models")
    return m if isinstance(m, dict) else {}


def _bench_cell(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "是" if v else "否"
    if isinstance(v, float):
        return f"{v:.2f}".rstrip("0").rstrip(".")
    return str(v)


def _bench_efficiency_scores(
    model_names: list[str],
    bench_models: dict[str, dict[str, Any]],
    *,
    global_norm_models: dict[str, dict[str, Any]] | None = None,
) -> dict[str, float | None]:
    """
    供 `merge_benchmark_json.py` 等写入 efficiency_score：benchmark 子分恒为 1（与报告效率分中该项一致）。
    """
    return {name: CH4_EFFICIENCY_SCORE_FIXED for name in model_names}


def _get_eval_metrics(tasks: dict[str, Any], task: str, mode: str) -> dict[str, Any]:
    m = tasks.get(task, {}).get(mode, {}).get("metrics")
    return m if isinstance(m, dict) else {}


def _sum_avg_gen_time_three_tasks(tasks: dict[str, Any], mode: str) -> float | None:
    """分类 / NL2SQL / RAG 在指定模式下 `avg_gen_time_s` 的加和；须三项均有有效值（≥0），否则 None。"""
    vals: list[float] = []
    for t in ("classification", "nl2sql", "rag"):
        m = _get_eval_metrics(tasks, t, mode)
        g = m.get("avg_gen_time_s")
        if not isinstance(g, (int, float)) or float(g) < 0:
            return None
        vals.append(float(g))
    return float(sum(vals))


def _sum_avg_gen_time_primary_mode(tasks: dict[str, Any]) -> float | None:
    """优先 Few-shot 三任务齐全时的加和，否则 Zero-shot。"""
    fs = _sum_avg_gen_time_three_tasks(tasks, "fewshot")
    if fs is not None:
        return fs
    return _sum_avg_gen_time_three_tasks(tasks, "zeroshot")


def _ch4_time_gate_score(total_s: float | None) -> float:
    """三任务合计耗时：≤CH4_TIME_SUM_GATE_S 为 1，否则或缺数据为 0。"""
    if total_s is None:
        return 0.0
    return 1.0 if float(total_s) <= CH4_TIME_SUM_GATE_S else 0.0


def _ch4_efficiency_score(tasks: dict[str, Any]) -> float:
    return 0.5 * CH4_EFFICIENCY_SCORE_FIXED + 0.5 * _ch4_time_gate_score(
        _sum_avg_gen_time_primary_mode(tasks)
    )


def _ch4_combined_for_tasks(tasks: dict[str, Any]) -> float:
    eff = _ch4_efficiency_score(tasks)
    return CH4_COMBINED_MAX * (
        CH4_EFFICIENCY_WEIGHT * eff + CH4_ENGINEERING_WEIGHT * CH4_ENGINEERING_SCORE_FIXED
    )


def ch4_normalized_from_tasks(tasks: dict[str, Any]) -> float:
    """第四章综合 / CH4_COMBINED_MAX，供雷达第五轴与报告一致。"""
    return _ch4_combined_for_tasks(tasks) / CH4_COMBINED_MAX


def _ch4_metrics_bundle(tasks: dict[str, Any]) -> dict[str, Any]:
    sum_s = _sum_avg_gen_time_primary_mode(tasks)
    gate = _ch4_time_gate_score(sum_s)
    eff = _ch4_efficiency_score(tasks)
    ch4 = _ch4_combined_for_tasks(tasks)
    return {"sum_s": sum_s, "gate": gate, "eff": eff, "ch4": ch4}


def generate_report(
    all_results: dict,
    out_path: Path,
    *,
    benchmark_json: Path | None = None,
):
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    bench_models = _load_benchmark_models(benchmark_json)
    ch4_by_model = {str(name): _ch4_metrics_bundle(tasks) for name, tasks in all_results.items()}

    lines = [
        "# 甄甄大模型选型评测报告",
        "",
        f"> 生成时间：{now}",
        "",
        "> 分类 **accuracy / macro_f1** 为**严格解析**（无关键词回退）；`accuracy_lenient` 供对照。",
        "",
        "> **说明**：若某场景未跑 Few-shot，第一章「分类/NL2SQL/RAG」列中的得分为 **Zero-shot 回退**，"
        "括号内 **↑** 为相对同列 Zero-shot 的差值（仅跑单模式时为 0）。"
        "未评测的场景计 **—**，不参与可塑性平均。",
        "",
        "> **能力综合（85%）**：分类 20% + NL2SQL 30% + RAG 25% + Prompt 可塑性 10%，满分约 **0.85**。"
        f" **最终得分** = 能力综合 + **第四章综合**（每模型单独算，满分 **{CH4_COMBINED_MAX:.2f}**），总分 **1.0**。"
        "**第四章**：**效率分** = **50%**×benchmark 子分（**固定 1**）+ **50%**×三任务生成耗时合计得分（分类+NL2SQL+RAG 须**优先 Few-shot、否则 Zero-shot** 下三项 `avg_gen_time_s` 齐全；"
        f"合计 **≤{CH4_TIME_SUM_GATE_S:.0f}s** 记 **1**，**>**{CH4_TIME_SUM_GATE_S:.0f}s **或缺数据** 记 **0**）；"
        f"**工程分** 固定 **{CH4_ENGINEERING_SCORE_FIXED:.0f}**；**第四章综合** = **{CH4_COMBINED_MAX:.2f}**×（**{CH4_EFFICIENCY_WEIGHT:.0%}**×效率 + **{CH4_ENGINEERING_WEIGHT:.0%}**×工程）。"
        "TTFT 等列为 benchmark **原始读数**，不参与效率分。",
        "",
        "---",
        "",
        "## 一、综合加权得分汇总",
        "",
        "| 模型 | 分类路由(20%) | NL2SQL(30%) | RAG(25%) | Prompt可塑性(10%) | 能力综合(85%) | 第四章(15%) | **最终得分(1.0)** |",
        "|------|-------------|------------|---------|-----------------|--------------|-------------|--------------|",
    ]

    model_scores = {}
    for model_name, tasks in all_results.items():
        def _get(task, mode):
            return tasks.get(task, {}).get(mode, {}).get("metrics", {})

        def _fmt_task_cell(zs_m: dict, fs_m: dict, score_fn) -> tuple[str, float, float, float]:
            """返回 (markdown_cell, zs_score, fs_agg_score, delta_for_arrow)。"""
            if not zs_m and not fs_m:
                return "—", 0.0, 0.0, 0.0
            zs_m = zs_m or fs_m
            zs_sc, _ = score_fn(zs_m, zs_m)
            _, fs_agg = score_fn(zs_m, _effective_fs_metrics(zs_m, fs_m))
            return f"{fs_agg:.3f} (↑{fs_agg - zs_sc:+.3f})", zs_sc, fs_agg, fs_agg - zs_sc

        cls_zs_m, cls_fs_m = _get("classification", "zeroshot"), _get("classification", "fewshot")
        sql_zs_m, sql_fs_m = _get("nl2sql", "zeroshot"), _get("nl2sql", "fewshot")
        rag_zs_m, rag_fs_m = _get("rag", "zeroshot"), _get("rag", "fewshot")

        cls_cell, cls_zs, cls_fs, _ = _fmt_task_cell(cls_zs_m, cls_fs_m, _classification_score)
        sql_cell, sql_zs, sql_fs, _ = _fmt_task_cell(sql_zs_m, sql_fs_m, _nl2sql_score)
        rag_cell, rag_zs, rag_fs, _ = _fmt_task_cell(rag_zs_m, rag_fs_m, _rag_score)

        def _plasticity_optional(zs_m: dict, fs_m: dict, score_fn) -> float | None:
            if not zs_m or not fs_m:
                return None
            zs_sc, _ = score_fn(zs_m, zs_m)
            _, fs_sc = score_fn(zs_m, fs_m)
            return _prompt_plasticity(zs_sc, fs_sc)

        plastics = [
            p
            for p in [
                _plasticity_optional(cls_zs_m, cls_fs_m, _classification_score),
                _plasticity_optional(sql_zs_m, sql_fs_m, _nl2sql_score),
                _plasticity_optional(rag_zs_m, rag_fs_m, _rag_score),
            ]
            if p is not None
        ]
        plasticity_avg = sum(plastics) / len(plastics) if plastics else 0.0

        weighted = (
            cls_fs * WEIGHTS["classification"]
            + sql_fs * WEIGHTS["nl2sql"]
            + rag_fs * WEIGHTS["rag"]
            + plasticity_avg * 0.10
        )
        ch4_val = ch4_by_model.get(str(model_name), {}).get("ch4", 0.0)
        final_score = weighted + float(ch4_val)

        model_scores[model_name] = {
            "cls_zs": cls_zs,
            "cls_fs": cls_fs,
            "sql_zs": sql_zs,
            "sql_fs": sql_fs,
            "rag_zs": rag_zs,
            "rag_fs": rag_fs,
            "plasticity": plasticity_avg,
            "weighted": weighted,
            "ch4": float(ch4_val),
            "final": final_score,
        }

        lines.append(
            f"| {model_name} | {cls_cell} | {sql_cell} | {rag_cell} | {plasticity_avg:.3f} "
            f"| {weighted:.3f} | {ch4_val:.3f} | **{final_score:.2f}** |"
        )

    if benchmark_json is not None and not bench_models:
        bench_note = (
            f"> 已传入 `--benchmark-json`：`{benchmark_json.name}`，但未读取到有效的顶层 **models** 字段。"
        )
    elif bench_models and benchmark_json is not None:
        bench_note = (
            f"> 推理效率原始读数来自 **`--benchmark-json`**：`{benchmark_json.name}`。"
            " **第四章综合** 按上文公式依每模型计算（benchmark 子分恒为 1，耗时门控见第四章表）。"
        )
    else:
        bench_note = (
            "> 未传入 `--benchmark-json` 时，下表 TTFT 等可能为空；**第四章综合** 仍按评测结果中的三任务耗时计算。"
            "可运行 `scripts/benchmark_inference.py` 生成 JSON 后传入 `--benchmark-json`。"
        )
    lines += [
        "",
        bench_note,
        "",
        "---",
        "",
        "## 二、分场景详细指标",
        "",
    ]

    for task_name, col_defs in [
        (
            "classification",
            [
                "accuracy",
                "macro_f1",
                "accuracy_lenient",
                "macro_f1_lenient",
                "n_unknown",
                "avg_gen_time_s",
            ],
        ),
        (
            "nl2sql",
            ["valid_sql_rate", "exec_accuracy", "exact_match", "avg_gen_time_s"],
        ),
        (
            "rag",
            [
                "faithfulness_avg",
                "relevance_avg",
                "rouge_l_avg",
                "avg_gen_time_s",
            ],
        ),
    ]:
        lines.append(f"### {task_name}")
        header = "| 模型 | 模式 | " + " | ".join(col_defs) + " |"
        sep = "|------|------|" + "------|" * len(col_defs)
        lines += [header, sep]

        for model_name, tasks in all_results.items():
            for mode in ["zeroshot", "fewshot"]:
                m = tasks.get(task_name, {}).get(mode, {}).get("metrics", {})
                if not m:
                    continue
                vals = []
                for c in col_defs:
                    v = m.get(c)
                    vals.append("-" if v is None else f"{v}")
                lines.append(f"| {model_name} | {mode} | {' | '.join(vals)} |")
        lines.append("")

    lines += [
        "---",
        "",
        "## 三、Prompt 可塑性（Zero-shot → Few-shot 提升）",
        "",
        "| 模型 | 分类路由↑ | NL2SQL↑ | RAG↑ | 平均可塑性 |",
        "|------|---------|--------|-----|---------|",
    ]
    for model_name, s in model_scores.items():
        tasks = all_results[model_name]

        def _delta(task: str) -> str:
            zs_m = tasks.get(task, {}).get("zeroshot", {}).get("metrics", {})
            fs_m = tasks.get(task, {}).get("fewshot", {}).get("metrics", {})
            if not zs_m or not fs_m:
                return "—"
            if task == "classification":
                a, b = _classification_score(zs_m, fs_m)
            elif task == "nl2sql":
                a, b = _nl2sql_score(zs_m, fs_m)
            else:
                a, b = _rag_score(zs_m, fs_m)
            return f"{b - a:+.3f}"

        lines.append(
            f"| {model_name} "
            f"| {_delta('classification')} "
            f"| {_delta('nl2sql')} "
            f"| {_delta('rag')} "
            f"| {s['plasticity']:.3f} |"
        )

    eng_cell = f"{CH4_ENGINEERING_SCORE_FIXED:.3f}"

    lines += [
        "",
        "---",
        "",
        "## 四、推理效率与工程兼容性",
        "",
        "> **benchmark 子分** 恒为 **1**（不参与 TTFT 归一）。**效率分** = **50%**×1 + **50%**×上表「耗时得分」。"
        f" **工程分** 固定 **{CH4_ENGINEERING_SCORE_FIXED:.0f}**。"
        f" **第四章综合** = **{CH4_COMBINED_MAX:.2f}**×（**{CH4_EFFICIENCY_WEIGHT:.0%}**×效率 + **{CH4_ENGINEERING_WEIGHT:.0%}**×工程）。",
        "",
        "| 模型 | TTFT(ms) | Token/s | 显存(GB) | 三任务合计(s) | 耗时得分 | 效率分(0~1) | 工程得分(0~1) | 第四章综合(满分0.15) | Transformers兼容 | vLLM支持 | INT4量化 |",
        "|------|---------|--------|---------|--------------|---------|-------------|-------------|---------------------|----------------|---------|---------|",
    ]

    for model_name in all_results:
        d = ch4_by_model.get(str(model_name), {})
        sum_s = d.get("sum_s")
        sum_cell = "—" if sum_s is None else f"{float(sum_s):.3f}"
        gate_cell = f"{float(d.get('gate', 0.0)):.0f}"
        eff_cell_m = f"{float(d.get('eff', 0.0)):.3f}"
        ch4_cell_m = f"{float(d.get('ch4', 0.0)):.3f}"
        b = bench_models.get(model_name) or {}
        if not b:
            lines.append(
                f"| {model_name} | — | — | — | {sum_cell} | {gate_cell} | {eff_cell_m} | {eng_cell} | {ch4_cell_m} | — | — | — |"
            )
            continue
        ttft = b.get("ttft_ms")
        tps = b.get("decode_tokens_per_s")
        vram = b.get("vram_peak_gb")
        tfm = b.get("transformers_display")
        if not tfm:
            tfm = "是" if b.get("transformers_ok") else "—"
        vl = b.get("vllm_support", "未测")
        i4 = b.get("int4_note", "未测")
        lines.append(
            f"| {model_name} | {_bench_cell(ttft)} | {_bench_cell(tps)} | {_bench_cell(vram)} | {sum_cell} | {gate_cell} | {eff_cell_m} "
            f"| {eng_cell} | {ch4_cell_m} | {tfm} | {vl} | {i4} |"
        )

    if not all_results:
        lines.append("| （无模型） | — | — | — | — | — | — | — | — | — | — | — |")

    lines += [
        "",
        "---",
        "",
        "## 五、选型建议（按自动加权排序）",
        "",
    ]

    ranked = sorted(model_scores.items(), key=lambda x: -x[1]["final"])
    for rank, (name, s) in enumerate(ranked, 1):
        lines.append(
            f"{rank}. **{name}** — 最终得分 {s['final']:.2f}（能力 {s['weighted']:.3f} + 第四章 {s['ch4']:.3f}）"
        )

    lines += [
        "",
        "> 最终选型应结合显存、延迟、合规与 PAI 成本人工裁定。",
        "",
        "---",
        "*由 eval/utils/report.py 生成。*",
    ]

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Markdown report written: {out_path}")
