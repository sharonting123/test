"""
eval/utils/report.py
=====================
汇总所有模型、所有场景的指标，生成 Markdown 报告。

报告结构与调研报告第五章加权评分体系对应：
    NL2SQL 30% + RAG 25% + 分类路由 20% + Prompt可塑性 10%
    推理效率 10% + 工程兼容性 5%
    （推理效率与工程兼容性不在自动评测范围内，留空待人工填写）
"""

from __future__ import annotations
import json
from pathlib import Path
from datetime import datetime


# 报告第五章权重设计
WEIGHTS = {
    "classification": 0.20,
    "nl2sql":         0.30,
    "rag":            0.25,
    # prompt_plasticity: 0.10  — 由 zeroshot vs fewshot delta 计算
    # inference_eff:     0.10  — 人工填写
    # engineering:       0.05  — 人工填写
}


def _classification_score(metrics_zs: dict, metrics_fs: dict) -> tuple[float, float]:
    """返回 (zeroshot_score, fewshot_score)，满分 1.0。"""
    def _s(m):
        return (m.get("accuracy", 0) + m.get("macro_f1", 0)) / 2
    return _s(metrics_zs), _s(metrics_fs)


def _nl2sql_score(metrics_zs: dict, metrics_fs: dict) -> tuple[float, float]:
    def _s(m):
        ex   = m.get("exec_accuracy") or 0
        vld  = m.get("valid_sql_rate", 0)
        em   = m.get("exact_match", 0)
        # 执行准确率权重最高；无执行结果时退化为 valid+em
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
    """Prompt 可塑性 = Few-shot 相对于 Zero-shot 的提升幅度（0-1 归一化）。"""
    if zs >= 1.0:
        return 1.0
    return max(0.0, min(1.0, (fs - zs) / (1.0 - zs + 1e-9)))


def generate_report(all_results: dict, out_path: Path):
    """
    all_results 结构：
        { model_name: { task: { mode: { metrics, elapsed_s } } } }
    """
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        f"# 甄甄大模型选型评测报告",
        f"",
        f"> 生成时间：{now}",
        f"",
        "---",
        "",
        "## 一、综合加权得分汇总",
        "",
        "| 模型 | 分类路由(20%) | NL2SQL(30%) | RAG(25%) | Prompt可塑性(10%) | 综合得分(75%自动) |",
        "|------|-------------|------------|---------|-----------------|--------------|",
    ]

    model_scores = {}
    for model_name, tasks in all_results.items():
        def _get(task, mode):
            return tasks.get(task, {}).get(mode, {}).get("metrics", {})

        cls_zs, cls_fs = _classification_score(
            _get("classification", "zeroshot"), _get("classification", "fewshot")
        )
        sql_zs, sql_fs = _nl2sql_score(
            _get("nl2sql", "zeroshot"), _get("nl2sql", "fewshot")
        )
        rag_zs, rag_fs = _rag_score(
            _get("rag", "zeroshot"), _get("rag", "fewshot")
        )

        # 取 fewshot（引导后）作为最终任务得分
        plasticity_cls = _prompt_plasticity(cls_zs, cls_fs)
        plasticity_sql = _prompt_plasticity(sql_zs, sql_fs)
        plasticity_rag = _prompt_plasticity(rag_zs, rag_fs)
        plasticity_avg = (plasticity_cls + plasticity_sql + plasticity_rag) / 3

        weighted = (
            cls_fs * WEIGHTS["classification"] +
            sql_fs * WEIGHTS["nl2sql"] +
            rag_fs * WEIGHTS["rag"] +
            plasticity_avg * 0.10
        )

        model_scores[model_name] = {
            "cls_zs": cls_zs, "cls_fs": cls_fs,
            "sql_zs": sql_zs, "sql_fs": sql_fs,
            "rag_zs": rag_zs, "rag_fs": rag_fs,
            "plasticity": plasticity_avg,
            "weighted": weighted,
        }

        lines.append(
            f"| {model_name} "
            f"| {cls_fs:.3f} (↑{cls_fs-cls_zs:+.3f}) "
            f"| {sql_fs:.3f} (↑{sql_fs-sql_zs:+.3f}) "
            f"| {rag_fs:.3f} (↑{rag_fs-rag_zs:+.3f}) "
            f"| {plasticity_avg:.3f} "
            f"| **{weighted:.3f}** |"
        )

    lines += [
        "",
        "> 推理效率（10%）与工程兼容性（5%）需人工补录，见第四节。",
        "",
        "---",
        "",
        "## 二、分场景详细指标",
        "",
    ]

    # ── 分场景详细表格 ────────────────────────────────────────────────
    for task_name, col_defs in [
        ("classification", ["accuracy", "macro_f1"]),
        ("nl2sql",         ["valid_sql_rate", "exec_accuracy", "exact_match"]),
        ("rag",            ["faithfulness_avg", "relevance_avg", "rouge_l_avg"]),
    ]:
        lines.append(f"### {task_name}")
        header = "| 模型 | 模式 | " + " | ".join(col_defs) + " |"
        sep    = "|------|------|" + "------|" * len(col_defs)
        lines += [header, sep]

        for model_name, tasks in all_results.items():
            for mode in ["zeroshot", "fewshot"]:
                m = tasks.get(task_name, {}).get(mode, {}).get("metrics", {})
                if not m:
                    continue
                vals = " | ".join(
                    f"{m.get(c, '-')}" if m.get(c) is not None else "-"
                    for c in col_defs
                )
                lines.append(f"| {model_name} | {mode} | {vals} |")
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
        lines.append(
            f"| {model_name} "
            f"| {s['cls_fs']-s['cls_zs']:+.3f} "
            f"| {s['sql_fs']-s['sql_zs']:+.3f} "
            f"| {s['rag_fs']-s['rag_zs']:+.3f} "
            f"| {s['plasticity']:.3f} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 四、推理效率与工程兼容性（人工补录）",
        "",
        "| 模型 | TTFT(ms) | Token/s | 显存(GB) | Transformers兼容 | vLLM支持 | INT4量化 |",
        "|------|---------|--------|---------|----------------|---------|---------|",
        "| chatglm2-6b           | - | ~30 | ~13 | ✅(需补丁) | ⚠️ | ✅ |",
        "| qwen3-8b-instruct     | - | ~50 | ~16 | ✅ | ✅ | ✅ |",
        "| qwen2.5-7b-instruct   | - | ~50 | ~15 | ✅ | ✅ | ✅ |",
        "| glm-4-9b-chat         | - | ~45 | ~18 | ✅ | ✅ | ✅ |",
        "| deepseek-v2-lite      | - | ~70 | ~10 | ✅ | ✅ | ✅ |",
        "| yi-1.5-9b-chat        | - | ~40 | ~18 | ✅ | ⚠️ | ✅ |",
        "",
        "> TTFT 需在实际部署环境中测量后填入。",
        "",
        "---",
        "",
        "## 五、选型建议（自动生成）",
        "",
    ]

    # 按加权得分排序给出建议
    ranked = sorted(model_scores.items(), key=lambda x: -x[1]["weighted"])
    for rank, (name, s) in enumerate(ranked, 1):
        lines.append(f"{rank}. **{name}** — 综合得分 {s['weighted']:.3f}")

    lines += [
        "",
        "> 最终选型建议应结合推理效率、显存约束、数据隐私等因素人工判断。",
        "",
        "---",
        f"*本报告由 eval/utils/report.py 自动生成，run_id 见文件名。*",
    ]

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  📄 Markdown 报告: {out_path}")
