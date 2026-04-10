# -*- coding: utf-8 -*-
"""一次性脚本：将「大模型调研计划」与 codes/eval 当前实现对齐。"""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parent
DOC = ROOT / "大模型调研计划_202604.docx"


def _clear_table_body(tbl, keep_header: bool = True) -> None:
    start = 1 if keep_header else 0
    for i in range(len(tbl.rows) - 1, start - 1, -1):
        tbl._element.remove(tbl.rows[i]._tr)


def main() -> None:
    d = Document(str(DOC))

    d.paragraphs[3].text = "文档日期：2026-04-06　　版本：v1.1（与 codes/eval 评测实现对齐）"

    # 4.2 测试集设计 — 保留场景描述，重写权重段（原 29–35）
    d.paragraphs[28].text = (
        "覆盖数据集核心场景；问题分类路由（A=库表/SQL 类，F=政策/法规类）、NL2SQL（自然语言生成可执行查询并与金标比对）、"
        "RAG（基于检索片段的问答，输出忠实度/相关性/ROUGE 等）。数据上支持固定种子子集（如 seed42 每场景 20 条、seed42n100 等规模）。"
    )
    d.paragraphs[29].text = "综合分与权重（已落盘实现，见 codes/eval/utils/report.py）："
    d.paragraphs[30].text = (
        "（1）能力综合（约占最终得分 85%）：分类路由 20% + NL2SQL 30% + RAG 25% + Prompt 可塑性 10%。"
        "报告中三场景列展示 Few-shot 综合分（未跑 Few-shot 时回退 Zero-shot）；括号内 ↑ 为相对同任务 Zero-shot 的差值。"
    )
    d.paragraphs[31].text = (
        "（2）Prompt 可塑性：各任务 Few-shot 与 Zero-shot 标量分提升，按 (fs−zs)/(1−zs) 截断到 [0,1] 后取平均（与雷达图第 4 轴算法不同，雷达为 FS−ZS 有符号差线性映射）。"
    )
    d.paragraphs[32].text = (
        "（3）第四章（占最终得分 15%，报告表头为「第四章(15%)」）：第四章综合 = 0.15 × (60% × 效率分 + 40% × 工程分)。"
        "效率分 = 50% × benchmark 子分（当前恒为 1）+ 50% × 三任务生成耗时合计得分：分类、NL2SQL、RAG 在优先 Few-shot、否则 Zero-shot 下须均有 avg_gen_time_s，"
        "三项秒数相加；合计 ≤10s 记 1，>10s 或缺数据记 0。工程分当前固定为 1。"
    )
    d.paragraphs[33].text = (
        "（4）最终得分 = 能力综合 + 第四章综合（总分 1.0）；报告中「最终得分」保留两位小数。"
    )
    d.paragraphs[34].text = (
        "（5）可选 benchmark JSON：TTFT、decode Token/s、显存、Transformers/vLLM/INT4 等为原始读数，仅在第四章表展示，不参与上述效率分自动计算。"
    )
    d.paragraphs[35].text = (
        "金标与人工抽检仍可用于题库维护；主指标以评测脚本自动汇总为准。"
    )

    # 4.3 表：替换 TABLE 2
    tbl = d.tables[2]
    _clear_table_body(tbl, keep_header=True)
    hdr = [c.text for c in tbl.rows[0].cells]
    if hdr != ["指标", "描述", "计分方式", "权重"]:
        raise SystemExit(f"unexpected table2 header: {hdr}")

    rows = [
        (
            "分类路由",
            "严格标签/宏平均 F1",
            "标量分 = (accuracy + macro_f1) / 2；主列为严格解析（无关键词回退），lenient 供对照",
            "能力 20%",
        ),
        (
            "NL2SQL",
            "可执行 SQL 与金标比对",
            "有 exec_accuracy 时：0.6×exec + 0.3×valid_sql + 0.1×exact_match；否则 0.7×valid + 0.3×exact",
            "能力 30%",
        ),
        (
            "RAG",
            "检索增强问答",
            "0.5×faithfulness + 0.4×relevance + 0.1×ROUGE-L（均为样本均值）",
            "能力 25%",
        ),
        (
            "Prompt 可塑性",
            "Few-shot 相对 Zero-shot 提升",
            "各任务 (fs−zs)/(1−zs) 截断 [0,1] 后平均；未双模式同跑的任务不参与平均",
            "能力 10%",
        ),
        (
            "第四章·综合",
            "效率 + 工程（占最终 15%）",
            "0.15×(0.6×效率 + 0.4×工程)；效率见上文「三任务耗时门控」；工程当前恒 1",
            "15%（0.15 分）",
        ),
        (
            "雷达图（展示）",
            "五维对比",
            "前 3 维同报告标量；第 4 维 FS 图为有符号 Δ 映射；第 5 维 = 50% 同图相对速度(ln(1+三任务耗时))+50% 第四章归一",
            "—",
        ),
    ]
    for row in rows:
        cells = tbl.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = val

    # 4.4
    d.paragraphs[39].text = (
        "Day 4：题库定稿，配置模型注册表与 run_eval / 统一调用（支持 Zero-shot + Few-shot、按种子与样本规模输出目录）。"
    )
    d.paragraphs[40].text = (
        "Day 5：批量跑评测，落盘 per-run JSON、*_summary.json，并记录 avg_gen_time_s 等耗时。"
    )
    d.paragraphs[41].text = (
        "Day 6：generate_report 生成 Markdown 报告；plot_radar_pngs_for_summary / regenerate_report 生成雷达图（非以人工打分为主路径）。"
    )

    # 4.5
    d.paragraphs[43].text = (
        "评测原始与汇总：JSON（含 metrics、可选 generations）、*_summary.json；Markdown 报告 *_report.md（甄甄大模型选型评测报告）。"
    )
    d.paragraphs[44].text = "各模型综合得分对比、五维雷达图（PNG），脚注与实现见 codes/eval/utils/radar_plots.py。"

    # 8.2 软件工具（段落索引对应未插入 8.3 标题前的 v1.0 结构）
    d.paragraphs[95].text = "业务编排（可选）：LangChain / LlamaIndex；评测主路径不依赖二者。"
    d.paragraphs[96].text = "调用与数据：Python + OpenAI 兼容 SDK；模型与路径配置见 codes/eval/models/model_registry.py。"
    d.paragraphs[97].text = (
        "主评测：codes/eval（run_eval、utils/report.py、utils/radar_plots.py；"
        "scripts/regenerate_report.py、merge_benchmark_json.py 等）；可选 RAGAS 等做专项对照。"
    )
    d.paragraphs[98].text = "可视化：Matplotlib 五维雷达图（与 Markdown 报告脚注口径一致）；表格与排序见自动生成的 report.md。"

    # 恢复「8.3 参考资料」标题（避免与 8.2 最后一项粘连）
    def insert_paragraph_after(paragraph: Paragraph, text: str = "") -> Paragraph:
        new_p = OxmlElement("w:p")
        paragraph._p.addnext(new_p)
        npara = Paragraph(new_p, paragraph._parent)
        if text:
            npara.add_run(text)
        return npara

    p_vis = d.paragraphs[98]
    if p_vis.text.startswith("可视化："):
        nxt_el = p_vis._p.getnext()
        nxt_txt = ""
        if nxt_el is not None:
            nxt_txt = Paragraph(nxt_el, p_vis._parent).text.strip()
        if nxt_txt != "8.3 参考资料":
            insert_paragraph_after(p_vis, "8.3 参考资料")

    # 风险表：人工评分行 → 自动评测为主
    rt = d.tables[8]
    for row in rt.rows:
        c0 = row.cells[0].text
        if c0.startswith("人工评分") or c0.startswith("自动评测与金标"):
            row.cells[0].text = "自动评测与金标不一致或脚本偏差"
            row.cells[1].text = "低"
            row.cells[2].text = "中"
            row.cells[3].text = (
                "以严格解析与可执行 SQL 为准；金标与边界用例单测；重要结论人工 spot-check"
            )
            break

    # 交付物清单 第 2 行略更新
    t7 = d.tables[7]
    for row in t7.rows:
        if row.cells[0].text.strip() == "2":
            row.cells[1].text = "场景评测汇总（summary/report）+ 雷达图 + 可选 benchmark JSON"
            row.cells[2].text = "JSON + Markdown + PNG"
            break

    # 文末说明（拆成「分隔线」+「修订说明」两段，避免重复横线）
    footer_msg = (
        "v1.1：评价指标与权重、第四章耗时门控、报告与雷达口径已与 codes/eval 一致；"
        "若后续改 report.py / radar_plots.py，请同步修订本计划对应小节。"
    )
    sep = "────────────────────────────────────────────────────────────"
    found = False
    for i, p in enumerate(d.paragraphs):
        if p.text.strip().startswith("v1.1："):
            p.text = footer_msg
            if i > 0 and not d.paragraphs[i - 1].text.startswith("v1.1"):
                d.paragraphs[i - 1].text = sep
            found = True
            break
        if "初稿" in p.text or "阶段一结束后" in p.text:
            p.text = footer_msg
            if i > 0:
                d.paragraphs[i - 1].text = sep
            found = True
            break
    if not found:
        d.add_paragraph(sep)
        d.add_paragraph(footer_msg)

    out = DOC
    d.save(str(out))
    print("saved", out)


if __name__ == "__main__":
    main()
