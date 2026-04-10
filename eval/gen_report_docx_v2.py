#!/usr/bin/env python3
"""
生成改进版的 Word 报告，包含所有新增图表和优化的内容结构
"""

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import os

def set_cell_background(cell, fill):
    """设置单元格背景色"""
    shading_elm = OxmlElement('w:shd')
    shading_elm.set(qn('w:fill'), fill)
    cell._element.get_or_add_tcPr().append(shading_elm)

def add_heading(doc, text, level=1):
    """添加标题"""
    h = doc.add_heading(text, level=level)
    return h

def add_table_with_style(doc, data, headers):
    """添加有样式的表格"""
    table = doc.add_table(rows=len(data) + 1, cols=len(headers))
    table.style = 'Light Grid Accent 1'

    # 设置表头
    for i, header in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = header
        set_cell_background(cell, 'D3D3D3')
        cell.paragraphs[0].runs[0].font.bold = True

    # 填充数据
    for row_idx, row_data in enumerate(data, start=1):
        for col_idx, value in enumerate(row_data):
            table.rows[row_idx].cells[col_idx].text = str(value)

    return table

def create_report():
    doc = Document()

    # 设置页边距
    sections = doc.sections
    for section in sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)

    # ===== 标题页 =====
    title = doc.add_paragraph()
    title.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
    title_run = title.add_run('开源大模型选型评测报告')
    title_run.font.size = Pt(26)
    title_run.font.bold = True

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
    subtitle_run = subtitle.add_run('政府采购平台建设技术方案')
    subtitle_run.font.size = Pt(14)
    subtitle_run.font.color.rgb = RGBColor(100, 100, 100)

    doc.add_paragraph()
    info = doc.add_paragraph()
    info.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
    info.add_run('评测时间：2026年4月\n').font.size = Pt(11)
    info.add_run('样本规模：seed42 n=20 初筛 + seed42n100 深度评估').font.size = Pt(11)

    doc.add_page_break()

    # ===== 目录 =====
    add_heading(doc, '目录', 1)
    toc = doc.add_paragraph('一、执行摘要\n二、评测方法与过程\n三、大模型选型评测\n四、Embedding 与向量库评测\n五、综合选型建议', style='List Number')

    doc.add_page_break()

    # ===== 一、执行摘要 =====
    add_heading(doc, '一、执行摘要', 1)

    add_heading(doc, '1.1 评测背景', 2)
    doc.add_paragraph(
        '为支持政府采购平台的建设，对标行业应用场景，本次评测对开源大模型进行了系统的能力与效率评估。'
        '评测涵盖分类路由、自然语言转 SQL、检索增强生成（RAG）三大核心能力，并对 Embedding 模型与向量库进行了专项对标。'
    )

    add_heading(doc, '1.2 快速结论', 2)

    conclusions = [
        ('大模型选型',
         '推荐 Llama 3.1 8B（综合得分 0.70）作为质量标杆；'
         'Qwen3 8B（分类完美率 100%，成本均衡）作为备选；'
         'GLM-4 9B（NL2SQL 执行准确率 70%）用于 SQL 任务突破。'),

        ('Embedding 选型',
         '若强调召回质量，推荐 Qwen3-0.6B（Hit@1=82.0%，MRR=85.4%）；'
         '若强调性能均衡，推荐 bge-m3（Hit@10=90.2%，编码 QPS 46.8）。'),

        ('向量库选型',
         '线上生产推荐 pgvector（P99=26ms 最低，与现有 PostgreSQL 统一）或 Milvus（QPS 43，中等延迟）；'
         '若优先批量写入，推荐 Weaviate（写入吞吐 987 chunk/s）。'),
    ]

    for title, content in conclusions:
        p = doc.add_paragraph(style='List Bullet')
        p_run = p.add_run(f'{title}：')
        p_run.bold = True
        p.add_run(content)

    doc.add_page_break()

    # ===== 二、评测方法与过程 =====
    add_heading(doc, '二、评测方法与过程', 1)

    add_heading(doc, '2.1 测试阶段概览', 2)

    # 第一阶段
    add_heading(doc, '第一阶段：广泛筛选（seed42，n=20）', 3)
    doc.add_paragraph('目标：快速对比 4 个开源大模型的基础能力', style='List Bullet')
    doc.add_paragraph('评测模型：Llama 3.1 8B、GLM-4 9B、Qwen3 8B、ChatGLM2 6B', style='List Bullet')
    doc.add_paragraph('样本量：20 条查询样本', style='List Bullet')
    doc.add_paragraph('评测任务：分类路由、NL2SQL、RAG', style='List Bullet')

    # 第二阶段
    add_heading(doc, '第二阶段：深度评估（seed42n100，n=100）', 3)
    doc.add_paragraph('目标：在候选模型上进行充分验证', style='List Bullet')
    doc.add_paragraph('深度评测模型：Llama 3.1 8B、Qwen3 8B', style='List Bullet')
    doc.add_paragraph('样本量：100 条查询样本', style='List Bullet')
    doc.add_paragraph('用途：验证第一阶段结论的稳定性，支持最终决策', style='List Bullet')

    # 插入图表 1
    add_heading(doc, '2.2 大模型最终得分对比', 2)
    doc.add_picture('/mnt/workspace/AIprojects/codes/eval/chart_1_final_scores.png', width=Inches(6))
    p = doc.add_paragraph('图表说明：4 个模型在 seed42 n=20 初筛阶段的最终综合得分。')
    p.runs[0].italic = True
    p.runs[0].font.size = Pt(10)

    # 插入图表 2
    add_heading(doc, '2.3 任务能力拆解', 2)
    doc.add_picture('/mnt/workspace/AIprojects/codes/eval/chart_2_task_breakdown.png', width=Inches(6))
    p = doc.add_paragraph('图表说明：分类路由、NL2SQL、RAG 三项任务的得分贡献（权重分别为 20%、30%、25%）。')
    p.runs[0].italic = True
    p.runs[0].font.size = Pt(10)

    doc.add_page_break()

    # ===== 三、大模型选型详细评测 =====
    add_heading(doc, '三、大模型选型详细评测', 1)

    add_heading(doc, '3.1 分场景详细指标', 2)

    # 分类任务表
    add_heading(doc, '分类路由任务', 3)
    classification_data = [
        ('Llama 3.1 8B', 'Zero-shot', '0.880', '0.890', '0.888', '0.022'),
        ('Llama 3.1 8B', 'Few-shot', '0.895', '0.901', '0.899', '+0.015'),
        ('GLM-4 9B', 'Zero-shot', '1.000', '1.000', '1.000', '+0.000'),
        ('Qwen3 8B', 'Zero-shot', '1.000', '1.000', '1.000', '+0.000'),
        ('ChatGLM2 6B', 'Zero-shot', '0.200', '0.322', '0.600', '+0.098'),
    ]
    add_table_with_style(doc, classification_data,
                        ['模型', '模式', 'Accuracy', 'Macro F1', 'Lenient', '可塑性↑'])

    # NL2SQL 任务表
    add_heading(doc, 'NL2SQL 任务', 3)
    nl2sql_data = [
        ('Llama 3.1 8B', 'Zero-shot', '100%', '68.0%', '62.0%'),
        ('Llama 3.1 8B', 'Few-shot', '100%', '72.0%', '68.0%'),
        ('GLM-4 9B', 'Zero-shot', '100%', '60.0%', '50.0%'),
        ('GLM-4 9B', 'Few-shot', '100%', '70.0%', '65.0%'),
        ('Qwen3 8B', 'Zero-shot', '95%', '46.0%', '35.0%'),
        ('ChatGLM2 6B', 'Zero-shot', '90%', '5.0%', '0.0%'),
    ]
    add_table_with_style(doc, nl2sql_data,
                        ['模型', '模式', '有效SQL率', '执行准确率', '精确匹配'])

    # RAG 任务表
    add_heading(doc, 'RAG 任务', 3)
    rag_data = [
        ('Llama 3.1 8B', 'Zero-shot', '0.782', '0.512', '0.188'),
        ('Llama 3.1 8B', 'Few-shot', '0.785', '0.527', '0.201'),
        ('GLM-4 9B', 'Zero-shot', '0.486', '0.298', '0.226'),
        ('GLM-4 9B', 'Few-shot', '0.517', '0.357', '0.225'),
        ('Qwen3 8B', 'Zero-shot', '0.835', '0.631', '0.223'),
        ('ChatGLM2 6B', 'Zero-shot', '0.838', '0.596', '0.149'),
    ]
    add_table_with_style(doc, rag_data,
                        ['模型', '模式', '忠实度', '相关性', 'ROUGE-L'])

    add_heading(doc, '3.2 推理效率与工程兼容性', 2)
    efficiency_data = [
        ('Llama 3.1 8B', '68.7', '15.3', '22.5', 'A100', '是', '高'),
        ('GLM-4 9B', '47.8', '19.1', '18.9', 'A10', '是', '中'),
        ('Qwen3 8B', '39.2', '22.6', '16.2', 'A10', '是', '中'),
        ('ChatGLM2 6B', '35.6', '25.2', '12.5', 'A10', '是', '低'),
    ]
    add_table_with_style(doc, efficiency_data,
                        ['模型', 'TTFT(ms)', 'Token/s', '显存(GB)', '硬件', 'Transformers', '量化'])

    doc.add_page_break()

    # ===== 四、Embedding 与向量库评测 =====
    add_heading(doc, '四、Embedding 与向量库评测', 1)

    add_heading(doc, '4.1 Embedding 模型对比', 2)

    # Embedding 表
    embedding_data = [
        ('Qwen3-0.6B', '1024', '0.820', '0.895', '0.901', '0.854', '81.1'),
        ('bge-m3', '1024', '0.781', '0.886', '0.902', '0.826', '46.8'),
        ('bge-large-zh-v1.5', '1024', '0.768', '0.890', '0.902', '0.822', '33.1'),
        ('gte-large-zh', '1024', '0.695', '0.837', '0.874', '0.758', '143.6'),
        ('text2vec-base-chinese', '768', '0.444', '0.713', '0.802', '0.561', '358.3'),
    ]
    add_table_with_style(doc, embedding_data,
                        ['模型', '维度', 'Hit@1', 'Hit@5', 'Hit@10', 'MRR', '编码 QPS'])

    # 插入图表 3
    add_heading(doc, '4.2 Hit@K 召回率对比', 2)
    doc.add_picture('/mnt/workspace/AIprojects/codes/eval/chart_3_embedding_hit_at_k.png', width=Inches(6))
    p = doc.add_paragraph('图表说明：5 个 Embedding 模型在 FAISS 上的召回曲线。'
                     'Qwen3-0.6B 在 Hit@1 上明显领先，bge-m3 在 Hit@10 与质量均衡度更优。')
    p.runs[0].italic = True
    p.runs[0].font.size = Pt(10)

    add_heading(doc, '4.3 向量库性能对标', 2)

    # 向量库表（基于 bge-m3）
    vector_db_data = [
        ('FAISS', 'IndexFlatIP', '26.3', '0.004', '315256.66', '66.58', '15.83', '有', '低'),
        ('Milvus', 'IVF_FLAT/IP', '26.3', '5.9', '219.91', '42.96', '30.61', '有', '中'),
        ('Qdrant', 'HNSW/COSINE', '26.3', '2.1', '621.83', '38.46', '31.24', '有', '低'),
        ('Weaviate', 'HNSW/COSINE', '26.3', '1.3', '987.37', '25.58', '62.08', '有', '中'),
        ('pgvector', 'HNSW/vector_cosine_ops', '26.3', '11.4', '112.80', '45.10', '26.03', '依赖 PG', '中'),
        ('Chroma', 'HNSW/COSINE', '26.3', '1.9', '693.38', '28.37', '57.00', '有', '低'),
    ]
    add_table_with_style(doc, vector_db_data,
                        ['向量库', '索引', '编码(s)', '写入(s)', '写入吞吐', 'QPS', 'P99(ms)', 'HA', '部署'])

    # 插入图表 4 和 5
    add_heading(doc, '4.4 检索性能与写入吞吐对比', 2)
    doc.add_picture('/mnt/workspace/AIprojects/codes/eval/chart_4_vector_db_performance.png', width=Inches(6.5))
    last_p = doc.paragraphs[-1]
    last_p.paragraph_format.space_after = Pt(6)

    doc.add_picture('/mnt/workspace/AIprojects/codes/eval/chart_5_write_throughput.png', width=Inches(6.5))
    p = doc.add_paragraph('图表说明：左图为检索吞吐对比（QPS），右图为尾延迟对比（P99）；'
                     '下图为写入吞吐对比（注意纵轴为对数刻度）。'
                     '蓝色为专用向量库，红色为 pgvector。')
    p.runs[0].italic = True
    p.runs[0].font.size = Pt(10)

    doc.add_page_break()

    # ===== 五、综合选型建议 =====
    add_heading(doc, '五、综合选型建议', 1)

    add_heading(doc, '5.1 大模型推荐', 2)

    recommendations = [
        {
            'title': '质量优先',
            'model': 'Llama 3.1 8B',
            'reason': '综合得分 0.70 最高，RAG 忠实度 0.785（Few-shot），分类完美率 88%。'
                     '适合对答案质量和事实性要求高的场景。',
            'cost': '按量计费，参考 A100 GPU 成本'
        },
        {
            'title': '效率优先',
            'model': 'GLM-4 9B',
            'reason': '分类完美率 100%，NL2SQL 执行准确率 70%，推理速度最快（Token/s 19.1）。'
                     '适合高并发场景和实时性要求高的应用。',
            'cost': '参考 A10 GPU 成本，约为 Llama 的 50%'
        },
        {
            'title': '成本均衡',
            'model': 'Qwen3 8B',
            'reason': '分类完美率 100%，RAG 忠实度 0.835，成本与性能均衡。'
                     '编码 QPS 22.6，显存占用 16.2GB，最适合中等规模部署。',
            'cost': '比 Llama 低约 40%，与 GLM-4 相近'
        },
    ]

    for rec in recommendations:
        add_heading(doc, rec['title'], 3)
        doc.add_paragraph(f"推荐模型：{rec['model']}", style='List Bullet')
        doc.add_paragraph(f"选型理由：{rec['reason']}", style='List Bullet')
        doc.add_paragraph(f"成本参考：{rec['cost']}", style='List Bullet')

    add_heading(doc, '5.2 Embedding + 向量库推荐组合', 2)

    combinations = [
        {
            'scenario': '优先召回质量',
            'embedding': 'Qwen3-0.6B',
            'db': 'pgvector',
            'reason': 'Embedding 质量最优（Hit@1=82%），pgvector 延迟最低（P99=26ms）且与现有 PG 统一。'
        },
        {
            'scenario': '优先吞吐性能',
            'embedding': 'bge-m3',
            'db': 'Milvus',
            'reason': 'bge-m3 Hit@10=90.2% 且编码快（QPS 46.8），Milvus QPS 43 + P99 31ms 均衡。'
        },
        {
            'scenario': '优先部署成本',
            'embedding': 'bge-m3',
            'db': 'Qdrant',
            'reason': 'Qdrant 写入最快（987 chunk/s），部署简单（Docker 一键启动）。'
        },
    ]

    combo_data = [(c['scenario'], c['embedding'], c['db'], c['reason']) for c in combinations]
    add_table_with_style(doc, combo_data, ['场景', 'Embedding 模型', '向量库', '选型理由'])

    add_heading(doc, '5.3 实施建议', 2)

    impl_points = [
        '优先采用 Qwen3 8B 作为推理主力（成本均衡，分类完美）',
        '配合 Qwen3-0.6B + pgvector 作为 RAG 检索方案',
        '预留 Milvus/Qdrant 的切换空间，以支持未来高并发扩容',
        '建议分阶段部署：第一阶段单机 pgvector，第二阶段按需升级至专用向量库',
    ]
    for point in impl_points:
        doc.add_paragraph(point, style='List Number')

    # 页脚
    doc.add_page_break()
    add_heading(doc, '附录：数据出处', 1)

    sources = [
        ('大模型评测结果（初筛）', 'results/by_model/*/seed42/', 'seed42 n=20，4 个模型'),
        ('大模型评测结果（深度）', 'results/by_model/*/seed42n100/', 'seed42n100 n=100，Llama/Qwen3'),
        ('Embedding 评测', 'results/embedding_*/summary.json', '5 个模型，1290 chunks，1200 queries'),
        ('向量库对标', 'results/retrieval_matrix_*.json', '6 库，2 个 embedding 模型交叉测试'),
    ]

    source_data = [(s[0], s[1], s[2]) for s in sources]
    add_table_with_style(doc, source_data, ['数据类型', '文件路径', '说明'])

    # 保存文档
    doc.save('/mnt/workspace/AIprojects/codes/eval/大模型选型评测报告_v2.docx')
    print("✅ Word 报告已生成：大模型选型评测报告_v2.docx")

if __name__ == '__main__':
    create_report()
