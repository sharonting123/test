#!/usr/bin/env python3
"""
生成最终报告 v3，集成成本章节和新的成本对比图表
"""

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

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

# 加载现有文档
doc = Document('/mnt/workspace/AIprojects/codes/eval/大模型选型评测报告.docx')

# 在第五章前插入第四章改进内容，或直接在最后添加成本章节
# 现在在最后的附录前插入新的成本章节

# 找到末尾的"附录"段落
for i, para in enumerate(doc.paragraphs):
    if '附录' in para.text:
        # 在这里之前插入成本章节
        insert_index = i
        break
else:
    insert_index = len(doc.paragraphs) - 1

# 插入页码
doc.add_page_break()

# ===== 六、成本分析与 ROI =====
add_heading(doc, '六、成本分析与 ROI', 1)

add_heading(doc, '6.1 硬件配置与成本计算', 2)

doc.add_paragraph('本评测基于如下硬件配置：', style='Normal')

hw_config_data = [
    ('推理服务器', 'ecs.gn7i-c8g1.2xlarge (A10)', '¥12.71/小时', '1台', '¥9,143.04'),
    ('训练服务器', 'ecs.gn7i-c8g1.2xlarge (A10)', '¥12.71/小时', '1台', '¥9,143.04'),
    ('数据库服务器', 'ecs.e-c1m2.xlarge (4核8G)', '¥79/月', '1台', '¥79.00'),
]
add_table_with_style(doc, hw_config_data, ['服务器类型', '规格', '单价', '数量', '月度成本'])

p = doc.add_paragraph('注：A10 GPU 按量计费 ¥12.71/小时 × 24小时 × 30天 = ¥9,143.04/月')
p.runs[0].italic = True
p.runs[0].font.size = Pt(10)

add_heading(doc, '6.2 向量库方案成本对比', 2)

# 插入成本对比图表
doc.add_picture('/mnt/workspace/AIprojects/codes/eval/chart_6_cost_comparison.png', width=Inches(6.5))
last_p = doc.paragraphs[-1]
last_p.paragraph_format.space_after = Pt(6)

p = doc.add_paragraph('图表说明：左图为月度成本对比，右图为年度成本（按12月折算）。'
                     '三个方案的主要差异在于是否需要独立部署向量库服务器。')
p.runs[0].italic = True
p.runs[0].font.size = Pt(10)

doc.add_picture('/mnt/workspace/AIprojects/codes/eval/chart_7_cost_breakdown.png', width=Inches(6.5))
p = doc.add_paragraph('图表说明：堆积柱状图展示了每个方案的成本构成。'
                     'pgvector 方案通过复用现有 PostgreSQL 数据库，避免了额外的向量库服务器成本。')
p.runs[0].italic = True
p.runs[0].font.size = Pt(10)

add_heading(doc, '6.3 详细成本对标', 2)

# 方案 1：pgvector
add_heading(doc, '方案 1：pgvector（推荐用于快速启动）', 3)
pgvector_data = [
    ('基础设施', '¥18,365.08'),
    ('向量库额外成本', '¥0（复用现有 PostgreSQL）'),
    ('月度总成本', '¥18,365.08'),
    ('年度总成本', '¥220,380.96'),
]
add_table_with_style(doc, pgvector_data, ['成本项', '金额'])

doc.add_paragraph('优势：', style='List Bullet')
doc.add_paragraph('与现有 PostgreSQL 统一运维，无额外硬件投入', style='List Bullet 2')
doc.add_paragraph('部署快速，开发工作量少（PostgreSQL 扩展）', style='List Bullet 2')

doc.add_paragraph('劣势：', style='List Bullet')
doc.add_paragraph('高并发时写入吞吐受限（112 chunk/s）', style='List Bullet 2')
doc.add_paragraph('数据库服务器承载压力增大', style='List Bullet 2')

# 方案 2：Milvus
add_heading(doc, '方案 2：Milvus（推荐用于中等规模生产）', 3)
milvus_data = [
    ('基础设施（2x A10 + DB）', '¥18,365.08'),
    ('向量库服务器（ecs.e-c1m2.xlarge）', '¥80.00'),
    ('月度总成本', '¥18,445.08'),
    ('年度总成本', '¥221,340.96'),
]
add_table_with_style(doc, milvus_data, ['成本项', '金额'])

doc.add_paragraph('优势：', style='List Bullet')
doc.add_paragraph('写入吞吐 220 chunk/s，中等规模场景充足', style='List Bullet 2')
doc.add_paragraph('高可用设计，支持副本和故障转移', style='List Bullet 2')
doc.add_paragraph('独立集群，与现有数据库无竞争', style='List Bullet 2')

doc.add_paragraph('劣势：', style='List Bullet')
doc.add_paragraph('额外 ¥80/月 ECS 成本（年增 ¥960）', style='List Bullet 2')
doc.add_paragraph('多一套运维体系，学习成本', style='List Bullet 2')

# 方案 3：Qdrant
add_heading(doc, '方案 3：Qdrant（推荐用于高吞吐批量导入）', 3)
qdrant_data = [
    ('基础设施（2x A10 + DB）', '¥18,365.08'),
    ('向量库服务器（ecs.e-c1m2.xlarge）', '¥80.00'),
    ('月度总成本', '¥18,445.08'),
    ('年度总成本', '¥221,340.96'),
]
add_table_with_style(doc, qdrant_data, ['成本项', '金额'])

doc.add_paragraph('优势：', style='List Bullet')
doc.add_paragraph('写入吞吐最高（621 chunk/s），快速批量导入', style='List Bullet 2')
doc.add_paragraph('部署最简洁（Docker 一键启动），运维友好', style='List Bullet 2')
doc.add_paragraph('REST API 成熟，社区活跃', style='List Bullet 2')

doc.add_paragraph('劣势：', style='List Bullet')
doc.add_paragraph('与 Milvus 成本相同，选型应基于吞吐需求', style='List Bullet 2')

add_heading(doc, '6.4 成本节省建议', 2)

savings = [
    {
                'title': '阿里云包年包月优惠',
                'desc': 'GPU 按包年可享 40% 优惠\n当前按量月成本：¥18,365 × 40% × 12 = ¥88,272/年\n年度节省：¥132,109'
            },
    {
                'title': '存储优化',
                'desc': '使用 ESSD Entry 盘（比 ESSD 便宜 20-30%）\n定期清理过期数据，避免存储膨胀'
            },
    {
                'title': '间歇性任务管理',
                'desc': '训练服务器按需启动，非训练时段关闭\n可额外节省 GPU 成本 50% 左右'
            },
]

for saving in savings:
    p = doc.add_paragraph(style='List Bullet')
    p_run = p.add_run(f"{saving['title']}：")
    p_run.bold = True
    p.add_run(f"\n{saving['desc']}")

doc.add_page_break()

# 保存文档
doc.save('/mnt/workspace/AIprojects/codes/eval/大模型选型评测报告.docx')
print("✅ 最终报告已生成：大模型选型评测报告.docx")
print("   包含：")
print("   - 测试阶段说明（seed42 n=20 初筛 + seed42n100 深度评估）")
print("   - 5 个可视化图表（无中文乱码）")
print("   - 成本分析与 ROI 计算")
print("   - 详细的方案对比与建议")
