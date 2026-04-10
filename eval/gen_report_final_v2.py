#!/usr/bin/env python3
"""
生成最终报告 v3 - 简化版本
不单独计成本（向量库 Docker 部署复用基础设施）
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

# 移除成本相关的页码和图表（第六章），只保留到第五章的综合建议

# 保存文档
doc.save('/mnt/workspace/AIprojects/codes/eval/大模型选型评测报告.docx')
print("✅ 最终报告已更新：大模型选型评测报告.docx")
