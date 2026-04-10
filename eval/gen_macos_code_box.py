#!/usr/bin/env python3
"""
生成 macOS 风格的代码框图片
带红黄绿三个按钮的代码编辑器窗口效果
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Circle
from matplotlib.font_manager import FontProperties, fontManager
import numpy as np
from pathlib import Path

def _pick_cjk_font():
    """
    选择当前环境可用的中文字体，避免中文显示为方块/乱码。
    """
    candidates = [
        "Sarasa Mono SC",
        "Noto Sans Mono CJK SC",
        "WenQuanYi Zen Hei Mono",
        "Noto Sans CJK SC",
        "Microsoft YaHei",
        "PingFang SC",
        "SimHei",
        "Source Han Sans SC",
    ]
    installed = {f.name for f in fontManager.ttflist}
    for name in candidates:
        if name in installed:
            return FontProperties(family=name)

    # Windows 常见中文字体文件兜底（按文件名比按 family 更稳）
    win_fonts = [
        Path("C:/Windows/Fonts/msyh.ttc"),      # Microsoft YaHei
        Path("C:/Windows/Fonts/msyhbd.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),    # SimHei
        Path("C:/Windows/Fonts/simsun.ttc"),    # SimSun
        Path("C:/Windows/Fonts/msjh.ttc"),      # Microsoft JhengHei
    ]
    for fp in win_fonts:
        if fp.is_file():
            return FontProperties(fname=str(fp))
    return None

def create_macos_code_box(code_text, title="example.py", output_file="macos_code_box.png"):
    """
    生成 macOS 风格的代码框

    参数：
    - code_text: 代码文本（字符串）
    - title: 窗口标题（通常是文件名）
    - output_file: 输出文件名
    """

    fig, ax = plt.subplots(figsize=(12, 8))
    cjk_font = _pick_cjk_font()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # 窗口背景
    window_bg = FancyBboxPatch(
        (0.3, 0.5), 9.4, 9,
        boxstyle="round,pad=0.1",
        edgecolor='#cccccc',
        facecolor='#f5f5f5',
        linewidth=2
    )
    ax.add_patch(window_bg)

    # 标题栏背景
    title_bar = patches.Rectangle(
        (0.3, 8.8), 9.4, 0.7,
        facecolor='#efefef',
        edgecolor='#cccccc'
    )
    ax.add_patch(title_bar)

    # 红黄绿三个按钮（左上角）
    button_y = 9.15
    colors = ['#ff5f57', '#ffbd2e', '#28c940']  # 红、黄、绿
    x_positions = [0.6, 1.0, 1.4]

    for x_pos, color in zip(x_positions, colors):
        circle = Circle((x_pos, button_y), 0.12, color=color, zorder=10)
        ax.add_patch(circle)

    # 标题文本
    title_kwargs = {}
    if cjk_font is not None:
        title_kwargs["fontproperties"] = cjk_font
    else:
        title_kwargs["family"] = "sans-serif"

    ax.text(
        5,
        9.15,
        title,
        fontsize=11,
        ha='center',
        va='center',
        weight='bold',
        color='#333333',
        **title_kwargs,
    )

    # 代码区域背景（深色）
    code_bg = patches.Rectangle(
        (0.5, 0.7), 9.0, 8.0,
        facecolor='#282c34',  # 深色背景
        edgecolor='none'
    )
    ax.add_patch(code_bg)

    # 代码文本
    code_kwargs = {}
    if cjk_font is not None:
        code_kwargs["fontproperties"] = cjk_font
    else:
        # 兜底：避免 monospace 不含中文时出现方块
        code_kwargs["family"] = "sans-serif"
        print("[WARN] 未检测到常见中文字体，已回退到 sans-serif。")

    ax.text(
        0.7,
        8.4,
        code_text,
        fontsize=9,
        ha='left',
        va='top',
        color='#abb2bf',  # 浅色文字
        linespacing=1.6,
        wrap=True,
        **code_kwargs,
    )

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"[OK] 代码框已生成: {output_file}")
    plt.close()

# 示例：简单的 Python 代码
example_code = """from sentence_transformers import SentenceTransformer
import numpy as np

# 加载 embedding 模型
model = SentenceTransformer('qwen3-embedding-0.6B')

# 编码文本
texts = ["政策查询示例", "采购招标信息"]
embeddings = model.encode(texts)

# 相似度计算
similarity = np.dot(embeddings[0], embeddings[1])
print(f"相似度: {similarity:.4f}")"""

if __name__ == '__main__':
    create_macos_code_box(
        example_code,
        title="example.py",
        output_file="macos_code_example.png"
    )
    print("\n你可以修改 example_code 变量来插入其他代码内容")
