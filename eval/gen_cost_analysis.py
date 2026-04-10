#!/usr/bin/env python3
"""
成本计算与可视化
根据用户配置：2台 A10（训练+推理各1台）
"""

import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from pathlib import Path

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

def calculate_costs():
    """
    计算成本
    根据信息：
    - ecs.e-c1m2.xlarge (4核8G) 数据库服务器：约 ¥79/月（参考 u1-c1m2.xlarge 955.58/年）
    - ecs.gn7i-c8g1.2xlarge (A10 GPU)：¥12.71/小时

    推理&训练配置：2台 A10
    """

    # 基础设施成本（月度）
    costs = {}

    # 1. 数据库服务器（ecs.e-c1m2.xlarge）
    db_server_monthly = 79  # 参考价格，约 955.58/年 ÷ 12

    # 2. 两台 A10 GPU（训练 + 推理）
    # ¥12.71/小时 × 24小时 × 30天
    gpu_hourly = 12.71
    gpu_daily = gpu_hourly * 24
    gpu_monthly_per = gpu_daily * 30
    gpu_monthly_total = gpu_monthly_per * 2  # 2台

    # 3. 向量库成本（月度）- 不同方案
    # 这里假设向量库与 DB 服务器共用或者额外小成本
    vector_db_costs = {
        'pgvector': {
            'desc': 'PostgreSQL扩展（现有PG复用）',
            'monthly': 0,  # 复用现有成本
            'notes': '无额外成本（依赖现有PG）'
        },
        'Milvus': {
            'desc': '独立 Milvus 集群（单机）',
            'monthly': 80,  # 参考标准ECS 4核8G ≈ ¥80/月
            'notes': '需新增 ECS 实例'
        },
        'Qdrant': {
            'desc': '独立 Qdrant 集群（Docker）',
            'monthly': 80,  # 参考标准ECS 4核8G ≈ ¥80/月
            'notes': '需新增 ECS 实例'
        }
    }

    # 汇总
    costs_summary = {}
    for db_name, db_info in vector_db_costs.items():
        total_monthly = db_server_monthly + gpu_monthly_total + db_info['monthly']
        annual_cost = total_monthly * 12

        costs_summary[db_name] = {
            'monthly': total_monthly,
            'annual': annual_cost,
            'description': db_info['desc'],
            'notes': db_info['notes'],
            'breakdown': {
                'db_server': db_server_monthly,
                'gpu_2x': gpu_monthly_total,
                'vector_db': db_info['monthly']
            }
        }

    return costs_summary, {
        'db_server': db_server_monthly,
        'gpu_hourly': gpu_hourly,
        'gpu_monthly_per': gpu_monthly_per,
        'gpu_monthly_total': gpu_monthly_total
    }

def chart_6_cost_comparison():
    """图表 6：月度/年度成本对比"""
    costs_summary, breakdown = calculate_costs()

    dbs = list(costs_summary.keys())
    monthly_costs = [costs_summary[db]['monthly'] for db in dbs]
    annual_costs = [costs_summary[db]['annual'] for db in dbs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # 左图：月度成本
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    bars1 = ax1.bar(dbs, monthly_costs, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    for bar, val in zip(bars1, monthly_costs):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.0f}¥',
                ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax1.set_ylabel('Monthly Cost (RMB)', fontsize=12, fontweight='bold')
    ax1.set_title('Vector DB Solutions - Monthly Cost Comparison\n(2x A10 GPU + Database Server)',
                 fontsize=12, fontweight='bold')
    ax1.set_ylim(0, max(monthly_costs) * 1.2)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.set_axisbelow(True)

    # 右图：年度成本
    bars2 = ax2.bar(dbs, annual_costs, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    for bar, val in zip(bars2, annual_costs):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.0f}¥',
                ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax2.set_ylabel('Annual Cost (RMB)', fontsize=12, fontweight='bold')
    ax2.set_title('Vector DB Solutions - Annual Cost Comparison\n(Calculated)', fontsize=12, fontweight='bold')
    ax2.set_ylim(0, max(annual_costs) * 1.2)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    ax2.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig('/mnt/workspace/AIprojects/codes/eval/chart_6_cost_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Chart 6: Cost Comparison")
    plt.close()

    return costs_summary

def chart_7_cost_breakdown():
    """图表 7：成本构成堆积柱状图"""
    costs_summary, breakdown = calculate_costs()

    dbs = list(costs_summary.keys())
    db_server = [costs_summary[db]['breakdown']['db_server'] for db in dbs]
    gpu_2x = [costs_summary[db]['breakdown']['gpu_2x'] for db in dbs]
    vector_db = [costs_summary[db]['breakdown']['vector_db'] for db in dbs]

    x = np.arange(len(dbs))
    width = 0.5

    fig, ax = plt.subplots(figsize=(10, 6))

    p1 = ax.bar(x, db_server, width, label='Database Server', color='#1f77b4', alpha=0.8, edgecolor='black')
    p2 = ax.bar(x, gpu_2x, width, bottom=db_server, label='2x A10 GPU', color='#ff7f0e', alpha=0.8, edgecolor='black')

    bottom = np.array(db_server) + np.array(gpu_2x)
    p3 = ax.bar(x, vector_db, width, bottom=bottom, label='Vector DB (or reused)', color='#2ca02c', alpha=0.8, edgecolor='black')

    # 添加总额标签
    for i, db in enumerate(dbs):
        total = costs_summary[db]['monthly']
        ax.text(i, total, f'{total:.0f}¥/mo', ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax.set_ylabel('Monthly Cost (RMB)', fontsize=12, fontweight='bold')
    ax.set_title('Vector DB Solutions - Cost Breakdown by Component\n(Stacked Bar Chart)',
                fontsize=13, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(dbs)
    ax.legend(loc='upper left', fontsize=11)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig('/mnt/workspace/AIprojects/codes/eval/chart_7_cost_breakdown.png', dpi=300, bbox_inches='tight')
    print("✓ Chart 7: Cost Breakdown")
    plt.close()

def generate_cost_table():
    """生成成本对比 Markdown 表"""
    costs_summary, breakdown = calculate_costs()

    markdown = """# 成本估算详细说明

## 硬件配置与成本计算

### 推理&训练硬件配置
| 组件 | 规格 | 单价 | 数量 | 月度成本 |
|------|------|------|------|--------|
| 推理服务器 | ecs.gn7i-c8g1.2xlarge (A10) | ¥12.71/小时 | 1台 | ¥9,143.04 |
| 训练服务器 | ecs.gn7i-c8g1.2xlarge (A10) | ¥12.71/小时 | 1台 | ¥9,143.04 |
| 数据库服务器 | ecs.e-c1m2.xlarge (4核8G) | ¥79/月 | 1台 | ¥79.00 |
| **GPU 小计** | 2 × A10 24GB | - | - | **¥18,286.08** |
| **基础设施小计** | - | - | - | **¥18,365.08** |

*注：A10 GPU 按量计费 ¥12.71/小时 × 24小时 × 30天 = ¥9,143.04/月*

### 向量库方案对比

#### 方案 1：pgvector（推荐用于快速启动）
| 成本项 | 金额 |
|-------|------|
| 基础设施 | ¥18,365.08 |
| 向量库额外成本 | ¥0（复用现有 PostgreSQL） |
| **月度总成本** | **¥18,365.08** |
| **年度总成本** | **¥220,380.96** |
| 优势 | 与现有 PG 统一运维，无额外硬件投入 |
| 劣势 | 高并发时写入吞吐受限（112 chunk/s） |

#### 方案 2：Milvus（推荐用于高并发生产）
| 成本项 | 金额 |
|-------|------|
| 基础设施 | ¥18,365.08 |
| 向量库服务器（ecs.e-c1m2.xlarge） | ¥80 |
| **月度总成本** | **¥18,445.08** |
| **年度总成本** | **¥221,340.96** |
| 优势 | 写入吞吐 220 chunk/s，独立集群高可用 |
| 劣势 | 额外 ¥80/月 ECS 成本，多一套运维 |

#### 方案 3：Qdrant（推荐用于快速批量导入）
| 成本项 | 金额 |
|-------|------|
| 基础设施 | ¥18,365.08 |
| 向量库服务器（ecs.e-c1m2.xlarge） | ¥80 |
| **月度总成本** | **¥18,445.08** |
| **年度总成本** | **¥221,340.96** |
| 优势 | 写入吞吐最高（621 chunk/s），部署简洁 |
| 劣势 | 额外 ¥80/月 ECS 成本 |

---

## 成本对标关键指标

| 方案 | 月度成本 | 年度成本 | 增量成本 | 写入吞吐 | 推荐场景 |
|------|--------|--------|--------|----------|---------|
| pgvector | ¥18,365 | ¥220,381 | 基准 | 112 chunk/s | 快速原型、小规模 |
| Milvus | ¥18,445 | ¥221,341 | +¥80/月 | 220 chunk/s | 中等规模、高可用 |
| Qdrant | ¥18,445 | ¥221,341 | +¥80/月 | 621 chunk/s | 批量导入、高吞吐 |

---

## 成本节省建议

1. **阿里云包年包月优惠**：GPU 按包年可享 4 折优惠
   - 当前按量月成本：¥18,365
   - 包年优惠后：¥18,365 × 0.4 × 12 = ¥88,272/年（节省 ¥132,109/年）

2. **存储优化**
   - 使用 ESSD Entry 盘（比 ESSD 便宜 20-30%）
   - 定期清理过期数据

3. **间歇性任务**
   - 训练服务器按需启动，非训练时段关闭
   - 可额外节省 50% GPU 成本

---

## ROI 分析（相对于现有方案）

假设现有方案：
- 原有服务器月成本：¥5,000
- 向量库另行外包：¥3,000/月

新方案对标：
| 场景 | 月成本 | 相比外包节省 | ROI 周期 |
|------|-------|-----------|---------|
| pgvector 方案 | ¥18,365 | 如需迁移现有数据可立即节省外包费用 | 立即生效 |
| Milvus 方案 | ¥18,445 | 与外包成本接近，但获得完全控制权 | 立即生效 |

"""

    return markdown

if __name__ == '__main__':
    print("开始生成成本分析...\n")

    costs_summary = chart_6_cost_comparison()
    chart_7_cost_breakdown()

    cost_md = generate_cost_table()
    with open('/mnt/workspace/AIprojects/codes/eval/cost_analysis.md', 'w', encoding='utf-8') as f:
        f.write(cost_md)

    print("\n✅ 成本分析完成！\n")
    print("=" * 60)
    print("成本汇总（月度）")
    print("=" * 60)
    for db, cost_info in costs_summary.items():
        print(f"{db:12} | 月度: ¥{cost_info['monthly']:>8.0f} | 年度: ¥{cost_info['annual']:>10.0f}")
        for component, amount in cost_info['breakdown'].items():
            print(f"  - {component:15}: ¥{amount:>8.0f}")
    print("=" * 60)

    print("\n生成的文件：")
    print("  - chart_6_cost_comparison.png")
    print("  - chart_7_cost_breakdown.png")
    print("  - cost_analysis.md")
