# 评价指标体系（分场景 · 与报告一致）

本文按**场景**说明 `codes/eval` 里进入 **Markdown 报告**与**总分**的指标与公式。字段解析、实现细节见 [evaluation_metrics_reference.md](evaluation_metrics_reference.md)。

---

## 1. 总分结构（报告第一章）

实现位置：`utils/report.py`（`WEIGHTS`、`CH4_*`）。

| 层级 | 占最终 1.0 | 说明 |
|------|------------|------|
| 能力综合 | 约 0.85 | 分类 20% + NL2SQL 30% + RAG 25% + Prompt 可塑性 10% |
| 第四章综合 | 0.15（表头「第四章(15%)」） | `0.15 × (0.6 × 效率 + 0.4 × 工程)` |
| 最终得分 | 1.0 | 能力综合 + 第四章综合（报告中最终得分保留两位小数） |

---

## 2. 分场景原始指标

各场景在 `summary` JSON 中路径：`tasks.<场景名>.<mode>.metrics`，`<mode>` 为 `zeroshot` / `fewshot`。

### 2.1 分类路由 `classification`

| 字段 | 含义 |
|------|------|
| `accuracy` | 严格解析与金标一致率 |
| `macro_f1` | 宏平均 F1（严格解析） |
| `accuracy_lenient` | 宽松解析一致率（对照，**不计入**报告标量分） |
| `macro_f1_lenient` | 宽松宏 F1（对照） |
| `n_unknown` | 严格解析为 UNKNOWN 的条数 |
| `avg_gen_time_s` | 该场景平均生成耗时（秒） |

**报告标量（「分类路由(20%)」列）**

- 公式：`(accuracy + macro_f1) / 2`（严格列）。
- 展示：主列为 **Few-shot** 标量；未跑 Few-shot 时回退 Zero-shot；括号内 ↑ 为相对同任务 Zero-shot 的差值。

### 2.2 NL2SQL `nl2sql`

| 字段 | 含义 |
|------|------|
| `valid_sql_rate` | 合法 / 可执行 SQL 比例 |
| `exec_accuracy` | 执行结果与金标一致率（`no_exec` 时可为空） |
| `exact_match` | 与金标 SQL 字符串完全一致比例 |
| `avg_gen_time_s` | 该场景平均生成耗时（秒） |

**报告标量（「NL2SQL(30%)」列）**

- 当 `exec_accuracy` 有值：`0.6×exec_accuracy + 0.3×valid_sql_rate + 0.1×exact_match`
- 否则：`0.7×valid_sql_rate + 0.3×exact_match`

其他 JSON 字段（如 `exec_accuracy_on_both_ok`）**不进入**报告加权列，仅供分析。

### 2.3 RAG `rag`

| 字段 | 含义 |
|------|------|
| `faithfulness_avg` | 忠实度样本均值 |
| `relevance_avg` | 相关性样本均值 |
| `rouge_l_avg` | ROUGE-L 均值（无参考时可空，加权时按 0） |
| `avg_gen_time_s` | 该场景平均生成耗时（秒） |

**报告标量（「RAG(25%)」列）**

- 公式：`0.5×faithfulness_avg + 0.4×relevance_avg + 0.1×(rouge_l_avg 或 0)`

---

## 3. Prompt 可塑性（能力综合 10%）

对分类、NL2SQL、RAG 各算 Zero-shot 标量 `zs` 与 Few-shot 标量 `fs`（即上节「报告标量」）。

- 单任务可塑性：`clip((fs − zs) / (1 − zs + ε), 0, 1)`，其中 `ε = 1e-9`（与 `report.py` 一致）。
- 报告：仅 **同时具备** 该任务 ZS 与 FS 指标时参与；再对参与任务**算术平均**。

---

## 4. 第四章（权重 15%，即满分 0.15 分）

| 项 | 规则 |
|----|------|
| 效率分 | `0.5 × 1`（benchmark 子分恒为 1）+ `0.5 ×` 三任务耗时门控（0 或 1） |
| 耗时门控 | 分类、NL2SQL、RAG 在 **优先 Few-shot、否则 Zero-shot** 下须均有 `avg_gen_time_s`；三项秒数**相加** ≤10s 记 1，否则或缺数据记 0 |
| 工程分 | 固定 1 |
| 第四章综合 | `0.15 × (0.6 × 效率分 + 0.4 × 工程分)` |
| Benchmark JSON | TTFT、Token/s、显存、框架与量化等：**仅第四章表展示**，**不参与**上式效率分 |

---

## 5. 雷达图（展示口径）

与报告可塑性、第四章的细微差别见 `utils/radar_plots.py` 脚注。

| 轴 | 含义 |
|----|------|
| 第 1～3 维 | 与报告三场景标量一致（ZS 图用 zeroshot，FS 图用 fewshot） |
| 第 4 维 | 雷达专用：三章 (FS−ZS) 有符号差均值映射到 [0,1]，**不同于**报告可塑性公式 |
| 第 5 维 | 一半为同图相对速度（对三任务耗时和取 ln(1+·) 后 min-max），一半为第四章归一 |

---

## 6. 相关入口

| 用途 | 路径 |
|------|------|
| 报告 | `utils/report.py` |
| 雷达 | `utils/radar_plots.py` |
| 单次评测 | `run_eval.py` |
| 从 summary 重生成报告 | `scripts/regenerate_report.py` |
