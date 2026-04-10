# 四模型完整指标评价体系（基于当前代码）

本文从代码实现出发，梳理当前四个核心候选模型的完整评价体系与计算口径：

- `qwen3-8b-instruct`
- `llama3.1-8b-instruct`
- `glm-4-9b-chat`
- `chatglm2-6b`

对应代码入口与核心实现：

- 评测入口：`run_eval.py`
- 分任务评测：`evaluators/classification_eval.py`、`evaluators/nl2sql_eval.py`、`evaluators/rag_eval.py`
- 综合汇总：`utils/report.py`
- RAG 检索层离线指标：`scripts/compute_rag_retrieval_metrics.py`、`utils/retrieval_metrics.py`
- 四模型对比图口径：`scripts/plot_seed42_four_model_radar.py`

---

## 1. 评测对象与总体框架

## 1.1 模型集合

主入口 `run_eval.py` 中的候选模型列表为：

- `chatglm2-6b`
- `qwen3-8b-instruct`
- `llama3.1-8b-instruct`
- `glm-4-9b-chat`
- `deepseek-v2-lite`
- `deepseek-v2-lite-chat`

当前“四模型对比”脚本固定使用前四个模型（见 `scripts/plot_seed42_four_model_radar.py` 的 `DEFAULT_MODELS`）。

## 1.2 任务集合

评测任务固定三类：

- `classification`（问题分类路由）
- `nl2sql`（自然语言到 SQL）
- `rag`（政策问答）

每个任务支持两种提示模式：

- `zeroshot`
- `fewshot`

默认 `--mode both` 会同时跑两种模式。

## 1.3 输出层级

单次运行会产生：

- 单模型完整 JSON：`results/by_model/<模型名>/<可选别名>/<run_id>.json`
- 单模型汇总 JSON：`results/by_model/<模型名>/<可选别名>/<run_id>_summary.json`
- 单模型 Markdown 报告：`results/by_model/<模型名>/<可选别名>/<run_id>_report.md`

`summary` 是后续对比和综合加权的关键输入。

---

## 2. 分任务原子指标体系

## 2.1 分类任务（`classification`）

实现：`evaluators/classification_eval.py`

### 2.1.1 标签与解析规则

- 金标标签：`A` / `F`
- 严格解析 `pred_strict`：仅接受明确的 `A/F` 输出（含中文语境下的边界匹配）
- 宽松解析 `pred_lenient`：在严格失败时做关键词回退（如“SQL/数据”偏 `A`，“政策/法规”偏 `F`）

### 2.1.2 主指标（用于综合评分）

- `accuracy`（严格）
- `macro_f1`（严格）

二者构成分类子分：

`classification_score = (accuracy + macro_f1) / 2`

### 2.1.3 辅助指标（诊断）

- `accuracy_lenient`
- `macro_f1_lenient`
- `per_class`（A/F 的 precision/recall/f1）
- `n_unknown`（严格解析失败数）
- `avg_gen_time_s`（单样本平均生成耗时）

> 说明：报告明确以严格口径为主，宽松口径仅作对照，防止关键词回退导致虚高。

---

## 2.2 NL2SQL 任务（`nl2sql`）

实现：`evaluators/nl2sql_eval.py`

### 2.2.1 SQL 提取与合法性

- 先去除思考块（`think/reasoning/analysis`）
- 优先提取最后一个可用 SQL 代码块
- 无代码块时提取最后一条 `SELECT/WITH` 语句
- 仅允许 `SELECT` 或 `WITH` 进入执行路径

### 2.2.2 原子指标

- `valid_sql_rate`：预测 SQL 语法与类型合法比例
- `exact_match`：归一化 SQL 文本后与金标完全一致比例
- `exec_accuracy`：执行结果集一致率（multiset 比较，考虑重复行）

另外还有执行稳定性诊断指标：

- `exec_accuracy_on_both_ok`：仅在“预测与金标都执行成功”的子集上统计 EX
- `exec_pred_ok_rate`：预测 SQL 可执行率
- `exec_ref_ok_rate`：金标 SQL 可执行率
- `no_exec_mode`：是否跳过执行（没库或 `--no-exec`）
- `avg_gen_time_s`

### 2.2.3 用于综合评分的 NL2SQL 子分

在 `utils/report.py` 中：

- 若有 `exec_accuracy`：
  - `nl2sql_score = 0.6*exec_accuracy + 0.3*valid_sql_rate + 0.1*exact_match`
- 若无执行口径（`exec_accuracy is None`）：
  - `nl2sql_score = 0.7*valid_sql_rate + 0.3*exact_match`

---

## 2.3 RAG 任务（`rag`）

实现：`evaluators/rag_eval.py`

### 2.3.1 上下文来源优先级

检索/上下文构建顺序：

1. 向量检索（由 `config/rag_retrieval.json` 的 `mode` 决定）  
   `faiss` / `qdrant` / `milvus` / `weaviate` / `pgvector` / `chroma`
2. `policy_ids + MySQL`（`db`）
3. 样本内 `context_chunks`（`json` 或 `json_fallback`）

### 2.3.2 生成质量原子指标

- `faithfulness_avg`：答案句子与上下文字符 2-gram 支撑比例的平均
- `relevance_avg`：问题与答案 2/3-gram 覆盖比例
- `rouge_l_avg`：若有 `ref_answer`，计算字符级 ROUGE-L 平均

记录级还输出：

- `context_source`
- `retrieval_meta`
- `refusal_markers_present`
- `avg_gen_time_s`

### 2.3.3 用于综合评分的 RAG 子分

`rag_score = 0.5*faithfulness_avg + 0.4*relevance_avg + 0.1*rouge_l_avg`

若 `rouge_l_avg` 缺失，按 0 参与该项（代码中 `None -> 0`）。

---

## 2.4 RAG 检索层离线指标（补充评价轴）

实现：`scripts/compute_rag_retrieval_metrics.py` + `utils/retrieval_metrics.py`

该部分不重新跑模型，仅基于历史 `details` 的 `retrieval_meta` 计算。

### 2.4.1 金标定义

- `policy_id`；若无则用 `policy_ids[0]`

### 2.4.2 统计对象过滤

仅统计 `context_source` 为以下值且 `retrieval_meta` 非空的行：

- `faiss`、`qdrant`、`milvus`、`weaviate`、`pgvector`、`chroma`

`db/json/json_fallback` 等行会被跳过。

### 2.4.3 指标定义

对每个 `K`（默认 `1,5,10`）：

- `hit@K`：Top-K 是否命中金标 policy（0/1 后求均值）
- `precision@K`：Top-K 命中数 / K
- `mrr`：首个命中位置倒数（1/rank）

这些检索层指标可与 RAG 生成质量指标组合使用，用于区分“检索问题”与“生成问题”。

---

## 3. Prompt 可塑性指标

实现：`utils/report.py::_prompt_plasticity`

定义：Few-shot 相对 Zero-shot 的可提升空间归一化

`plasticity = clamp((fewshot_score - zeroshot_score) / (1 - zeroshot_score), 0, 1)`

对分类/NL2SQL/RAG 三任务各算一个（仅当两种模式都存在），再取平均作为：

- `Prompt可塑性(10%)`

---

## 4. 综合加权评分体系（最终 1.0）

实现：`utils/report.py`

## 4.1 能力综合（85%）

三任务主分 + 可塑性：

- 分类：20%
- NL2SQL：30%
- RAG：25%
- Prompt可塑性：10%

公式：

`ability = 0.20*cls + 0.30*sql + 0.25*rag + 0.10*plasticity`

其中 `cls/sql/rag` 默认取 few-shot；若缺 few-shot，回退到 zero-shot（避免缺失直接算 0）。

## 4.2 第四章综合（15%）

最大值固定 `0.15`，由“效率 + 工程”组成：

- `CH4_COMBINED_MAX = 0.15`
- `CH4_EFFICIENCY_WEIGHT = 0.60`
- `CH4_ENGINEERING_WEIGHT = 0.40`
- `CH4_ENGINEERING_SCORE_FIXED = 1.0`

效率分：

- 一半来自 benchmark 子分（固定为 `1.0`）
- 一半来自三任务 `avg_gen_time_s` 合计门控：
  - 优先 few-shot 三任务合计；若无则 zero-shot 合计
  - 合计 `<= 10s` 记 1，否则 0（缺数据也记 0）

即：

- `efficiency = 0.5*1.0 + 0.5*time_gate`
- `ch4 = 0.15 * (0.60*efficiency + 0.40*1.0)`

## 4.3 最终分

`final_score = ability + ch4`

最终满分为 1.0。

---

## 5. 四模型对比时的统一口径

## 5.1 模型集合固定

`scripts/plot_seed42_four_model_radar.py` 默认使用：

- `qwen3-8b-instruct`
- `llama3.1-8b-instruct`
- `glm-4-9b-chat`
- `chatglm2-6b`

## 5.2 数据来源固定

脚本会从 `results/by_model/<模型>/seed42/` 中各取“最新” `*_summary.json` 合并出对比图。

因此四模型横向比较时，建议统一：

- 同一数据子集（如统一 `seed42`）
- 同一 `--mode`（建议 both）
- 同一是否执行 NL2SQL（`--no-exec` 要一致）
- 同一 RAG 检索配置（`mode/chunks_json/embedding_model/top_k`）

## 5.3 必看报告字段

每个模型建议同时看三层：

1. `能力综合(85%)` 与 `最终得分(1.0)`（排序主依据）
2. 三任务主分（定位能力短板）
3. 诊断指标（如 `n_unknown`、`exec_pred_ok_rate`、`context_source`、`retrieval_meta`）

---

## 6. 结果解读建议（实践版）

- 若 `NL2SQL exact_match` 低但 `exec_accuracy` 高：说明表达差异大但可执行结果正确，优先优化 prompt 输出规范而非模型本体。
- 若 `RAG relevance` 高但 `faithfulness` 低：多为“答到题但证据支撑弱”，先查检索 chunk 质量与引用约束。
- 若 `RAG 检索 hit@K` 低且 `context_source` 多为 `json/db`：说明向量检索链路未稳定启用，生成指标不能直接代表检索能力。
- 若 few-shot 提升显著（可塑性高）：该模型更适合通过提示工程持续榨取性能。
- 若总分接近：优先对比第四章与 `avg_gen_time_s`、显存、部署兼容，做工程侧决策。

---

## 7. 复现建议命令（四模型）

在 `codes/eval` 下可用：

```bash
python run_eval.py --model chatglm2-6b --task all --mode both --export-sample-dir data/seed42 --by-model-subdir seed42
python run_eval.py --model qwen3-8b-instruct --task all --mode both --export-sample-dir data/seed42 --by-model-subdir seed42
python run_eval.py --model llama3.1-8b-instruct --task all --mode both --export-sample-dir data/seed42 --by-model-subdir seed42
python run_eval.py --model glm-4-9b-chat --task all --mode both --export-sample-dir data/seed42 --by-model-subdir seed42
```

补充 RAG 检索层指标（示例）：

```bash
python scripts/compute_rag_retrieval_metrics.py results/by_model/qwen3-8b-instruct/seed42/<run_id>_summary.json --mode both --rag-json data/seed42/rag.json
```

生成四模型雷达图：

```bash
python scripts/plot_seed42_four_model_radar.py --out-dir results/seed42_4model_compare
```


