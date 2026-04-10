# 评测指标计算方式总览

本文汇总 `codes/eval` 中**所有与打分、汇总相关的指标**：各场景 evaluator 的原始指标、报告中的加权综合分、以及通用字段。实现分散在对应 Python 文件中，下文给出定义与公式。

---

## 1. 通用字段

### 1.1 `avg_gen_time_s`

- **定义**：当前任务、当前模式下，模型对每条样本生成回复的耗时（秒）的**算术平均**。
- **实现**：`model.generate_batch` 返回的 `gen_times` 逐条计时后 `sum / len`。
- **注意**：本地 HF 批推理时，同一 micro-batch 内各样本**均分**该批 wall time。

### 1.2 抽样元信息 `sampling`

- 当使用 `--max-samples` 且实际发生下采样时，结果中可能含 `sampling`：`full_n`、`used_n`、`subsampled`、`seed`。
- **规则**：`utils/subsample.maybe_subsample` 用 `random.Random(seed).sample` **无放回**抽取；若 `max_samples` 为空、≤0 或不少于全集，则全量、`subsampled=false`。

---

## 2. 场景 A：问题分类（`evaluators/classification_eval.py`）

标签空间：`A`（库表/SQL）、`F`（政策/法规）。金标来自数据字段 `label`。

### 2.1 预测解析

- **严格解析 `pred_strict`**（**主指标依据**）  
  - 整段去空白后若仅为 `A` 或 `F`，取该字母。  
  - 否则从**最后一行**起向上找：整行（去尾部标点）为 `A`/`F`，或匹配 `^([AF])[。.．…\s]*$`。  
  - 再否则用正则 `(?<![A-Z])([AF])(?![A-Z])` 在**大写化全文**上找所有匹配，取**最后一次**匹配的字母（避免 `\b` 在中文紧贴下失效）。  
  - 无法解析则为 `UNKNOWN`。

- **宽松解析 `pred_lenient`**（**仅对照**）  
  - 若严格已得 `A`/`F` 则不变。  
  - 否则若原文含「库表」「SQL」「数据」等则判 `A`；含「政策」「法规」「规定」等则判 `F`；否则 `UNKNOWN`。

### 2.2 单类指标（对 `y_true` / `y_pred` 列表）

对标签集合 `{A, F}` 中每一类 `lbl`：

- \( \text{TP}_{lbl} \)：真实与预测均为 `lbl` 的条数。  
- \( \text{FP}_{lbl} \)：预测为 `lbl` 但真实不是。  
- \( \text{FN}_{lbl} \)：真实为 `lbl` 但预测不是。

\[
\text{precision}_{lbl} = \frac{\text{TP}_{lbl}}{\text{TP}_{lbl}+\text{FP}_{lbl}},\quad
\text{recall}_{lbl} = \frac{\text{TP}_{lbl}}{\text{TP}_{lbl}+\text{FN}_{lbl}}
\]

\[
F1_{lbl} = \frac{2\cdot \text{precision}_{lbl}\cdot \text{recall}_{lbl}}{\text{precision}_{lbl}+\text{recall}_{lbl}}
\quad(\text{分母为 0 时 } F1_{lbl}=0)
\]

- **`macro_f1`**：\( (\,F1_A + F1_F\,) / 2 \)。  
- **`accuracy`**：预测与金标完全一致的样本数 / `n_samples`。  
- **`per_class`**：各类的 precision / recall / f1。  
- **`n_unknown`**：`pred_strict == "UNKNOWN"` 的条数。

### 2.3 输出中的主指标与对照

- **`accuracy` / `macro_f1` / `per_class` / `n_unknown`**：基于**严格**解析。  
- **`accuracy_lenient` / `macro_f1_lenient`**：将 `y_pred` 换为宽松解析再算同样公式。

---

## 3. 场景 B：NL2SQL（`evaluators/nl2sql_eval.py`）

### 3.1 SQL 抽取与合法性

- 先从模型输出中去掉常见思考/推理包裹段（代码中为 `think`、`reasoning`、`analysis` 等标签对），再抽取 SQL：  
  - 优先 **最后一个** 能通过「只读 + 可解析」检查的带 `sql` 语言标记的 fenced 代码块；  
  - 否则从后往前找形如 `(SELECT|WITH)...;` 的片段，要求 `_is_valid_sql`；  
  - 再否则取首个 `SELECT`/`WITH` 起的片段并补分号。
- **`valid`**（每条）：`pred_sql` 以 `SELECT` 或 `WITH` 开头，且 `sqlparse` 解析后语句中含 DML 类 keyword。

### 3.2 SQL 规范化（用于 exact match）

- `sqlparse.format`：关键字大写、标识符小写、去注释，再压缩空白为单空格。

### 3.3 执行与结果比较

- 仅允许只读形态进入执行路径；使用 SQLAlchemy 在 `db_url` 上执行 `SELECT`。  
- **行签名**：每行元组内各列转 `str` 后 `strip`，`None` 保持为 `None`。  
- **多集合相等**：对预测结果集与参考结果集的行签名用 `Counter` 计数，两 Counter 相等则 **`exec_acc` 为 true**（**重复行敏感**）。  
- 参考结果：若样本含 **`gold_rows`** 则直接用；否则执行 **`gold_sql`**。

### 3.4 聚合指标（分母均为 `n_samples`，除非另说明）

| 字段 | 计算 |
|------|------|
| `valid_sql_rate` | `valid` 为真的样本数 / `n_samples` |
| `exact_match` | 规范化后 `pred_sql` 与 `gold_sql` 字符串相同（无 `gold_sql` 时该条不计为 em）的样本数 / `n_samples` |
| `exec_accuracy` | `no_exec` 或未配置库时为 `null`；否则 **`exec_acc` 为真的样本数 / `n_samples`** |
| `exec_pred_ok_rate` | 预测 SQL 合法且执行无异常的样本数 / `n_samples` |
| `exec_ref_ok_rate` | 金标参考可用的样本数 / `n_samples`（有 `gold_rows` 或 `gold_sql` 执行成功） |
| `exec_accuracy_on_both_ok` | 仅在「金标可用且预测执行成功」的子集上，`exec_acc` 为真的比例；子集为空时为 `null` |
| `no_exec_mode` | `no_exec` 或未提供 `db_url` 时为 `true` |

更细的语义、示例与 FAQ 见同目录 **[`nl2sql_evaluation_metrics.md`](nl2sql_evaluation_metrics.md)**。

---

## 4. 场景 C：政策 RAG（`evaluators/rag_eval.py`）

上下文来源优先级：配置 **FAISS** → **MySQL 政策表** → 样本内 **`context_chunks`**（见该文件模块说明）。

### 4.1 `faithfulness`（单条）

- 将模型回答按 `。！？` 与换行切成句，去掉长度 ≤5 的片段。  
- 若无有效句子：**1.0**。  
- 否则将所有 `context_chunks` 拼为 `full_context`。对每句计算**二字串（字符 bigram）**集合与上下文的交集大小；若  
  `|交集| / max(|句子的 bigram 数|, 1) > 0.3`  
  则该句记为「被支持」。  
- **得分** = 被支持句数 / 句子总数，四舍五入到 4 位小数。

### 4.2 `relevance`（单条）

- 问题与回答分别取 **2-gram 与 3-gram** 的字符 n-gram **集合并集**。  
- 若问题侧 n-gram 集为空：**0**。  
- 否则 **得分** = `|问 ∩ 答| / |问|`，4 位小数。

### 4.3 `rouge_l`（单条，可选）

- 若样本无 **`ref_answer`**：该条 `rouge_l` 为 `null`，**不参与** `rouge_l_avg`。  
- 在**整段字符序列**上求最长公共子序列长度 `LCS`。  
  - \(P = \text{LCS} / |\text{预测}|\)，\(R = \text{LCS} / |\text{参考}|\)  
  - **F1** = \(2PR/(P+R)\)，预测或参考为空则 0。

### 4.4 `refusal_markers_present`（单条）

- 布尔：回答中是否出现固定短语子串（如「未包含」「无法找到」「文档中没有」「参考文档中未」）。**不参与**下方平均值字段。

### 4.5 聚合

- **`faithfulness_avg`**、`**relevance_avg**`：对所有样本的对应分数算术平均。  
- **`rouge_l_avg`**：仅对 `rouge_l` 非 `null` 的样本算术平均；若全无参考答案则为 `null`。

### 4.6 离线检索指标（Hit@K / Precision@K / MRR）

评测产物里每条向量检索样本带有 `retrieval_meta`（含 `rank`、`policy_id`、`score` 等；`context_source` 为 **`faiss`**、**`qdrant`**、**`milvus`**、**`weaviate`**、**`pgvector`** 或 **`chroma`**）。在**不重新推理**的前提下，可用数据侧 `rag.json` 的 `policy_id`（或 `policy_ids` 首项）作为金标，与 `*_summary.json` 的 `rag.<mode>.metrics.details` 或 `generations/rag.json` 的 `items` 对齐后计算：

- **Hit@K**、**Precision@K**、**MRR**（定义见脚本内注释）。

实现与用法：**`scripts/compute_rag_retrieval_metrics.py`**。仅 `context_source` 为 **`faiss`**、**`qdrant`**、**`milvus`**、**`weaviate`**、**`pgvector`** 或 **`chroma`** 且 `retrieval_meta` 非空时计入；`json` / `db` 跳过。

**多 embedding 离线对照**（不跑 LLM）：对 ``<models>/embedding/<模型名>/`` 下各权重，用同一份 `policy_chunks.json` 重建 FAISS 后，在同一 `rag.json` 上算上述指标；见 **`scripts/benchmark_embedding_retrieval.py`**（路径约定见 `utils/model_paths.embedding_models_hub`）。

---

## 5. 报告中的场景标量分与最终得分（`utils/report.py`）

报告第一章表格中的「分类 / NL2SQL / RAG」列，并非原始 accuracy 本身，而是先把**单次模式**下的 metrics 压成 **0～1 标量** `score`，再展示 Few-shot 侧分数及相对 Zero-shot 的差值（实现见 `_fmt_task_cell`）。

### 5.1 分类场景标量

\[
s_{\text{cls}} = \frac{\text{accuracy} + \text{macro\_f1}}{2}
\]

（使用**严格**解析对应的 `accuracy` / `macro_f1`。）

### 5.2 NL2SQL 场景标量

- 若 **`exec_accuracy` 不为 null**（已开执行且可算）：

\[
s_{\text{sql}} = 0.6 \cdot \text{exec\_accuracy} + 0.3 \cdot \text{valid\_sql\_rate} + 0.1 \cdot \text{exact\_match}
\]

- 否则（如 `no_exec`）：

\[
s_{\text{sql}} = 0.7 \cdot \text{valid\_sql\_rate} + 0.3 \cdot \text{exact\_match}
\]

### 5.3 RAG 场景标量

\[
s_{\text{rag}} = 0.5 \cdot \text{faithfulness\_avg} + 0.4 \cdot \text{relevance\_avg} + 0.1 \cdot (\text{rouge\_l\_avg} \text{ 缺失则按 } 0)
\]

### 5.4 Prompt 可塑性（每个场景）

在同时存在 Zero-shot 与 Few-shot 结果时，对同一 `score_fn`：

\[
\text{plasticity} = \text{clip}\left( \frac{s_{\text{fs}} - s_{\text{zs}}}{1 - s_{\text{zs}} + 10^{-9}},\ 0,\ 1 \right)
\]

其中 `clip` 到 \([0,1]\)。三场景可塑性有则取平均，得到报告中的「平均可塑性」。

若未跑 Few-shot，报告用 Zero-shot 指标**回退**代替 Few-shot，避免空指标当 0 分（`_effective_fs_metrics`）。

### 5.5 能力综合与最终得分

- **权重**（`WEIGHTS`）：分类 **0.20**，NL2SQL **0.30**，RAG **0.25**；可塑性 **0.10**。  

\[
\text{能力综合} = 0.20\, s_{\text{cls,fs}} + 0.30\, s_{\text{sql,fs}} + 0.25\, s_{\text{rag,fs}} + 0.10 \cdot \overline{\text{plasticity}}
\]

（此处 \(s_{\cdot,\text{fs}}\) 为上一节标量在 Few-shot 侧的值，或回退后的有效值。）

- **第四章综合**（固定）：效率分、工程分均为 **1.0**，按 `0.6` / `0.4` 加权后乘以 **`CH4_COMBINED_MAX` = 0.15**，得到常数 **0.15**（各模型相同）。**不按** TTFT、Token/s 等 benchmark 读数自动算分。

\[
\text{最终得分} = \text{能力综合} + 0.15
\]

理论满分 **1.0**（能力综合上限约 **0.85** + **0.15**）。

---

## 6. 相关脚本中的指标（补充）

- **`scripts/benchmark_inference.py`**：产出供 `--benchmark-json` 合并进报告的推理侧读数（如 TTFT、decode tokens/s、显存等）；**不参与**上述 `s_cls` / `s_sql` / `s_rag` 计算。  
- **`utils/radar_plots.py` / `scripts/plot_seed42_four_model_radar.py`**：雷达图轴通常来自各场景已算好的指标或报告用标量，以脚本内映射为准。

---

## 7. 实现索引

| 内容 | 文件 |
|------|------|
| 分类 | `evaluators/classification_eval.py` |
| NL2SQL | `evaluators/nl2sql_eval.py` |
| RAG | `evaluators/rag_eval.py` |
| 报告加权与最终得分 | `utils/report.py` |
| 抽样 | `utils/subsample.py` |

---

*文档随代码维护；若与实现不一致，以对应 `.py` 为准。*
