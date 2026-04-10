# 评测数据中金标（参考答案）生成说明

本文概括当前 **`scripts/generate_all_eval_data.py`** 生成的三类数据里，**金标字段**如何产生、性质如何。实现以仓库内代码为准。

---

## 1. 总览

| 数据集 | 金标字段 | 性质 |
|--------|----------|------|
| `classification.json` | `label`（`A` / `F`） | **规则赋值**，非模型生成 |
| `nl2sql.json` | `gold_sql`（及可选 `gold_rows`） | **模板 + 参数**确定性生成，对齐线库表结构 |
| `rag.json` | `ref_answer` | **启发式**从固定上下文摘句；离题题为 `null` |

**数据源**：政策侧统一来自 `agents/vector_index_policy_unzipped/vector_index_policy/policy_chunks.json`（按 `policy_id` 排序拼接正文，单政策约 **8 万字符**封顶）。

**与 FAISS**：生成阶段 **不使用** `policy.faiss`；仅使用 `policy_chunks.json` 中的文本与元数据。评测时若 `rag_retrieval.json` 为 `mode=faiss`，模型所见上下文可能来自检索，与 JSON 内 `context_chunks` / `ref_answer` 的对齐关系需单独理解（见 README / RAG 评测说明）。

**勿与 `top_k` 混淆**：`config/rag_retrieval.json` 里的 **`top_k`（如 5）** 仅作用于 **评测时 FAISS 检索**返回几条索引 chunk；**数据生成**里 `_pack_context_chunks` 的 **`max_chunks=4`（离题为 2）** 是把**本地大窗**压成几条写入 `rag.json`，两处在不同流程、**数值互不约束**。

---

## 2. 分类（`classification.json`）

### 2.1 金标是什么

- 每条样本仅有 **`label`**：`A`（库表 / 结构化查询类）或 `F`（政策法规文本类）。
- **`difficulty`**（`easy` / `medium` / `hard`）由模板池内预设，随题型槽位带出。

### 2.2 如何生成

- **A 类**：问法来自固定问题模板 + 随样本变化的参数（年份、机构、Top-N、金额阈值、采购方式、季度等），**人工设计规则下**一律标为 `A`，`detail_url` 为 `null`。
- **F 类**：问法为「政策标题 + 固定政策理解类问句模板」，**一律标为 `F`**，`detail_url` 取该政策在 chunks 中出现的链接（若有）。

**结论**：分类金标是 **出题规则直接指定的类别**，不存在单独的「文本参考答案」字段。

---

## 3. NL2SQL（`nl2sql.json`）

### 3.1 金标是什么

- **`gold_sql`**：与线库表 **`shggzy_bid_result`** 一致的可执行 SQL 字符串。
- **`gold_rows`**：当前生成脚本中恒为 **`null`**（评测可在运行时填执行结果）。
- **`note`**：题型标签（如 `COUNT + YEAR`），便于分析。

### 3.2 如何生成

- **结构**：**15 种 SQL 模板** × **80 组参数** → 共 1200 条；样本序号 `i` 拆为题型 `a = i % 15` 与参数组 `v = i // 15`。
- **schema 约定**（与 `utils/prompts.py` 一致）：
  - 项目编号：`project_no`
  - 中标方：`winner`
  - 无独立「采购方式」列：用 **`bid_content LIKE '%…%'`** 表达筛选
  - 按采购方式汇总：使用统一的 **`CASE … END`** 分桶（`_PM_CASE`），**`SELECT` 与 `GROUP BY` 使用同一 CASE 表达式**

**结论**：NL2SQL 金标为 **确定性模板 SQL**，非统计推断、非模型生成；对错评测依赖执行结果或字符串比较（见 `nl2sql_eval.py`）。

---

## 4. RAG（`rag.json`）

### 4.1 金标是什么

- **`ref_answer`**：短文本参考答案；**离题槽位**（文档中无相关答案意图）为 **`null`**。
- **`context_chunks`**：写入 JSON 的文档片段（规则切分 + 书名号式前缀装饰），用于静态评测或回退；与 `ref_answer` **同源**于同一段「原始打包片段」`raw`。

### 4.2 上下文如何固定（再生成金标的前提）

1. **政策全文 `full`**：由 `policy_chunks.json` 同 `policy_id` 的 `text` 按 `chunk_index` 拼接并截断得到。
2. **大窗口**：`_window(full, start, length)` 按字符截取；起点由题型决定（文首、`stride * k`、或 `_find_anchor_start` 关键词锚点等）。
3. **条带化**：`_pack_context_chunks` 在大窗口内按 **`。！？` 与换行** 分句，再打包为至多 **4 条**（离题干扰为 **2 条**、单条更短），控制单条长度。（此为生成脚本参数，**不是** FAISS 的 `top_k`。）
4. **装饰**：`_decorate_chunks` 为每条增加 **`《短标题》相关规定摘录：`** 等前缀（部分片段例外）。

### 4.3 `ref_answer`（启发式金标）

函数 **`_ref_from_chunks`**：

1. 将 **未装饰**的 `raw` 片段拼接，按句切分（与 `_sentences` 一致：长度大于 10 的句）。
2. **优先**选取包含下列子串之一的句子：`应当`、`不得`、`可以`、`必须`、`禁止`、`条`、`款`、`适用于`、`为了`。
3. 若此类句子 **不少于 2 句**，取 **前 2 句**；否则取 **普通句子的前 2 句**。
4. 句间用 `。` 连接，保证句末标点；全文 **最长约 420 字符**，超出截断并加 `…`。
5. 若无有效句，返回固定占位句：**「请依据所给文档片段归纳要点。」**

**性质说明**：该金标为 **规则化摘要**，用于 **ROUGE-L 等自动指标**的弱监督参考，**不等价于**人工撰写的唯一标准答案。

---

## 5. 生成后校验（`main`）

- **classification**：`question` 字段全局唯一。
- **nl2sql**：`id` 全局唯一（题干允许重复）。
- **rag**：`id` 全局唯一（题干允许重复）。

---

## 6. 维护入口

- 脚本：`eval/scripts/generate_all_eval_data.py`
- 运行：`python3 scripts/generate_all_eval_data.py`（在 `eval` 目录下）
- 抽样子集：`utils.subsample.write_sampled_data_dir`（如 `data/seed42`）

文档版本：与生成脚本同步维护；若修改 `_ref_from_chunks`、SQL 模板或分类规则，请更新本节对应段落。
