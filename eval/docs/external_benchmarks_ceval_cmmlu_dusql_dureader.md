# 对外对标：C-Eval、CMMLU、DuSQL、DuReader-Retrieval 测评说明

本文档说明四个常见**中文/检索/SQL**公开基准的任务形态、指标含义与业界常用跑法，便于与当前仓库内「甄甄」自建评测（分类 / NL2SQL / RAG + 自研 benchmark）对照，**不涉及**在本仓库内一键复现的脚本（需单独拉数据与评测框架）。

---

## 总览

| 基准 | 类型 | 主要测什么 | 典型主指标 |
|------|------|------------|------------|
| **C-Eval** | 中文多学科选择题 | 知识与推理（含中学到大学难度） | **Accuracy**（按学科/大类/Overall/Hard 子集） |
| **CMMLU** | 中文大规模多任务选择题 | 知识 + 中国语境相关科目 | **Accuracy**（常报 0-shot / 5-shot） |
| **DuSQL** | 中文跨域 Text-to-SQL | 自然语言 → SQL（需真实库执行） | **Exact Match (EM)**、**Execution Accuracy** 等 |
| **DuReader-Retrieval** | 中文段落检索 | Query–Passage 相关性（检索排序） | **Recall@K**、**MRR**、**nDCG** 等 |

---

## 1. C-Eval

### 1.1 是什么

- **C-Eval**：面向基础模型的**中文多层级、多学科**评测套件（NeurIPS 2023）。
- 规模量级（以官方/论文为准）：约 **1.3 万+** 道选择题，覆盖 **52 个学科**，并划分难度层级。
- 题目形式为 **单项选择题**（通常四个选项 A–D），模型需选出正确选项。

### 1.2 怎么评

- **核心指标**：**准确率（Accuracy）**，即选对题数 / 总题数。
- **常见报告维度**：
  - **按学科**：每门课单独 accuracy；
  - **按大类**：如 STEM / 社科 / 人文等聚合；
  - **Overall**：全量平均；
  - **C-Eval Hard**：高难度子集（如高等数学、概率统计、大学物理等若干门课）单独平均，用于区分顶尖模型。
- **常见设定**：
  - **Zero-shot**：无示例直接作答；
  - **5-shot**：每科或每题类给 5 个示例再作答（具体拼接方式依实现而定）。

### 1.3 怎么做测评（工程上）

- **官方站点**：<https://cevalbenchmark.com/> — 可上传预测结果 JSON，由平台计算 accuracy（适合 leaderboard 对齐）。
- **开源仓库**：如 **HKUST-NLP / ceval**（`hkust-nlp/ceval`）提供数据与评测脚本说明。
- **集成框架**：**OpenCompass**、**lm-evaluation-harness** 等常内置 C-Eval 配置；选择题多配合 **答案抽取/后处理**（例如从生成文本中取选项字母）再算 accuracy。

### 1.4 与自建评测的差异

- C-Eval 是**标准化、跨模型可比**的知识类选择题；与你们「政策/库表二分类（A/F）」**任务形态不同**，不宜直接数值对比，适合作为**能力侧补充**。

---

## 2. CMMLU

### 2.1 是什么

- **CMMLU**（Chinese Massive Multi-task Language Understanding）：中文 **MMLU 风格**的大规模多任务理解评测（ACL 2024 Findings）。
- 覆盖 **60+ 学科**，题目量约 **1.1 万+**（以官方仓库为准），强调**中文语境与中国相关科目**（如驾考、公务员、中国文学等）。
- 形式为 **四选一选择题（A–D）**。

### 2.2 怎么评

- **主指标**：**Accuracy**（全量或分科）。
- 文献与榜单中常见并列报告 **0-shot** 与 **5-shot**（与 C-Eval 类似，依赖 prompt 模板与后处理是否一致）。

### 2.3 怎么做测评（工程上）

- **数据与说明**：`haonan-li/CMMLU`（GitHub）。
- **集成**：OpenCompass、EvalScope、lm-evaluation-harness 等常有 CMMLU 配置；需统一 **prompt、温度、是否 cot、选项顺序** 等，否则横向对比会漂。

### 2.4 与 C-Eval 的关系

- 二者均为**中文选择题知识评测**，学科划分与题库不同；对外汇报常**同时报** C-Eval + CMMLU 以覆盖不同出题方与偏置。

---

## 3. DuSQL

### 3.1 是什么

- **DuSQL**：百度等提出的**大规模中文跨域 Text-to-SQL** 数据集（**EMNLP 2020**）。
- 规模（论文描述）：**200 个数据库、800+ 表、2 万+ 问答-SQL 对**量级；强调**跨域**与**贴近应用**的中文问法。

### 3.2 怎么评

Text-to-SQL 领域通用做法（DuSQL 论文中与基线对比时亦采用同类思路）：

1. **Exact Match（EM）**  
   - 预测 SQL 与参考答案在**规范化**（归一化别名、排序等）后是否**字符串一致**（或 token 级一致）。  
   - 缺点：语义等价但写法不同会判错。

2. **Execution Accuracy（EX）**  
   - 在**给定数据库**上执行预测 SQL 与参考 SQL，比较**查询结果**是否一致（或等价）。  
   - 更贴近「是否答对问题」，依赖执行环境与数据快照一致。

具体实现细节（是否去重、NULL 处理、ORDER BY 是否忽略等）**以官方发布或复现脚本为准**；复现时应对齐 **Spider 系评估工具**或论文附录。

### 3.3 怎么做测评（工程上）

- 需下载 **DuSQL 发布包**（库文件 + 标注 SQL + 划分）。
- 流程概览：**模型生成 SQL → 连接对应 SQLite/MySQL → 执行 → 算 EM/EX**。
- 与你们自建 NL2SQL 的差异：DuSQL **固定题库与固定库结构**；你们评测可能接**业务 MySQL** 与自造数据，**指标定义可对齐 EX，但数据集不可直接等同**。

---

## 4. DuReader-Retrieval

### 4.1 是什么

- **DuReader-Retrieval**（EMNLP 2022）：**大规模中文段落检索**基准，数据来自**真实搜索场景**。
- 规模量级（论文）：**9 万+ query**，**数百万级**不重复 passage；并含 **域外测试集**、**跨语种（翻译 query）** 等设置。
- 任务本质是：**给定 query，从候选 passage 集合中排序/召回相关文档**，而非让生成模型直接写答案。

### 4.2 怎么评

检索任务**不**用「生成准确率」，而用**排序质量**：

- **Recall@K（R@K）**：相关文档是否出现在 Top-K；
- **MRR（Mean Reciprocal Rank）**：首个相关结果名次的倒数平均；
- **nDCG@K**：考虑多相关文档与位置权重的增益。

具体 K 的取值、相关性二值/多档定义、是否去重等**以官方评测脚本 / 比赛说明为准**。百度 **AI Studio** 曾办相关检索竞赛，可对照榜单规则。

### 4.3 怎么做测评（工程上）

- 仓库路径：**`baidu/DuReader`** 下 **`DuReader-Retrieval`** 子目录（数据格式、划分、评测脚本）。
- 典型流程：**双塔/交互式检索模型**对 query–passage 打分 → 排序 → 用 qrels 算 R@K / MRR / nDCG。
- 与你们 **RAG 评测**的差异：DuReader-Retrieval 评的是**检索器**；你们 RAG 若评的是**端到端生成**（faithfulness、ROUGE 等），指标**不在同一维度**；若要对标，需单独训/评一个 **Retriever** 在 DuReader-Retrieval 上跑官方指标。

---

## 5. 对外汇报时的建议

1. **四者并列**：分别对应 **通识选择（C-Eval / CMMLU）**、**SQL（DuSQL）**、**检索（DuReader-Retrieval）**，与业务自建 NL2SQL/RAG **互补**。  
2. **固定实验协议**：模型版本、精度（FP16/BF16/INT4）、prompt、shot 数、是否 CoT、随机种子写清，便于复现。  
3. **优先使用官方或 OpenCompass 等广泛采用的配置**，减少「自改模板导致虚高/虚低」。  
4. **本仓库甄甄评测**：继续用于**业务场景与报告**；对外对标用本文四条基准时，建议在报告中**分节表述**，避免把 C-Eval accuracy 与自建分类 accuracy 混为一谈。

---

## 6. 参考链接（便于进一步查阅）

- C-Eval 官网：<https://cevalbenchmark.com/>  
- CMMLU 仓库：<https://github.com/haonan-li/CMMLU>  
- DuSQL 论文入口：ACL Anthology *DuSQL: A Large-Scale and Pragmatic Chinese Text-to-SQL Dataset*（EMNLP 2020）  
- DuReader-Retrieval 论文：arXiv:2203.10232；数据：<https://github.com/baidu/DuReader/tree/master/DuReader-Retrieval>  
- 集成评测框架示例：<https://github.com/open-compass/opencompass>  

*文档根据公开资料整理，具体数值与脚本以各仓库最新 README 及论文版本为准。*
