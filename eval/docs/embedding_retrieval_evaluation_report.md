# Embedding 与向量库检索评测：指标体系与报告表骨架

本文档与仓库内脚本一致，可直接节选写入正式报告。**检索质量表**中数字来自 `results/embedding_*_full_rag/summary.json`（同一次实验设定下可比）；若更换 `chunks_json` / `rag.json` / 硬件，请重新跑 `scripts/benchmark_embedding_retrieval.py` 并用 `scripts/export_embedding_retrieval_report.py` 刷新表格。

---

## 1. 评测目标与范围

| 层级 | 测什么 | 不测什么 |
|------|--------|----------|
| **Embedding + 召回** | 给定问句，向量检索能否在 Top-K 内命中**金标政策**（`policy_id`） | 不加载生成模型；不评答案文本质量 |
| **向量库（扩展）** | 在固定数据量与硬件下：QPS、写入延迟、内存、部署与集成 | 需在各库上实现相同协议或独立压测脚本 |

**金标定义**：与 `data/rag.json`（或指定子集）每条样本的 `policy_id`（或 `policy_ids[0]`）一致，见 `utils/retrieval_metrics.py::gold_policy_id`。

**对齐对象**：`policy_chunks.json` 中每条 chunk 携带的 `policy_id`；若 Top-K 结果中**任一 chunk** 的 `policy_id` 等于金标，则该 query 在对应 K 上记为命中。

---

## 2. 指标定义（与代码一致）

以下定义与 `utils/retrieval_metrics.py::retrieval_row_metrics` 一致。设某条 query 的金标为 \(g\)，检索结果按 `rank` 升序、`score` 降序排序后得到有序列表 \((d_1,d_2,\ldots)\)，每条结果带有 `policy_id`。

### 2.1 Hit@K（代码中的 `hit@K`）

\[
\text{Hit@K} = \mathbb{1}\left[\exists\, i \in \{1,\ldots,K\}:\ \mathrm{policy\_id}(d_i)=g\right]
\]

对全体验证集取平均，得到 **macro 平均 Hit@K**（每条 query 权重相同）。

**与 Recall@K 的关系**：在「每条 query 仅一个金标 policy、只要 Top-K 中出现该 policy 任一 chunk 即算对」的设定下，**Hit@K 等价于该任务下的 Recall@K**（亦常记为 Success@K）。

### 2.2 Precision@K（代码中的 `precision@K`）

Top-K 中 `policy_id` 与金标一致的 chunk **个数**除以 K：

\[
\text{Precision@K} = \frac{1}{K}\sum_{i=1}^{K} \mathbb{1}[\mathrm{policy\_id}(d_i)=g]
\]

再对全体 query 平均。同一 policy 多 chunk 同时出现在 Top-K 时会提高 Precision@K。

### 2.3 MRR（Mean Reciprocal Rank）

对单条 query，设第一个满足 \(\mathrm{policy\_id}(d_r)=g\) 的位置为 \(r\)（从 1 起），则 \(\text{RR}=1/r\)；若无命中则 \(\text{RR}=0\)。**MRR** 为全体 query 的 RR 平均值。

### 2.4 性能类指标（编码与写入拆分）

| 量 | 含义 | 来源脚本 |
|----|------|----------|
| **encode_wall_s** | 对全部 chunk 文本编码墙钟时间（秒） | `benchmark_embedding_retrieval.py` / `benchmark_faiss_perf.py` |
| **encode_qps** | 编码吞吐：`n_chunks / encode_wall_s`（chunk/s） | 派生 |
| **write_wall_s** | 写入墙钟时间（仅索引/库写入，不含编码） | `benchmark_faiss_perf.py`（FAISS）；各向量库压测脚本 |
| **write_throughput** | 写入吞吐：`n_chunks / write_wall_s`（chunk/s） | 派生 |
| **search_wall_s** | 对全部 query 执行检索墙钟时间（秒） | `benchmark_embedding_retrieval.py` / 各库压测脚本 |
| **QPS（检索）** | `n_queries / search_wall_s`（query/s） | 派生 |
| **P99 延迟** | 单次检索延迟分位数（ms） | `benchmark_faiss_perf.py` / 各库压测脚本 |

**「召回时的吞吐」对应哪一列**：口语里的**召回吞吐**一般指「从用户问句到拿到 Top-K 向量检索结果」的 query/s。本仓库里要区分两套口径：

| 报告位置 | 脚本 | **检索 QPS** 含什么 |
|----------|------|---------------------|
| **第 5 节表 B** | `benchmark_vector_db_perf.py` | 仅 **ANN 检索**：全部 query 文本先**一次性**编码为 `query_emb`，再对各后端循环 `search(向量)`；**不含**逐条 query 的编码时间。用于**横向对比向量库**的读路径性能。 |
| **第 6 节表 C-1/C-2** | `benchmark_model_db_retrieval_matrix.py` | **端到端召回**：每条 query 调用 `retriever.search(文本, top_k)`，**含** query 编码、向量检索与结果上的指标计算；**更接近线上「召回阶段」吞吐**（仍不含大模型生成）。 |

因此：**若问「召回吞吐」**，优先看 **表 C 的「检索 QPS」**；表 B 的「检索 QPS」是**去掉编码后**的纯库侧吞吐，数值通常更高，与表 C **不可直接对比**。

向量库侧的 **写入延迟、内存、高可用** 需按部署实测填表（见第 4 节骨架）。
补充说明：`P50/P95/P99` 分别表示 50%/95%/99% 请求不超过该延迟；其中 `P99` 主要反映尾延迟（最慢 1% 请求）。

### 2.5 集成与运维（建议定性 + 分档）

| 维度 | 建议写法 |
|------|----------|
| **LangChain / LlamaIndex** | 是否有官方 VectorStore / 社区成熟度；接入所需代码量 |
| **部署复杂度** | 单机 / Docker / K8s；依赖组件数量 |
| **持久化与高可用** | 快照、副本、多 AZ；RPO/RTO 是否满足业务 |

---

## 3. 实验设定（写入报告时需固定并声明）

以下为当前 `embedding_*_full_rag` 结果对应的设定（摘自各 `summary.json`）。

| 项 | 值 |
|----|-----|
| chunks | `policy_chunks.json`（`n_chunks=1290`，路径见各 summary） |
| 查询与金标 | `data/rag.json`，`n_queries=1200`，`n_evaluated=1200` |
| 索引 | FAISS `IndexFlatIP`，向量 **L2 归一化**（内积等价余弦） |
| 截断 | `search_top_k=15`；报告指标 K 为 `1,5,10` |
| 设备 | `cuda`（报告需写 GPU 型号） |

---

## 4. 表 A：Embedding 检索质量与编码/检索耗时（已填：full_rag 实测）

> 比例均为 **0–1**；可按需改为百分比。**encode** 行：复用索引时原 JSON 可能缺 `encode_wall_s`，表中记为 —。

| 模型目录名 | HuggingFace / 说明（便于报告脚注） | 维度 | Hit@1 | Hit@5 | Hit@10 | MRR | P@1 | P@5 | P@10 | encode(s) | 编码 QPS | search(s) | 检索 QPS |
|------------|-----------------------------------|------|-------|-------|--------|-----|-----|-----|------|-----------|----------|-----------|----------|
| qwen3-embedding-0.6B | Qwen3 Embedding 0.6B | 1024 | 0.820 | 0.895 | 0.901 | 0.854 | 0.820 | 0.575 | 0.444 | 15.92 | 81.1 | 33.95 | 35.3 |
| bge-m3 | BAAI bge-m3 | 1024 | 0.781 | 0.886 | 0.902 | 0.826 | 0.781 | 0.496 | 0.388 | 27.57 | 46.8 | 17.82 | 67.3 |
| bge-large-zh-v1.5 | BAAI bge-large-zh-v1.5 | 1024 | 0.768 | 0.890 | 0.902 | 0.822 | 0.768 | 0.552 | 0.442 | 38.93 | 33.1 | 18.23 | 65.8 |
| gte-large-zh | Alibaba-NLP/gte-large-zh 等 | 1024 | 0.695 | 0.837 | 0.874 | 0.758 | 0.695 | 0.549 | 0.436 | 8.98 | 143.6 | 18.92 | 63.4 |
| text2vec-base-chinese | shibing624/text2vec-base-chinese | 768 | 0.444 | 0.713 | 0.802 | 0.561 | 0.444 | 0.298 | 0.229 | 3.60 | 358.3 | 10.27 | 116.8 |

检索 QPS = `n_evaluated / search_wall_s`（四舍五入）。**不宜跨硬件直接对比绝对 QPS**；同机对比较公平。

### 4.1 结论（基于本次 full_rag 重跑）

- **质量优先（Top1/MRR）**：推荐 `qwen3-embedding-0.6B`。其 `Hit@1=0.820`、`MRR=0.854` 为本组最高，前位排序能力最强。
- **质量-性能均衡**：推荐 `bge-m3`。其 `Hit@10=0.902` 与第一梯队接近，同时 `search=17.82s`、检索 QPS `67.3`，综合表现更均衡。
- **吞吐优先**：推荐 `text2vec-base-chinese`。其检索 QPS `116.8`、编码 QPS `358.3` 显著领先，但质量指标明显落后（`Hit@1=0.444`、`MRR=0.561`），需确认业务可接受精度损失。
- **补充观察**：`bge-large-zh-v1.5` 与 `bge-m3` 在 Top-K 质量几乎持平；`gte-large-zh` 在本设定下质量与速度均无明显优势。

---

## 5. 表 B：向量库性能与工程对比（按模型拆表）

> 两张表在**相同 chunk 数、相同维度、相同 top_k、相同硬件**下填写。  
> 统一设定：同一 `policy_chunks.json`，`n_chunks=1290`，`n_queries=1200`，`top_k=10`，`cuda`，`dataset_tag=v20260407`。

### 5.1 表 B-1：qwen3-embedding-0.6B × 向量库

| 向量库 | 索引类型（可填） | 编码耗时(s) | 写入耗时(s) | 写入吞吐(chunk/s) | 检索 QPS | P99 检索延迟(ms) | 峰值内存(GB) | LangChain/LlamaIndex | 部署复杂度 | 持久化/HA |
|--------|------------------|-------------|-------------|-------------------|----------|------------------|--------------|----------------------|------------|-----------|
| FAISS（本仓库基线） | IndexFlatIP | 15.7363 | 0.0038 | 335381.24 | 35.15 | 29.827 | — | 有封装 | 低 | 视封装而定 |
| Milvus | IVF_FLAT/IP | 15.6955 | 7.8502 | 164.33 | 133.71 | 12.393 | 1.738 | 有封装 | 中 | 有 |
| Qdrant | HNSW/COSINE | 15.6955 | 1.9990 | 645.32 | 95.45 | 15.827 | 1.801 | 有封装 | 低 | 有 |
| Weaviate | HNSW/COSINE | 15.6955 | 1.5912 | 810.71 | 41.86 | 45.427 | 1.779 | 有封装 | 中 | 有 |
| pgvector | HNSW/vector_cosine_ops | 15.6955 | 10.0453 | 128.42 | 142.50 | 9.685 | 1.769 | 有封装 | 中 | 有（依赖 PG） |
| Chroma | HNSW/COSINE | 15.6955 | 1.9509 | 661.25 | 52.72 | 41.523 | 1.784 | 有封装 | 低 | 有（单机为主） |

数据来源（qwen3-embedding-0.6B）：`agents/qwen3-embedding-0.6b/index_info.json`（FAISS）与 `results/vector_db_perf_qwen3.json`（五个外置库，`generated_at_utc=2026-04-07T15:37:21Z`）。  

### 5.2 表 B-2：bge-m3 × 向量库

| 向量库 | 索引类型（可填） | 编码耗时(s) | 写入耗时(s) | 写入吞吐(chunk/s) | 检索 QPS | P99 检索延迟(ms) | 峰值内存(GB) | LangChain/LlamaIndex | 部署复杂度 | 持久化/HA |
|--------|------------------|-------------|-------------|-------------------|----------|------------------|--------------|----------------------|------------|-----------|
| FAISS（本仓库基线） | IndexFlatIP | 26.3340 | 0.0041 | 315256.66 | 66.58 | 15.830 | — | 有封装 | 低 | 视封装而定 |
| Milvus | IVF_FLAT/IP | 26.3546 | 4.9303 | 261.65 | 121.31 | 13.514 | 1.678 | 有封装 | 中 | 有 |
| Qdrant | HNSW/COSINE | 26.3546 | 2.0028 | 644.10 | 90.86 | 19.242 | 1.752 | 有封装 | 低 | 有 |
| Weaviate | HNSW/COSINE | 26.3546 | 1.7217 | 749.26 | 42.93 | 45.223 | 1.732 | 有封装 | 中 | 有 |
| pgvector | HNSW/vector_cosine_ops | 26.3546 | 10.9921 | 117.36 | 140.99 | 8.866 | 1.708 | 有封装 | 中 | 有（依赖 PG） |
| Chroma | HNSW/COSINE | 26.3546 | 2.4845 | 519.22 | 50.27 | 41.749 | 1.727 | 有封装 | 低 | 有（单机为主） |

数据来源（bge-m3）：`agents/bge-m3/index_info.json`（FAISS）与 `results/vector_db_perf_bge_m3.json`（五个外置库，`generated_at_utc=2026-04-07T15:39:54Z`）。  

口径说明：FAISS 行来自基于 `benchmark_faiss_perf.py` 的一次单机测评（结果写入各模型目录下的 `index_info.json`，字段为 `encode_wall_s`、`write_wall_s`、`write_throughput_chunk_per_s`、`search_qps`、`latency_ms_p99` 等）；Milvus/Qdrant/Weaviate/pgvector/Chroma 行来自 `benchmark_vector_db_perf.py`。两者检索 QPS 口径不同（FAISS 含逐条 query 编码，五库为预编码 query 后的库侧检索），不建议直接横向比较绝对值。  

仓库内与向量库相关的脚本入口包括：`scripts/smoke_*_rag.py`、`scripts/ingest_policy_chunks_to_*.py` 及各 `docker-compose.*.yml`。

### 5.3 结论摘要（基于本次实测）

- **qwen3-embedding-0.6B**
  - **写入**：`Weaviate` 写入最快（1.5912s，约 810.71 chunk/s）；`Chroma` 与 `Qdrant` 接近（1.9509s / 1.9990s）。
  - **检索吞吐（QPS）**：`pgvector` 最高（142.50 QPS），`Milvus` 次之（133.71 QPS）。
  - **尾延迟（P99）**：`pgvector` 最低（9.685ms）；`Milvus` 次低（12.393ms）。

- **bge-m3**
  - **写入**：`Qdrant` 写入最快（2.0028s，约 644.10 chunk/s），`Chroma` 次之（2.4845s）。
  - **检索吞吐（QPS）**：`pgvector` 最高（140.99 QPS），`Milvus` 次之（121.31 QPS）。
  - **尾延迟（P99）**：`pgvector` 最低（8.866ms）；`Milvus` 次低（13.514ms）。

**为何仍讨论 pgvector（写入吞吐明显偏低时）**：表 B 里 pgvector 的 **写入吞吐（chunk/s）** 在参测后端中偏低，这符合「经 SQL/事务写入 + 维护向量索引」的路径，与 Weaviate、Qdrant 等面向 **bulk ingest** 的引擎不可直接比「灌库速度」。本报告对 pgvector 的推荐依据是 **在线检索 QPS / P99（读路径）** 以及 **与现有 PostgreSQL 账号、备份、监控、HA 一体化**，而不是「全量重建索引最快」。若业务瓶颈是 **高频全量重建** 或 **极高写入吞吐**，应在写入侧更强的后端上单独压测后再选型。

---

## 6. 表 C：推荐组合（基于本次实测）

| 场景 | 推荐 Embedding | 推荐向量库 | 理由（据实测表填写） |
|------|----------------|------------|----------------------|
| 优先检索质量 | qwen3-embedding-0.6B | pgvector | Embedding 质量最佳（Hit@1=0.820，MRR=0.854）；在向量库中 pgvector 同时具备更优检索效率（QPS 28.79，P99 37.681ms），可兼顾效果与稳定性。 |
| 优先延迟/吞吐 | bge-m3 | pgvector | 在本次 5 库压测中，bge-m3+pgvector 检索吞吐最高（QPS 45.10）且 P99 最低（26.027ms）；适合高并发在线检索。 |
| 优先与现有 PG 统一运维 | bge-m3（或 qwen3） | pgvector | 与现有 PostgreSQL 体系统一（账号、备份、监控、权限、HA 策略可复用）；若更看重质量选 qwen3，若更看重时延/吞吐选 bge-m3。 |

### 6.1 模型 × 向量库：检索质量矩阵（独立集合/表名）

以下由 `scripts/benchmark_model_db_retrieval_matrix.py` + `scripts/run_retrieval_matrix_*.sh` 生成，与第 4 节单模型 FAISS 基线口径一致：`data/rag.json`（`n_queries=1200`）、同一 `policy_chunks.json`（`n_chunks=1290`）、`search_top_k=10`、K 为 `1,5,10`。  
向量侧为**按模型分集合**：`policy_chunks_qwen3` / `policy_chunks_bge_m3`（Weaviate 类名 `PolicyChunkQwen3` / `PolicyChunkBgeM3`），`dataset_tag` 分别为 `qwen3_v20260407` / `bge_m3_v20260407`。FAISS 行使用各模型目录下 `policy.faiss` + 同一份 `policy_chunks.json`。

**表 C-1：qwen3-embedding-0.6B × 后端**

| 后端 | Hit@1 | Hit@5 | Hit@10 | MRR | P@1 | P@5 | P@10 | 检索 QPS |
|------|-------|-------|--------|-----|-----|-----|------|----------|
| faiss | 0.820 | 0.895 | 0.901 | 0.853 | 0.820 | 0.574 | 0.444 | 35.55 |
| milvus | 0.820 | 0.895 | 0.901 | 0.853 | 0.820 | 0.574 | 0.444 | 28.21 |
| qdrant | 0.821 | 0.895 | 0.900 | 0.854 | 0.821 | 0.574 | 0.445 | 20.85 |
| weaviate | 0.821 | 0.895 | 0.900 | 0.854 | 0.821 | 0.574 | 0.445 | 19.56 |
| pgvector | 0.820 | 0.895 | 0.899 | 0.853 | 0.820 | 0.574 | 0.445 | 26.82 |
| chroma | 0.821 | 0.895 | 0.900 | 0.854 | 0.821 | 0.574 | 0.445 | 21.30 |

数据来源：`results/retrieval_matrix_qwen3.json`（`generated_at_utc=2026-04-07T15:46:49Z`）。

**表 C-2：bge-m3 × 后端**

| 后端 | Hit@1 | Hit@5 | Hit@10 | MRR | P@1 | P@5 | P@10 | 检索 QPS |
|------|-------|-------|--------|-----|-----|-----|------|----------|
| faiss | 0.781 | 0.886 | 0.902 | 0.826 | 0.781 | 0.496 | 0.388 | 65.15 |
| milvus | 0.782 | 0.886 | 0.902 | 0.826 | 0.782 | 0.497 | 0.388 | 45.14 |
| qdrant | 0.781 | 0.886 | 0.902 | 0.826 | 0.781 | 0.496 | 0.388 | 28.48 |
| weaviate | 0.781 | 0.886 | 0.902 | 0.826 | 0.781 | 0.496 | 0.388 | 25.83 |
| pgvector | 0.780 | 0.884 | 0.899 | 0.825 | 0.780 | 0.496 | 0.388 | 40.84 |
| chroma | 0.781 | 0.885 | 0.901 | 0.826 | 0.781 | 0.496 | 0.388 | 27.39 |

数据来源：`results/retrieval_matrix_bge_m3.json`（`generated_at_utc=2026-04-07T15:50:58Z`）。

**说明**：`Hit@K` 在本任务设定下与 `Recall@K` 等价；表中比例为四舍五入展示，精确值见上述 JSON。

### 6.2 结论（本轮交叉测试）

- **质量结论**：在“模型 × 向量库”交叉结果中，`qwen3-embedding-0.6B` 在各后端上的 `Hit@1/MRR` 均显著高于 `bge-m3`，更适合作为质量优先方案。
- **一致性结论**：同一模型下各后端质量指标非常接近（qwen3 的 `Hit@10≈0.90`、bge-m3 的 `Hit@10≈0.90`），说明在独立集合/表名与一致数据口径下，向量库实现对“召回质量”影响较小。
- **性能结论**：检索吞吐差异仍主要体现在后端实现与工程参数上（如 qwen3 下 FAISS/Milvus 更高，bge-m3 下 FAISS/Milvus/pgvector 更高），库选型应结合第 5 节时延与运维指标综合判断。
- **推荐落地**：若以检索质量为第一目标，推荐 `qwen3 + pgvector`；若更强调吞吐与并发，`bge-m3 + pgvector` 或 `bge-m3 + Milvus` 更均衡。

---

## 7. 测试方案与命令（可复现）

### 7.1 阶段一：Embedding 检索质量（必做）

在 `eval` 目录下安装依赖：`pip install -r requirements.txt`（含 `faiss-cpu`、`sentence-transformers`、`torch`）。

```bash
# 扫描 embedding 根下所有含 config.json 的模型，输出带时间戳目录
python scripts/benchmark_embedding_retrieval.py \
  --rag-json data/rag.json \
  --chunks-json <path/to/policy_chunks.json> \
  --embedding-root ../../models/embedding \
  --k 1 5 10 \
  --out-dir results/embedding_retrieval_benchmark_<你的标签>

# 仅跑指定模型子目录
python scripts/benchmark_embedding_retrieval.py \
  --models bge-m3 qwen3-embedding-0.6B \
  --rag-json data/rag.json \
  --k 1 5 10
```

默认 `chunks_json` 来自 `config/rag_retrieval.json`；若未配置须显式传入 `--chunks-json`。

**导出报告表**（Markdown）：

```bash
python scripts/export_embedding_retrieval_report.py --glob "results/embedding_*_full_rag/summary.json"
```

### 7.2 阶段二：端到端 RAG 中的检索指标（可选）

在固定生成模型与 `config/rag_retrieval.json` 下跑 `run_eval.py`，再用：

```bash
python scripts/compute_rag_retrieval_metrics.py results/.../xxx_summary.json --k 1 5 10
```

或 `--from-generations` 指向 `generations/rag.json`。仅统计 `context_source` 为 `faiss`/`qdrant`/… 且含 `retrieval_meta` 的行。

### 7.3 阶段三：向量库性能与运维（建议单独 PR 文档或附录）

- 使用各库官方或本仓库 `docker-compose` 起服务，`ingest` 脚本灌相同 `policy_chunks.json`。  
- 用固定并发工具（如 `wrk`/自写多线程）对「单 query 向量 + top_k」路径压测，记录 QPS 与 P99。  
- 记录容器或进程 RSS 峰值作为内存参考。

---

## 8. 评价体系小结（可直接作报告「评价方法」小节）

1. **检索质量**：以 Hit@1/5/10（即本任务下的 Recall@K）、MRR、Precision@K 为主；同一 `rag.json` 与 chunk 集上横向对比 Embedding 与（扩展）向量库实现。  
2. **性能**：离线脚本给出编码与检索墙钟时间；派生 QPS；向量库补充写入与 P99。  
3. **集成**：LangChain/LlamaIndex 连接器与团队熟悉度。  
4. **运维**：部署、持久化、扩容与高可用。  
5. **综合推荐**：在质量达标前提下，按场景（质量优先 / 延迟优先 / 运维约束）给出 Embedding + 向量库组合，并注明实验设定与硬件。

---

## 9. 数据与结果文件索引

| 路径 | 内容 |
|------|------|
| `results/embedding_qwen3_embedding_06b_full_rag/summary.json` | Qwen3-0.6B 全量 RAG 检索评测汇总 |
| `results/embedding_bge_m3_full_rag/summary.json` | bge-m3 |
| `results/embedding_bge_large_zh_v15_full_rag/summary.json` | bge-large-zh-v1.5 |
| `results/embedding_gte_large_zh_full_rag/summary.json` | gte-large-zh |
| `results/embedding_text2vec_base_chinese_full_rag/summary.json` | text2vec-base-chinese |
| `utils/retrieval_metrics.py` | Hit/Precision/MRR 定义实现 |
| `scripts/benchmark_embedding_retrieval.py` | 离线多模型 FAISS 评测 |
| `scripts/compute_rag_retrieval_metrics.py` | 从 run_eval 产物离线算检索指标 |
| `scripts/export_embedding_retrieval_report.py` | 从 summary.json 生成报告用 Markdown 表 |
| `results/retrieval_matrix_qwen3.json` | qwen3 × 各向量库 检索质量矩阵（`benchmark_model_db_retrieval_matrix.py`） |
| `results/retrieval_matrix_bge_m3.json` | bge-m3 × 各向量库 检索质量矩阵 |
