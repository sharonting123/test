# 甄甄大模型选型评测（本地工作副本）

本目录为 `AIprojects/codes/eval` 下的独立评测工程，**与 GitHub 上的 agents 源码分离**。

## 目录结构

```
eval/
├── run_eval.py                 # 主入口（请在 eval 目录下运行）
├── requirements.txt
├── docker-compose.qdrant.yml   # Qdrant 本地
├── docker-compose.milvus.yml   # Milvus standalone（etcd+minio）
├── docker-compose.weaviate.yml
├── docker-compose.pgvector.yml
├── docker-compose.chroma.yml   # Chroma Server（HTTP 8000）
├── docker/                     # 预留目录（当前为空）
├── docs/                       # 指标、命令、目录结构与分析文档
├── results/                    # 输出 JSON / Markdown / 图表
├── gen_report_final.py         # 报告生成脚本
├── gen_report_docx_v2.py
├── gen_report_charts.py
├── config/
│   ├── eas_models.example.json # PAI-EAS 配置样例
│   ├── mysql.example.json      # MySQL + 政策表字段模板
│   ├── mysql.local.json        # 真实连接（已 .gitignore，勿提交）
│   ├── rag_retrieval.example.json
│   ├── rag_retrieval.json      # RAG：合并 faiss/qdrant/milvus/weaviate/pgvector/chroma 字段，通常只改 mode
│   ├── rag_retrieval.qdrant.example.json
│   ├── rag_retrieval.milvus.example.json
│   ├── rag_retrieval.weaviate.example.json
│   ├── rag_retrieval.pgvector.example.json
│   └── env.example             # 环境变量说明
├── data/
│   ├── classification.json
│   ├── nl2sql.json
│   └── rag.json
├── evaluators/
├── models/
├── utils/
├── scripts/
│   ├── start_retrieval_faiss.sh      # 检查本地 FAISS 文件（无 Docker）
│   ├── start_retrieval_qdrant.sh
│   ├── start_retrieval_milvus.sh
│   ├── start_retrieval_weaviate.sh
│   ├── start_retrieval_pgvector.sh
│   ├── start_retrieval_chroma.sh     # Chroma Server（HTTP 8000）
│   ├── ingest_policy_chunks_to_chroma.py
│   ├── smoke_faiss_rag.py
│   ├── smoke_qdrant_rag.py
│   ├── smoke_milvus_rag.py
│   ├── smoke_weaviate_rag.py
│   ├── smoke_pgvector_rag.py
│   ├── smoke_chroma_rag.py
│   ├── benchmark_vector_db_perf.py
│   └── benchmark_model_db_retrieval_matrix.py
```

在 **`eval`** 目录下执行（Git Bash / WSL / Linux；**除 `start_retrieval_faiss.sh` 外**需本机已装 **Docker**）：

```bash
bash scripts/start_retrieval_qdrant.sh
bash scripts/start_retrieval_milvus.sh
# …
```

脚本会 `docker compose up -d` 对应服务，并打印 **ingest** 与 **`config/rag_retrieval.json` 中 `mode=`** 的提示。FAISS 脚本仅校验 `policy.faiss` / `policy_chunks.json` 是否存在。

### 向量后端 smoke 验收（可选）

在各后端 **ingest 完成** 后，可用 `scripts/smoke_*_rag.py` 做快速验收：默认读取 **`config/rag_retrieval.json`**（或 **`rag_retrieval.local.json`**）中的连接与 `chunks_json` / `embedding_model`，与入库时保持一致即可。

| 后端 | 脚本 | `--health-only` 时主要依赖 |
|------|------|---------------------------|
| FAISS | `scripts/smoke_faiss_rag.py` | `faiss-cpu`（或 `faiss-gpu`） |
| Qdrant | `scripts/smoke_qdrant_rag.py` | `qdrant-client` |
| Milvus | `scripts/smoke_milvus_rag.py` | `pymilvus` |
| Weaviate | `scripts/smoke_weaviate_rag.py` | `weaviate-client` |
| pgvector | `scripts/smoke_pgvector_rag.py` | `pgvector`、`psycopg[binary]` |
| Chroma | `scripts/smoke_chroma_rag.py` | `chromadb` |

**`--health-only`**：只做连通性、集合/表/索引行数与 `chunks_json` 条数是否一致，**不**加载 SentenceTransformer。完整检索再加 `pip install sentence-transformers torch`，并去掉 `--health-only`，例如带 `--query "采购政策"`、`--top-k 3`。可用命令行参数覆盖 URL、集合名、DSN、`--chunks-json`、`--embedding-model` 等。

```bash
cd eval
python scripts/smoke_faiss_rag.py --health-only
python scripts/smoke_qdrant_rag.py --health-only
python scripts/smoke_milvus_rag.py --health-only
python scripts/smoke_weaviate_rag.py --health-only
python scripts/smoke_pgvector_rag.py --health-only
python scripts/smoke_chroma_rag.py --health-only
```

## 依赖

```bash
pip install transformers torch sqlparse sqlalchemy pymysql openai pandas openpyxl tqdm accelerate
# USE_API=1 时 Qwen/GLM 使用 openai 库 + 百炼/智谱兼容端点（无需单独安装 dashscope、zhipuai）
#
# RAG 且 config/rag_retrieval.json 为 mode=faiss 时还需要（否则会回退库表 / JSON）：
pip install faiss-cpu sentence-transformers
# GPU 环境可将 faiss-cpu 换成与 CUDA 匹配的 faiss-gpu。
```

## 运行方式

**启动命令速查（含 seed42、造数）：** 见 [`docs/run_commands.md`](docs/run_commands.md)。

```bash
cd /mnt/workspace/AIprojects/codes/eval

# 单模型 · 全场景 · Zero-shot + Few-shot（需本地 GPU 与显存）
python run_eval.py --model chatglm2-6b --task all --mode both

# NL2SQL 不连库（仅语法与 EM）
python run_eval.py --model qwen2.5-7b-instruct --task nl2sql --no-exec

# 全模型轮询
python run_eval.py --model all --task all --mode both

# 每任务随机抽 N 条（验链路 / 省时间；指标仅作 smoke 参考）
python run_eval.py --model qwen3-8b-instruct --task all --mode both --max-samples 20

# 同上，并把抽样后的 JSON 落盘到 data/seed42、结果写到 by_model/seed42/，且拆分 generations/*.json
python run_eval.py --model qwen3-8b-instruct --task all --mode both --max-samples 20 --sample-seed 42 \
  --export-sample-dir data/seed42 --by-model-subdir seed42
```

`generations/*.json` 在 **zeroshot + fewshot** 并存时为 `{"items":[...], "modes":[...]}`：**两模式完全相同的字段**（如 `question`、`gold`）只在顶层出现一份；**不一致的字段**（如 NL2SQL 的 `pred_sql`）放在 `zeroshot` / `fewshot` 子对象里。若两模式输出完全相同（如分类全对且 `raw` 一致），则不再重复整段列表。

### 模型与路径约定（本地）

- **通用权重根**：默认 ``<仓库上一级>/models``（即 `eval` → `codes` → 再上一级下的 `models/`，相对 eval 常为 ``../../models``），可用 **`ZHEN_MODELS_HUB`** 设为相对或绝对路径。
- **多 Embedding 选型**：各句向量放在 ``<models>/embedding/<模型名>/``（每目录一套 HF 权重），或用 **`ZHEN_EMBEDDING_HUB`** 只改 embedding 父目录。
- **Llama 3.1 8B Instruct**：默认 ``<models>/Llama/Llama-3.1-8B-Instruct``；其它路径用 **`ZHEN_LOCAL_LLAMA31_8B`**。

### 多 Embedding 离线检索评测（不加载 LLM）

对 embedding 目录批量建 FAISS，用同一套 `rag.json`（`question` + `policy_id`）算 Hit@K / P@K / MRR；指标定义见 [`docs/evaluation_metrics_reference.md`](docs/evaluation_metrics_reference.md) §4.6。

```bash
cd eval
# 扫描 <models>/embedding/ 下所有含 config.json 的子目录
python scripts/benchmark_embedding_retrieval.py --rag-json data/seed42/rag.json --device cuda

# 只跑指定子目录，并指定输出
python scripts/benchmark_embedding_retrieval.py --models my-bge my-text2vec --out-dir results/emb_bench_1
```

端到端 RAG 且固定本地 Llama：``USE_API=0``，在 `config/rag_retrieval.json` 把 **`embedding_model`** 设为某一 embedding 的绝对路径，再照常 `python run_eval.py --model llama3.1-8b-instruct --task rag ...`。

### RAG 使用 Qdrant（替代本地 FAISS）

1. 启动 Qdrant（推荐本仓库 compose，持久化卷；或一行：`docker run -p 6333:6333 qdrant/qdrant`）：

```bash
cd eval
docker compose -f docker-compose.qdrant.yml up -d
```

2. 安装：`pip install qdrant-client`
3. 将 chunk 写入集合（**须与 `chunks_json`、`embedding_model` 和线上一致**）：

```bash
cd eval
python scripts/ingest_policy_chunks_to_qdrant.py --url http://localhost:6333 --collection policy_chunks --recreate
```

4. 在 `config/rag_retrieval.json`（或 `rag_retrieval.local.json`）中把 **`mode`** 设为 **`"qdrant"`**（文件内已合并 `qdrant_url` / `qdrant_collection` 等，一般只需改 `mode`；首次请核对与入库一致）。亦可对照 [`config/rag_retrieval.qdrant.example.json`](config/rag_retrieval.qdrant.example.json)。

5. **验收（可选）**：见上文 **「向量后端 smoke 验收」**；Qdrant 对应 `scripts/smoke_qdrant_rag.py`（`--health-only` 为 `GET /healthz` + 集合点数；加 `--query` 做一次向量检索）。

评测时 `context_source` 为 **`qdrant`**；**`scripts/compute_rag_retrieval_metrics.py`** 与 **FAISS** 一样计入检索指标。

### RAG 使用 Milvus（替代本地 FAISS / Qdrant）

1. **启动**（本仓库 compose：etcd + minio + standalone；与官方 [standalone 文档](https://milvus.io/docs/install_standalone-docker-compose.md) 同拓扑）。在 **`eval` 目录**下执行：

```bash
cd eval
docker compose -f docker-compose.milvus.yml up -d
docker compose -f docker-compose.milvus.yml ps
```

首次拉起约需 **1～2 分钟**。**健康检查**（Milvus 就绪后应返回 200 或 JSON）：

```bash
curl -sf http://127.0.0.1:9091/healthz
```

Windows PowerShell 里若 `curl` 被别名占用，请用 **`curl.exe`**，或直接浏览器访问 `http://127.0.0.1:9091/healthz`。对外端口：**gRPC `19530`**（客户端）、**HTTP `9091`**（健康）。

2. **依赖**：`pip install pymilvus sentence-transformers torch`

3. **入库**：`chunks_json` / `embedding_model` 与 `config/rag_retrieval.json` 一致时可省略部分参数：

```bash
cd eval
python scripts/ingest_policy_chunks_to_milvus.py --host 127.0.0.1 --port 19530 --collection policy_chunks --recreate
```

4. **评测配置**：在 [`config/rag_retrieval.json`](config/rag_retrieval.json) 中把 **`mode`** 设为 **`"milvus"`**（该文件已合并各后端连接字段；首次使用请确认 `milvus_*` 与入库一致）。若使用 `rag_retrieval.local.json`，它会覆盖 `rag_retrieval.json`。

5. **快速验证（可选）**：`python scripts/smoke_milvus_rag.py --health-only`（见 **「向量后端 smoke 验收」**）；或一行检查集合：`python -c "from pymilvus import connections, utility; connections.connect('default', host='127.0.0.1', port='19530'); print('policy_chunks:', utility.has_collection('policy_chunks'))"`。完整检索可加 `--query`，或跑 RAG 任务 / 直接调用 `utils.milvus_retriever.MilvusChunkRetriever`。

评测时 `context_source` 为 **`milvus`**；**`scripts/compute_rag_retrieval_metrics.py`** 与 FAISS / Qdrant 一样计入检索指标。

### RAG 使用 Weaviate（Docker 本地）

1. 启动 Weaviate（本仓库自带 compose，默认 **HTTP 8080**、**gRPC 50051**）：

```bash
cd eval
docker compose -f docker-compose.weaviate.yml up -d
```

2. 安装：`pip install weaviate-client sentence-transformers`
3. 将 chunk 写入类（**须与 `chunks_json`、`embedding_model` 和线上一致**）：

```bash
cd eval
python scripts/ingest_policy_chunks_to_weaviate.py --recreate
```

4. 在 `config/rag_retrieval.json`（或 `rag_retrieval.local.json`）中把 **`mode`** 设为 **`"weaviate"`**（`weaviate_*` 已写在同一文件，通常只改 `mode`）。亦可对照 [`config/rag_retrieval.weaviate.example.json`](config/rag_retrieval.weaviate.example.json)。

5. **验收（可选）**：`python scripts/smoke_weaviate_rag.py --health-only`（见 **「向量后端 smoke 验收」**）。

评测时 `context_source` 为 **`weaviate`**；**`scripts/compute_rag_retrieval_metrics.py`** 与其它向量后端一样计入检索指标。

### RAG 使用 PostgreSQL + pgvector（Docker 本地）

1. 启动 Postgres（本仓库自带 compose，默认 **5432**，库 **`eval_rag`**，用户/密码 **`postgres`/`postgres`**）：

```bash
cd eval
docker compose -f docker-compose.pgvector.yml up -d
```

2. 安装：`pip install pgvector psycopg[binary] sentence-transformers`
3. 将 chunk 写入表（**须与 `chunks_json`、`embedding_model` 和线上一致**）：

```bash
cd eval
python scripts/ingest_policy_chunks_to_pgvector.py --dsn postgresql://postgres:postgres@127.0.0.1:5432/eval_rag --recreate
```

4. 在 `config/rag_retrieval.json`（或 `rag_retrieval.local.json`）中把 **`mode`** 设为 **`"pgvector"`**（`pgvector_dsn` / `pgvector_table` 已在同一文件）。亦可对照 [`config/rag_retrieval.pgvector.example.json`](config/rag_retrieval.pgvector.example.json)。

5. **验收（可选）**：`python scripts/smoke_pgvector_rag.py --health-only`（见 **「向量后端 smoke 验收」**）。

评测时 `context_source` 为 **`pgvector`**；**`scripts/compute_rag_retrieval_metrics.py`** 与其它向量后端一样计入检索指标。

### RAG 使用 Chroma（Docker 本地）

1. 启动 Chroma Server（本仓库 compose，默认 **HTTP 8000**；`pip` 的 **`chromadb` 大版本建议与镜像一致**，如 compose 中 **1.5.x**）：

```bash
cd eval
docker compose -f docker-compose.chroma.yml up -d
```

2. 安装：`pip install chromadb sentence-transformers torch`。若本机还装有 **TensorFlow 2.21+**，`chromadb` 可能把 **protobuf** 降到 5.x，导致 `sentence_transformers` 导入失败；此时请再执行：`pip install "protobuf>=6.31.1,<7"`。
3. 将 chunk 写入 collection（**须与 `chunks_json`、`embedding_model` 和线上一致**；collection 使用 **cosine** 空间，与入库脚本一致）：

```bash
cd eval
python scripts/ingest_policy_chunks_to_chroma.py --recreate
```

4. 在 `config/rag_retrieval.json`（或 `rag_retrieval.local.json`）中把 **`mode`** 设为 **`"chroma"`**，并核对 **`chroma_host`**（默认 `localhost`）、**`chroma_port`**（`8000`）、**`chroma_collection`**（默认 `policy_chunks`）。

5. **验收（可选）**：`python scripts/smoke_chroma_rag.py --health-only`（见 **「向量后端 smoke 验收」**）。

评测时 `context_source` 为 **`chroma`**；**`scripts/compute_rag_retrieval_metrics.py`** 与其它向量后端一样计入检索指标。

### 本地 Qwen3-8B 全量评测（不走云 API）

在 **`eval/`** 目录下执行；若 `config/env` 里仍是 `USE_API=1`，请在命令前 **显式 `USE_API=0`**，否则会走百炼/智谱而不加载本机权重。默认会从 **`AIprojects/models/Qwen/Qwen3-8B`**（相对本仓库布局）解析本地目录；也可通过 **`ZHEN_LOCAL_QWEN3_8B`** 指向含 `config.json` 的目录。

```bash
cd /mnt/workspace/AIprojects/codes/eval
USE_API=0 ZHEN_DEVICE=cuda CUDA_VISIBLE_DEVICES=0 \
  python3 run_eval.py --model qwen3-8b-instruct --task all --mode both
```

可选：日志落盘示例：`... 2>&1 | tee results/qwen3_local_full_eval.log`。

若导入 `transformers` 时出现 **`cannot import name 'Inf' from 'numpy'`**，请将 NumPy 固定在 1.26 线：`pip install 'numpy>=1.26.4,<2'`。

## PAI-EAS（OpenAI 兼容）

1. 复制 `config/eas_models.example.json` 为 `config/eas_models.json`。
2. 按每个已部署服务填写 `base_url`（需以 `/v1` 结尾）、`api_key`（EAS Token）、`model`（与该服务一致的模型名）。
3. 评测前执行：

```bash
export USE_EAS=1
# 可选：export ZHEN_EAS_CONFIG=/绝对路径/eas_models.json
python run_eval.py --model qwen2.5-7b-instruct --task classification
```

`USE_EAS=1` 时，只要在 `eas_models.json` 中出现的模型键会走 EAS；其余仍按本地 HF（或配合 `USE_API` 走云 API）。

## 环境变量

| 变量 | 说明 |
|------|------|
| `USE_EAS` | `1`：优先使用 `config/eas_models.json` 中的 OpenAI 兼容网关 |
| `ZHEN_EAS_CONFIG` | 自定义 EAS 配置文件路径 |
| `USE_API` | `1`：Qwen/GLM 经 `openai` 库走百炼/智谱 **OpenAI 兼容**端点（与 `USE_EAS` 同时设时，EAS 优先） |
| `ZHEN_DB_URL` | MySQL 连接串，例如 `mysql+pymysql://user:pass@host:3306/bidding?charset=utf8mb4` |
| `DASHSCOPE_API_KEY` / `ZHIPU_API_KEY` | 云 API 密钥 |
| `ZHEN_DEVICE` | 本地 HF：`auto`（默认，有 GPU 则 `device_map=auto`）/ `cuda` / `cpu` |
| `CUDA_VISIBLE_DEVICES` | 指定可见 GPU（如 `0`） |
| `ZHEN_EVAL_BATCH_SIZE` | 本地 HF 评测批大小（`text-generation` pipeline），默认 `4`；显存不足改为 `1` 或 `2` |
| `ZHEN_CUDA_FAST` | `1`（默认）开启 TF32；`ZHEN_CUDNN_BENCHMARK=1` 可额外开 cudnn benchmark |

**说明：** `USE_API=1` 时 Qwen/GLM 走云端，**不会**用本机 CUDA；要用 GPU 推理请 **unset `USE_API`** 并选用对应 HF 模型。

## 业务数据库（`config/mysql.local.json`）

默认从 **`config/mysql.local.json`** 读取连接信息并生成 SQLAlchemy URL（**该文件已加入 .gitignore**，勿提交到 Git）。可复制 `config/mysql.example.json` 为 `mysql.local.json` 后修改。

| 用途 | 表 | 字段 / 行为 |
|------|-----|-------------|
| **NL2SQL** | `shggzy_bid_result` | `data/nl2sql.json` 中 `gold_sql` 在该表上执行；未传 `--no-exec` 且已配置 MySQL 时计算 **EX**。Schema 见 `utils/prompts.py`。 |
| **政策 RAG** | `shggzy_policy` / **向量库** | 读 **`config/rag_retrieval.json`**：`mode=faiss` 时用本地 **`policy.faiss`** + 句向量；`mode` 为 qdrant / milvus / weaviate / pgvector / chroma 时用对应服务（需先 ingest）；失败时回退 **`policy_ids` 读库** 或 **`context_chunks`**。 |

若某条样本 **`policy_ids` 为空**，可继续使用 JSON 里的 **`context_chunks`**（离线兜底）。拉库失败且存在 `context_chunks` 时会自动回退到 JSON。

覆盖连接串仍可使用环境变量 **`ZHEN_DB_URL`** 或 **`run_eval.py --db-url`**（优先级高于 `mysql.local.json`）。

**安全**：数据库密码仅放在 `mysql.local.json` 或私密环境变量中；公网库请限制来源 IP、使用强密码并定期轮换。

## 指标说明（与调研报告对齐）

- **分类**：`accuracy` / `macro_f1` 为**严格**解析；`accuracy_lenient` 等含关键词回退，仅供对照。
- **NL2SQL**：`exec_accuracy` 对结果集做 **multiset** 比较；仅 `SELECT`/`WITH` 会执行。
- **RAG**：自动 faithfulness / relevance 为粗粒度启发式，正式报告请叠加人工或 LLM 裁判。
