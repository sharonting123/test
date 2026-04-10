# 评测启动命令速查

均在 **`eval/` 目录下**执行（先 `cd` 到本仓库的 `eval`）。

**`USE_API` 与 CUDA：**  
`model_registry` 里若环境变量 **未设置** `USE_API`，默认等价 **`USE_API=0`**（Qwen/GLM 用 **本地 HF + GPU**）。  
`run_eval` 会加载 **`config/env`**；若其中写了 **`export USE_API=1`**，则会 **强制走百炼/智谱**，**不再用本机 CUDA 推理**（此时 `ZHEN_DEVICE=cuda` 仅对仍走本地的模型有意义）。  
本地 GPU 跑满评测：请保证 **`USE_API=0`**（或注释掉 `USE_API=1`）。

```bash
cd /mnt/workspace/AIprojects/codes/eval   # 按你本机路径调整
```

---

## 0. 现成两条命令（seed42 / 全量 1200）

**方式 A：整行复制（默认模型 `qwen3-8b-instruct`，按需加 `USE_API=0` 等）**

```bash
# ① 抽样 seed42（每任务 20 条）→ results/by_model/seed42/
cd /mnt/workspace/AIprojects/codes/eval && python run_eval.py --model qwen3-8b-instruct --task all --mode both --data-dir data/seed42 --by-model-subdir seed42
```

```bash
# ② 全量 1200 → results/by_model/full1200/
cd /mnt/workspace/AIprojects/codes/eval && python run_eval.py --model qwen3-8b-instruct --task all --mode both --data-dir data --by-model-subdir full1200
```

**方式 B：脚本（任意目录执行）**

```bash
bash /mnt/workspace/AIprojects/codes/eval/scripts/run_eval_seed42.sh
bash /mnt/workspace/AIprojects/codes/eval/scripts/run_eval_full1200.sh
```

换模型：`export MODEL=qwen2.5-7b-instruct` 后再执行脚本或把上面命令里的模型名改掉。

---

## 0.1 推理打桩（TTFT / Token/s / 显存）并写入报告第四章

```bash
cd /mnt/workspace/AIprojects/codes/eval
# 本地 HF（示例）
USE_API=0 python scripts/benchmark_inference.py --model qwen3-8b-instruct --output results/benchmark_qwen3.json
# 评测结束后合并进 Markdown（路径相对 eval 根）
python run_eval.py --model qwen3-8b-instruct --task all --mode both --data-dir data/seed42 \
  --benchmark-json results/benchmark_qwen3.json
```

`--vllm`、`--int4` 可传给 benchmark 脚本，写入 JSON 后在报告中展示。多模型可对同一 `--output` 多次运行，会 **合并** `models` 字段。

---

## 0.2 Embedding 检索离线评测（全量 1200，单模型单次运行）

> 说明：该脚本**不加载 LLM**，只评测 embedding 在 RAG 检索金标上的 Hit@K/MRR 等指标。  
> `data/rag.json` 为全量 1200；`data/seed42/rag.json` 为抽样 20。  
> 建议一次只跑一个模型，输出目录按模型拆分：`results/embedding_<模型名>_full_rag/`。

```bash
cd /mnt/workspace/AIprojects/codes/eval

python scripts/benchmark_embedding_retrieval.py \
  --embedding-root ../models/embedding \
  --models bge-m3 \
  --rag-json data/rag.json \
  --out-dir results/embedding_bge-m3_full_rag \
  --device cuda \
  --k 1 5 10
```

### 如何换成另一个模型

把上面命令中的两处一起替换：

1. `--models bge-m3` 改成目标模型目录名  
2. `--out-dir results/embedding_bge-m3_full_rag` 改成对应目录名

例如换成 `qwen3-embedding-0.6B`：

```bash
python scripts/benchmark_embedding_retrieval.py \
  --embedding-root ../models/embedding \
  --models qwen3-embedding-0.6B \
  --rag-json data/rag.json \
  --out-dir results/embedding_qwen3-embedding-0.6B_full_rag \
  --device cuda \
  --k 1 5 10
```

---

## 1. 主入口：`run_eval.py`

| 场景 | 命令 |
|------|------|
| 单模型、三任务、zeroshot + fewshot、**全量** `data/` | `python run_eval.py --model <注册名> --task all --mode both` |
| 使用 **已抽样** `data/seed42`（每任务 20 条，不再二次抽样） | `python run_eval.py --model <注册名> --task all --mode both --data-dir data/seed42` |
| 结果写入 `results/by_model/seed42/` 并导出 `generations/*.json` | 在上条基础上加 `--by-model-subdir seed42` |
| 仅 NL2SQL、不连库（语法 + 字符串 EM） | `python run_eval.py --model <注册名> --task nl2sql --no-exec` |
| 内存里随机抽 N 条（**会**从当前 `data-dir` 再抽样） | 加 `--max-samples N --sample-seed 42` |
| 写出抽样目录并从此目录评测（与上一种二选一） | `--max-samples 20 --sample-seed 42 --export-sample-dir data/seed42`（之后评测用 `--data-dir data/seed42`，勿再带 max-samples） |

**注册模型名**见 `run_eval.py` 中 `CANDIDATE_MODELS`（如 `qwen3-8b-instruct`、`qwen2.5-7b-instruct`）。

**本地 Qwen3-8B（不走云 API）**：

```bash
USE_API=0 ZHEN_DEVICE=cuda CUDA_VISIBLE_DEVICES=0 \
  python run_eval.py --model qwen3-8b-instruct --task all --mode both --data-dir data/seed42
```

可选：`ZHEN_LOCAL_QWEN3_8B=/path/to/Qwen3-8B` 指定含 `config.json` 的目录。

---

## 2. 生成 / 刷新评测数据

| 场景 | 命令 |
|------|------|
| 重生成 `data/*.json`（各 1200 条） | `python3 scripts/generate_all_eval_data.py` |
| 按 seed=42、每文件 20 条刷新 `data/seed42/` | `python3 -c "from pathlib import Path; from utils.subsample import write_sampled_data_dir; write_sampled_data_dir(Path('data'), Path('data/seed42'), 20, 42)"` |

---

## 3. 环境与 RAG 检索

- **MySQL**：`config/mysql.local.json` 或 `ZHEN_DB_URL` / `--db-url`（NL2SQL 执行、RAG 读库）。
- **FAISS**：`config/rag_retrieval.json`（或 `rag_retrieval.local.json`）。`mode=faiss` 时需存在 `policy.faiss` 与 `policy_chunks.json`；路径相对 **`eval` 包根**解析。句向量默认 **`../../models/temp/text2vec-base-chinese`**（相对 eval → `AIprojects/models/...`）；也可用环境变量 **`ZHEN_MODELS_HUB`** 改模型根目录（见 `utils/model_paths.py`）。
- **EAS / 云 API**：`USE_EAS=1`、`USE_API=1` 等见根目录 **`README.md`**「环境变量」表。

---

## 4. 输出位置

- 汇总与时间戳结果：默认 **`results/`**。
- 按模型（或别名子目录）：**`results/by_model/<名>/`**；带 `--by-model-subdir seed42` 时为 **`results/by_model/seed42/`**。

更完整的依赖说明、PAI-EAS、指标含义见 **`README.md`**。
