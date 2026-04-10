# eval/

甄甄大模型选型评测框架（对应调研报告第三、四章）

## 目录结构

```
eval/
├── run_eval.py              # 主入口
├── data/
│   ├── classification.json  # 场景A：分类路由测试集（20条）
│   ├── nl2sql.json          # 场景B：NL2SQL测试集（15条）
│   └── rag.json             # 场景C：政策RAG测试集（10条）
├── evaluators/
│   ├── classification_eval.py
│   ├── nl2sql_eval.py
│   └── rag_eval.py
├── models/
│   └── model_registry.py    # 6个候选模型统一接入层
├── utils/
│   ├── prompts.py           # Zero-shot / Few-shot 系统提示（对应报告4.2节）
│   └── report.py            # Markdown 汇总报告生成
└── results/                 # 评测结果输出目录（gitignored）
```

## 快速开始

```bash
# 安装依赖
pip install transformers torch sqlparse sqlalchemy

# 基线测试（ChatGLM2，所有场景，zero/fewshot）
python run_eval.py --model chatglm2-6b --task all --mode both

# 单场景快速验证（跳过 SQL 执行）
python run_eval.py --model qwen3-8b-instruct --task nl2sql --no-exec

# 全量对比（所有模型 × 所有场景）
python run_eval.py --model all --task all --mode both

# API 模式（设置环境变量后）
export USE_API=1
export DASHSCOPE_API_KEY=sk-xxx
export ZHIPU_API_KEY=xxx
python run_eval.py --model qwen3-8b-instruct --task all
```

## 环境变量

| 变量 | 说明 | 默认 |
|------|------|------|
| `USE_API` | `1` = 使用 API，`0` = 本地部署 | `0` |
| `DASHSCOPE_API_KEY` | 阿里云 DashScope API Key | - |
| `ZHIPU_API_KEY` | 智谱 AI API Key | - |
| `ZHEN_DB_URL` | MySQL 连接串（NL2SQL 执行准确率用）| - |

## 评测指标（对应报告第五章）

| 场景 | 权重 | 指标 |
|------|------|------|
| 分类路由 | 20% | Accuracy、Macro-F1 |
| NL2SQL | 30% | 执行准确率(EX)、有效SQL率、Exact Match |
| 政策RAG | 25% | 忠实度、答案相关性、ROUGE-L |
| Prompt可塑性 | 10% | Few-shot 相对于 Zero-shot 提升幅度 |
| 推理效率 | 10% | 人工补录（TTFT、Token/s、显存） |
| 工程兼容性 | 5% | 人工评估 |
