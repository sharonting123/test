# `eval` 目录结构（已更新）

项目根目录：`codes/eval`  
更新时间：2026-04-09（基于当前工作区实际文件）

## 更新说明

- 修正了旧文档中的路径描述偏差。
- 补充了当前真实存在的 `docker/` 目录（目前为空）和根目录报告生成脚本/图表文件。
- 同步了 `scripts/`、`config/`、`results/` 的最新组织方式（含多向量库评测与检索矩阵相关脚本/产物）。
- 补充了本轮新增的向量库对比绘图脚本与产物（QPS / P99 / 写入吞吐三张小图）。

## 目录树（主干）

```text
eval
|   .gitignore
|   README.md
|   requirements.txt
|   run_eval.py
|
|   # 根目录报告与图表相关
|   cost_analysis.md
|   report_methodology.md
|   gen_cost_analysis.py
|   gen_report_final.py
|   gen_report_final_v2.py
|   gen_report_docx_v2.py
|   gen_report_charts.py
|   gen_macos_code_box.py
|   chart_4_search_qps_comparison_v2.png
|   chart_4_p99_latency_comparison_v2.png
|   chart_5_write_throughput_comparison_v2.png
|   macos_vector_db_eval_core.png
|   chart_*.png
|   *.docx
|
+---config
|       eas_models.example.json
|       env
|       env.example
|       mysql.example.json
|       mysql.local.json
|       rag_retrieval.json
|       rag_retrieval.example.json
|       rag_retrieval.qdrant.example.json
|       rag_retrieval.milvus.example.json
|       rag_retrieval.weaviate.example.json
|       rag_retrieval.pgvector.example.json
|
+---data
|   |   classification.json
|   |   nl2sql.json
|   |   rag.json
|   |
|   +---seed42
|   \---seed42n100
|
+---docker
|       (预留目录，当前为空)
|
+---docs
|   |   run_commands.md
|   |   directory_structure.md
|   |   evaluation_metrics_reference.md
|   |   evaluation_metrics_by_scenario.md
|   |   nl2sql_evaluation_metrics.md
|   |   gold_label_generation.md
|   |   external_benchmarks_ceval_cmmlu_dusql_dureader.md
|   |   analysis_qwen3_seed42n100_20260405.md
|   |   embedding_retrieval_evaluation_report.md
|   |
|   \---.ipynb_checkpoints
|
+---evaluators
|       classification_eval.py
|       nl2sql_eval.py
|       rag_eval.py
|
+---models
|       model_registry.py
|
+---scripts
|       (数据生成/评测执行/向量库 ingest/smoke/benchmark/report 辅助脚本)
|       benchmark_embedding_retrieval.py
|       benchmark_vector_db_perf.py
|       benchmark_model_db_retrieval_matrix.py
|       benchmark_faiss_perf.py
|       plot_search_throughput_comparison.py
|       make_macos_eval_snippet.py
|       ingest_policy_chunks_to_*.py
|       smoke_*_rag.py
|       run_retrieval_matrix_*.sh
|       run_benchmark_vector_db_*.sh
|       rebuild_policy_chunks_from_mysql_and_build_faiss.py
|       clear_vector_dbs_eval.sh
|       ...
|
+---utils
|       report.py
|       prompts.py
|       model_paths.py
|       retrieval_metrics.py
|       faiss_retriever.py
|       qdrant_retriever.py
|       milvus_retriever.py
|       weaviate_retriever.py
|       pgvector_retriever.py
|       chroma_retriever.py
|       ...
|
\---results
        .gitkeep
        faiss_perf_qwen3_v20260407.json
        vector_db_perf_qwen3.json
        vector_db_perf_bge_m3.json
        retrieval_matrix_qwen3.json
        retrieval_matrix_bge_m3.json
        retrieval_matrix_*.json
        vector_db_perf_*.json
        +---backup
        +---by_model
        +---mmlu_pro
        +---seed42_4model_compare
        \---embedding_*_full_rag
```

## 顶层职责速查

| 路径 | 职责 |
|------|------|
| `run_eval.py` | 评测主入口（模型、任务、模式调度） |
| `config/` | 本地环境、数据库、检索后端配置 |
| `data/` | 原始评测集与固定抽样子集 |
| `evaluators/` | 分类、NL2SQL、RAG 三类评测实现 |
| `models/` | 模型注册与统一推理接口 |
| `utils/` | 提示词、检索、报告、路径与工具函数 |
| `scripts/` | 数据准备、批量运行、向量库 ingest/smoke、性能基准与报表脚本 |
| `docs/` | 运行说明、指标文档、分析文档 |
| `results/` | 评测输出与历史归档（按模型/实验组织） |

## 文档维护建议

- 当目录结构变更后，优先更新本文件与 `README.md` 的“目录结构”相关段落。
- 建议在 `codes/eval` 下执行 `tree /F /A` 获取完整快照，再按本文件风格保留“主干结构 + 关键样例”。
- `results/` 与 `__pycache__/` 为高变更目录，文档中只保留类型级描述，不追踪每次 run 的细粒度文件。
