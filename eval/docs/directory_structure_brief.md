# `eval` 目录结构（简版）

项目根目录：`codes/eval`  
更新时间：2026-04-09

## 1) 核心入口

- `run_eval.py`：三任务评测主入口（分类 / NL2SQL / RAG）
- `scripts/benchmark_vector_db_perf.py`：五个外置向量库性能压测（写入、QPS、P99）
- `scripts/benchmark_model_db_retrieval_matrix.py`：模型 × 向量库 检索质量矩阵
- `scripts/benchmark_faiss_perf.py`：FAISS 基线性能

## 2) 本轮新增与常用脚本

- `scripts/plot_search_throughput_comparison.py`：从 `vector_db_perf_*.json` + `agents/*/index_info.json` 自动画 3 张图
- `scripts/make_macos_eval_snippet.py`：生成苹果风格代码框示例图
- `gen_macos_code_box.py`：macOS 风格代码图通用生成器

## 3) 当前常看结果文件

- `results/vector_db_perf_qwen3.json`
- `results/vector_db_perf_bge_m3.json`
- `results/retrieval_matrix_qwen3.json`
- `results/retrieval_matrix_bge_m3.json`
- `results/faiss_perf_qwen3_v20260407.json`
- `agents/qwen3-embedding-0.6b/index_info.json`（FAISS 基线）
- `agents/bge-m3/index_info.json`（FAISS 基线）

## 4) 当前常用图表产物

- `chart_4_search_qps_comparison_v2.png`
- `chart_4_p99_latency_comparison_v2.png`
- `chart_5_write_throughput_comparison_v2.png`
- `macos_vector_db_eval_core.png`

## 5) 文档

- `docs/embedding_retrieval_evaluation_report.md`：Embedding + 向量库报告主文档
- `docs/directory_structure.md`：完整版目录结构
- `docs/directory_structure_brief.md`：本简版
