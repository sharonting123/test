# Qwen3-8B-Instruct 评测分析（seed42n100，run 20260405_094610）

本文档整理 **`results/by_model/qwen3-8b-instruct/seed42n100/`** 目录下 **`20260405_094610`** 一次完整跑分的结果：数据为 **`data/seed42n100`**（每任务随机 **100** 条，seed=42），本地 GPU，MySQL 已配置且 **未** 使用 `--no-exec`。

---

## 1. 目录与产物

| 文件 / 目录 | 说明 |
|-------------|------|
| `20260405_094610.json` | 主结果：`meta` + `results`（三任务 × zeroshot/fewshot，含完整 `details`） |
| `20260405_094610_summary.json` | 按模型名聚合的同一套结果 |
| `20260405_094610_report.md` | 自动生成的 Markdown 报告 |
| `generations/classification.json` | 分类场景合并明细 |
| `generations/nl2sql.json` | NL2SQL 合并明细 |
| `generations/rag.json` | RAG 合并明细 |

**Meta 摘要**

- `run_id`: `20260405_094610`
- `model`: `qwen3-8b-instruct`
- `data_dir`: `eval/data/seed42n100`
- `db_configured`: true，`no_exec`: false

---

## 2. Classification（100 条）

| 模式 | accuracy | macro_f1 | accuracy_lenient | macro_f1_lenient | n_unknown | 耗时（约） |
|------|----------|----------|------------------|------------------|-----------|------------|
| zeroshot | 1.0 | 1.0 | 1.0 | 1.0 | 0 | ~280 s |
| fewshot | 1.0 | 1.0 | 1.0 | 1.0 | 0 | ~255 s |

在该 100 条子集上，严格/宽松分类均为 **满分**，无 `UNKNOWN`。

---

## 3. NL2SQL（100 条）

### 3.1 指标（分子 / 分母）

与 `evaluators/nl2sql_eval.py` 及 `scripts/analyze_nl2sql_results.py` 重算一致。

| 指标 | zeroshot | fewshot |
|------|----------|---------|
| valid_sql_rate | 89 / 100 = **0.89** | 75 / 100 = **0.75** |
| exact_match | 9 / 100 = **0.09** | 24 / 100 = **0.24** |
| exec_ref_ok_rate | 100 / 100 = **1.0** | 100 / 100 = **1.0** |
| exec_pred_ok_rate | 79 / 100 = **0.79** | 53 / 100 = **0.53** |
| exec_accuracy | 53 / 100 = **0.53** | 46 / 100 = **0.46** |
| exec_accuracy_on_both_ok | 53 / 79 ≈ **0.6709** | 46 / 53 ≈ **0.8679** |

**解读要点**

- 金标与库 **全部可用**（`exec_ref_ok_rate = 1`），指标主要反映模型与 SQL 抽取/执行质量。
- **Zeroshot**：预测 SQL **合法且执行成功** 约占 **79%**；全量 **执行结果与金标一致** 约 **53%**。在「预测执行成功」的 79 条子集上，约 **67%** 结果一致。
- **Fewshot**：**exact_match** 明显高于 zeroshot，但 **合法率与可执行率** 下降；全量 **exec_accuracy** 略低。在「预测执行成功」的 53 条子集上，约 **87%** 结果一致——**能跑通时更准**，但 **抽不出合法 SQL 或执行报错** 的样本更多。

### 3.2 错题分桶（按 `details` 下标）

**Zeroshot**

| 桶 | 条数 | 含义（见 `docs/nl2sql_evaluation_metrics.md`） |
|----|------|--------------------------------------------------|
| ok | 53 | 执行结果与金标多集合一致 |
| exec_result_mismatch | 26 | 能执行但结果不一致 |
| invalid_or_unparsed_sql | 11 | 未通过合法 SQL 检查 |
| pred_exec_failed | 10 | 合法但数据库执行报错 |

**Fewshot**

| 桶 | 条数 |
|----|------|
| ok | 46 |
| exec_result_mismatch | 7 |
| invalid_or_unparsed_sql | 25 |
| pred_exec_failed | 22 |

### 3.3 复现分析命令

```bash
cd eval
python scripts/analyze_nl2sql_results.py \
  results/by_model/qwen3-8b-instruct/seed42n100/20260405_094610.json \
  --mode zeroshot --wrong-json /tmp/nl2sql_zs_wrong.json
```

指标含义详见：[nl2sql_evaluation_metrics.md](./nl2sql_evaluation_metrics.md)。

---

## 4. RAG（100 条）

| 指标 | zeroshot | fewshot |
|------|----------|---------|
| faithfulness_avg | 0.434 | 0.4223 |
| relevance_avg | 0.8274 | 0.8309 |
| rouge_l_avg | 0.115 | 0.1154 |
| 耗时（约） | ~806 s | ~1069 s |

相关性与 ROUGE 略升；忠实度与 zeroshot 接近。Fewshot 单场景墙钟时间更长（与生成量有关）。

---

## 5. 与 seed42（每任务 20 条）对比

同一模型、同一套指标定义；seed42 结果目录：`results/by_model/qwen3-8b-instruct/seed42/`（`20260404_152340`）。

### NL2SQL zeroshot

| 指标 | seed42 (n=20) | seed42n100 (n=100) |
|------|---------------|---------------------|
| exec_accuracy | 0.40（8/20） | **0.53（53/100）** |
| exec_pred_ok_rate | 0.60 | **0.79** |
| valid_sql_rate | 0.80 | **0.89** |

更大子集上 zeroshot **可执行率与执行准确率** 高于 20 条 smoke 集，小样本不宜单独代表整体。

### NL2SQL fewshot

| 指标 | seed42 (n=20) | seed42n100 (n=100) |
|------|---------------|---------------------|
| exec_accuracy | 0.55（11/20） | **0.46（46/100）** |
| exec_pred_ok_rate | 0.55 | **0.53** |

100 条上全量 **exec_accuracy** 低于 20 条那次，主要因 **invalid + pred_exec_failed** 占比放大；**exec_accuracy_on_both_ok** 仍较高（≈0.87），说明 **能跑通时** fewshot 仍较可靠。

---

## 6. 相关路径（本机）

- 结果目录：`/mnt/workspace/AIprojects/codes/eval/results/by_model/qwen3-8b-instruct/seed42n100/`
- 数据目录：`/mnt/workspace/AIprojects/codes/eval/data/seed42n100/`

---

*文档由评测结果 JSON 与 `analyze_nl2sql_results.py` 对齐整理；若重新跑分产生新的 `run_id`，请同步更新文件名与文中 run 标识。*
