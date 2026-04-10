# NL2SQL 评测指标说明

本文说明本仓库 `evaluators/nl2sql_eval.py` 中 **NL2SQL 场景**各输出字段的含义、计算方式，以及如何理解指标高低（含一组示例结果的解读）。

实现代码：[`evaluators/nl2sql_eval.py`](../evaluators/nl2sql_eval.py)。

---

## 评测在做什么

1. 对每条样本用模型生成自然语言回答，从中 **抽取一条 SQL**（优先代码块、否则从文本中解析 `SELECT`/`WITH`）。
2. 对预测 SQL 做 **合法性检查**（只读、可解析）。
3. 在配置好 MySQL 且未开启 `--no-exec` 时，将 **金标 SQL** 或数据中的 **gold_rows** 作为参考结果，在库上 **执行预测 SQL**，用 **多集合语义** 比较行结果（支持重复行，行内字段会规范成字符串再比）。

因此指标同时反映：**格式与语法**、**字符串是否与金标一致**、**执行是否成功**、**结果是否与金标一致**。

---

## 指标一览

| 字段 | 类型 | 含义（一句话） |
|------|------|----------------|
| `valid_sql_rate` | 0～1 | 预测被抽出的 SQL 通过「只读 + 可解析」检查的比例 |
| `exact_match` | 0～1 | 预测 SQL 与金标 SQL 在规范化后 **字符串完全相同** 的比例 |
| `exec_accuracy` | 0～1 或 null | 预测结果集与金标结果集 **多集合相等** 的比例（除以 **总样本数**） |
| `exec_accuracy_on_both_ok` | 0～1 或 null | 仅在「金标可执行成功且预测执行成功」的子集上计算的 **执行结果一致率** |
| `exec_pred_ok_rate` | 0～1 或 null | 预测 SQL **在库上执行成功**（无报错）的比例 |
| `exec_ref_ok_rate` | 0～1 或 null | 金标侧 **参考结果可用**（有 gold_rows 或金标 SQL 执行成功）的比例 |
| `n_samples` | int | 本评测使用的样本条数 |
| `no_exec_mode` | bool | 为 `true` 时表示未连库或未执行，此时多数 exec 相关指标为 `null` |
| `avg_gen_time_s` | float | 每条样本模型生成耗时的平均值（秒） |

---

## 各指标详细说明

### `valid_sql_rate`（合法 SQL 比例）

- **定义**：抽取后的 `pred_sql` 满足：以 `SELECT` 或 `WITH` 开头，且 `sqlparse` 能解析为包含 DML 的语句。
- **不代表**：能在数据库里执行成功，也不代表结果正确。
- **用途**：快速看模型是否「像样地」输出了查询，而不是胡写或只输出自然语言。

### `exact_match`（字符串级完全匹配）

- **定义**：将预测与金标 `gold_sql` 经 `sqlparse` 格式化（关键字大写、标识符小写、去注释、空白归一）后，字符串完全一致则记 1。
- **特点**：非常严格。等价写法（不同别名、条件顺序、多余括号等）通常算错。
- **用途**：对齐论文中的 exact match；实际业务中往往更看 `exec_accuracy`。

### `exec_accuracy`（执行结果准确率，全样本分母）

- **定义**：在开启执行的前提下，对每条样本若预测 SQL 合法，则执行预测并与金标结果比较；若 **多集合相等**（行可重复，按行内容规范化后计数一致）则记为正确。最终 **正确条数 / 总样本数 `n_samples`**。
- **注意**：若预测不合法、预测执行失败、或金标参考不可用，该条通常难以记为「对」，会拉低分子或使该条天然为错。
- **用途**：端到端「在这批题上答对了几成」；与数据质量、库可用性、抽取失败率都相关。

### `exec_accuracy_on_both_ok`（双可执行子集上的结果一致率）

- **定义**：只统计 **金标参考执行成功** 且 **预测 SQL 执行成功** 的样本；在这些样本上，结果多集合一致的比例 **正确条数 / 该子集大小**。
- **用途**：排除「库挂了 / 金标跑不通 / 预测 SQL 根本执行不了」带来的噪声，更纯粹地反映 **「能跑通时，结果对不对」**。一般 **高于或等于** 在全量上看的体感，因为分母变小了。
- **解读**：若 `exec_ref_ok_rate ≈ 1` 而 `exec_pred_ok_rate` 明显低于 1，说明大量失分来自「SQL 跑不通」；若两者都高但 `exec_accuracy` 仍低，说明「能跑但结果错」。

### `exec_pred_ok_rate`（预测可执行率）

- **定义**：预测 SQL 合法且在配置的 MySQL 上 **执行无异常** 的比例（相对总样本数）。
- **不比较**结果是否与金标一致，只看能否跑完。

#### 执行成功但「没有返回任何行」算成功吗？

**算。** 实现上 `SELECT` 正常跑完、`fetchall()` 得到 **空列表 `[]`** 时仍返回 `(rows, None)`，**没有异常**，因此：

- 计入 **`exec_pred_ok_rate`**（`pred_exec_error` 为空）；
- 与金标比较时，**空结果对空结果** 在多集合意义下 **相等**，若金标也是 0 行，则 **`exec_acc` 为 true**。

只有 **驱动/语法/权限等抛错** 时才会返回 `(None, 错误信息)`，才算执行失败。

### `exec_ref_ok_rate`（金标参考可用率）

- **定义**：数据里若提供 `gold_rows` 则视为金标可用；否则尝试执行 `gold_sql`；成功则记 1。
- **用途**：诊断数据与库环境。若显著低于 1，应先修库、连接串或金标 SQL，再解读模型分数。

### `no_exec_mode`

- 为 `true` 时（未配置 `db_url` 或传入 `--no-exec`）：不做真实执行，`exec_*` 多为 `null`，仅看 `valid_sql_rate` / `exact_match` 等。

### `avg_gen_time_s`

- 每条问题从调用模型到返回文本的平均墙钟时间（秒），与批大小、硬件、模型大小有关，**不表示准确率**。

---

## 示例结果好不好？（一组典型打印）

下面是一组真实可能出现的指标，用于 **说明如何读**，不是固定标准答案：

```json
{
  "valid_sql_rate": 0.89,
  "exact_match": 0.09,
  "exec_accuracy": 0.53,
  "exec_accuracy_on_both_ok": 0.6709,
  "exec_pred_ok_rate": 0.79,
  "exec_ref_ok_rate": 1.0,
  "n_samples": 100,
  "no_exec_mode": false,
  "avg_gen_time_s": 7.1286
}
```

### 简要解读

| 观察 | 说明 |
|------|------|
| `exec_ref_ok_rate = 1.0` | 金标与库环境 **可靠**，分数主要反映模型而非数据/连接问题。 |
| `valid_sql_rate = 0.89` | 绝大多数回复里能抽出像样的 SELECT/WITH。 |
| `exec_pred_ok_rate = 0.79` | 约 **21%** 的题在「合法」之外或执行阶段仍失败（语法边缘、表列名错、权限等）。 |
| `exact_match = 0.09` | 与金标 **逐字 SQL** 一致很少，在开放题上很常见；**不能单独说明模型差**。 |
| `exec_accuracy = 0.53` | 全量 100 条里约一半 **结果与金标一致**；是否「好」取决于基线（随机、规则、小模型）与业务要求。 |
| `exec_accuracy_on_both_ok ≈ 0.67` | 在「预测和金标都能跑通」的子集里，约 **2/3** 结果对；说明在 **可执行** 前提下仍有约 1/3 逻辑/条件错误。 |
| `avg_gen_time_s ≈ 7.1` | 仅作吞吐参考，与好坏无关。 |

### 是否「好」

- **没有绝对阈值**：同一组数在不同题库难度、表复杂度、提示词下不可横向硬比。
- **实用读法**：
  - 优先看 **`exec_accuracy`**（或 **`exec_accuracy_on_both_ok`** 看「纯能力」）与 **`exec_pred_ok_rate`** 的组合；
  - **`exact_match` 低、`exec_accuracy` 中等** 往往表示模型爱写「等价但不同写法」的 SQL，属于常见现象；
  - 若要做迭代，优先拉高 **`exec_pred_ok_rate`**（先能跑），再拉高 **`exec_accuracy_on_both_ok`**（再算对）。

---

## 与命令行参数的关系

- **`run_eval.py --no-exec`**：不连库执行，`no_exec_mode` 为 true，`exec_*` 多为 null。
- **`--db-url` / `config/mysql.local.json`**：提供连接串后才会填充执行类指标。

---

## 从结果 JSON 重算分母 / 分子与错题

脚本 [`scripts/analyze_nl2sql_results.py`](../scripts/analyze_nl2sql_results.py) 读取评测产物，按 `details` **重算**各指标分子、分母，并按原因分桶列出错题（便于两次跑分前后对比）。

**输入（二选一）**

1. `run_eval` 完整结果：`results/by_model/<模型>/<子目录>/<run_id>.json`
2. 导出明细：`results/.../generations/nl2sql.json`（需加 `--from-generations`）

**示例**

```bash
cd eval

# 打印分母、分子、重算 rate，并对照 JSON 里的 metrics
python scripts/analyze_nl2sql_results.py \
  results/by_model/qwen3-8b-instruct/seed42/20260404_152340.json \
  --mode zeroshot

# 将错题（含 question、gold_sql、pred_sql 摘要、错误类型）写入文件
python scripts/analyze_nl2sql_results.py run.json --mode fewshot \
  --wrong-json /tmp/nl2sql_wrong.json

# 两份结果按题目顺序对比（index 对齐）
python scripts/analyze_nl2sql_results.py run_a.json --compare run_b.json --mode zeroshot
```

**分桶含义（错题）**

| 桶 | 含义 |
|----|------|
| `invalid_or_unparsed_sql` | `valid=false`，抽取的 SQL 未通过合法性检查 |
| `pred_exec_failed` | `valid=true` 但预测 SQL 在库上执行报错 |
| `ref_exec_failed` | 金标参考执行失败（`ref_exec_error` 非空） |
| `exec_result_mismatch` | 能执行但 `exec_acc=false`（结果集与金标不一致） |
| `ok` | 该条在评测逻辑下视为通过 |

**关于 `exec_accuracy_on_both_ok` 的分子**  
实现上与 `nl2sql_eval.py` 一致：分子与全量 **`exec_accuracy` 的分子相同**（均为 `exec_acc=True` 的条数），**分母**改为「金标可用且预测执行成功」的条数 `n_both_ok`。

---

## 相关文档

- 运行命令示例：[`docs/run_commands.md`](run_commands.md)
