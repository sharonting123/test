# 四模型指标评价体系（XMind导入版）
## 评测对象
### 四个核心模型
#### qwen3-8b-instruct
#### llama3.1-8b-instruct
#### glm-4-9b-chat
#### chatglm2-6b
### 代码口径来源
#### run_eval.py（主入口）
#### evaluators/classification_eval.py
#### evaluators/nl2sql_eval.py
#### evaluators/rag_eval.py
#### utils/report.py（综合评分）
#### scripts/compute_rag_retrieval_metrics.py（检索层指标）

## 评测框架
### 任务维度
#### classification（分类路由）
#### nl2sql（自然语言转SQL）
#### rag（政策问答）
### 提示模式
#### zeroshot
#### fewshot
### 输出产物
#### 单模型完整JSON
##### results/by_model/<model>/<alias>/<run_id>.json
#### 单模型汇总JSON
##### results/by_model/<model>/<alias>/<run_id>_summary.json
#### 单模型报告
##### results/by_model/<model>/<alias>/<run_id>_report.md

## 指标体系（任务层）
### 分类任务（classification）
#### 主指标（严格口径）
##### accuracy
##### macro_f1
#### 分类子分公式
##### classification_score = (accuracy + macro_f1) / 2
#### 诊断指标
##### accuracy_lenient
##### macro_f1_lenient
##### per_class（A/F精确率召回率F1）
##### n_unknown
##### avg_gen_time_s

### NL2SQL任务（nl2sql）
#### 主指标
##### valid_sql_rate
##### exact_match
##### exec_accuracy（有执行条件时）
#### NL2SQL子分公式
##### 有exec_accuracy
###### nl2sql_score = 0.6*exec_accuracy + 0.3*valid_sql_rate + 0.1*exact_match
##### 无exec_accuracy
###### nl2sql_score = 0.7*valid_sql_rate + 0.3*exact_match
#### 诊断指标
##### exec_accuracy_on_both_ok
##### exec_pred_ok_rate
##### exec_ref_ok_rate
##### no_exec_mode
##### avg_gen_time_s

### RAG任务（rag）
#### 上下文来源优先级
##### 向量库检索（faiss/qdrant/milvus/weaviate/pgvector/chroma）
##### policy_ids + MySQL（db）
##### 样本内context_chunks（json/json_fallback）
#### 主指标
##### faithfulness_avg
##### relevance_avg
##### rouge_l_avg
#### RAG子分公式
##### rag_score = 0.5*faithfulness_avg + 0.4*relevance_avg + 0.1*rouge_l_avg
#### 诊断指标
##### context_source
##### retrieval_meta
##### refusal_markers_present
##### avg_gen_time_s

## Prompt可塑性（10%）
### 定义
#### Few-shot相对Zero-shot提升归一化
#### plasticity = clamp((fewshot_score - zeroshot_score) / (1 - zeroshot_score), 0, 1)
### 计算方式
#### 分类可塑性
#### NL2SQL可塑性
#### RAG可塑性
#### 三者平均 = Prompt可塑性

## 综合加权评分（最终1.0）
### 能力综合（85%）
#### 权重
##### classification：20%
##### nl2sql：30%
##### rag：25%
##### prompt plasticity：10%
#### 公式
##### ability = 0.20*cls + 0.30*sql + 0.25*rag + 0.10*plasticity
#### 模式取值规则
##### 优先fewshot
##### 缺fewshot时回退zeroshot

### 效率与工程综合得分（15%）
#### 常量
##### CH4_COMBINED_MAX = 0.15
##### CH4_EFFICIENCY_WEIGHT = 0.60
##### CH4_ENGINEERING_WEIGHT = 0.40
##### CH4_ENGINEERING_SCORE_FIXED = 1.0
#### 效率分
##### efficiency = 0.5*benchmark子分 + 0.5*time_gate
##### benchmark子分固定1.0
##### time_gate规则
###### 三任务avg_gen_time_s合计（优先fewshot，否则zeroshot）
###### <= 10s 记1
###### > 10s或缺数据 记0
#### 综合得分公式
##### efficiency_engineering_score = 0.15 * (0.60*efficiency + 0.40*1.0)

### 最终总分
#### final_score = ability + efficiency_engineering_score

## 四模型横向对比口径
### 对比脚本
#### scripts/plot_seed42_four_model_radar.py
### 固定模型集合
#### qwen3-8b-instruct
#### llama3.1-8b-instruct
#### glm-4-9b-chat
#### chatglm2-6b
### 数据读取规则
#### 各模型seed42目录最新*_summary.json
### 对齐要求
#### 同一数据子集（建议seed42）
#### 同一mode（建议both）
#### NL2SQL执行策略一致（no_exec一致）
#### RAG检索配置一致（mode/chunks_json/embedding_model/top_k）

## 结果解读（决策层）
### NL2SQL
#### exact_match低但exec_accuracy高
##### 语义正确但表达不一致，优先优化SQL输出规范
### RAG生成
#### relevance高但faithfulness低
##### 答题相关但证据支撑弱，优先优化检索与引用约束
### Prompt策略
#### 可塑性高
##### 适合通过few-shot和提示工程继续提升
### 工程决策
#### 总分接近时
##### 对比效率与工程综合得分、时延、显存、部署兼容与成本

## 复现路径（执行顺序）
### 1) 跑四模型评测
#### run_eval.py --task all --mode both --export-sample-dir data/seed42 --by-model-subdir seed42
### 2) 生成四模型雷达图
#### scripts/plot_seed42_four_model_radar.py --out-dir results/seed42_4model_compare
