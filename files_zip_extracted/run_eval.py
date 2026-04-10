"""
eval/run_eval.py
================
甄甄大模型选型评测主入口

用法：
    python run_eval.py --model qwen3-8b --task all
    python run_eval.py --model chatglm2 --task classification
    python run_eval.py --model all --task nl2sql --mode zeroshot

支持场景：
    - classification  问题分类路由（A类 / F类）
    - nl2sql          自然语言转SQL生成
    - rag             政策问答（RAG 忠实度 + 相关性）

支持模式：
    - zeroshot        零样本（3.x 学习能力测试）
    - fewshot         Few-shot Prompt 引导（4.x 可训练能力测试）
"""

import argparse
import json
import os
import time
from pathlib import Path
from datetime import datetime

from evaluators.classification_eval import ClassificationEvaluator
from evaluators.nl2sql_eval import NL2SQLEvaluator
from evaluators.rag_eval import RAGEvaluator
from models.model_registry import get_model
from utils.report import generate_report

# ── 候选模型清单（与报告第二章一致） ─────────────────────────────────────────
CANDIDATE_MODELS = [
    "chatglm2-6b",          # 基线（现用）
    "qwen3-8b-instruct",    # 重点候选
    "qwen2.5-7b-instruct",  # 稳健备选
    "glm-4-9b-chat",        # 同系升级
    "deepseek-v2-lite",     # 效率候选
    "yi-1.5-9b-chat",       # 对比项
]

TASK_MAP = {
    "classification": ClassificationEvaluator,
    "nl2sql":         NL2SQLEvaluator,
    "rag":            RAGEvaluator,
}


def parse_args():
    parser = argparse.ArgumentParser(description="甄甄大模型选型评测框架")
    parser.add_argument(
        "--model", default="chatglm2-6b",
        help=f"目标模型，或 'all'。可选：{', '.join(CANDIDATE_MODELS)}"
    )
    parser.add_argument(
        "--task", default="all",
        help="评测场景：classification | nl2sql | rag | all"
    )
    parser.add_argument(
        "--mode", default="both",
        choices=["zeroshot", "fewshot", "both"],
        help="提示模式：zeroshot（3.x）/ fewshot（4.x）/ both"
    )
    parser.add_argument(
        "--data-dir", default="data",
        help="测试集根目录（默认 ./data/）"
    )
    parser.add_argument(
        "--output-dir", default="results",
        help="结果输出目录（默认 ./results/）"
    )
    parser.add_argument(
        "--db-url", default=os.getenv("ZHEN_DB_URL", ""),
        help="MySQL 连接串（NL2SQL 执行准确率需要）"
    )
    parser.add_argument(
        "--no-exec", action="store_true",
        help="NL2SQL 跳过实际执行，仅做语法检查"
    )
    return parser.parse_args()


def resolve_models(model_arg: str) -> list[str]:
    if model_arg == "all":
        return CANDIDATE_MODELS
    if model_arg in CANDIDATE_MODELS:
        return [model_arg]
    raise ValueError(f"未知模型: {model_arg}。可选: {CANDIDATE_MODELS}")


def resolve_tasks(task_arg: str) -> list[str]:
    if task_arg == "all":
        return list(TASK_MAP.keys())
    if task_arg in TASK_MAP:
        return [task_arg]
    raise ValueError(f"未知任务: {task_arg}")


def resolve_modes(mode_arg: str) -> list[str]:
    if mode_arg == "both":
        return ["zeroshot", "fewshot"]
    return [mode_arg]


def main():
    args = parse_args()
    models = resolve_models(args.model)
    tasks  = resolve_tasks(args.task)
    modes  = resolve_modes(args.mode)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    all_results = {}

    print(f"\n{'='*60}")
    print(f"  甄甄大模型选型评测  run_id={run_id}")
    print(f"  模型: {models}")
    print(f"  场景: {tasks}")
    print(f"  模式: {modes}")
    print(f"{'='*60}\n")

    for model_name in models:
        print(f"\n▶ 加载模型: {model_name}")
        model = get_model(model_name)
        all_results[model_name] = {}

        for task_name in tasks:
            EvalClass = TASK_MAP[task_name]
            evaluator = EvalClass(
                data_dir  = Path(args.data_dir),
                db_url    = args.db_url,
                no_exec   = args.no_exec,
            )
            all_results[model_name][task_name] = {}

            for mode in modes:
                print(f"  ├─ [{task_name}] mode={mode} ...", end=" ", flush=True)
                t0 = time.time()

                metrics = evaluator.run(model=model, mode=mode)

                elapsed = time.time() - t0
                print(f"完成 ({elapsed:.1f}s)")
                print(f"  │   指标: {json.dumps(metrics, ensure_ascii=False)}")

                all_results[model_name][task_name][mode] = {
                    "metrics": metrics,
                    "elapsed_s": round(elapsed, 2),
                }

        # 单模型结果写盘
        model_out = output_dir / f"{run_id}_{model_name.replace('/', '_')}.json"
        model_out.write_text(
            json.dumps(all_results[model_name], ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

    # 汇总报告
    report_path = output_dir / f"{run_id}_summary.json"
    report_path.write_text(
        json.dumps(all_results, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    generate_report(all_results, output_dir / f"{run_id}_report.md")

    print(f"\n✅ 评测完成，结果写入 {output_dir}/")
    print(f"   汇总: {report_path.name}")


if __name__ == "__main__":
    main()
