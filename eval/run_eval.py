"""
甄甄大模型选型评测主入口。

在 eval 目录下执行：
    python run_eval.py --model chatglm2-6b --task all --mode both

PAI-EAS：复制 config/eas_models.example.json 为 config/eas_models.json，填写各服务
Endpoint/Token，并设置 USE_EAS=1。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def _load_config_env() -> None:
    """从 config/env 读入 export KEY=value（不覆盖已在环境中的变量）。"""
    path = SCRIPT_DIR / "config" / "env"
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        if not key or key in os.environ:
            continue
        val = val.strip().strip('"').strip("'")
        os.environ[key] = val


_load_config_env()

from evaluators.classification_eval import ClassificationEvaluator
from evaluators.nl2sql_eval import NL2SQLEvaluator
from evaluators.rag_eval import RAGEvaluator
from models.model_registry import get_model
from utils.mysql_settings import load_mysql_config, sqlalchemy_url_from_config
from utils.report import generate_report
from utils.subsample import write_sampled_data_dir

CANDIDATE_MODELS = [
    "chatglm2-6b",
    "qwen3-8b-instruct",
    "llama3.1-8b-instruct",
    "glm-4-9b-chat",
    "deepseek-v2-lite",
    "deepseek-v2-lite-chat",
]

TASK_MAP = {
    "classification": ClassificationEvaluator,
    "nl2sql": NL2SQLEvaluator,
    "rag": RAGEvaluator,
}


def parse_args():
    parser = argparse.ArgumentParser(description="甄甄大模型选型评测框架")
    parser.add_argument(
        "--model",
        default="chatglm2-6b",
        help=f"目标模型，或 'all'。可选：{', '.join(CANDIDATE_MODELS)}",
    )
    parser.add_argument(
        "--task",
        default="all",
        help="评测场景：classification | nl2sql | rag | all",
    )
    parser.add_argument(
        "--mode",
        default="both",
        choices=["zeroshot", "fewshot", "both"],
        help="提示模式：zeroshot / fewshot / both",
    )
    parser.add_argument(
        "--data-dir",
        default=str(SCRIPT_DIR / "data"),
        help="测试集目录（内含 classification.json、nl2sql.json、rag.json），默认 eval/data",
    )
    parser.add_argument(
        "--output-dir",
        default=str(SCRIPT_DIR / "results"),
        help="结果输出目录，默认 eval/results",
    )
    parser.add_argument(
        "--no-by-model-files",
        action="store_true",
        help="不写入 by_model/<模型名>/ 下按模型拆分的完整 JSON（仅写汇总与报告）",
    )
    parser.add_argument(
        "--db-url",
        default=os.getenv("ZHEN_DB_URL", ""),
        help="MySQL 连接串；未设置时尝试从 config/mysql.local.json 读取",
    )
    parser.add_argument(
        "--no-exec",
        action="store_true",
        help="NL2SQL 跳过实际执行，仅做语法检查",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        metavar="N",
        help="每个任务从对应 JSON 中随机抽取至多 N 条（验链路/省时间）；不设则全量",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=42,
        help="与 --max-samples 配合，固定随机种子以便复现（默认 42）",
    )
    parser.add_argument(
        "--export-sample-dir",
        default="",
        metavar="REL_PATH",
        help=(
            "将抽样后的三个 JSON 写入 eval 下相对路径（如 data/seed42），"
            "本评测改为从该目录读入且不再二次抽样；与 --max-samples/--sample-seed 一致"
        ),
    )
    parser.add_argument(
        "--by-model-subdir",
        default="",
        metavar="NAME",
        help="完整结果 JSON 写入 results/by_model/<NAME>/ 而非按注册模型名分目录；"
        "若设置且非 --no-by-model-files，会额外写入 generations/*.json（仅 details）",
    )
    parser.add_argument(
        "--benchmark-json",
        default="",
        metavar="PATH",
        help="合并 scripts/benchmark_inference.py 生成的 JSON（顶层 models 字段）到报告第四章表",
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


def _merge_generation_details_for_export(
    task_block: dict[str, dict], mode_order: list[str]
) -> dict:
    """
    多模式时合并为「每条样本一条记录」：各模式完全相同的字段提到顶层，
    其余（如 raw、pred_*）放在对应模式键下，避免 zeroshot/fewshot 整表重复。
    单模式时仍为 {mode: [details...]}。
    """
    by_mode: dict[str, list] = {
        m: (task_block.get(m) or {}).get("metrics", {}).get("details") or []
        for m in mode_order
    }
    present = [m for m in mode_order if by_mode[m]]
    if len(present) <= 1:
        m0 = present[0] if present else mode_order[0]
        return {m0: by_mode.get(m0, [])}
    lengths = {len(by_mode[m]) for m in present}
    if len(lengths) != 1:
        return {m: by_mode.get(m, []) for m in mode_order}
    n = next(iter(lengths))
    items: list[dict] = []
    for i in range(n):
        rows = {m: by_mode[m][i] for m in present}
        common_keys = set(rows[present[0]].keys())
        for m in present[1:]:
            common_keys &= set(rows[m].keys())
        shared: dict = {}
        for k in common_keys:
            v0 = rows[present[0]][k]
            if all(rows[m].get(k) == v0 for m in present):
                shared[k] = v0
        out_row: dict = dict(shared)
        for m in present:
            per = {k: v for k, v in rows[m].items() if k not in shared}
            if per:
                out_row[m] = per
        items.append(out_row)
    return {"items": items, "modes": present}


def _preload_model_if_possible(model) -> float | None:
    """
    预加载本地模型权重（若 wrapper 提供 _load），返回耗时秒数。
    返回 None 表示该 wrapper 无显式预加载动作（如 API wrapper）。
    """
    load_fn = getattr(model, "_load", None)
    if not callable(load_fn):
        return None
    t0 = time.time()
    load_fn()
    return time.time() - t0


def main():
    args = parse_args()
    models = resolve_models(args.model)
    tasks = resolve_tasks(args.task)
    modes = resolve_modes(args.mode)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mysql_cfg = load_mysql_config()
    db_url = (args.db_url or "").strip()
    if not db_url and mysql_cfg:
        db_url = sqlalchemy_url_from_config(mysql_cfg)

    data_dir_path = Path(args.data_dir).resolve()
    eval_max_samples = args.max_samples
    eval_data_dir = data_dir_path
    export_rel = (args.export_sample_dir or "").strip()
    if export_rel:
        dest_sample = Path(export_rel)
        if not dest_sample.is_absolute():
            dest_sample = (SCRIPT_DIR / dest_sample).resolve()
        write_sampled_data_dir(data_dir_path, dest_sample, args.max_samples, args.sample_seed)
        eval_data_dir = dest_sample
        eval_max_samples = None
        print(f"  抽样集已写入: {dest_sample}（评测数据目录已切换为此路径，不再二次抽样）")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    all_results = {}
    alias = (args.by_model_subdir or "").strip()
    bench_arg = (args.benchmark_json or "").strip()
    bench_path = None
    if bench_arg:
        bp = Path(bench_arg)
        bench_path = bp.resolve() if bp.is_absolute() else (SCRIPT_DIR / bp).resolve()
        if not bench_path.is_file():
            print(f"  [WARN] --benchmark-json 文件不存在，忽略: {bench_path}")
            bench_path = None

    print(f"\n{'='*60}")
    print(f"  甄甄大模型选型评测  run_id={run_id}")
    print(f"  模型: {models}")
    print(f"  场景: {tasks}")
    print(f"  模式: {modes}")
    print(f"  数据目录: {eval_data_dir}")
    if args.max_samples and args.max_samples > 0:
        print(
            f"  抽样: 每任务随机 ≤{args.max_samples} 条（seed={args.sample_seed}，指标仅作 smoke 参考）"
        )
    else:
        print("  抽样: 全量")
    print(f"  MySQL: {'已解析连接串' if db_url else '未配置（NL2SQL EX / RAG 库读将受限）'}")
    print(f"  USE_EAS={os.environ.get('USE_EAS', '0')} USE_API={os.environ.get('USE_API', '0')}")
    print(f"{'='*60}\n")

    for model_name in models:
        print(f"\n▶ 加载模型: {model_name}")
        model = get_model(model_name)
        preload_s = _preload_model_if_possible(model)
        if preload_s is not None:
            print(f"  ├─ 预加载完成（不计入分场景计时）: {preload_s:.1f}s")
        all_results[model_name] = {}
        model_safe = model_name.replace("/", "_")
        model_out_dir = output_dir / "by_model" / model_safe
        if alias:
            model_out_dir = model_out_dir / alias
        model_out_dir.mkdir(parents=True, exist_ok=True)

        for task_name in tasks:
            EvalClass = TASK_MAP[task_name]
            evaluator = EvalClass(
                data_dir=eval_data_dir,
                db_url=db_url,
                mysql_cfg=mysql_cfg,
                no_exec=args.no_exec,
                max_samples=eval_max_samples,
                sample_seed=args.sample_seed,
            )
            all_results[model_name][task_name] = {}

            for mode in modes:
                if task_name == "classification":
                    print(
                        f"  ├─ [classification] mode={mode} … 运行中（标签 A=库表/SQL，F=政策/法规）",
                        end=" ",
                        flush=True,
                    )
                else:
                    print(f"  ├─ [{task_name}] mode={mode} ...", end=" ", flush=True)
                t0 = time.time()

                metrics = evaluator.run(model=model, mode=mode)

                elapsed = time.time() - t0
                print(f"完成 ({elapsed:.1f}s)")
                brief = {k: v for k, v in metrics.items() if k != "details"}
                print(f"  │   指标: {json.dumps(brief, ensure_ascii=False)}")

                all_results[model_name][task_name][mode] = {
                    "metrics": metrics,
                    "elapsed_s": round(elapsed, 2),
                }

        if not args.no_by_model_files:
            by_model_dir = model_out_dir
            model_payload = {
                "meta": {
                    "run_id": run_id,
                    "model": model_name,
                    "tasks": tasks,
                    "modes": modes,
                    "data_dir": str(eval_data_dir.resolve()),
                    "data_dir_original": str(data_dir_path),
                    "export_sample_dir": export_rel or None,
                    "use_api": os.environ.get("USE_API", "0"),
                    "use_eas": os.environ.get("USE_EAS", "0"),
                    "db_configured": bool(db_url),
                    "no_exec": bool(args.no_exec),
                    "max_samples": args.max_samples,
                    "sample_seed": args.sample_seed,
                },
                "results": all_results[model_name],
            }
            model_file = by_model_dir / f"{run_id}.json"
            model_file.write_text(
                json.dumps(model_payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"  └─ 单模型完整数据: {model_file.relative_to(output_dir)}")
            if alias:
                gdir = by_model_dir / "generations"
                gdir.mkdir(parents=True, exist_ok=True)
                for tname, tblock in all_results[model_name].items():
                    gen_payload = _merge_generation_details_for_export(tblock, modes)
                    (gdir / f"{tname}.json").write_text(
                        json.dumps(gen_payload, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                print(f"  └─ 分场景生成明细: {gdir.relative_to(output_dir)}/")

        model_summary = {model_name: all_results[model_name]}
        summary_path = model_out_dir / f"{run_id}_summary.json"
        summary_path.write_text(
            json.dumps(model_summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        report_path = model_out_dir / f"{run_id}_report.md"
        generate_report(
            model_summary,
            report_path,
            benchmark_json=bench_path,
        )
        print(f"  └─ 汇总: {summary_path.relative_to(output_dir)}")
        print(f"  └─ 报告: {report_path.relative_to(output_dir)}")

    print(f"\n✅ 评测完成，结果写入 {output_dir / 'by_model'}/<模型名>/")
    if not args.no_by_model_files:
        print(f"   分模型目录: {output_dir / 'by_model'}/<模型名>/{run_id}.json")


if __name__ == "__main__":
    main()
