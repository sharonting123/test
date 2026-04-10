#!/usr/bin/env python3
"""
甄甄选型模型 — MMLU-Pro 风格多选题测评（与 TIGER-AI-Lab 官方 evaluate_from_api 的 CoT 提示与解析对齐）。

**默认数据源（你的数据）**：eval/data/mmlu_pro/ 下本地文件（与 classification.json 同级惯例）：
  - test.json 或 test.jsonl       必测集
  - validation.json 或 .jsonl     可选，供 few-shot；不存在则 few-shot 为空

也可用**单文件** ``--data-json``（或环境变量 ``ZHEN_MMLU_PRO_DATA``）：顶层含 ``test`` 与 ``validation`` 键。

每条样本字段（与 HF 版 MMLU-Pro 兼容，可增减）：
  - question (str) 题干
  - options (list[str]) 选项，最多 10 个，对应 A–J；可为 "N/A" 的占位（会自动剔除）
  - answer (str) 正确选项字母 A–J；或用 answer_index (int) 0-based
  - category (str) 科目，用于 prompt 与分科统计；可省略，默认为 general
  - question_id 可选；cot_content 可选（validation 里 few-shot 用）

路径环境变量（未设则用默认相对 eval/data/mmlu_pro/）：
  ``ZHEN_MMLU_PRO_DATA`` 单文件 |
  ``ZHEN_MMLU_PRO_TEST`` / ``ZHEN_MMLU_PRO_DEV``

仍可从 HuggingFace 拉取：``--use-hf`` + ``--hf-dataset``。

用法（在 eval 目录下）：
  python scripts/run_mmlu_pro_zhen.py --model qwen3-8b-instruct --max-samples 200
  python scripts/run_mmlu_pro_zhen.py --data-json D:/data/my_mmlu_pro.json --model all

环境：与 run_eval 相同。输出上限：``ZHEN_MMLU_PRO_MAX_TOKENS``（默认 2048）。

参考：https://github.com/TIGER-AI-Lab/MMLU-Pro
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_ROOT = SCRIPT_DIR.parent
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))


def _load_config_env() -> None:
    path = EVAL_ROOT / "config" / "env"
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

from models.model_registry import get_model  # noqa: E402

# 与 run_eval.CANDIDATE_MODELS 一致（deepseek-v2-lite 与 -chat 同权重/API 时只跑其一即可）
DEFAULT_MODELS = [
    "chatglm2-6b",
    "qwen3-8b-instruct",
    "llama3.1-8b-instruct",
    "glm-4-9b-chat",
    "deepseek-v2-lite",
]


def _strip_na_options(row: dict) -> dict:
    opts = [o for o in row["options"] if o != "N/A"]
    out = dict(row)
    out["options"] = opts
    return out


def _resolve_path(s: str) -> Path:
    p = Path(s.strip())
    if p.is_absolute():
        return p.resolve()
    cwd_try = (Path.cwd() / p).resolve()
    if cwd_try.is_file():
        return cwd_try
    return (EVAL_ROOT / p).resolve()


def _parse_json_payload(raw: str) -> object:
    return json.loads(raw)


def _load_jsonl_lines(path: Path) -> list[dict]:
    rows: list[dict] = []
    text = path.read_text(encoding="utf-8")
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _coerce_split_list(data: object, *, role: str) -> list[dict]:
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        for key in ("test", "validation", "dev", "data", "items"):
            if key in data and isinstance(data[key], list):
                if role == "test" and key in ("validation", "dev"):
                    continue
                if role == "dev" and key == "test":
                    continue
                return [x for x in data[key] if isinstance(x, dict)]
        # 单键且值为 list
        if len(data) == 1:
            v = next(iter(data.values()))
            if isinstance(v, list):
                return [x for x in v if isinstance(x, dict)]
    raise ValueError(f"无法从内容解析为 {role} 样本列表（需要 JSON 数组或含 test/validation 的对象）")


def _load_records_file(path: Path, *, role: str) -> list[dict]:
    if not path.is_file():
        return []
    suf = path.suffix.lower()
    if suf == ".jsonl":
        return _load_jsonl_lines(path)
    if suf == ".json":
        data = _parse_json_payload(path.read_text(encoding="utf-8"))
        return _coerce_split_list(data, role=role)
    raise ValueError(f"不支持的文件类型: {path}（请使用 .json 或 .jsonl）")


def _normalize_record(row: dict) -> dict:
    q = row.get("question") or row.get("Question") or row.get("stem")
    if not isinstance(q, str) or not str(q).strip():
        raise ValueError(f"样本缺少非空 question 字段: keys={list(row.keys())}")
    opts = row.get("options")
    if opts is None:
        opts = row.get("choices")
    if not isinstance(opts, (list, tuple)):
        raise ValueError(f"样本 options/choices 须为列表: {row.get('question_id', '')!r}")
    opts = [str(x) for x in opts]

    cat = row.get("category") or row.get("subject") or "general"
    cat = str(cat).strip() or "general"

    letters = "ABCDEFGHIJ"
    ans = row.get("answer")
    if ans is None and row.get("answer_index") is not None:
        ai = int(row["answer_index"])
        if 0 <= ai < min(len(opts), len(letters)):
            ans = letters[ai]
    if ans is None:
        raise ValueError(f"样本缺少 answer 或 answer_index: {row.get('question_id', '')!r}")
    ans = str(ans).strip().upper()
    if len(ans) != 1 or ans not in letters:
        raise ValueError(f"answer 须为单字母 A–J: got {ans!r}")

    out = {
        "question_id": row.get("question_id"),
        "question": str(q).strip(),
        "options": opts,
        "answer": ans,
        "category": cat,
        "cot_content": (row.get("cot_content") or "") if isinstance(row.get("cot_content"), str) else "",
    }
    return _strip_na_options(out)


def load_local_sources(
    *,
    data_json: str,
    test_json: str,
    dev_json: str,
) -> tuple[list[dict], dict[str, list[dict]], str]:
    """
    返回 (test 行, dev 按 category 分桶, 数据来源描述字符串)。
    """
    combined = (data_json or "").strip()
    if combined:
        path = _resolve_path(combined)
        if not path.is_file():
            raise FileNotFoundError(f"未找到数据文件: {path}")
        raw = _parse_json_payload(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"{path} 须为 JSON 对象，且含 test（及可选 validation）键")
        test_raw = raw.get("test")
        if test_raw is None:
            raise ValueError(f"{path} 缺少 test 键")
        if isinstance(test_raw, list):
            test_list = [x for x in test_raw if isinstance(x, dict)]
        else:
            test_list = _coerce_split_list(test_raw, role="test")
        val_raw = raw.get("validation") or raw.get("dev") or []
        if isinstance(val_raw, list):
            val_list = [x for x in val_raw if isinstance(x, dict)]
        elif isinstance(val_raw, dict):
            val_list = _coerce_split_list(val_raw, role="dev")
        else:
            val_list = []
        test_norm = [_normalize_record(dict(x)) for x in test_list]
        val_norm = [_normalize_record(dict(x)) for x in val_list]
        label = str(path)
    else:
        test_path = _resolve_path(test_json)
        if not test_path.is_file():
            raise FileNotFoundError(
                f"未找到测试集文件: {test_path}\n"
                f"请将你的 MMLU-Pro 数据放到该路径，或指定 --test-json / --data-json / 环境变量 ZHEN_MMLU_PRO_DATA。"
            )
        test_norm = [_normalize_record(x) for x in _load_records_file(test_path, role="test")]
        dev_path_str = (dev_json or "").strip()
        val_norm: list[dict] = []
        dev_resolved: Path | None = None
        if dev_path_str:
            dev_resolved = _resolve_path(dev_path_str)
            if dev_resolved.is_file():
                val_norm = [_normalize_record(x) for x in _load_records_file(dev_resolved, role="dev")]
        label = str(test_path)
        if val_norm and dev_resolved is not None:
            label = f"{test_path} | dev={dev_resolved}"

    return test_norm, _rows_by_category(val_norm), label


def load_splits_hf(
    dataset_id: str,
    *,
    data_dir: str | None,
):
    from datasets import load_dataset

    kw: dict = {}
    if data_dir and data_dir.strip():
        kw["data_dir"] = data_dir.strip()
    ds = load_dataset(dataset_id, **kw)
    test = [_normalize_record(dict(r)) for r in ds["test"]]
    val = [_normalize_record(dict(r)) for r in ds["validation"]]
    return test, _rows_by_category(val), f"hf:{dataset_id}"


def _rows_by_category(split) -> dict[str, list[dict]]:
    buckets: dict[str, list[dict]] = defaultdict(list)
    for row in split:
        r = _strip_na_options(row)
        buckets[r["category"]].append(r)
    return dict(buckets)


def format_example(question: str, options: list[str], cot_content: str = "") -> str:
    """与官方 MMLU-Pro evaluate_from_api.format_example 一致。"""
    if cot_content == "":
        cot_content = "Let's think step by step."
    if cot_content.startswith("A: "):
        cot_content = cot_content[3:]
    example = "Question: {}\nOptions: ".format(question)
    choice_map = "ABCDEFGHIJ"
    for i, opt in enumerate(options):
        example += "{}. {}\n".format(choice_map[i], opt)
    if cot_content == "":
        example += "Answer: "
    else:
        example += "Answer: " + cot_content + "\n\n"
    return example


def extract_answer(text: str) -> str | None:
    if not text:
        return None
    pattern = r"answer is \(?([A-J])\)?"
    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    match = re.search(r".*[aA]nswer:\s*([A-J])", text)
    if match:
        return match.group(1).upper()
    pattern = r"\b[A-J]\b(?!.*\b[A-J]\b)"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(0).upper()
    return None


def _pick_fewshot(dev_by_cat: dict[str, list[dict]], category: str, k: int, rng: random.Random) -> list[dict]:
    pool = dev_by_cat.get(category) or []
    if not pool:
        return []
    k = min(k, len(pool))
    return rng.sample(pool, k)


def build_prompt(
    item: dict,
    *,
    dev_by_cat: dict[str, list[dict]],
    fewshot: int,
    rng: random.Random,
) -> str:
    category = item["category"]
    instruction = (
        "The following are multiple choice questions (with answers) about {}. Think step by step and "
        'then output the answer in the format of "The answer is (X)" at the end.\n\n'
    ).format(category)
    prompt = instruction
    if fewshot > 0:
        for ex in _pick_fewshot(dev_by_cat, category, fewshot, rng):
            cot = (ex.get("cot_content") or "").strip()
            prompt += format_example(ex["question"], ex["options"], cot)
    prompt += format_example(item["question"], item["options"])
    return prompt


def _apply_max_tokens(wrapper, n: int) -> None:
    if hasattr(wrapper, "max_new_tokens"):
        wrapper.max_new_tokens = n
        sync = getattr(wrapper, "_sync_hf_generation_config", None)
        if callable(sync) and getattr(wrapper, "_pipeline", None) is not None:
            try:
                sync()
            except Exception:
                pass
    if hasattr(wrapper, "max_tokens"):
        wrapper.max_tokens = n


def subsample_test(test: list[dict], max_samples: int | None, seed: int) -> list[dict]:
    if not max_samples or max_samples <= 0 or max_samples >= len(test):
        return list(test)
    rng = random.Random(seed)
    idx = list(range(len(test)))
    rng.shuffle(idx)
    pick = idx[:max_samples]
    return [test[i] for i in pick]


def _default_data_json() -> str:
    return os.environ.get("ZHEN_MMLU_PRO_DATA", "").strip()


def _default_test_json() -> str:
    return os.environ.get("ZHEN_MMLU_PRO_TEST", "").strip() or str(
        EVAL_ROOT / "data" / "mmlu_pro" / "test.json"
    )


def _default_dev_json() -> str:
    return os.environ.get("ZHEN_MMLU_PRO_DEV", "").strip() or str(
        EVAL_ROOT / "data" / "mmlu_pro" / "validation.json"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MMLU-Pro 评测（甄甄模型注册表）")
    p.add_argument(
        "--model",
        nargs="+",
        default=["qwen3-8b-instruct"],
        help="模型名（可多个）或 all",
    )
    p.add_argument(
        "--data-json",
        default=_default_data_json(),
        help="单文件 JSON：含 test 与可选 validation/dev；设此项时忽略默认 test/validation 路径",
    )
    p.add_argument(
        "--test-json",
        default=_default_test_json(),
        help="测试集 .json / .jsonl（默认 eval/data/mmlu_pro/test.json）",
    )
    p.add_argument(
        "--dev-json",
        default=_default_dev_json(),
        help="few-shot 池 .json / .jsonl（默认 eval/data/mmlu_pro/validation.json，可不存在）",
    )
    p.add_argument(
        "--use-hf",
        action="store_true",
        help="从 HuggingFace 加载 TIGER-Lab/MMLU-Pro（需网络），而非本地文件",
    )
    p.add_argument("--hf-dataset", default="TIGER-Lab/MMLU-Pro", help="与 --use-hf 配合")
    p.add_argument(
        "--hf-data-dir",
        default="",
        help="已缓存的 HF 数据集本地目录（传给 load_dataset data_dir）",
    )
    p.add_argument("--fewshot", type=int, default=0, help="每题从 validation 同科目抽样的 few-shot 条数（0=仅 0-shot CoT）")
    p.add_argument("--max-samples", type=int, default=0, help="仅评测随机子集条数；0 表示全量 test（约 12k）")
    p.add_argument("--seed", type=int, default=42, help="子集抽样与 few-shot 抽样种子")
    p.add_argument(
        "--output-dir",
        default=str(EVAL_ROOT / "results" / "mmlu_pro"),
        help="结果 JSON 目录",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="只加载数据并打印一条 prompt 长度，不加载模型",
    )
    return p.parse_args()


def resolve_models(names: list[str]) -> list[str]:
    if len(names) == 1 and names[0] == "all":
        return list(DEFAULT_MODELS)
    out = []
    for n in names:
        if n == "all":
            out.extend(DEFAULT_MODELS)
        else:
            out.append(n)
    seen = set()
    uniq = []
    for m in out:
        if m not in seen:
            seen.add(m)
            uniq.append(m)
    return uniq


def run_one_model(
    model_name: str,
    test_items: list[dict],
    dev_by_cat: dict[str, list[dict]],
    *,
    fewshot: int,
    seed: int,
    max_tokens: int,
    data_source: str,
) -> dict:
    rng = random.Random(seed)
    wrapper = get_model(model_name)
    _apply_max_tokens(wrapper, max_tokens)

    by_cat: dict[str, dict[str, float]] = defaultdict(lambda: {"corr": 0.0, "wrong": 0.0})
    details: list[dict] = []
    t0 = time.perf_counter()

    for i, item in enumerate(test_items):
        prompt = build_prompt(item, dev_by_cat=dev_by_cat, fewshot=fewshot, rng=rng)
        try:
            raw = wrapper.generate(prompt)
        except Exception as e:
            raw = ""
            err = str(e)
        else:
            err = ""
        pred = extract_answer(raw)
        gold = str(item["answer"]).strip().upper()
        ok = pred == gold if pred else False
        cat = item["category"]
        if ok:
            by_cat[cat]["corr"] += 1
        else:
            by_cat[cat]["wrong"] += 1
        details.append(
            {
                "question_id": item.get("question_id"),
                "category": cat,
                "gold": gold,
                "pred": pred,
                "correct": ok,
                "error": err,
                "response_preview": (raw[:500] + "…") if len(raw) > 500 else raw,
            }
        )
        if (i + 1) % 50 == 0 or i == 0:
            print(f"    [{model_name}] {i + 1}/{len(test_items)} …", flush=True)

    elapsed = time.perf_counter() - t0
    total_corr = sum(v["corr"] for v in by_cat.values())
    total_wrong = sum(v["wrong"] for v in by_cat.values())
    denom = total_corr + total_wrong
    overall = (total_corr / denom) if denom else 0.0
    per_cat_acc = {}
    for k, v in by_cat.items():
        d = v["corr"] + v["wrong"]
        per_cat_acc[k] = (v["corr"] / d) if d else 0.0

    return {
        "model": model_name,
        "dataset": "MMLU-Pro",
        "data_source": data_source,
        "fewshot": fewshot,
        "n_items": len(test_items),
        "elapsed_s": round(elapsed, 2),
        "accuracy": round(overall, 6),
        "per_category_accuracy": {k: round(per_cat_acc[k], 6) for k in sorted(per_cat_acc)},
        "counts": {"correct": int(total_corr), "wrong": int(total_wrong)},
        "details": details,
    }


def main() -> None:
    args = parse_args()
    max_tokens = int(os.environ.get("ZHEN_MMLU_PRO_MAX_TOKENS", "2048").strip() or "2048")

    if args.use_hf:
        test, dev_by_cat, source_label = load_splits_hf(
            args.hf_dataset, data_dir=args.hf_data_dir or None
        )
    else:
        test, dev_by_cat, source_label = load_local_sources(
            data_json=args.data_json or "",
            test_json=args.test_json,
            dev_json=args.dev_json,
        )
    test_items = subsample_test(test, args.max_samples, args.seed)

    if not test_items:
        raise SystemExit("测试集为空：请检查 --test-json / --data-json 或导出文件内容。")

    if args.dry_run:
        rng = random.Random(args.seed)
        p = build_prompt(test_items[0], dev_by_cat=dev_by_cat, fewshot=min(args.fewshot, 2), rng=rng)
        print(f"dry-run: test_size={len(test)} sampled={len(test_items)} prompt_chars={len(p)}")
        print(p[:1200] + ("…" if len(p) > 1200 else ""))
        return

    models = resolve_models(args.model)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"MMLU-Pro: source={source_label!r} models={models} "
        f"n={len(test_items)} fewshot={args.fewshot} max_tokens={max_tokens}"
    )

    for name in models:
        print(f"\n>> {name}")
        try:
            summary = run_one_model(
                name,
                test_items,
                dev_by_cat,
                fewshot=args.fewshot,
                seed=args.seed,
                max_tokens=max_tokens,
                data_source=source_label,
            )
        except Exception as e:
            print(f"  [FAIL] {e}")
            summary = {"model": name, "error": str(e)}

        safe = name.replace("/", "_")
        outp = out_dir / f"mmlu_pro_{safe}.json"
        outp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  accuracy={summary.get('accuracy')} -> {outp}")

    bundle = out_dir / "mmlu_pro_summary.json"
    rows = []
    for p in sorted(out_dir.glob("mmlu_pro_*.json")):
        if p.name == "mmlu_pro_summary.json":
            continue
        try:
            rows.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            pass
    bundle.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n汇总: {bundle}")


if __name__ == "__main__":
    main()
