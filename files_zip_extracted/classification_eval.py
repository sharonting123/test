"""
eval/evaluators/classification_eval.py
=======================================
场景 A：问题分类路由评测（报告第三章 / 第四章）

测试集：data/classification.json（20 条，A/F 各 10）
指标：Accuracy、Macro-F1、每类 Precision/Recall
"""

from __future__ import annotations
import json
import re
from pathlib import Path
from collections import defaultdict

from models.model_registry import BaseModelWrapper
from utils.prompts import CLASSIFICATION_SYSTEM_ZEROSHOT, CLASSIFICATION_SYSTEM_FEWSHOT


VALID_LABELS = {"A", "F"}


def _parse_label(raw: str) -> str:
    """从模型输出中提取 A 或 F，容忍多余文字。"""
    raw = raw.strip().upper()
    # 优先精确匹配
    if raw in VALID_LABELS:
        return raw
    # 尝试提取首个出现的 A/F
    m = re.search(r"\b([AF])\b", raw)
    if m:
        return m.group(1)
    # 关键词回退
    if "库表" in raw or "SQL" in raw or "数据" in raw:
        return "A"
    if "政策" in raw or "法规" in raw or "规定" in raw:
        return "F"
    return "UNKNOWN"


def _compute_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    labels = sorted(VALID_LABELS)
    n = len(y_true)
    correct = sum(t == p for t, p in zip(y_true, y_pred))
    accuracy = correct / n if n else 0.0

    # 每类 TP / FP / FN
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    for t, p in zip(y_true, y_pred):
        if t == p:
            tp[t] += 1
        else:
            fp[p] += 1
            fn[t] += 1

    per_class = {}
    f1_list = []
    for lbl in labels:
        prec = tp[lbl] / (tp[lbl] + fp[lbl]) if (tp[lbl] + fp[lbl]) else 0.0
        rec  = tp[lbl] / (tp[lbl] + fn[lbl]) if (tp[lbl] + fn[lbl]) else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_class[lbl] = {"precision": round(prec, 4),
                          "recall":    round(rec, 4),
                          "f1":        round(f1, 4)}
        f1_list.append(f1)

    macro_f1 = sum(f1_list) / len(f1_list) if f1_list else 0.0
    return {
        "accuracy":   round(accuracy, 4),
        "macro_f1":   round(macro_f1, 4),
        "per_class":  per_class,
        "n_samples":  n,
        "n_unknown":  sum(1 for p in y_pred if p == "UNKNOWN"),
    }


class ClassificationEvaluator:
    """
    参数
    ----
    data_dir : Path
        根目录，期望有 data/classification.json
    """

    SYSTEM_PROMPTS = {
        "zeroshot": CLASSIFICATION_SYSTEM_ZEROSHOT,
        "fewshot":  CLASSIFICATION_SYSTEM_FEWSHOT,
    }

    def __init__(self, data_dir: Path, **kwargs):
        data_file = data_dir / "classification.json"
        if not data_file.exists():
            raise FileNotFoundError(f"测试集不存在: {data_file}")
        self.samples = json.loads(data_file.read_text(encoding="utf-8"))

    def run(self, model: BaseModelWrapper, mode: str) -> dict:
        system = self.SYSTEM_PROMPTS[mode]
        y_true, y_pred, details = [], [], []

        for item in self.samples:
            question = item["question"]
            gold     = item["label"].upper()

            raw  = model.generate(prompt=question, system=system)
            pred = _parse_label(raw)

            y_true.append(gold)
            y_pred.append(pred)
            details.append({
                "question": question,
                "gold":     gold,
                "pred":     pred,
                "raw":      raw,
                "correct":  gold == pred,
            })

        metrics = _compute_metrics(y_true, y_pred)
        metrics["details"] = details
        return metrics
