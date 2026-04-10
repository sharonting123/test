"""
场景 A：问题分类路由。
主指标（accuracy / macro_f1）基于严格解析；lenient 供对比，避免关键词回退虚高误导结论。
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from models.model_registry import BaseModelWrapper
from utils.prompts import CLASSIFICATION_SYSTEM_FEWSHOT, CLASSIFICATION_SYSTEM_ZEROSHOT
from utils.subsample import maybe_subsample

VALID_LABELS = {"A", "F"}


def _parse_label_strict(raw: str) -> str:
    """
    仅接受单独 A/F，或文本中与拉丁字母不相邻的 A/F（无关键词启发）。
    注意：不能用 ``\\b([AF])\\b``——在中文紧贴「选A」「答：F」时 \\b 不成立，会误判 UNKNOWN。
    """
    raw_clean = raw.strip()
    if not raw_clean:
        return "UNKNOWN"
    u = raw_clean.upper()
    if u in VALID_LABELS:
        return u
    lines = [ln.strip() for ln in raw_clean.splitlines() if ln.strip()]
    for line in reversed(lines):
        lu = line.upper().strip("。．.！! \t")
        if lu in VALID_LABELS:
            return lu
        m_line = re.match(r"^([AF])[。.．…\s]*$", lu)
        if m_line:
            return m_line.group(1)
    # 与 A–Z 不相邻的 A/F（中文、标点、空白、行首行尾均可）；取最后一次出现作最终答案
    matches = list(re.finditer(r"(?<![A-Z])([AF])(?![A-Z])", u))
    if matches:
        return matches[-1].group(1)
    return "UNKNOWN"


def _parse_label_lenient(raw: str) -> str:
    """在严格规则基础上增加关键词回退，仅供对照。"""
    s = _parse_label_strict(raw)
    if s in VALID_LABELS:
        return s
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
        rec = tp[lbl] / (tp[lbl] + fn[lbl]) if (tp[lbl] + fn[lbl]) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_class[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        f1_list.append(f1)

    macro_f1 = sum(f1_list) / len(f1_list) if f1_list else 0.0
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "n_samples": n,
        "n_unknown": sum(1 for p in y_pred if p == "UNKNOWN"),
    }


class ClassificationEvaluator:
    SYSTEM_PROMPTS = {
        "zeroshot": CLASSIFICATION_SYSTEM_ZEROSHOT,
        "fewshot": CLASSIFICATION_SYSTEM_FEWSHOT,
    }

    def __init__(
        self,
        data_dir: Path,
        max_samples: int | None = None,
        sample_seed: int = 42,
        **kwargs,
    ):
        data_file = data_dir / "classification.json"
        if not data_file.exists():
            raise FileNotFoundError(f"测试集不存在: {data_file}")
        raw = json.loads(data_file.read_text(encoding="utf-8"))
        self.samples, self.sample_info = maybe_subsample(raw, max_samples, sample_seed)

    def run(self, model: BaseModelWrapper, mode: str) -> dict:
        system = self.SYSTEM_PROMPTS[mode]
        y_true: list[str] = []
        y_pred_strict: list[str] = []
        y_pred_lenient: list[str] = []
        details: list[dict] = []

        questions = [item["question"] for item in self.samples]
        raws, gen_times = model.generate_batch(questions, system=system)
        avg_gen_time_s = (
            round(sum(gen_times) / len(gen_times), 4) if gen_times else 0.0
        )

        for item, raw, gen_s in zip(self.samples, raws, gen_times):
            question = item["question"]
            gold = item["label"].upper()

            ps = _parse_label_strict(raw)
            pl = _parse_label_lenient(raw)

            y_true.append(gold)
            y_pred_strict.append(ps)
            y_pred_lenient.append(pl)
            details.append(
                {
                    "question": question,
                    "gold": gold,
                    "pred_strict": ps,
                    "pred_lenient": pl,
                    "raw": raw,
                    "correct_strict": gold == ps,
                    "correct_lenient": gold == pl,
                    "gen_time_s": round(gen_s, 4),
                }
            )

        m_s = _compute_metrics(y_true, y_pred_strict)
        m_l = _compute_metrics(y_true, y_pred_lenient)
        out = {
            "accuracy": m_s["accuracy"],
            "macro_f1": m_s["macro_f1"],
            "accuracy_lenient": m_l["accuracy"],
            "macro_f1_lenient": m_l["macro_f1"],
            "per_class": m_s["per_class"],
            "n_samples": m_s["n_samples"],
            "n_unknown": m_s["n_unknown"],
            "avg_gen_time_s": avg_gen_time_s,
            "details": details,
        }
        if self.sample_info.get("subsampled"):
            out["sampling"] = dict(self.sample_info)
        return out
