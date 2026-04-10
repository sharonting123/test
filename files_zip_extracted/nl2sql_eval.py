"""
eval/evaluators/nl2sql_eval.py
===============================
场景 B：NL2SQL 生成质量评测（报告第三章 / 第四章）

测试集：data/nl2sql.json（15 条）
指标：
    - Execution Accuracy (EX)   生成 SQL 执行结果与标准答案完全匹配
    - Valid SQL 率               语法合法且可执行
    - Exact Match (EM)          SQL 字符串规范化后完全相同（参考指标）
"""

from __future__ import annotations
import json
import re
import sqlparse
from pathlib import Path
from typing import Optional

from models.model_registry import BaseModelWrapper
from utils.prompts import NL2SQL_SYSTEM_ZEROSHOT, NL2SQL_SYSTEM_FEWSHOT


# ── SQL 提取与规范化 ─────────────────────────────────────────────────────────

def _extract_sql(raw: str) -> str:
    """从模型输出中提取第一条 SQL 语句，容忍 markdown 代码块。"""
    # ```sql ... ``` 块
    m = re.search(r"```(?:sql)?\s*(.*?)```", raw, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # 直接以 SELECT/WITH/INSERT 开头的部分
    m = re.search(r"((?:SELECT|WITH|INSERT|UPDATE|DELETE)\b.*)", raw,
                  re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip().rstrip(";") + ";"
    return raw.strip()


def _normalize_sql(sql: str) -> str:
    """关键字大写 + 去除多余空白，用于 Exact Match 对比。"""
    try:
        parsed = sqlparse.format(
            sql,
            keyword_case="upper",
            identifier_case="lower",
            strip_comments=True,
            reindent=False,
        )
        return " ".join(parsed.split())
    except Exception:
        return " ".join(sql.upper().split())


def _is_valid_sql(sql: str) -> bool:
    """粗粒度语法检查：sqlparse 可解析 + 包含 SELECT 关键字。"""
    try:
        stmts = sqlparse.parse(sql)
        if not stmts:
            return False
        stmt = stmts[0]
        has_select = any(
            t.ttype is sqlparse.tokens.Keyword.DML
            for t in stmt.flatten()
        )
        return has_select
    except Exception:
        return False


# ── 执行比对 ─────────────────────────────────────────────────────────────────

def _exec_sql(sql: str, db_url: str) -> Optional[list]:
    """执行 SQL，返回结果集（行列表），失败返回 None。"""
    try:
        import sqlalchemy
        engine = sqlalchemy.create_engine(db_url)
        with engine.connect() as conn:
            result = conn.execute(sqlalchemy.text(sql))
            rows = [tuple(r) for r in result.fetchall()]
        return rows
    except Exception as e:
        return None


def _results_equal(a: Optional[list], b: Optional[list]) -> bool:
    if a is None or b is None:
        return False
    # 顺序无关的集合比较
    return sorted(str(r) for r in a) == sorted(str(r) for r in b)


# ── 评测器 ────────────────────────────────────────────────────────────────────

class NL2SQLEvaluator:
    SYSTEM_PROMPTS = {
        "zeroshot": NL2SQL_SYSTEM_ZEROSHOT,
        "fewshot":  NL2SQL_SYSTEM_FEWSHOT,
    }

    def __init__(self, data_dir: Path, db_url: str = "", no_exec: bool = False, **kwargs):
        data_file = data_dir / "nl2sql.json"
        if not data_file.exists():
            raise FileNotFoundError(f"测试集不存在: {data_file}")
        self.samples = json.loads(data_file.read_text(encoding="utf-8"))
        self.db_url  = db_url
        self.no_exec = no_exec or (not db_url)

    def run(self, model: BaseModelWrapper, mode: str) -> dict:
        system = self.SYSTEM_PROMPTS[mode]
        details = []
        n_valid = n_ex = n_em = 0

        for item in self.samples:
            question   = item["question"]
            gold_sql   = item.get("gold_sql", "")
            gold_rows  = item.get("gold_rows")   # 预存结果集（可选）

            raw      = model.generate(prompt=question, system=system)
            pred_sql = _extract_sql(raw)
            valid    = _is_valid_sql(pred_sql)

            # Exact Match
            em = (_normalize_sql(pred_sql) == _normalize_sql(gold_sql)) if gold_sql else False

            # Execution Accuracy
            if not self.no_exec and valid:
                pred_rows = _exec_sql(pred_sql, self.db_url)
                ref_rows  = gold_rows if gold_rows is not None else (
                    _exec_sql(gold_sql, self.db_url) if gold_sql else None
                )
                ex = _results_equal(pred_rows, ref_rows)
            else:
                ex = None   # 无法评估

            if valid:  n_valid += 1
            if em:     n_em    += 1
            if ex:     n_ex    += 1

            details.append({
                "question":  question,
                "gold_sql":  gold_sql,
                "pred_sql":  pred_sql,
                "valid":     valid,
                "exact_match": em,
                "exec_acc":  ex,
            })

        n = len(self.samples)
        return {
            "valid_sql_rate": round(n_valid / n, 4) if n else 0,
            "exact_match":    round(n_em    / n, 4) if n else 0,
            "exec_accuracy":  round(n_ex    / n, 4) if (n and not self.no_exec) else None,
            "n_samples":      n,
            "no_exec_mode":   self.no_exec,
            "details":        details,
        }
