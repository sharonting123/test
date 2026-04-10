"""
场景 B：NL2SQL。EX 使用 multiset 比较（支持重复行）；仅允许 SELECT/WITH 进入执行路径。
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Optional

import sqlparse

from models.model_registry import BaseModelWrapper
from utils.prompts import NL2SQL_SYSTEM_FEWSHOT, NL2SQL_SYSTEM_ZEROSHOT
from utils.subsample import maybe_subsample

try:
    import sqlalchemy
except ImportError:
    sqlalchemy = None


def _strip_thinking_blocks(text: str) -> str:
    """去掉常见「思考 / reasoning」包裹段，避免其中的 SELECT 字样干扰抽取。"""
    s = text
    # 用 \x3c/\x3e 规避标签字面量，避免与平台侧标记冲突
    patterns = (
        r"\x3cthink\x3e[\s\S]*?\x3c/think\x3e",
        r"\x3creasoning\x3e[\s\S]*?\x3c/reasoning\x3e",
        r"\x3canalysis\x3e[\s\S]*?\x3c/analysis\x3e",
    )
    for pat in patterns:
        s = re.sub(pat, "", s, flags=re.DOTALL | re.IGNORECASE)
    # 兜底：删掉常见思考前缀行（保留后续答案区）
    s = re.sub(r"(?im)^\s*(思考|推理|analysis|reasoning)\s*[:：].*$", "", s)
    return s


def _finalize_sql_fragment(fragment: str) -> str:
    t = fragment.strip()
    if not t:
        return t
    return t.rstrip(";") + ";"


def _extract_sql(raw: str) -> str:
    """
    从模型完整回复中抽取待执行 SQL。
    若模型先输出 thinking / reasoning，再给出答案，则优先采用「最后一个」像样的 SQL 代码块
    或「最后一条」可解析的 SELECT/WITH 语句，减少过程文本污染。
    """
    text = _strip_thinking_blocks(raw)

    blocks = re.findall(r"```(?:sql)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        for body in reversed(blocks):
            cand = body.strip()
            if not cand:
                continue
            if _allowed_sql(cand):
                return _finalize_sql_fragment(cand)
        return blocks[-1].strip()

    # 无代码围栏：收集 … ; 形式的候选，从后往前取第一条能通过语法探测的语句
    candidates = re.findall(
        r"((?:SELECT|WITH)\b[\s\S]{1,8000}?;)",
        text,
        flags=re.IGNORECASE,
    )
    for cand in reversed(candidates):
        frag = cand.strip()
        if _is_valid_sql(frag):
            return frag

    m = re.search(r"((?:SELECT|WITH)\b[\s\S]*)", text, flags=re.IGNORECASE)
    if m:
        return _finalize_sql_fragment(m.group(1))
    return text.strip()


def _normalize_sql(sql: str) -> str:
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


def _allowed_sql(sql: str) -> bool:
    s = sql.strip().upper()
    return s.startswith("SELECT") or s.startswith("WITH")


def _is_valid_sql(sql: str) -> bool:
    if not _allowed_sql(sql):
        return False
    try:
        stmts = sqlparse.parse(sql)
        if not stmts:
            return False
        stmt = stmts[0]
        has_select = any(
            t.ttype is sqlparse.tokens.Keyword.DML for t in stmt.flatten()
        )
        return has_select
    except Exception:
        return False


def _row_sig(row: tuple) -> tuple:
    """将一行转为可比较的元组（统一转字符串，避免 Decimal/datetime 差异）。"""
    out = []
    for x in row:
        if x is None:
            out.append(None)
        else:
            out.append(str(x).strip())
    return tuple(out)


def _results_equal(a: Optional[list], b: Optional[list]) -> bool:
    if a is None or b is None:
        return False
    ca = Counter(_row_sig(tuple(r)) for r in a)
    cb = Counter(_row_sig(tuple(r)) for r in b)
    return ca == cb


def _exec_sql(sql: str, db_url: str) -> tuple[Optional[list], Optional[str]]:
    """执行 SELECT；成功返回 (rows, None)，失败返回 (None, 简短错误信息)。"""
    if sqlalchemy is None:
        return None, "sqlalchemy_not_installed"
    if not (db_url or "").strip():
        return None, "db_url_empty"
    try:
        engine = sqlalchemy.create_engine(db_url, pool_pre_ping=True)
        with engine.connect() as conn:
            result = conn.execute(sqlalchemy.text(sql))
            rows = [tuple(r) for r in result.fetchall()]
        return rows, None
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        return None, msg[:500]


class NL2SQLEvaluator:
    SYSTEM_PROMPTS = {
        "zeroshot": NL2SQL_SYSTEM_ZEROSHOT,
        "fewshot": NL2SQL_SYSTEM_FEWSHOT,
    }

    def __init__(
        self,
        data_dir: Path,
        db_url: str = "",
        no_exec: bool = False,
        max_samples: int | None = None,
        sample_seed: int = 42,
        **kwargs,
    ):
        data_file = data_dir / "nl2sql.json"
        if not data_file.exists():
            raise FileNotFoundError(f"测试集不存在: {data_file}")
        raw = json.loads(data_file.read_text(encoding="utf-8"))
        self.samples, self.sample_info = maybe_subsample(raw, max_samples, sample_seed)
        self.db_url = db_url
        self.no_exec = no_exec or (not db_url)

    def run(self, model: BaseModelWrapper, mode: str) -> dict:
        system = self.SYSTEM_PROMPTS[mode]
        details = []
        n_valid = n_ex = n_em = 0
        n_pred_ok = n_ref_ok = n_both_ok = 0

        questions = [item["question"] for item in self.samples]
        raws, gen_times = model.generate_batch(questions, system=system)
        avg_gen_time_s = (
            round(sum(gen_times) / len(gen_times), 4) if gen_times else 0.0
        )

        for item, raw, gen_s in zip(self.samples, raws, gen_times):
            question = item["question"]
            gold_sql = item.get("gold_sql", "")
            gold_rows = item.get("gold_rows")

            pred_sql = _extract_sql(raw)
            valid = _is_valid_sql(pred_sql)

            em = (
                (_normalize_sql(pred_sql) == _normalize_sql(gold_sql)) if gold_sql else False
            )

            pred_err: Optional[str] = None
            ref_err: Optional[str] = None
            pred_rows: Optional[list] = None
            ref_rows: Optional[list] = None
            ex: Optional[bool] = None

            # Gold 与预测解耦：无论预测是否合法都在库上跑金标 SQL，便于从 exec_ref_ok_rate / ref_exec_error 判断库是否可用。
            if not self.no_exec:
                if gold_rows is not None:
                    ref_rows = gold_rows
                    ref_err = None
                elif gold_sql:
                    ref_rows, ref_err = _exec_sql(gold_sql, self.db_url)
                else:
                    ref_rows = None
                if gold_rows is not None:
                    ref_ok = True
                elif gold_sql:
                    ref_ok = ref_err is None
                else:
                    ref_ok = False
                if ref_ok:
                    n_ref_ok += 1

                if valid:
                    pred_rows, pred_err = _exec_sql(pred_sql, self.db_url)
                    ex = _results_equal(pred_rows, ref_rows)
                    if pred_err is None:
                        n_pred_ok += 1
                    if pred_err is None and ref_ok:
                        n_both_ok += 1

            if valid:
                n_valid += 1
            if em:
                n_em += 1
            if ex:
                n_ex += 1

            row_detail: dict = {
                "question": question,
                "gold_sql": gold_sql,
                "pred_sql": pred_sql,
                "valid": valid,
                "exact_match": em,
                "exec_acc": ex,
                "gen_time_s": round(gen_s, 4),
            }
            if not self.no_exec:
                row_detail["ref_exec_error"] = ref_err
                if valid:
                    row_detail["pred_exec_error"] = pred_err
            details.append(row_detail)

        n = len(self.samples)
        out = {
            "valid_sql_rate": round(n_valid / n, 4) if n else 0,
            "exact_match": round(n_em / n, 4) if n else 0,
            "exec_accuracy": round(n_ex / n, 4) if (n and not self.no_exec) else None,
            "exec_accuracy_on_both_ok": (
                round(n_ex / n_both_ok, 4)
                if (n_both_ok > 0 and not self.no_exec)
                else None
            ),
            "exec_pred_ok_rate": (
                round(n_pred_ok / n, 4) if (n and not self.no_exec) else None
            ),
            "exec_ref_ok_rate": (
                round(n_ref_ok / n, 4) if (n and not self.no_exec) else None
            ),
            "n_samples": n,
            "no_exec_mode": self.no_exec,
            "avg_gen_time_s": avg_gen_time_s,
            "details": details,
        }
        if self.sample_info.get("subsampled"):
            out["sampling"] = dict(self.sample_info)
        return out
