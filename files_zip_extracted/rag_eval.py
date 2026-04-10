"""
eval/evaluators/rag_eval.py
============================
场景 C：政策 RAG 问答评测（报告第三章 / 第四章）

测试集：data/rag.json（10 条，每条含 FAISS 预召回文档块）
指标：
    - Faithfulness（忠实度）  答案每个主张是否有上下文支撑（自动 + 可选人工）
    - Answer Relevance（相关性）  回答是否切中问题要点
    - ROUGE-L                  与参考答案的文本相似度（辅助）
    - Hallucination flag       是否含"参考文档中未包含"等拒答标记
"""

from __future__ import annotations
import json
import re
from pathlib import Path
from typing import Optional

from models.model_registry import BaseModelWrapper
from utils.prompts import RAG_SYSTEM_ZEROSHOT, RAG_SYSTEM_FEWSHOT


# ── ROUGE-L ──────────────────────────────────────────────────────────────────

def _lcs_length(a: list, b: list) -> int:
    """最长公共子序列长度（字符级 token）。"""
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return 0
    # 空间优化版
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        for j in range(1, n + 1):
            curr[j] = prev[j - 1] + 1 if a[i-1] == b[j-1] else max(curr[j-1], prev[j])
        prev = curr
    return prev[n]


def _rouge_l(pred: str, ref: str) -> float:
    if not pred or not ref:
        return 0.0
    # 字符级分词（中文友好）
    p_chars = list(pred.strip())
    r_chars = list(ref.strip())
    lcs = _lcs_length(p_chars, r_chars)
    prec = lcs / len(p_chars) if p_chars else 0.0
    rec  = lcs / len(r_chars) if r_chars else 0.0
    if prec + rec == 0:
        return 0.0
    return round(2 * prec * rec / (prec + rec), 4)


# ── 忠实度（简单自动评估）────────────────────────────────────────────────────

def _auto_faithfulness(answer: str, context_chunks: list[str]) -> float:
    """
    粗粒度：将答案按句切分，检查每句是否与某个文档块有重叠词（精确词级）。
    输出：有上下文支撑的句子比例（0-1）。
    这只是低成本近似；高质量场景应用 LLM-as-Judge。
    """
    sentences = [s.strip() for s in re.split(r"[。！？\n]", answer) if len(s.strip()) > 5]
    if not sentences:
        return 1.0  # 空答案视为未幻觉
    full_context = " ".join(context_chunks)
    supported = 0
    for sent in sentences:
        # 取 2-char n-gram 重叠作为近似
        ngrams_sent = {sent[i:i+2] for i in range(len(sent)-1)}
        ngrams_ctx  = {full_context[i:i+2] for i in range(len(full_context)-1)}
        overlap = len(ngrams_sent & ngrams_ctx)
        if overlap / max(len(ngrams_sent), 1) > 0.3:
            supported += 1
    return round(supported / len(sentences), 4)


def _hallucination_flag(answer: str) -> bool:
    """检测模型是否正确拒答（输出参考文档中未包含相关信息）。"""
    markers = ["未包含", "无法找到", "文档中没有", "参考文档中未"]
    return any(m in answer for m in markers)


def _answer_relevance(question: str, answer: str) -> float:
    """
    关键词覆盖率近似：问题关键词有多少出现在答案中。
    低成本近似，实际建议用 embedding 余弦相似度或 LLM-as-Judge。
    """
    # 中文简单分词：2-char 及 3-char n-gram
    def ngrams(text, n):
        return {text[i:i+n] for i in range(len(text)-n+1)}

    q_ng = ngrams(question, 2) | ngrams(question, 3)
    a_ng = ngrams(answer, 2)   | ngrams(answer, 3)
    if not q_ng:
        return 0.0
    return round(len(q_ng & a_ng) / len(q_ng), 4)


# ── 评测器 ────────────────────────────────────────────────────────────────────

class RAGEvaluator:
    SYSTEM_PROMPTS = {
        "zeroshot": RAG_SYSTEM_ZEROSHOT,
        "fewshot":  RAG_SYSTEM_FEWSHOT,
    }

    def __init__(self, data_dir: Path, **kwargs):
        data_file = data_dir / "rag.json"
        if not data_file.exists():
            raise FileNotFoundError(f"测试集不存在: {data_file}")
        self.samples = json.loads(data_file.read_text(encoding="utf-8"))

    def run(self, model: BaseModelWrapper, mode: str) -> dict:
        system_tpl = self.SYSTEM_PROMPTS[mode]
        details = []
        faithfulness_scores  = []
        relevance_scores     = []
        rouge_l_scores       = []

        for item in self.samples:
            question       = item["question"]
            context_chunks = item.get("context_chunks", [])  # FAISS 预召回结果
            ref_answer     = item.get("ref_answer", "")

            # 将检索文档注入 system prompt
            context_str = "\n".join(
                f"【文档{i+1}】{chunk}" for i, chunk in enumerate(context_chunks)
            )
            system = system_tpl.replace("{context}", context_str)
            answer = model.generate(prompt=question, system=system)

            faith   = _auto_faithfulness(answer, context_chunks)
            relev   = _answer_relevance(question, answer)
            rouge   = _rouge_l(answer, ref_answer) if ref_answer else None
            halluc  = _hallucination_flag(answer)

            faithfulness_scores.append(faith)
            relevance_scores.append(relev)
            if rouge is not None:
                rouge_l_scores.append(rouge)

            details.append({
                "question":        question,
                "answer":          answer,
                "ref_answer":      ref_answer,
                "faithfulness":    faith,
                "relevance":       relev,
                "rouge_l":         rouge,
                "hallucination_refused": halluc,
            })

        n = len(self.samples)
        return {
            "faithfulness_avg":  round(sum(faithfulness_scores) / n, 4) if n else 0,
            "relevance_avg":     round(sum(relevance_scores)    / n, 4) if n else 0,
            "rouge_l_avg":       round(sum(rouge_l_scores) / len(rouge_l_scores), 4)
                                 if rouge_l_scores else None,
            "n_samples":         n,
            "details":           details,
        }
