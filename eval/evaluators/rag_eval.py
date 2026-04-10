"""
场景 C：政策 RAG。

上下文优先级（由高到低）：
1. config/rag_retrieval.json：mode=faiss → FAISS（IndexFlatIP）+ 句向量；mode=qdrant / milvus / weaviate / pgvector / chroma → 对应向量库 + 句向量（需先 ingest）；
2. 样本 policy_id（或 policy_ids）+ MySQL shggzy_policy；
3. 样本内嵌 context_chunks。
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

from models.model_registry import BaseModelWrapper
from utils.faiss_retriever import DEFAULT_TEXT2VEC_MODEL, FaissChunkRetriever
from utils.mysql_policy import fetch_policy_chunks
from utils.mysql_settings import load_mysql_config, policy_table_config
from utils.prompts import RAG_SYSTEM_FEWSHOT, RAG_SYSTEM_ZEROSHOT
from utils.rag_retrieval_config import EVAL_ROOT, load_rag_retrieval_config, resolve_path
from utils.subsample import maybe_subsample


def _lcs_length(a: list, b: list) -> int:
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return 0
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        for j in range(1, n + 1):
            curr[j] = prev[j - 1] + 1 if a[i - 1] == b[j - 1] else max(curr[j - 1], prev[j])
        prev = curr
    return prev[n]


def _rouge_l(pred: str, ref: str) -> float:
    if not pred or not ref:
        return 0.0
    p_chars = list(pred.strip())
    r_chars = list(ref.strip())
    lcs = _lcs_length(p_chars, r_chars)
    prec = lcs / len(p_chars) if p_chars else 0.0
    rec = lcs / len(r_chars) if r_chars else 0.0
    if prec + rec == 0:
        return 0.0
    return round(2 * prec * rec / (prec + rec), 4)


def _auto_faithfulness(answer: str, context_chunks: list[str]) -> float:
    sentences = [s.strip() for s in re.split(r"[。！？\n]", answer) if len(s.strip()) > 5]
    if not sentences:
        return 1.0
    full_context = " ".join(context_chunks)
    supported = 0
    for sent in sentences:
        ngrams_sent = {sent[i : i + 2] for i in range(len(sent) - 1)}
        ngrams_ctx = {full_context[i : i + 2] for i in range(len(full_context) - 1)}
        overlap = len(ngrams_sent & ngrams_ctx)
        if overlap / max(len(ngrams_sent), 1) > 0.3:
            supported += 1
    return round(supported / len(sentences), 4)


def _hallucination_refusal_markers(answer: str) -> bool:
    markers = ["未包含", "无法找到", "文档中没有", "参考文档中未"]
    return any(m in answer for m in markers)


def _answer_relevance(question: str, answer: str) -> float:
    def ngrams(text, n):
        return {text[i : i + n] for i in range(len(text) - n + 1)}

    q_ng = ngrams(question, 2) | ngrams(question, 3)
    a_ng = ngrams(answer, 2) | ngrams(answer, 3)
    if not q_ng:
        return 0.0
    return round(len(q_ng & a_ng) / len(q_ng), 4)


class RAGEvaluator:
    SYSTEM_PROMPTS = {
        "zeroshot": RAG_SYSTEM_ZEROSHOT,
        "fewshot": RAG_SYSTEM_FEWSHOT,
    }

    def __init__(
        self,
        data_dir: Path,
        db_url: str = "",
        mysql_cfg=None,
        max_samples: int | None = None,
        sample_seed: int = 42,
        **kwargs,
    ):
        data_file = data_dir / "rag.json"
        if not data_file.exists():
            raise FileNotFoundError(f"测试集不存在: {data_file}")
        raw = json.loads(data_file.read_text(encoding="utf-8"))
        self.samples, self.sample_info = maybe_subsample(raw, max_samples, sample_seed)
        self.mysql_cfg = mysql_cfg if mysql_cfg is not None else load_mysql_config()
        self.db_url = (db_url or "").strip()
        self.rag_cfg = load_rag_retrieval_config()
        self._faiss: FaissChunkRetriever | None = None
        self._qdrant = None  # 可选 QdrantChunkRetriever，按需 import
        self._milvus = None  # 可选 MilvusChunkRetriever，按需 import
        self._weaviate = None  # 可选 WeaviateChunkRetriever，按需 import
        self._pgvector = None  # 可选 PgvectorChunkRetriever，按需 import
        self._chroma = None  # 可选 ChromaChunkRetriever，按需 import
        mode = (self.rag_cfg.get("mode") or "").strip().lower()
        if mode == "faiss":
            try:
                # 与 config 中相对路径一致：始终以 eval 包根为基准（勿用 data_dir.parent，
                # 否则 --data-dir data/seed42 时会错解到 codes/agents/...）
                idx = resolve_path(EVAL_ROOT, self.rag_cfg["faiss_index"])
                ch = resolve_path(EVAL_ROOT, self.rag_cfg["chunks_json"])
                model = self.rag_cfg.get("embedding_model", DEFAULT_TEXT2VEC_MODEL)
                self._faiss = FaissChunkRetriever(idx, ch, model_name=model)
            except Exception as e:
                hint = ""
                err = f"{type(e).__name__}: {e}"
                low = err.lower()
                if isinstance(e, FileNotFoundError) or "索引不存在" in str(e):
                    hint = (
                        " 请把 policy.faiss / policy_chunks.json 放到 config 所指路径，"
                        "或改 rag_retrieval.local.json 的 faiss_index/chunks_json；"
                        "也可设 mode 为 static 仅用样本内 context_chunks。"
                    )
                elif "sentence_transformers" in low:
                    hint = " 安装句向量依赖：pip install sentence-transformers"
                elif "no module named 'faiss'" in low or "importerror" in low and "faiss" in low:
                    hint = " 安装向量库：pip install faiss-cpu  # 或 faiss-gpu（CUDA）"
                elif "faiss" in low:
                    hint = " 若为缺依赖可 pip install faiss-cpu；若为缺文件请检查索引路径。"
                warnings.warn(f"[RAG] FAISS 未启用，将使用 policy_db / JSON：{err}.{hint}")
        elif mode == "qdrant":
            try:
                from utils.qdrant_retriever import QdrantChunkRetriever

                ch = resolve_path(EVAL_ROOT, self.rag_cfg["chunks_json"])
                model = self.rag_cfg.get("embedding_model", DEFAULT_TEXT2VEC_MODEL)
                url = (self.rag_cfg.get("qdrant_url") or "http://localhost:6333").strip()
                coll = (self.rag_cfg.get("qdrant_collection") or "policy_chunks").strip()
                api_key = (self.rag_cfg.get("qdrant_api_key") or "").strip() or None
                self._qdrant = QdrantChunkRetriever(
                    ch,
                    url=url,
                    collection_name=coll,
                    model_name=model,
                    api_key=api_key,
                )
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                low = err.lower()
                hint = (
                    " 请先 ``python scripts/ingest_policy_chunks_to_qdrant.py`` 写入集合，"
                    "并 pip install qdrant-client；或改 mode 为 faiss/milvus/weaviate/pgvector/chroma/static。"
                )
                if "qdrant" in low or "connection" in low:
                    hint = " 检查 Qdrant 是否已启动（docker compose -f docker-compose.qdrant.yml up -d）。" + hint
                warnings.warn(f"[RAG] Qdrant 未启用，将使用 policy_db / JSON：{err}.{hint}")
        elif mode == "milvus":
            try:
                from utils.milvus_retriever import MilvusChunkRetriever

                ch = resolve_path(EVAL_ROOT, self.rag_cfg["chunks_json"])
                model = self.rag_cfg.get("embedding_model", DEFAULT_TEXT2VEC_MODEL)
                host = (self.rag_cfg.get("milvus_host") or "127.0.0.1").strip()
                port = str(self.rag_cfg.get("milvus_port") or "19530").strip()
                coll = (self.rag_cfg.get("milvus_collection") or "policy_chunks").strip()
                mu = (self.rag_cfg.get("milvus_user") or "").strip()
                mp = (self.rag_cfg.get("milvus_password") or "").strip()
                self._milvus = MilvusChunkRetriever(
                    ch,
                    host=host,
                    port=port,
                    collection_name=coll,
                    model_name=model,
                    user=mu,
                    password=mp,
                )
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                low = err.lower()
                hint = (
                    " 请先 ``python scripts/ingest_policy_chunks_to_milvus.py`` 写入集合，"
                    "并 pip install pymilvus；或改 mode 为 faiss/qdrant/weaviate/pgvector/chroma/static。"
                )
                if "milvus" in low or "connection" in low or "rpc" in low:
                    hint = " 检查 Milvus 是否已启动（docker compose -f docker-compose.milvus.yml up -d，gRPC 19530）。" + hint
                warnings.warn(f"[RAG] Milvus 未启用，将使用 policy_db / JSON：{err}.{hint}")
        elif mode == "weaviate":
            try:
                from utils.weaviate_retriever import (
                    DEFAULT_WEAVIATE_CLASS,
                    WeaviateChunkRetriever,
                )

                ch = resolve_path(EVAL_ROOT, self.rag_cfg["chunks_json"])
                model = self.rag_cfg.get("embedding_model", DEFAULT_TEXT2VEC_MODEL)
                host = (self.rag_cfg.get("weaviate_host") or "localhost").strip()
                http_port = int(self.rag_cfg.get("weaviate_http_port") or 8080)
                grpc_port = int(self.rag_cfg.get("weaviate_grpc_port") or 50051)
                wclass = (self.rag_cfg.get("weaviate_class") or DEFAULT_WEAVIATE_CLASS).strip()
                wkey = (self.rag_cfg.get("weaviate_api_key") or "").strip() or None
                self._weaviate = WeaviateChunkRetriever(
                    ch,
                    host=host,
                    http_port=http_port,
                    grpc_port=grpc_port,
                    class_name=wclass,
                    model_name=model,
                    api_key=wkey,
                )
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                low = err.lower()
                hint = (
                    " 请先 ``python scripts/ingest_policy_chunks_to_weaviate.py`` 写入类，"
                    "并 pip install weaviate-client；或改 mode 为 faiss/qdrant/milvus/pgvector/chroma/static。"
                )
                if "weaviate" in low or "connection" in low or "grpc" in low:
                    hint = (
                        " 检查 Weaviate 是否已启动（docker compose -f docker-compose.weaviate.yml up -d，"
                        "HTTP 8080 / gRPC 50051）。"
                    ) + hint
                warnings.warn(f"[RAG] Weaviate 未启用，将使用 policy_db / JSON：{err}.{hint}")
        elif mode == "pgvector":
            try:
                from utils.pgvector_retriever import PgvectorChunkRetriever

                ch = resolve_path(EVAL_ROOT, self.rag_cfg["chunks_json"])
                model = self.rag_cfg.get("embedding_model", DEFAULT_TEXT2VEC_MODEL)
                dsn = (self.rag_cfg.get("pgvector_dsn") or "").strip()
                tbl = (self.rag_cfg.get("pgvector_table") or "policy_chunks").strip()
                self._pgvector = PgvectorChunkRetriever(
                    ch,
                    dsn=dsn,
                    table_name=tbl,
                    model_name=model,
                )
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                low = err.lower()
                hint = (
                    " 请先 ``python scripts/ingest_policy_chunks_to_pgvector.py`` 写入表，"
                    "并 pip install pgvector psycopg[binary]；或改 mode 为 faiss/qdrant/milvus/weaviate/static。"
                )
                if "postgres" in low or "connection" in low or "psycopg" in low:
                    hint = (
                        " 检查 Postgres 是否已启动（docker compose -f docker-compose.pgvector.yml up -d）。"
                    ) + hint
                warnings.warn(f"[RAG] pgvector 未启用，将使用 policy_db / JSON：{err}.{hint}")

    def _build_context(self, item: dict) -> tuple[list[str], str, list]:
        """
        返回 (context_chunks, context_source, meta)。
        context_source: 'faiss' | 'qdrant' | 'milvus' | 'weaviate' | 'pgvector' | 'chroma' | 'db' | 'json' | 'json_fallback'
        """
        question = item["question"]
        embedded = item.get("context_chunks") or []
        policy_ids = list(item.get("policy_ids") or [])
        if not policy_ids and item.get("policy_id") is not None:
            policy_ids = [int(item["policy_id"])]

        if self._faiss is not None:
            top_k = int(self.rag_cfg.get("top_k", 5))
            chunks, meta = self._faiss.search(question, top_k)
            return chunks, "faiss", meta

        if self._qdrant is not None:
            top_k = int(self.rag_cfg.get("top_k", 5))
            chunks, meta = self._qdrant.search(question, top_k)
            return chunks, "qdrant", meta

        if self._milvus is not None:
            top_k = int(self.rag_cfg.get("top_k", 5))
            chunks, meta = self._milvus.search(question, top_k)
            return chunks, "milvus", meta

        if self._weaviate is not None:
            top_k = int(self.rag_cfg.get("top_k", 5))
            chunks, meta = self._weaviate.search(question, top_k)
            return chunks, "weaviate", meta

        if self._pgvector is not None:
            top_k = int(self.rag_cfg.get("top_k", 5))
            chunks, meta = self._pgvector.search(question, top_k)
            return chunks, "pgvector", meta

        if self._chroma is not None:
            top_k = int(self.rag_cfg.get("top_k", 5))
            chunks, meta = self._chroma.search(question, top_k)
            return chunks, "chroma", meta

        if policy_ids and self.db_url and self.mysql_cfg:
            pol = policy_table_config(self.mysql_cfg)
            try:
                chunks, meta = fetch_policy_chunks(self.db_url, policy_ids, pol)
                return chunks, "db", meta
            except Exception as e:
                if embedded:
                    return list(embedded), "json_fallback", [{"db_error": str(e)}]
                raise

        if embedded:
            return list(embedded), "json", []

        raise ValueError(
            f"样本 {item.get('id', '?')} 既无有效 policy_id/policy_ids+数据库，也无 context_chunks"
        )

    def run(self, model: BaseModelWrapper, mode: str) -> dict:
        system_tpl = self.SYSTEM_PROMPTS[mode]
        details = []
        faithfulness_scores = []
        relevance_scores = []
        rouge_l_scores = []

        prompts: list[str] = []
        systems: list[str] = []
        meta_rows: list[tuple] = []

        for item in self.samples:
            question = item["question"]
            ref_answer = item.get("ref_answer") or ""

            context_chunks, ctx_src, policy_meta = self._build_context(item)

            context_str = "\n".join(
                f"【文档{i+1}】{chunk}" for i, chunk in enumerate(context_chunks)
            )
            system = system_tpl.replace("{context}", context_str)
            prompts.append(question)
            systems.append(system)
            meta_rows.append((item, ref_answer, context_chunks, ctx_src, policy_meta))

        answers, gen_times = model.generate_batch(prompts, systems=systems)
        avg_gen_time_s = (
            round(sum(gen_times) / len(gen_times), 4) if gen_times else 0.0
        )

        for (item, ref_answer, context_chunks, ctx_src, policy_meta), answer, gen_s in zip(
            meta_rows, answers, gen_times
        ):
            question = item["question"]

            faith = _auto_faithfulness(answer, context_chunks)
            relev = _answer_relevance(question, answer)
            rouge = _rouge_l(answer, ref_answer) if ref_answer else None
            halluc = _hallucination_refusal_markers(answer)

            faithfulness_scores.append(faith)
            relevance_scores.append(relev)
            if rouge is not None:
                rouge_l_scores.append(rouge)

            details.append(
                {
                    "question": question,
                    "answer": answer,
                    "ref_answer": ref_answer,
                    "context_source": ctx_src,
                    "retrieval_meta": policy_meta,
                    "faithfulness": faith,
                    "relevance": relev,
                    "rouge_l": rouge,
                    "refusal_markers_present": halluc,
                    "gen_time_s": round(gen_s, 4),
                }
            )

        n = len(self.samples)
        out = {
            "faithfulness_avg": round(sum(faithfulness_scores) / n, 4) if n else 0,
            "relevance_avg": round(sum(relevance_scores) / n, 4) if n else 0,
            "rouge_l_avg": round(sum(rouge_l_scores) / len(rouge_l_scores), 4)
            if rouge_l_scores
            else None,
            "n_samples": n,
            "avg_gen_time_s": avg_gen_time_s,
            "details": details,
        }
        if self.sample_info.get("subsampled"):
            out["sampling"] = dict(self.sample_info)
        return out
