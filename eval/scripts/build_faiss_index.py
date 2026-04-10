#!/usr/bin/env python3
"""
从 MySQL shggzy_policy 读取正文，滑窗切分为短片段，句向量编码后写入 FAISS（IndexFlatIP，已 L2 归一化 ≈ 余弦）。

用法（在 eval 目录下）：
    pip install faiss-cpu sentence-transformers pymysql sqlalchemy
    python scripts/build_faiss_index.py --output-dir data/indices

依赖 config/mysql.local.json（或 mysql.json）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(EVAL_ROOT))

import numpy as np
from sqlalchemy import create_engine, text

from utils.faiss_retriever import DEFAULT_TEXT2VEC_MODEL
from utils.mysql_settings import load_mysql_config, sqlalchemy_url_from_config


def sliding_char_chunks(s: str, max_len: int = 450, stride: int = 320) -> list[str]:
    s = s.strip()
    if not s:
        return []
    out = []
    i = 0
    while i < len(s):
        piece = s[i : i + max_len].strip()
        if len(piece) >= 30:
            out.append(piece)
        i += stride
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        default=str(EVAL_ROOT / "data" / "indices"),
        help="输出 policy_ip.faiss / policy_chunks.json",
    )
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_TEXT2VEC_MODEL,
        help="默认 models/temp/text2vec-base-chinese；可改为 HuggingFace id",
    )
    parser.add_argument(
        "--max-chunk-chars",
        type=int,
        default=450,
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=320,
    )
    args = parser.parse_args()

    cfg = load_mysql_config()
    if not cfg:
        raise SystemExit("未找到 config/mysql.local.json 或 mysql.json")

    url = sqlalchemy_url_from_config(cfg)
    pol = cfg.get("policy") or {}
    table = pol.get("table", "shggzy_policy")
    id_c = pol.get("id_column", "id")
    body_c = pol.get("body_column", "body_text")
    title_c = pol.get("title_column", "title")
    link_c = pol.get("link_column", "detail_url")

    for name in (table, id_c, body_c, title_c, link_c):
        if not name.replace("_", "").isalnum():
            raise SystemExit(f"非法标识符: {name}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = create_engine(url, pool_pre_ping=True)
    sql = text(
        f"SELECT `{id_c}`, `{title_c}`, `{body_c}`, `{link_c}` FROM `{table}` "
        f"WHERE `{body_c}` IS NOT NULL AND LENGTH(TRIM(`{body_c}`)) > 50"
    )

    all_chunks: list[str] = []
    with engine.connect() as conn:
        rows = conn.execute(sql).fetchall()

    for row in rows:
        pid, title, body, link = row[0], row[1] or "", row[2] or "", row[3] or ""
        head = f"【政策 id={pid}】{str(title).strip()}\n" if title else f"【政策 id={pid}】\n"
        body_s = str(body).strip()
        link_s = str(link).strip() if link else ""
        for ch in sliding_char_chunks(body_s, args.max_chunk_chars, args.stride):
            block = head + ch
            if link_s:
                block += f"\n原文链接：{link_s}"
            all_chunks.append(block)

    if not all_chunks:
        raise SystemExit("未切出任何片段，请检查表数据")

    print(f"共 {len(all_chunks)} 条向量片段，加载模型 {args.embedding_model} ...")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(args.embedding_model, device="cuda" if __import__(
        "torch"
    ).cuda.is_available() else "cpu")
    emb = model.encode(
        all_chunks,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
        batch_size=32,
    ).astype("float32")

    import faiss

    dim = emb.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(emb)

    faiss_path = out_dir / "policy_ip.faiss"
    chunks_path = out_dir / "policy_chunks.json"
    faiss.write_index(index, str(faiss_path))
    chunks_path.write_text(json.dumps(all_chunks, ensure_ascii=False), encoding="utf-8")

    print(f"写入 {faiss_path}")
    print(f"写入 {chunks_path}（{len(all_chunks)} 条）")


if __name__ == "__main__":
    main()
