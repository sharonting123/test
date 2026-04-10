#!/usr/bin/env python3
"""
从 MySQL shggzy_policy 拉取原始正文并重新分块，然后按多个 embedding 模型分别生成：
- /mnt/workspace/AIprojects/agents/<model_alias>/policy_chunks.json（结构化，含 policy_id/chunk_index/title/detail_url/text）
- /mnt/workspace/AIprojects/agents/<model_alias>/policy.faiss（FAISS IndexFlatIP，向量 L2 归一化）
- model_name.txt / index_info.json

依赖：
- config/mysql.local.json（或 mysql.json）
- pip install sentence-transformers faiss-cpu sqlalchemy pymysql

示例（在 eval 目录下）：
  python scripts/rebuild_policy_chunks_from_mysql_and_build_faiss.py \\
    --table shggzy_policy \\
    --channel gjzcfg --max-chunk-chars 520 --chunk-overlap 80 \\
    --device cuda \\
    --model qwen3-embedding-0.6b /mnt/workspace/AIprojects/models/embedding/qwen3-embedding-0.6B \\
    --model bge-m3 /mnt/workspace/AIprojects/models/embedding/bge-m3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import create_engine, text

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(EVAL_ROOT))

from utils.mysql_settings import load_mysql_config, policy_table_config, sqlalchemy_url_from_config


def _normalize_ws(s: str) -> str:
    return " ".join((s or "").strip().split())


def _split_long_chars(piece: str, max_chars: int, overlap: int) -> list[str]:
    piece = _normalize_ws(piece)
    if not piece:
        return []
    if len(piece) <= max_chars:
        return [piece]
    out = []
    start = 0
    while start < len(piece):
        end = min(start + max_chars, len(piece))
        seg = piece[start:end].strip()
        if seg:
            out.append(seg)
        if end >= len(piece):
            break
        start = max(0, end - overlap)
    return out


def chunk_body_text(text: str, max_chars: int, overlap: int) -> list[str]:
    text = (text or "").replace("\r\n", "\n").strip()
    if not text:
        return []
    paragraphs = [_normalize_ws(p) for p in text.split("\n") if p.strip()]
    if not paragraphs:
        paragraphs = [_normalize_ws(text)]

    raw_pieces: list[str] = []
    buf = ""
    for p in paragraphs:
        if not buf:
            buf = p
        elif len(buf) + 1 + len(p) <= max_chars:
            buf = f"{buf}\n{p}"
        else:
            raw_pieces.extend(_split_long_chars(buf, max_chars, overlap))
            buf = p
    if buf:
        raw_pieces.extend(_split_long_chars(buf, max_chars, overlap))

    chunks: list[str] = []
    for piece in raw_pieces:
        piece = _normalize_ws(piece)
        if not piece:
            continue
        if len(piece) <= max_chars:
            chunks.append(piece)
        else:
            chunks.extend(_split_long_chars(piece, max_chars, overlap))
    return [c for c in chunks if c]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="MySQL shggzy_policy → chunks → per-model FAISS")
    ap.add_argument("--out-base-dir", type=Path, default=Path("/mnt/workspace/AIprojects/agents"))
    ap.add_argument("--table", default=None, help="默认读取 mysql.local.json 的 policy.table 或 shggzy_policy")
    ap.add_argument("--id-column", default=None)
    ap.add_argument("--title-column", default=None)
    ap.add_argument("--body-column", default=None)
    ap.add_argument("--link-column", default=None)
    ap.add_argument("--channel", default="gjzcfg", help="按渠道过滤（默认 gjzcfg）")
    ap.add_argument("--max-chunk-chars", type=int, default=520)
    ap.add_argument("--chunk-overlap", type=int, default=80)
    ap.add_argument("--min-body-chars", type=int, default=0)
    ap.add_argument("--limit-rows", type=int, default=None, help="可选：仅取前 N 条政策（按 id 升序）")

    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument(
        "--model",
        action="append",
        nargs=2,
        metavar=("ALIAS", "MODEL_DIR_OR_ID"),
        help="可重复：每个 embedding 模型一组（目录或 HF id）",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_mysql_config()
    if not cfg:
        raise SystemExit("未找到 config/mysql.local.json 或 mysql.json")

    pol = policy_table_config(cfg)
    table = (args.table or pol.get("table") or "shggzy_policy").strip()
    id_c = (args.id_column or pol.get("id_column") or "id").strip()
    body_c = (args.body_column or pol.get("body_column") or "body_text").strip()
    link_c = (args.link_column or pol.get("link_column") or "detail_url").strip()
    title_c = (args.title_column or pol.get("title_column") or "title").strip()

    if not args.model:
        raise SystemExit("请至少指定一个 --model ALIAS PATH")

    url = sqlalchemy_url_from_config(cfg)
    engine = create_engine(url, pool_pre_ping=True)

    limit_sql = f"LIMIT {int(args.limit_rows)}" if args.limit_rows is not None else ""
    if int(args.min_body_chars) <= 0:
        sql = text(
            f"SELECT `{id_c}`, `{title_c}`, `{body_c}`, `{link_c}` FROM `{table}` "
            f"WHERE `channel` = :channel "
            f"AND `{body_c}` IS NOT NULL "
            f"AND CHAR_LENGTH(TRIM(`{body_c}`)) > 0 "
            f"ORDER BY `{id_c}` ASC {limit_sql}"
        )
        params = {"channel": str(args.channel)}
    else:
        sql = text(
            f"SELECT `{id_c}`, `{title_c}`, `{body_c}`, `{link_c}` FROM `{table}` "
            f"WHERE `channel` = :channel "
            f"AND `{body_c}` IS NOT NULL "
            f"AND CHAR_LENGTH(TRIM(`{body_c}`)) > :min_chars "
            f"ORDER BY `{id_c}` ASC {limit_sql}"
        )
        params = {"channel": str(args.channel), "min_chars": int(args.min_body_chars)}

    t0 = time.perf_counter()
    with engine.connect() as conn:
        rows = conn.execute(sql, params).fetchall()
    fetch_s = time.perf_counter() - t0
    if not rows:
        raise SystemExit(f"未从 {table} 拉取到任何正文记录")

    chunks: list[dict[str, Any]] = []
    for r in rows:
        pid, title, body, link = r[0], r[1] or "", r[2] or "", r[3] or ""
        pid_i = int(pid)
        title_s = str(title).strip()
        link_s = str(link).strip() if link else ""
        parts = chunk_body_text(
            str(body),
            int(args.max_chunk_chars),
            int(args.chunk_overlap),
        )
        for cix, part in enumerate(parts):
            head = f"【政策 id={pid_i}】{title_s}\n" if title_s else f"【政策 id={pid_i}】\n"
            chunks.append(
                {
                    "policy_id": pid_i,
                    "chunk_index": int(cix),
                    "title": title_s,
                    "detail_url": link_s,
                    "text": head + part.strip(),
                }
            )

    if not chunks:
        raise SystemExit("分块结果为空，请检查 max_chunk_chars/stride 或库中正文内容")

    print(f"[ok] fetched policies={len(rows)} in {fetch_s:.2f}s, chunks={len(chunks)}")

    texts = [c["text"] for c in chunks]

    import faiss
    from sentence_transformers import SentenceTransformer

    try:
        import torch

        dev = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
        if args.device == "cuda" and dev == "cpu":
            print("[warn] CUDA 不可用，改用 cpu")
    except Exception:
        dev = "cpu"

    out_base = args.out_base_dir.resolve()
    out_base.mkdir(parents=True, exist_ok=True)

    for alias, model_name in args.model:
        alias_s = str(alias).strip()
        if not alias_s:
            raise SystemExit("model alias 不能为空")
        mn = str(model_name).strip()
        local = Path(mn).expanduser()
        st_id = str(local.resolve()) if local.is_dir() else mn

        out_dir = out_base / alias_s
        out_dir.mkdir(parents=True, exist_ok=True)

        t_enc0 = time.perf_counter()
        st = SentenceTransformer(st_id, device=dev)
        emb = st.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
            batch_size=max(1, int(args.batch_size)),
        ).astype("float32")
        t_enc1 = time.perf_counter()

        dim = int(emb.shape[1])
        t_wr0 = time.perf_counter()
        index = faiss.IndexFlatIP(dim)
        index.add(emb)
        faiss.write_index(index, str(out_dir / "policy.faiss"))
        t_wr1 = time.perf_counter()

        (out_dir / "policy_chunks.json").write_text(
            json.dumps(chunks, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (out_dir / "model_name.txt").write_text(st_id + "\n", encoding="utf-8")

        info = {
            "source": "mysql",
            "mysql_host": str(cfg.get("host")),
            "mysql_db": str(cfg.get("database")),
            "table": table,
            "id_column": id_c,
            "title_column": title_c,
            "body_column": body_c,
            "link_column": link_c,
            "channel": str(args.channel),
            "min_body_chars": int(args.min_body_chars),
            "chunk_max_chars": int(args.max_chunk_chars),
            "chunk_overlap": int(args.chunk_overlap),
            "n_rows": int(len(rows)),
            "n_chunks": int(len(chunks)),
            "embedding_model": st_id,
            "dimension": dim,
            "index_type": "IndexFlatIP",
            "device": dev,
            "encode_wall_s": round(float(t_enc1 - t_enc0), 4),
            "write_wall_s": round(float(t_wr1 - t_wr0), 4),
        }
        (out_dir / "index_info.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[ok] {alias_s}: dim={dim} encode_s={info['encode_wall_s']} write_s={info['write_wall_s']} -> {out_dir}")


if __name__ == "__main__":
    main()

