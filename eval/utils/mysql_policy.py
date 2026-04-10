"""
从 shggzy_policy（或可配置表名）按主键拉取正文与原文链接，供 RAG 评测注入上下文。
"""

from __future__ import annotations

import re
from typing import Any, Optional

from sqlalchemy import create_engine, text


def _validate_ident(name: str) -> str:
    if not name or not re.match(r"^[a-zA-Z0-9_]+$", name):
        raise ValueError(f"非法的 SQL 标识符: {name!r}")
    return name


def fetch_policy_chunks(
    db_url: str,
    ids: list[int],
    pol: dict[str, Any],
) -> tuple[list[str], list[dict[str, Any]]]:
    """
    按 id 顺序返回 context 文本块列表；每条含 body_text（可截断）与原文链接行。
    """
    if not ids:
        return [], []

    body_max_chars = int(pol.get("body_max_chars", 12000))
    pol_sql = {
        "table": pol["table"],
        "id_column": pol["id_column"],
        "body_column": pol["body_column"],
        "link_column": pol["link_column"],
    }

    ids_int = [int(i) for i in ids]
    tn = _validate_ident(pol_sql["table"])
    idc = _validate_ident(pol_sql["id_column"])
    bc = _validate_ident(pol_sql["body_column"])
    lc = _validate_ident(pol_sql["link_column"])

    in_list = ",".join(str(i) for i in ids_int)
    field_order = ",".join(str(i) for i in ids_int)
    sql = text(
        f"SELECT `{idc}`, `{bc}`, `{lc}` FROM `{tn}` "
        f"WHERE `{idc}` IN ({in_list}) "
        f"ORDER BY FIELD(`{idc}`, {field_order})"
    )

    engine = create_engine(db_url, pool_pre_ping=True)
    chunks: list[str] = []
    meta: list[dict[str, Any]] = []

    with engine.connect() as conn:
        rows = conn.execute(sql).fetchall()

    row_map = {int(r[0]): r for r in rows}
    for i in ids_int:
        r = row_map.get(i)
        if r is None:
            chunks.append(f"(id={i} 在表 {tn} 中未找到记录)")
            meta.append({"id": i, "missing": True})
            continue
        _id, body, link = r[0], r[1] or "", r[2] or ""
        body_s = str(body).strip()
        was_truncated = body_max_chars > 0 and len(body_s) > body_max_chars
        if was_truncated:
            body_s = body_s[:body_max_chars] + "\n\n…(正文已按配置截断，完整内容见原文链接)"
        link_s = str(link).strip() if link else ""
        link_line = f"原文链接：{link_s}" if link_s else "原文链接：（库中为空）"
        chunk = f"{body_s}\n\n{link_line}"
        chunks.append(chunk)
        meta.append(
            {
                "id": i,
                "detail_url": link_s,
                "truncated": was_truncated,
            }
        )

    return chunks, meta
