"""
从 config/mysql.local.json（或 mysql.json）加载 MySQL 配置，生成 SQLAlchemy URL，
并提供政策表 shggzy_policy 的字段配置。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote_plus

EVAL_ROOT = Path(__file__).resolve().parent.parent


def _config_paths() -> list[Path]:
    d = EVAL_ROOT / "config"
    return [d / "mysql.local.json", d / "mysql.json"]


def load_mysql_config() -> Optional[dict[str, Any]]:
    for p in _config_paths():
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def sqlalchemy_url_from_config(cfg: dict[str, Any]) -> str:
    pw = quote_plus(str(cfg["password"]))
    user = quote_plus(str(cfg["user"]))
    host = cfg["host"]
    port = int(cfg.get("port", 3306))
    db = cfg["database"]
    charset = cfg.get("charset", "utf8mb4")
    return (
        f"mysql+pymysql://{user}:{pw}@{host}:{port}/{db}?charset={charset}"
    )


def policy_table_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """policy 块可与根级并列，或放在 tables.policy 下。"""
    pol = cfg.get("policy") or cfg.get("tables", {}).get("policy") or {}
    return {
        "table": pol.get("table", pol.get("name", "shggzy_policy")),
        "id_column": pol.get("id_column", "id"),
        "body_column": pol.get("body_column", "body_text"),
        "link_column": pol.get("link_column", "detail_url"),
        "body_max_chars": int(pol.get("body_max_chars", 12000)),
    }
