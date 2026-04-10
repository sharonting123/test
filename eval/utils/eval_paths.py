"""将绝对路径转为相对 eval 包根的路径，便于 JSON/日志可移植。"""

from __future__ import annotations

import os
from pathlib import Path


def eval_package_root() -> Path:
    return Path(__file__).resolve().parent.parent


def relative_to_eval(p: Path | str) -> str:
    """优先 ``relative_to(eval_root)``，否则 ``os.path.relpath``；统一用 POSIX ``/``。"""
    root = eval_package_root().resolve()
    path = Path(p).expanduser()
    rp = path.resolve()
    try:
        return rp.relative_to(root).as_posix()
    except ValueError:
        return Path(os.path.relpath(rp, root)).as_posix()
