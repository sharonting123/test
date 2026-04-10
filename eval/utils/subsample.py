"""评测集随机子抽样（快速验链路）。"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")

_DATASET_FILES = ("classification.json", "nl2sql.json", "rag.json")


def maybe_subsample(
    items: list[T],
    max_samples: int | None,
    seed: int,
) -> tuple[list[T], dict[str, Any]]:
    """
    若 max_samples 为 None 或 <=0 或 len(items)<=max，则返回全量副本；
    否则用 random.Random(seed).sample 无放回抽取 max_samples 条（顺序不保证与原文一致）。
    """
    n = len(items)
    if max_samples is None or max_samples <= 0 or n <= max_samples:
        return list(items), {
            "full_n": n,
            "used_n": n,
            "subsampled": False,
            "seed": seed,
        }
    rng = random.Random(seed)
    out = rng.sample(items, max_samples)
    return out, {
        "full_n": n,
        "used_n": max_samples,
        "subsampled": True,
        "seed": seed,
    }


def write_sampled_data_dir(
    source_data_dir: Path,
    dest_dir: Path,
    max_samples: int | None,
    sample_seed: int,
) -> dict[str, Any]:
    """
    从 source_data_dir 读取三个 JSON，按与评测相同的 maybe_subsample 规则写入 dest_dir，
    并写入 _sampling_meta.json（含每文件 full_n/used_n/seed）。
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    bundle: dict[str, Any] = {
        "sample_seed": sample_seed,
        "max_samples": max_samples,
        "source_data_dir": str(source_data_dir.resolve()),
        "files": {},
    }
    for name in _DATASET_FILES:
        src = source_data_dir / name
        if not src.is_file():
            continue
        raw = json.loads(src.read_text(encoding="utf-8"))
        samples, info = maybe_subsample(raw, max_samples, sample_seed)
        (dest_dir / name).write_text(
            json.dumps(samples, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        bundle["files"][name] = info
    (dest_dir / "_sampling_meta.json").write_text(
        json.dumps(bundle, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return bundle
