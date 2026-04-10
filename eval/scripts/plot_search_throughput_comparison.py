#!/usr/bin/env python3
"""
基于 vector_db_perf 结果绘制向量库性能对比图：
- 检索吞吐（QPS）
- 尾延迟（P99）
- 写入吞吐（chunk/s）

默认读取：
- results/vector_db_perf_qwen3.json
- results/vector_db_perf_bge_m3.json
- agents/qwen3-embedding-0.6b/index_info.json
- agents/bge-m3/index_info.json

输出（3 张小图）：
- codes/eval/chart_4_search_qps_comparison_v2.png
- codes/eval/chart_4_p99_latency_comparison_v2.png
- codes/eval/chart_5_write_throughput_comparison_v2.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_DIR = SCRIPT_DIR.parent

DEFAULT_QWEN_JSON = EVAL_DIR / "results" / "vector_db_perf_qwen3.json"
DEFAULT_BGE_JSON = EVAL_DIR / "results" / "vector_db_perf_bge_m3.json"
DEFAULT_QWEN_FAISS_JSON = EVAL_DIR.parent.parent / "agents" / "qwen3-embedding-0.6b" / "index_info.json"
DEFAULT_BGE_FAISS_JSON = EVAL_DIR.parent.parent / "agents" / "bge-m3" / "index_info.json"
DEFAULT_OUT_DIR = EVAL_DIR

BACKEND_ORDER = ["faiss", "milvus", "qdrant", "weaviate", "pgvector", "chroma"]
BACKEND_LABEL = {
    "faiss": "FAISS",
    "milvus": "Milvus",
    "qdrant": "Qdrant",
    "weaviate": "Weaviate",
    "pgvector": "pgvector",
    "chroma": "Chroma",
}


# Use common CJK-capable font fallback.
matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False


def _load_perf(path: Path) -> dict[str, dict[str, float]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("results") or []
    out: dict[str, dict[str, float]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        b = str(row.get("backend") or "").lower().strip()
        if b in BACKEND_ORDER:
            out[b] = {
                "search_qps": float(row.get("search_qps") or 0.0),
                "p99_ms": float(row.get("p99_ms") or 0.0),
                "write_tput": float(row.get("write_throughput_chunk_per_s") or 0.0),
            }
    return out


def _fmt(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


def _fmt_k(v: float) -> str:
    if v >= 1000:
        return f"{v / 1000.0:.1f}k"
    return f"{v:.1f}"


def _save_rel(path: Path) -> None:
    try:
        rel = path.relative_to(EVAL_DIR.parent.parent)
    except ValueError:
        rel = path
    print(f"[OK] {rel.as_posix()}")


def _merge_faiss(perf: dict[str, dict[str, float]], faiss_json: Path) -> None:
    data = json.loads(faiss_json.read_text(encoding="utf-8"))
    perf["faiss"] = {
        "search_qps": float(data.get("search_qps") or 0.0),
        "p99_ms": float(data.get("latency_ms_p99") or 0.0),
        "write_tput": float(data.get("write_throughput_chunk_per_s") or 0.0),
    }


def plot(qwen_json: Path, bge_json: Path, qwen_faiss_json: Path, bge_faiss_json: Path, out_dir: Path) -> None:
    qwen = _load_perf(qwen_json)
    bge = _load_perf(bge_json)
    _merge_faiss(qwen, qwen_faiss_json)
    _merge_faiss(bge, bge_faiss_json)

    missing = [
        b
        for b in BACKEND_ORDER
        if b not in qwen or b not in bge
    ]
    if missing:
        raise SystemExit(f"缺少后端数据: {missing}. 请检查 JSON 文件是否完整。")

    labels = [BACKEND_LABEL[b] for b in BACKEND_ORDER]
    qwen_qps = [qwen[b]["search_qps"] for b in BACKEND_ORDER]
    bge_qps = [bge[b]["search_qps"] for b in BACKEND_ORDER]
    qwen_p99 = [qwen[b]["p99_ms"] for b in BACKEND_ORDER]
    bge_p99 = [bge[b]["p99_ms"] for b in BACKEND_ORDER]
    qwen_write = [qwen[b]["write_tput"] for b in BACKEND_ORDER]
    bge_write = [bge[b]["write_tput"] for b in BACKEND_ORDER]

    x = np.arange(len(BACKEND_ORDER))
    width = 0.36

    out_dir.mkdir(parents=True, exist_ok=True)

    # 图 1：检索吞吐（QPS）
    fig1, ax_qps = plt.subplots(figsize=(8, 3.8))
    bars1 = ax_qps.bar(
        x - width / 2,
        qwen_qps,
        width,
        label="qwen3",
        color="#1f77b4",
        alpha=0.85,
        edgecolor="black",
    )
    bars2 = ax_qps.bar(
        x + width / 2,
        bge_qps,
        width,
        label="bge-m3",
        color="#ff7f0e",
        alpha=0.85,
        edgecolor="black",
    )

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax_qps.text(
                bar.get_x() + bar.get_width() / 2,
                h,
                _fmt(h),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax_qps.set_ylabel("Search QPS (queries/s)", fontsize=10, fontweight="bold")
    ax_qps.set_title("Search Throughput", fontsize=11, fontweight="bold")
    ax_qps.set_xticks(x)
    ax_qps.set_xticklabels(labels)
    ax_qps.grid(axis="y", alpha=0.3, linestyle="--")
    ax_qps.set_axisbelow(True)
    ax_qps.legend(fontsize=9, loc="upper right")
    plt.tight_layout()
    out_qps = out_dir / "chart_4_search_qps_comparison_v2.png"
    fig1.savefig(out_qps, dpi=300, bbox_inches="tight")
    plt.close(fig1)
    _save_rel(out_qps)

    # 图 2：尾延迟（P99）
    fig2, ax_p99 = plt.subplots(figsize=(8, 3.8))
    bars3 = ax_p99.bar(
        x - width / 2,
        qwen_p99,
        width,
        label="qwen3",
        color="#1f77b4",
        alpha=0.85,
        edgecolor="black",
    )
    bars4 = ax_p99.bar(
        x + width / 2,
        bge_p99,
        width,
        label="bge-m3",
        color="#ff7f0e",
        alpha=0.85,
        edgecolor="black",
    )
    for bars in (bars3, bars4):
        for bar in bars:
            h = bar.get_height()
            ax_p99.text(
                bar.get_x() + bar.get_width() / 2,
                h,
                _fmt(h),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax_p99.set_ylabel("P99 Latency (ms)", fontsize=10, fontweight="bold")
    ax_p99.set_title("Tail Latency (P99)", fontsize=11, fontweight="bold")
    ax_p99.set_xticks(x)
    ax_p99.set_xticklabels(labels)
    ax_p99.grid(axis="y", alpha=0.3, linestyle="--")
    ax_p99.set_axisbelow(True)
    ax_p99.legend(fontsize=9, loc="upper right")
    plt.tight_layout()
    out_p99 = out_dir / "chart_4_p99_latency_comparison_v2.png"
    fig2.savefig(out_p99, dpi=300, bbox_inches="tight")
    plt.close(fig2)
    _save_rel(out_p99)

    # 图 3：写入吞吐
    fig3, ax_write = plt.subplots(figsize=(8, 3.8))
    bars5 = ax_write.bar(
        x - width / 2,
        qwen_write,
        width,
        label="qwen3",
        color="#1f77b4",
        alpha=0.85,
        edgecolor="black",
    )
    bars6 = ax_write.bar(
        x + width / 2,
        bge_write,
        width,
        label="bge-m3",
        color="#ff7f0e",
        alpha=0.85,
        edgecolor="black",
    )
    for bars in (bars5, bars6):
        for bar in bars:
            h = bar.get_height()
            ax_write.text(
                bar.get_x() + bar.get_width() / 2,
                h,
                _fmt_k(h),
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    ax_write.set_ylabel("Write Throughput (chunks/s)", fontsize=10, fontweight="bold")
    ax_write.set_title("Write Throughput", fontsize=11, fontweight="bold")
    ax_write.set_yscale("log")
    ax_write.set_xticks(x)
    ax_write.set_xticklabels(labels)
    ax_write.grid(axis="y", alpha=0.3, linestyle="--")
    ax_write.set_axisbelow(True)
    ax_write.legend(fontsize=9, loc="upper right")
    plt.tight_layout()
    out_write = out_dir / "chart_5_write_throughput_comparison_v2.png"
    fig3.savefig(out_write, dpi=300, bbox_inches="tight")
    plt.close(fig3)
    _save_rel(out_write)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Plot QPS/P99/write throughput from vector_db_perf JSON files")
    ap.add_argument("--qwen-json", type=Path, default=DEFAULT_QWEN_JSON)
    ap.add_argument("--bge-json", type=Path, default=DEFAULT_BGE_JSON)
    ap.add_argument("--qwen-faiss-json", type=Path, default=DEFAULT_QWEN_FAISS_JSON)
    ap.add_argument("--bge-faiss-json", type=Path, default=DEFAULT_BGE_FAISS_JSON)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    plot(
        args.qwen_json.resolve(),
        args.bge_json.resolve(),
        args.qwen_faiss_json.resolve(),
        args.bge_faiss_json.resolve(),
        args.out_dir.resolve(),
    )


if __name__ == "__main__":
    main()

