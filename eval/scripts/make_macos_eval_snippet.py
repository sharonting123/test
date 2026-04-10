#!/usr/bin/env python3
"""Generate macOS-style image for eval core snippet."""

from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(EVAL_DIR))

from gen_macos_code_box import create_macos_code_box


SNIPPET = """# 向量库性能主流程（摘自 benchmark_vector_db_perf.py）
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(st_id, device=dev)

# 1) 全量 chunk 编码
t_e0 = time.perf_counter()
emb = model.encode(
    texts,
    normalize_embeddings=True,
    convert_to_numpy=True,
    batch_size=args.batch_size,
).astype("float32")
encode_wall_s = time.perf_counter() - t_e0

# 2) query 一次性编码，供所有后端复用
query_emb = model.encode(
    queries,
    normalize_embeddings=True,
    convert_to_numpy=True,
    batch_size=args.batch_size,
).astype("float32")

# 3) 逐后端压测（Milvus/Qdrant/Weaviate/pgvector/Chroma）
for backend in run_backends:
    row = bench_fns[backend](args, cfg, records, emb, query_emb)
    row.update({
        "encode_wall_s": round(encode_wall_s, 4),
        "write_throughput_chunk_per_s": round(_qps(len(records), row["write_wall_s"]), 2),
        "search_qps": round(row["search_qps"], 2),
        "p99_ms": round(row["p99_ms"], 3),
    })
"""


if __name__ == "__main__":
    out = EVAL_DIR / "macos_vector_db_eval_core.png"
    create_macos_code_box(
        SNIPPET,
        title="benchmark_vector_db_perf.py (core flow)",
        output_file=str(out),
    )
