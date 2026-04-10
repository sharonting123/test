#!/usr/bin/env python3
"""
统一压测 5 个向量库（Milvus/Qdrant/Weaviate/pgvector/Chroma），输出表 B 可直接填充的指标：
- encode_wall_s
- write_wall_s
- write_throughput_chunk_per_s
- search_qps
- p99_ms

口径与 benchmark_faiss_perf.py 对齐：
- 编码耗时：仅 chunks 编码
- 写入耗时：建表/建集合 + 写入 + 建索引（不含 chunks 编码）
- 检索耗时：逐条 query 执行（query 编码 + 向量库 search）
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(EVAL_ROOT))

from utils.rag_retrieval_config import load_rag_retrieval_config, resolve_path

BACKENDS = ("milvus", "qdrant", "weaviate", "pgvector", "chroma")


def _pctl(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), pct))


def _qps(n: int, wall_s: float) -> float:
    if n <= 0 or wall_s <= 0:
        return 0.0
    return float(n / wall_s)


def _load_chunks(path: Path) -> list[dict[str, Any] | str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise SystemExit(f"chunks 须为非空 JSON 数组: {path}")
    return raw


def _chunk_text(rec: dict[str, Any] | str) -> str:
    if isinstance(rec, str):
        return rec
    return (rec.get("text") or "").strip()


def _load_queries(rag_path: Path, max_queries: int | None) -> list[str]:
    raw = json.loads(rag_path.read_text(encoding="utf-8"))
    items = raw.get("items") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        raise SystemExit(f"rag_json 格式非法: {rag_path}")
    out: list[str] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        q = (it.get("question") or "").strip()
        if q:
            out.append(q)
    if max_queries is not None:
        out = out[: max(0, int(max_queries))]
    if not out:
        raise SystemExit(f"未在 rag_json 中解析到有效 question: {rag_path}")
    return out


def _model_device(req_device: str) -> str:
    try:
        import torch

        if req_device == "cpu":
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class _PeakRssMonitor:
    """采样当前进程 RSS，记录阶段内峰值（GB）。"""

    def __init__(self, interval_s: float = 0.02) -> None:
        self.interval_s = max(0.005, float(interval_s))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_rss_bytes = 0
        self._proc = None
        try:
            import psutil  # type: ignore

            self._proc = psutil.Process()
        except Exception:
            self._proc = None

    def _sample_once(self) -> None:
        if self._proc is None:
            return
        try:
            rss = int(self._proc.memory_info().rss)
        except Exception:
            return
        if rss > self.peak_rss_bytes:
            self.peak_rss_bytes = rss

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self._sample_once()
        if self._proc is None:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> float | None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._sample_once()
        if self.peak_rss_bytes <= 0:
            return None
        return float(self.peak_rss_bytes) / (1024**3)


def _gpu_peak_gb() -> float | None:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return float(torch.cuda.max_memory_allocated()) / (1024**3)
    except Exception:
        return None


def _graphql_post(host: str, port: int, gql: str, api_key: str = "") -> dict[str, Any]:
    url = f"http://{host}:{int(port)}/v1/graphql"
    body = json.dumps({"query": gql}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    if api_key:
        req.add_header("X-API-Key", api_key)
    try:
        with urllib.request.urlopen(req, timeout=120.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            raise RuntimeError(f"Weaviate GraphQL HTTPError: {e.code} {raw[:300]}") from e
    except Exception as e:
        raise RuntimeError(f"Weaviate GraphQL 请求失败: {e}") from e


def _bench_milvus(
    args: argparse.Namespace,
    cfg: dict[str, Any],
    records: list[dict[str, Any] | str],
    emb: np.ndarray,
    query_emb: np.ndarray,
) -> dict[str, Any]:
    from pymilvus import Collection, CollectionSchema, DataType, FieldSchema, connections, utility

    host = (args.milvus_host or cfg.get("milvus_host") or "127.0.0.1").strip()
    port = str(args.milvus_port or cfg.get("milvus_port") or "19530").strip()
    user = (args.milvus_user or cfg.get("milvus_user") or "").strip()
    password = (args.milvus_password or cfg.get("milvus_password") or "").strip()
    coll_name = (args.milvus_collection or cfg.get("milvus_collection") or "policy_chunks").strip()
    alias = "eval_bench_milvus"

    if connections.has_connection(alias):
        connections.disconnect(alias)
    kw: dict[str, Any] = {"alias": alias, "host": host, "port": port}
    if user:
        kw["user"] = user
    if password:
        kw["password"] = password
    connections.connect(**kw)

    dim = int(emb.shape[1])
    n = len(records)
    ids = list(range(n))
    policy_ids: list[int] = []
    chunk_indices: list[int] = []
    dataset_tags: list[str] = []
    for rec in records:
        if isinstance(rec, dict):
            policy_ids.append(int(rec.get("policy_id", -1)))
            chunk_indices.append(int(rec.get("chunk_index", -1)))
        else:
            policy_ids.append(-1)
            chunk_indices.append(-1)
        dataset_tags.append(args.dataset_tag)

    t_w0 = time.perf_counter()
    if args.recreate and utility.has_collection(coll_name, using=alias):
        utility.drop_collection(coll_name, using=alias)
    if not utility.has_collection(coll_name, using=alias):
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim),
            FieldSchema(name="policy_id", dtype=DataType.INT64),
            FieldSchema(name="chunk_index", dtype=DataType.INT64),
            FieldSchema(name="dataset_tag", dtype=DataType.VARCHAR, max_length=128),
        ]
        schema = CollectionSchema(fields=fields, description="policy chunks (benchmark)")
        collection = Collection(name=coll_name, schema=schema, using=alias)
    else:
        collection = Collection(name=coll_name, using=alias)

    vecs = [emb[i].tolist() for i in range(n)]
    ib = max(1, int(args.insert_batch))
    for off in range(0, n, ib):
        hi = min(off + ib, n)
        collection.insert(
            [
                ids[off:hi],
                vecs[off:hi],
                policy_ids[off:hi],
                chunk_indices[off:hi],
                dataset_tags[off:hi],
            ]
        )
    collection.flush()
    nlist = min(128, max(8, n // 4))
    collection.create_index(
        field_name="embedding",
        index_params={"metric_type": "IP", "index_type": "IVF_FLAT", "params": {"nlist": nlist}},
    )
    collection.load()
    t_w1 = time.perf_counter()

    top_k = min(max(1, int(args.top_k)), n)
    lat_ms: list[float] = []
    t_s0 = time.perf_counter()
    for i in range(query_emb.shape[0]):
        t0 = time.perf_counter()
        qv = query_emb[i : i + 1].astype("float32")
        kw_s: dict[str, Any] = {
            "data": [qv[0].tolist()],
            "anns_field": "embedding",
            "param": {"metric_type": "IP", "params": {"nprobe": 16}},
            "limit": top_k,
            "output_fields": ["policy_id", "chunk_index"],
        }
        if args.dataset_tag:
            kw_s["expr"] = f'dataset_tag == "{args.dataset_tag}"'
        collection.search(**kw_s)
        t1 = time.perf_counter()
        lat_ms.append((t1 - t0) * 1000.0)
    t_s1 = time.perf_counter()

    return {
        "backend": "milvus",
        "index_type": "IVF_FLAT/IP",
        "write_wall_s": float(t_w1 - t_w0),
        "search_wall_s": float(t_s1 - t_s0),
        "search_qps": _qps(int(query_emb.shape[0]), float(t_s1 - t_s0)),
        "p99_ms": _pctl(lat_ms, 99),
    }


def _bench_qdrant(
    args: argparse.Namespace,
    cfg: dict[str, Any],
    records: list[dict[str, Any] | str],
    emb: np.ndarray,
    query_emb: np.ndarray,
) -> dict[str, Any]:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams

    url = (args.qdrant_url or cfg.get("qdrant_url") or "http://127.0.0.1:6333").strip()
    coll_name = (args.qdrant_collection or cfg.get("qdrant_collection") or "policy_chunks").strip()
    api_key = (args.qdrant_api_key or cfg.get("qdrant_api_key") or "").strip() or None

    client = QdrantClient(url=url, api_key=api_key)
    dim = int(emb.shape[1])
    if args.recreate:
        try:
            client.delete_collection(coll_name)
        except Exception:
            pass
    if not client.collection_exists(coll_name):
        client.create_collection(
            collection_name=coll_name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )

    t_w0 = time.perf_counter()
    points: list[PointStruct] = []
    for i, rec in enumerate(records):
        payload: dict[str, Any] = {"row": i}
        if isinstance(rec, dict):
            payload["policy_id"] = int(rec.get("policy_id", -1))
            payload["chunk_index"] = int(rec.get("chunk_index", -1))
        if args.dataset_tag:
            payload["dataset_tag"] = args.dataset_tag
        points.append(PointStruct(id=i, vector=emb[i].astype("float32").tolist(), payload=payload))
    ib = max(1, int(args.insert_batch))
    for off in range(0, len(points), ib):
        client.upsert(collection_name=coll_name, points=points[off : off + ib])
    t_w1 = time.perf_counter()

    top_k = min(max(1, int(args.top_k)), len(records))
    qfilter = None
    if args.dataset_tag:
        qfilter = Filter(
            must=[FieldCondition(key="dataset_tag", match=MatchValue(value=args.dataset_tag))]
        )
    lat_ms: list[float] = []
    t_s0 = time.perf_counter()
    for i in range(query_emb.shape[0]):
        t0 = time.perf_counter()
        qv = query_emb[i].astype("float32").tolist()
        if hasattr(client, "query_points"):
            client.query_points(
                collection_name=coll_name,
                query=qv,
                limit=top_k,
                with_payload=False,
                query_filter=qfilter,
            )
        else:
            client.search(
                collection_name=coll_name,
                query_vector=qv,
                limit=top_k,
                with_payload=False,
                query_filter=qfilter,
            )
        t1 = time.perf_counter()
        lat_ms.append((t1 - t0) * 1000.0)
    t_s1 = time.perf_counter()

    return {
        "backend": "qdrant",
        "index_type": "HNSW/COSINE",
        "write_wall_s": float(t_w1 - t_w0),
        "search_wall_s": float(t_s1 - t_s0),
        "search_qps": _qps(int(query_emb.shape[0]), float(t_s1 - t_s0)),
        "p99_ms": _pctl(lat_ms, 99),
    }


def _bench_weaviate(
    args: argparse.Namespace,
    cfg: dict[str, Any],
    records: list[dict[str, Any] | str],
    emb: np.ndarray,
    query_emb: np.ndarray,
) -> dict[str, Any]:
    import weaviate
    from weaviate.classes.config import Configure, DataType, Property, VectorDistances
    from weaviate.classes.data import DataObject
    from weaviate.classes.init import Auth

    host = (args.weaviate_host or cfg.get("weaviate_host") or "127.0.0.1").strip()
    http_port = int(args.weaviate_http_port or cfg.get("weaviate_http_port") or 8080)
    grpc_port = int(args.weaviate_grpc_port or cfg.get("weaviate_grpc_port") or 50051)
    class_name = (args.weaviate_class or cfg.get("weaviate_class") or "PolicyChunk").strip()
    api_key = (args.weaviate_api_key or cfg.get("weaviate_api_key") or "").strip()
    named_vector = "default"

    if api_key:
        client = weaviate.connect_to_custom(
            http_host=host,
            http_port=http_port,
            http_secure=False,
            grpc_host=host,
            grpc_port=grpc_port,
            grpc_secure=False,
            auth_credentials=Auth.api_key(api_key),
        )
    else:
        client = weaviate.connect_to_local(host=host, port=http_port, grpc_port=grpc_port)

    try:
        if args.recreate and client.collections.exists(class_name):
            client.collections.delete(class_name)
        if not client.collections.exists(class_name):
            client.collections.create(
                name=class_name,
                vector_config=Configure.Vectors.self_provided(
                    vector_index_config=Configure.VectorIndex.hnsw(distance_metric=VectorDistances.COSINE),
                ),
                properties=[
                    Property(name="row", data_type=DataType.INT),
                    Property(name="policy_id", data_type=DataType.INT),
                    Property(name="chunk_index", data_type=DataType.INT),
                    Property(name="dataset_tag", data_type=DataType.TEXT),
                ],
            )
        coll = client.collections.get(class_name)

        t_w0 = time.perf_counter()
        ib = max(1, int(args.insert_batch))
        n = len(records)
        for off in range(0, n, ib):
            batch_objs: list[DataObject] = []
            for j in range(off, min(off + ib, n)):
                rec = records[j]
                pid = int(rec.get("policy_id", -1)) if isinstance(rec, dict) else -1
                cix = int(rec.get("chunk_index", -1)) if isinstance(rec, dict) else -1
                props: dict[str, Any] = {"row": j, "policy_id": pid, "chunk_index": cix}
                if args.dataset_tag:
                    props["dataset_tag"] = args.dataset_tag
                batch_objs.append(
                    DataObject(
                        properties=props,
                        vector={named_vector: emb[j].astype("float32").tolist()},
                    )
                )
            r = coll.data.insert_many(batch_objs)
            if r.has_errors:
                raise RuntimeError(f"Weaviate insert_many 失败: {r.errors}")
        t_w1 = time.perf_counter()

        top_k = min(max(1, int(args.top_k)), len(records))
        lat_ms: list[float] = []
        t_s0 = time.perf_counter()
        for i in range(query_emb.shape[0]):
            t0 = time.perf_counter()
            qv = query_emb[i].astype("float32").tolist()
            where_clause = ""
            if args.dataset_tag:
                tag = args.dataset_tag.replace('"', '\\"')
                where_clause = f'where: {{ path: ["dataset_tag"], operator: Equal, valueText: "{tag}" }}'
            gql = f"""
            {{
              Get {{
                {class_name}(
                  nearVector: {{ vector: {json.dumps(qv)}, targetVectors: ["{named_vector}"] }}
                  {where_clause}
                  limit: {top_k}
                ) {{
                  row
                  _additional {{ distance certainty }}
                }}
              }}
            }}
            """
            payload = _graphql_post(host, http_port, gql, api_key=api_key)
            if payload.get("errors"):
                raise RuntimeError(f"Weaviate nearVector 错误: {payload.get('errors')}")
            t1 = time.perf_counter()
            lat_ms.append((t1 - t0) * 1000.0)
        t_s1 = time.perf_counter()
    finally:
        client.close()

    return {
        "backend": "weaviate",
        "index_type": "HNSW/COSINE",
        "write_wall_s": float(t_w1 - t_w0),
        "search_wall_s": float(t_s1 - t_s0),
        "search_qps": _qps(int(query_emb.shape[0]), float(t_s1 - t_s0)),
        "p99_ms": _pctl(lat_ms, 99),
    }


def _bench_pgvector(
    args: argparse.Namespace,
    cfg: dict[str, Any],
    records: list[dict[str, Any] | str],
    emb: np.ndarray,
    query_emb: np.ndarray,
) -> dict[str, Any]:
    import re

    from pgvector.psycopg import register_vector
    from psycopg import connect

    dsn = (args.pgvector_dsn or cfg.get("pgvector_dsn") or "").strip()
    tbl = (args.pgvector_table or cfg.get("pgvector_table") or "policy_chunks").strip()
    if not dsn:
        raise RuntimeError("pgvector_dsn 为空，请在配置或参数中指定")
    if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", tbl):
        raise RuntimeError(f"非法表名: {tbl!r}")

    conn = connect(dsn, autocommit=True)
    dim = int(emb.shape[1])
    n = len(records)
    try:
        t_w0 = time.perf_counter()
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        with conn.cursor() as cur:
            if args.recreate:
                cur.execute(f"DROP TABLE IF EXISTS {tbl}")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {tbl} (
                    id BIGINT PRIMARY KEY,
                    embedding vector({dim}),
                    policy_id BIGINT NOT NULL DEFAULT -1,
                    chunk_index BIGINT NOT NULL DEFAULT -1,
                    dataset_tag TEXT NOT NULL DEFAULT ''
                )
                """
            )
            # 不重建时避免主键冲突：
            # - 有 dataset_tag：仅清理该分区后重写
            # - 无 dataset_tag：清空整表后重写
            if args.dataset_tag:
                cur.execute(f"DELETE FROM {tbl} WHERE dataset_tag = %s", (args.dataset_tag,))
            else:
                cur.execute(f"TRUNCATE TABLE {tbl}")
            ins = (
                f"INSERT INTO {tbl} (id, embedding, policy_id, chunk_index, dataset_tag) "
                f"VALUES (%s, %s, %s, %s, %s) "
                f"ON CONFLICT (id) DO UPDATE SET "
                f"embedding = EXCLUDED.embedding, "
                f"policy_id = EXCLUDED.policy_id, "
                f"chunk_index = EXCLUDED.chunk_index, "
                f"dataset_tag = EXCLUDED.dataset_tag"
            )
            for i, rec in enumerate(records):
                pid = int(rec.get("policy_id", -1)) if isinstance(rec, dict) else -1
                cix = int(rec.get("chunk_index", -1)) if isinstance(rec, dict) else -1
                cur.execute(ins, (i, emb[i].astype("float32").tolist(), pid, cix, args.dataset_tag))
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS {tbl}_embedding_hnsw ON {tbl} USING hnsw (embedding vector_cosine_ops)"
            )
            cur.execute(f"ANALYZE {tbl}")
        t_w1 = time.perf_counter()

        top_k = min(max(1, int(args.top_k)), n)
        lat_ms: list[float] = []
        t_s0 = time.perf_counter()
        for i in range(query_emb.shape[0]):
            t0 = time.perf_counter()
            qv = query_emb[i].astype("float32").tolist()
            with conn.cursor() as cur:
                if args.dataset_tag:
                    cur.execute(
                        f"SELECT id FROM {tbl} WHERE dataset_tag = %s "
                        f"ORDER BY embedding <=> %s::vector ASC LIMIT %s",
                        (args.dataset_tag, qv, top_k),
                    )
                else:
                    cur.execute(
                        f"SELECT id FROM {tbl} ORDER BY embedding <=> %s::vector ASC LIMIT %s",
                        (qv, top_k),
                    )
                cur.fetchall()
            t1 = time.perf_counter()
            lat_ms.append((t1 - t0) * 1000.0)
        t_s1 = time.perf_counter()
    finally:
        conn.close()

    return {
        "backend": "pgvector",
        "index_type": "HNSW/vector_cosine_ops",
        "write_wall_s": float(t_w1 - t_w0),
        "search_wall_s": float(t_s1 - t_s0),
        "search_qps": _qps(int(query_emb.shape[0]), float(t_s1 - t_s0)),
        "p99_ms": _pctl(lat_ms, 99),
    }


def _bench_chroma(
    args: argparse.Namespace,
    cfg: dict[str, Any],
    records: list[dict[str, Any] | str],
    emb: np.ndarray,
    query_emb: np.ndarray,
) -> dict[str, Any]:
    import chromadb

    host = (args.chroma_host or cfg.get("chroma_host") or "127.0.0.1").strip()
    port = int(args.chroma_port or cfg.get("chroma_port") or 8000)
    coll_name = (args.chroma_collection or cfg.get("chroma_collection") or "policy_chunks").strip()
    client = chromadb.HttpClient(host=host, port=port)

    if args.recreate:
        try:
            client.delete_collection(name=coll_name)
        except Exception:
            pass
    try:
        collection = client.get_collection(name=coll_name)
    except Exception:
        collection = client.create_collection(name=coll_name, metadata={"hnsw:space": "cosine"})

    t_w0 = time.perf_counter()
    ib = max(1, int(args.insert_batch))
    n = len(records)
    for off in range(0, n, ib):
        hi = min(off + ib, n)
        ids = [str(i) for i in range(off, hi)]
        vectors = [emb[i].astype("float32").tolist() for i in range(off, hi)]
        metas: list[dict[str, Any]] = []
        for i in range(off, hi):
            rec = records[i]
            pid = int(rec.get("policy_id", -1)) if isinstance(rec, dict) else -1
            cix = int(rec.get("chunk_index", -1)) if isinstance(rec, dict) else -1
            md: dict[str, Any] = {"row": i, "policy_id": pid, "chunk_index": cix}
            if args.dataset_tag:
                md["dataset_tag"] = args.dataset_tag
            metas.append(md)
        collection.add(ids=ids, embeddings=vectors, metadatas=metas)
    t_w1 = time.perf_counter()

    top_k = min(max(1, int(args.top_k)), n)
    lat_ms: list[float] = []
    t_s0 = time.perf_counter()
    for i in range(query_emb.shape[0]):
        t0 = time.perf_counter()
        qv = query_emb[i].astype("float32").tolist()
        kw: dict[str, Any] = {"query_embeddings": [qv], "n_results": top_k, "include": ["distances"]}
        if args.dataset_tag:
            kw["where"] = {"dataset_tag": args.dataset_tag}
        collection.query(**kw)
        t1 = time.perf_counter()
        lat_ms.append((t1 - t0) * 1000.0)
    t_s1 = time.perf_counter()

    return {
        "backend": "chroma",
        "index_type": "HNSW/COSINE",
        "write_wall_s": float(t_w1 - t_w0),
        "search_wall_s": float(t_s1 - t_s0),
        "search_qps": _qps(int(query_emb.shape[0]), float(t_s1 - t_s0)),
        "p99_ms": _pctl(lat_ms, 99),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="统一向量库性能压测（表 B）")
    ap.add_argument("--backends", nargs="+", default=["all"], help="all 或 milvus qdrant weaviate pgvector chroma")
    ap.add_argument("--chunks-json", type=Path, default=None)
    ap.add_argument("--rag-json", type=Path, default=EVAL_ROOT / "data" / "rag.json")
    ap.add_argument("--embedding-model", default=None)
    ap.add_argument("--dataset-tag", default="", help="写入和检索过滤用 dataset_tag")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--batch-size", type=int, default=64, help="chunks 编码 batch")
    ap.add_argument("--insert-batch", type=int, default=200, help="数据库写入 batch")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--max-queries", type=int, default=None)
    ap.add_argument("--recreate", action="store_true", help="每个库压测前重建集合/表")
    ap.add_argument("--out-json", type=Path, default=None)

    ap.add_argument("--milvus-host", default=None)
    ap.add_argument("--milvus-port", default=None)
    ap.add_argument("--milvus-user", default=None)
    ap.add_argument("--milvus-password", default=None)
    ap.add_argument("--milvus-collection", default=None)

    ap.add_argument("--qdrant-url", default=None)
    ap.add_argument("--qdrant-api-key", default=None)
    ap.add_argument("--qdrant-collection", default=None)

    ap.add_argument("--weaviate-host", default=None)
    ap.add_argument("--weaviate-http-port", type=int, default=None)
    ap.add_argument("--weaviate-grpc-port", type=int, default=None)
    ap.add_argument("--weaviate-api-key", default=None)
    ap.add_argument("--weaviate-class", default=None)

    ap.add_argument("--pgvector-dsn", default=None)
    ap.add_argument("--pgvector-table", default=None)

    ap.add_argument("--chroma-host", default=None)
    ap.add_argument("--chroma-port", type=int, default=None)
    ap.add_argument("--chroma-collection", default=None)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_rag_retrieval_config()

    if args.chunks_json is not None:
        chunks_path = args.chunks_json.resolve()
    else:
        ch = cfg.get("chunks_json")
        if not ch:
            raise SystemExit("请指定 --chunks-json 或在 rag_retrieval.json 中配置 chunks_json")
        chunks_path = resolve_path(EVAL_ROOT, str(ch))
    rag_path = args.rag_json.resolve()

    model_name = args.embedding_model or cfg.get("embedding_model")
    if not model_name:
        raise SystemExit("请指定 --embedding-model 或在 rag_retrieval.json 中配置 embedding_model")

    if not chunks_path.is_file():
        raise SystemExit(f"chunks 文件不存在: {chunks_path}")
    if not rag_path.is_file():
        raise SystemExit(f"rag 文件不存在: {rag_path}")

    records = _load_chunks(chunks_path)
    texts = [_chunk_text(r) for r in records]
    queries = _load_queries(rag_path, args.max_queries)

    from sentence_transformers import SentenceTransformer

    dev = _model_device(args.device)
    if args.device == "cuda" and dev == "cpu":
        print("[warn] CUDA 不可用，改用 cpu")
    mn = str(model_name).strip()
    local = Path(mn).expanduser()
    st_id = str(local.resolve()) if local.is_dir() else mn
    model = SentenceTransformer(st_id, device=dev)

    t_e0 = time.perf_counter()
    emb = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
        batch_size=max(1, int(args.batch_size)),
    ).astype("float32")
    t_e1 = time.perf_counter()
    encode_wall_s = float(t_e1 - t_e0)

    # 查询向量一次性编码，所有后端复用，避免重复 encode 导致总时长过高
    query_emb = model.encode(
        queries,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
        batch_size=max(1, int(args.batch_size)),
    ).astype("float32")

    req_b = [b.lower() for b in args.backends]
    if "all" in req_b:
        run_backends = list(BACKENDS)
    else:
        bad = [b for b in req_b if b not in BACKENDS]
        if bad:
            raise SystemExit(f"未知 backend: {bad}，可选: {BACKENDS} / all")
        run_backends = req_b

    bench_fns = {
        "milvus": _bench_milvus,
        "qdrant": _bench_qdrant,
        "weaviate": _bench_weaviate,
        "pgvector": _bench_pgvector,
        "chroma": _bench_chroma,
    }

    results: list[dict[str, Any]] = []
    for b in run_backends:
        print(f"\n[bench] backend={b} ...")
        fn = bench_fns[b]
        rss_mon = _PeakRssMonitor()
        rss_mon.start()
        try:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass
            row = fn(args, cfg, records, emb, query_emb)
        finally:
            mem_rss_peak_gb = rss_mon.stop()
        gpu_vram_peak_gb = _gpu_peak_gb()
        row.update(
            {
                "encode_wall_s": round(encode_wall_s, 4),
                "write_throughput_chunk_per_s": round(_qps(len(records), float(row["write_wall_s"])), 2),
                "search_qps": round(float(row["search_qps"]), 2),
                "p99_ms": round(float(row["p99_ms"]), 3),
                "write_wall_s": round(float(row["write_wall_s"]), 4),
                "search_wall_s": round(float(row["search_wall_s"]), 4),
                "n_chunks": len(records),
                "n_queries": len(queries),
                "top_k": min(max(1, int(args.top_k)), len(records)),
                "dataset_tag": args.dataset_tag,
                "mem_rss_peak_gb": round(float(mem_rss_peak_gb), 3) if mem_rss_peak_gb is not None else None,
                "gpu_vram_peak_gb": round(float(gpu_vram_peak_gb), 3) if gpu_vram_peak_gb is not None else None,
            }
        )
        results.append(row)
        print(
            f"[ok] {b} encode={row['encode_wall_s']}s write={row['write_wall_s']}s "
            f"write_tput={row['write_throughput_chunk_per_s']} qps={row['search_qps']} p99={row['p99_ms']}ms "
            f"rss_peak={row['mem_rss_peak_gb']}GB vram_peak={row['gpu_vram_peak_gb']}GB"
        )

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "chunks_json": str(chunks_path),
        "rag_json": str(rag_path),
        "embedding_model": st_id,
        "device": dev,
        "store_names": {
            "milvus_collection": (args.milvus_collection or cfg.get("milvus_collection") or "policy_chunks").strip(),
            "qdrant_collection": (args.qdrant_collection or cfg.get("qdrant_collection") or "policy_chunks").strip(),
            "weaviate_class": (args.weaviate_class or cfg.get("weaviate_class") or "PolicyChunk").strip(),
            "pgvector_table": (args.pgvector_table or cfg.get("pgvector_table") or "policy_chunks").strip(),
            "chroma_collection": (args.chroma_collection or cfg.get("chroma_collection") or "policy_chunks").strip(),
        },
        "results": results,
    }
    print("\n" + json.dumps(out, ensure_ascii=False, indent=2))

    op = args.out_json
    if op is None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        op = EVAL_ROOT / "results" / f"vector_db_perf_{ts}.json"
    op = op.resolve()
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n写入 {op}")


if __name__ == "__main__":
    main()

