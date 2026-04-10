#!/usr/bin/env python3
"""清空 Milvus / Qdrant / Weaviate / pgvector / Chroma 中与 policy 评测相关的集合与表。"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

EVAL_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EVAL_ROOT))

from utils.rag_retrieval_config import load_rag_retrieval_config

MILVUS_NAMES = ["policy_chunks", "policy_chunks_qwen3", "policy_chunks_bge_m3"]
QDRANT_NAMES = list(MILVUS_NAMES)
CHROMA_NAMES = list(MILVUS_NAMES)
WEAVIATE_CLASSES = ["PolicyChunk", "PolicyChunkQwen3", "PolicyChunkBgeM3"]
PG_TABLES = list(MILVUS_NAMES)


def main() -> None:
    cfg = load_rag_retrieval_config()
    print("[start] clear vector DB eval objects\n")

    # Milvus
    try:
        from pymilvus import connections, utility

        alias = "clear_eval_milvus"
        if connections.has_connection(alias):
            connections.disconnect(alias)
        kw: dict = {
            "alias": alias,
            "host": str(cfg.get("milvus_host", "127.0.0.1")).strip(),
            "port": str(cfg.get("milvus_port", "19530")).strip(),
        }
        u = str(cfg.get("milvus_user") or "").strip()
        p = str(cfg.get("milvus_password") or "").strip()
        if u:
            kw["user"] = u
        if p:
            kw["password"] = p
        connections.connect(**kw)
        for name in MILVUS_NAMES:
            if utility.has_collection(name, using=alias):
                utility.drop_collection(name, using=alias)
                print(f"[ok] milvus dropped: {name}")
            else:
                print(f"[ok] milvus skip (not exists): {name}")
        connections.disconnect(alias)
    except Exception as e:
        print(f"[warn] milvus: {e}")

    # Qdrant
    try:
        from qdrant_client import QdrantClient

        url = str(cfg.get("qdrant_url", "http://127.0.0.1:6333")).strip()
        key = str(cfg.get("qdrant_api_key") or "").strip() or None
        qc = QdrantClient(url=url, api_key=key)

        def exists(n: str) -> bool:
            if hasattr(qc, "collection_exists"):
                return qc.collection_exists(n)
            return n in {c.name for c in qc.get_collections().collections}

        for name in QDRANT_NAMES:
            if exists(name):
                qc.delete_collection(name)
                print(f"[ok] qdrant deleted: {name}")
            else:
                print(f"[ok] qdrant skip (not exists): {name}")
    except Exception as e:
        print(f"[warn] qdrant: {e}")

    # Weaviate
    try:
        import weaviate
        from weaviate.classes.init import Auth

        h = str(cfg.get("weaviate_host", "127.0.0.1")).strip()
        hp = int(cfg.get("weaviate_http_port", 8080))
        gp = int(cfg.get("weaviate_grpc_port", 50051))
        api_key = str(cfg.get("weaviate_api_key") or "").strip()
        if api_key:
            client = weaviate.connect_to_custom(
                http_host=h,
                http_port=hp,
                http_secure=False,
                grpc_host=h,
                grpc_port=gp,
                grpc_secure=False,
                auth_credentials=Auth.api_key(api_key),
            )
        else:
            client = weaviate.connect_to_local(host=h, port=hp, grpc_port=gp)
        try:
            for cls in WEAVIATE_CLASSES:
                if client.collections.exists(cls):
                    client.collections.delete(cls)
                    print(f"[ok] weaviate deleted: {cls}")
                else:
                    print(f"[ok] weaviate skip (not exists): {cls}")
        finally:
            client.close()
    except Exception as e:
        print(f"[warn] weaviate: {e}")

    # pgvector — try config DSN then postgres
    pg_ok = False
    for label, dsn in [
        ("config", str(cfg.get("pgvector_dsn") or "").strip()),
        ("postgres", "postgresql://postgres:postgres@172.22.157.187:5432/postgres"),
    ]:
        if not dsn:
            continue
        try:
            from psycopg import connect

            conn = connect(dsn, autocommit=True)
            try:
                with conn.cursor() as cur:
                    for tbl in PG_TABLES:
                        if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", tbl):
                            continue
                        cur.execute("SELECT to_regclass(%s)", (tbl,))
                        if cur.fetchone()[0] is not None:
                            cur.execute(f"DROP TABLE IF EXISTS {tbl}")
                            print(f"[ok] pgvector dropped: {tbl} ({label})")
                        else:
                            print(f"[ok] pgvector skip (not exists): {tbl}")
                pg_ok = True
            finally:
                conn.close()
            break
        except Exception as e:
            print(f"[warn] pgvector ({label}): {e}")
    if not pg_ok:
        print("[warn] pgvector: no successful connection")

    # Chroma
    try:
        import chromadb

        host = str(cfg.get("chroma_host", "127.0.0.1")).strip()
        port = int(cfg.get("chroma_port", 8000))
        cc = chromadb.HttpClient(host=host, port=port)
        for name in CHROMA_NAMES:
            try:
                cc.delete_collection(name=name)
                print(f"[ok] chroma deleted: {name}")
            except Exception:
                print(f"[ok] chroma skip (not exists): {name}")
    except Exception as e:
        print(f"[warn] chroma: {e}")

    print("\n[done] clear finished")


if __name__ == "__main__":
    main()
