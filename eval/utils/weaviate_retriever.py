"""
Weaviate 向量检索 + SentenceTransformer 查询编码。

与 ``FaissChunkRetriever`` / ``QdrantChunkRetriever`` 对齐：同一 ``policy_chunks.json``、
同一 ``embedding_model``；入库向量 **L2 归一化**，集合使用 **cosine** 距离（与 Qdrant COSINE 一致）。

入库请使用 ``scripts/ingest_policy_chunks_to_weaviate.py``（本地 Docker 见 ``docker-compose.weaviate.yml``）。

优先 gRPC（``hybrid`` / ``near_vector``）；若仍拿不到 ``row``，再 **HTTP POST /v1/graphql** 做 ``nearVector``（绕开部分 Windows 环境下 v4 gRPC 响应里标量 properties 丢失的问题）。
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional, Union

from utils.faiss_retriever import DEFAULT_TEXT2VEC_MODEL, _format_policy_chunk

Record = Union[str, dict[str, Any]]

DEFAULT_WEAVIATE_CLASS = "PolicyChunk"
WEAVIATE_TARGET_VECTOR = "default"

_LOG = logging.getLogger(__name__)


def _weaviate_props_as_dict(props: Any) -> dict[str, Any]:
    """gRPC 查询返回的 properties 在部分客户端下为 dict / Mapping / pydantic。"""
    if props is None:
        return {}
    if isinstance(props, dict):
        raw = props
    elif hasattr(props, "model_dump") and callable(getattr(props, "model_dump", None)):
        raw = props.model_dump()
    else:
        try:
            raw = dict(props)
        except Exception:
            return {}
    out: dict[str, Any] = {}
    for k, v in raw.items():
        out[str(k).lower()] = v
    return out


def _row_index_from_props(props: dict[str, Any]) -> int | None:
    v = props.get("row")
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


class WeaviateChunkRetriever:
    def __init__(
        self,
        chunks_path: Path,
        host: str,
        http_port: int,
        grpc_port: int,
        class_name: str,
        model_name: str = DEFAULT_TEXT2VEC_MODEL,
        api_key: Optional[str] = None,
        dataset_tag: str = "",
        device: Optional[str] = None,
    ):
        import weaviate
        from weaviate.classes.init import Auth
        from sentence_transformers import SentenceTransformer

        if not chunks_path.is_file():
            raise FileNotFoundError(f"chunks 文件不存在: {chunks_path}")

        raw = json.loads(chunks_path.read_text(encoding="utf-8"))
        if not raw:
            raise ValueError("chunks 文件为空")

        self.chunks_path = chunks_path
        self.class_name = class_name
        self.model_name = model_name
        self.dataset_tag = (dataset_tag or "").strip()
        self._records: list[Record] = raw
        if isinstance(raw[0], dict):
            self._encode_key = "text"
        else:
            self._encode_key = None

        h = (host or "localhost").strip()
        http_p = int(http_port)
        grpc_p = int(grpc_port)
        key = (api_key or "").strip() or None

        if key:
            self._client = weaviate.connect_to_custom(
                http_host=h,
                http_port=http_p,
                http_secure=False,
                grpc_host=h,
                grpc_port=grpc_p,
                grpc_secure=False,
                auth_credentials=Auth.api_key(key),
            )
        else:
            self._client = weaviate.connect_to_local(
                host=h,
                port=http_p,
                grpc_port=grpc_p,
            )

        if not self._client.collections.exists(class_name):
            self._client.close()
            raise ValueError(
                f"Weaviate 类不存在: {class_name}，请先运行 ingest_policy_chunks_to_weaviate.py"
            )

        self._collection = self._client.collections.get(class_name)
        self._http_host = h
        self._http_port = http_p
        self._api_key = key
        self._last_graphql_errors: list[Any] | None = None
        self._last_graphql_transport_error: str | None = None
        self._last_graphql_item_count: int | None = None

        dev = device or ("cuda" if self._try_cuda() else "cpu")
        self.model = SentenceTransformer(model_name, device=dev)

        stored_dim = self._probe_stored_vector_dim_http()
        model_dim = int(self.model.get_sentence_embedding_dimension())
        if stored_dim is not None and stored_dim != model_dim:
            self._client.close()
            raise ValueError(
                f"Weaviate 已存向量维度为 {stored_dim}，当前模型 {model_name!r} 输出维度为 {model_dim}。"
                "查询与入库必须使用同一 embedding_model；请执行 "
                "scripts/ingest_policy_chunks_to_weaviate.py --recreate 后重试。"
            )
        if stored_dim is None:
            _LOG.debug(
                "未能读取样例向量的维度（GraphQL _additional.vector 不可用或查询失败），跳过向量维度自检。"
            )

        total = self._collection.aggregate.over_all(total_count=True).total_count
        if (not self.dataset_tag) and (total is None or int(total) != len(self._records)):
            self._client.close()
            raise ValueError(
                f"Weaviate 类 {class_name} 对象数={total} 与 chunks 条数 {len(self._records)} 不一致，请重新 ingest"
            )

    @staticmethod
    def _try_cuda() -> bool:
        try:
            import torch

            return torch.cuda.is_available()
        except Exception:
            return False

    def _to_prompt_chunk(self, rec: Record) -> str:
        if isinstance(rec, str):
            return rec
        return _format_policy_chunk(rec)

    def _graphql_post(self, gql: str, timeout_s: float = 120.0) -> dict[str, Any]:
        url = f"http://{self._http_host}:{self._http_port}/v1/graphql"
        body = json.dumps({"query": gql}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        if self._api_key:
            req.add_header("X-API-Key", self._api_key)
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            # 4xx/5xx 时仍可能返回 JSON body（含 GraphQL errors）；勿吞掉否则维度不匹配等无法诊断
            raw = e.read().decode("utf-8", errors="replace")
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                self._last_graphql_transport_error = f"HTTP {e.code} {e.reason!r}: {raw[:800]}"
                _LOG.warning("Weaviate GraphQL HTTP 错误: %s", self._last_graphql_transport_error)
                return {}
        except urllib.error.URLError as e:
            self._last_graphql_transport_error = str(e.reason if hasattr(e, "reason") else e)
            _LOG.warning("Weaviate GraphQL 连接失败: %s", self._last_graphql_transport_error)
            return {}
        except (json.JSONDecodeError, OSError) as e:
            self._last_graphql_transport_error = str(e)
            _LOG.warning("Weaviate GraphQL 读响应失败: %s", e)
            return {}

    def _probe_stored_vector_dim_http(self) -> int | None:
        """用 GraphQL 读一条对象的向量长度，与当前 SentenceTransformer 维度对齐检查。"""
        cls = self.class_name
        gql = f"{{ Get {{ {cls}(limit: 1) {{ _additional {{ vector }} }} }} }}"
        payload = self._graphql_post(gql, timeout_s=30.0)
        if payload.get("errors"):
            _LOG.warning("探测向量维度时 GraphQL 错误: %s", payload.get("errors"))
            return None
        items = ((payload.get("data") or {}).get("Get") or {}).get(cls)
        if not isinstance(items, list) or not items:
            return None
        add = items[0].get("_additional") if isinstance(items[0], dict) else None
        if not isinstance(add, dict):
            return None
        vec = add.get("vector")
        if isinstance(vec, list) and vec:
            return len(vec)
        if isinstance(vec, dict):
            for v in vec.values():
                if isinstance(v, list) and v:
                    return len(v)
        return None

    def _search_graphql_http(
        self, vec: list[float], top_k: int
    ) -> tuple[list[str], list[dict[str, Any]]]:
        """通过 REST GraphQL 取 nearVector 结果（不依赖 gRPC 反序列化 properties）。"""
        cls = self.class_name
        vec_json = json.dumps(vec)
        where_clause = ""
        if self.dataset_tag:
            tag = self.dataset_tag.replace('"', '\\"')
            where_clause = (
                f'where: {{ path: ["dataset_tag"], operator: Equal, valueText: "{tag}" }}'
            )
        gql = f"""
        {{
          Get {{
            {cls}(
              nearVector: {{ vector: {vec_json}, targetVectors: ["{WEAVIATE_TARGET_VECTOR}"] }}
              {where_clause}
              limit: {int(top_k)}
            ) {{
              row
              policy_id
              chunk_index
              _additional {{
                distance
                certainty
              }}
            }}
          }}
        }}
        """
        payload = self._graphql_post(gql, timeout_s=120.0)
        if not payload:
            return [], []

        if payload.get("errors"):
            self._last_graphql_errors = list(payload["errors"])
            _LOG.warning("Weaviate GraphQL nearVector 错误: %s", self._last_graphql_errors)
            return [], []
        items = ((payload.get("data") or {}).get("Get") or {}).get(cls)
        if not isinstance(items, list):
            self._last_graphql_item_count = 0
            return [], []

        self._last_graphql_item_count = len(items)

        meta_out: list[dict[str, Any]] = []
        chunks_out: list[str] = []
        for rank, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            props = _weaviate_props_as_dict(item)
            ri = _row_index_from_props(props)
            if ri is None or ri < 0 or ri >= len(self._records):
                continue
            rec = self._records[ri]
            chunks_out.append(self._to_prompt_chunk(rec))
            add = item.get("_additional") if isinstance(item.get("_additional"), dict) else {}
            cert = add.get("certainty")
            dist = add.get("distance")
            if cert is not None:
                try:
                    score = float(cert)
                except (TypeError, ValueError):
                    score = 0.0
            elif dist is not None:
                try:
                    score = float(1.0 - float(dist))
                except (TypeError, ValueError):
                    score = 0.0
            else:
                score = 0.0
            pl_pid = props.get("policy_id")
            pl_cidx = props.get("chunk_index")
            m: dict[str, Any] = {
                "rank": rank,
                "faiss_index": ri,
                "score": score,
            }
            if isinstance(rec, dict):
                m["policy_id"] = rec.get("policy_id", pl_pid)
                m["chunk_index"] = rec.get("chunk_index", pl_cidx)
            else:
                m["policy_id"] = pl_pid
                m["chunk_index"] = pl_cidx
            meta_out.append(m)
        return chunks_out, meta_out

    def search(self, query: str, top_k: int = 5) -> tuple[list[str], list[dict[str, Any]]]:
        self._last_graphql_errors = None
        self._last_graphql_transport_error = None
        self._last_graphql_item_count = None
        top_k = min(max(1, top_k), len(self._records))
        q = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")
        vec = [float(x) for x in q[0].tolist()]
        return self._search_graphql_http(vec, top_k)

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass
