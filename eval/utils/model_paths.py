"""
评测用本地模型根路径：默认 **AIprojects/models**（与 `codes` 同级）。

布局示例：`models/Qwen/Qwen3-8B`、`models/Llama/Llama-3.1-8B-Instruct`、`models/temp/text2vec-base-chinese`。
"""

from __future__ import annotations

import os
from pathlib import Path


def eval_package_root() -> Path:
    """eval 包根（含 run_eval.py、utils/、models/）。"""
    return Path(__file__).resolve().parent.parent


def ai_projects_root() -> Path:
    """AIprojects 根：eval → codes → 上一级。"""
    return eval_package_root().parent.parent


def models_hub_root() -> Path:
    """
    统一模型目录，默认 ``<AIprojects>/models``。
    若权重不在默认盘符，可设环境变量 **ZHEN_MODELS_HUB** 为绝对路径覆盖。
    """
    raw = os.environ.get("ZHEN_MODELS_HUB", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return (ai_projects_root() / "models").resolve()


def qwen3_8b_weights_dir() -> Path:
    return models_hub_root() / "Qwen" / "Qwen3-8B"


def llama31_8b_instruct_dir() -> Path:
    """``<models 根>/Llama/Llama-3.1-8B-Instruct``。其它布局请用 **ZHEN_LOCAL_LLAMA31_8B**。"""
    return (models_hub_root() / "Llama" / "Llama-3.1-8B-Instruct").resolve()


def embedding_models_hub() -> Path:
    """
    多 embedding 离线选型：各模型目录放在 ``<models>/embedding/<名称>/``。
    可用环境变量 **ZHEN_EMBEDDING_HUB** 指向其它根目录（建议填相对 eval 的路径或绝对路径）。
    """
    raw = os.environ.get("ZHEN_EMBEDDING_HUB", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return (models_hub_root() / "embedding").resolve()


def deepseek_v2_lite_dir() -> Path:
    """
    DeepSeek-V2-Lite-**Chat** 权重目录（评测默认 Chat 版）。

    优先 ``deepseek-v2-lite-chat``，其次旧目录名 ``deepseek-v2-lite``；
    厂商文件夹兼容 ``Deepseek-ai`` / ``deepseek-ai``。

    与 workspace 挂载并存时，若 ``/mnt/workspace/AIprojects/models`` 下存在完整权重，则优先该盘。
    """
    names = ("deepseek-v2-lite-chat", "deepseek-v2-lite")
    vendors = ("Deepseek-ai", "deepseek-ai")

    def _scan(base: Path) -> Path | None:
        if not base.is_dir():
            return None
        for vendor in vendors:
            for name in names:
                p = base / vendor / name
                if p.is_dir() and (p / "config.json").is_file():
                    return p.resolve()
        return None

    ws_models = Path("/mnt/workspace/AIprojects/models")
    hit = _scan(ws_models)
    if hit is not None:
        return hit
    hit = _scan(models_hub_root())
    if hit is not None:
        return hit
    return (models_hub_root() / "Deepseek-ai" / "deepseek-v2-lite-chat").resolve()


def chatglm2_6b_dir() -> Path:
    return models_hub_root() / "Zhipu" / "chatglm2-6b"


def glm4_9b_chat_dir() -> Path:
    """GLM-4-9B-Chat 默认目录（与常见本地下载布局一致）。"""
    return models_hub_root() / "Zhipu" / "glm-4-9b-chat"


def text2vec_weights_dir() -> Path:
    """RAG/FAISS 句向量默认目录（与 rag_retrieval.json 相对路径一致）。"""
    return models_hub_root() / "temp" / "text2vec-base-chinese"
