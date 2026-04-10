"""
eval/models/model_registry.py
==============================
模型注册表：统一接口，适配本地部署与 API 调用两种接入方式。

每个 ModelWrapper 暴露：
    wrapper.generate(prompt: str, system: str = "") -> str

本地模型使用 HuggingFace Transformers pipeline；
API 模型使用各厂商 SDK 或 OpenAI-兼容接口。
"""

from __future__ import annotations
import os
from abc import ABC, abstractmethod
from typing import Optional


# ── 基类 ────────────────────────────────────────────────────────────────────

class BaseModelWrapper(ABC):
    name: str

    @abstractmethod
    def generate(self, prompt: str, system: str = "") -> str:
        ...

    def __repr__(self):
        return f"<ModelWrapper: {self.name}>"


# ── 本地 HuggingFace 模型 ────────────────────────────────────────────────────

class HFModelWrapper(BaseModelWrapper):
    """
    适用于：chatglm2-6b、qwen2.5-7b-instruct、qwen3-8b-instruct、
            glm-4-9b-chat、yi-1.5-9b-chat
    """

    def __init__(self, model_id: str, name: str,
                 device: str = "cuda", dtype: str = "bfloat16",
                 max_new_tokens: int = 512):
        self.name = name
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self._pipeline = None
        self._device = device
        self._dtype = dtype

    def _load(self):
        if self._pipeline is not None:
            return
        import torch
        from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16":  torch.float16,
            "float32":  torch.float32,
        }
        print(f"    [HF] 加载 {self.model_id} ...")
        self._pipeline = pipeline(
            "text-generation",
            model=self.model_id,
            device_map="auto",
            torch_dtype=dtype_map.get(self._dtype, torch.bfloat16),
            trust_remote_code=True,
        )

    def generate(self, prompt: str, system: str = "") -> str:
        self._load()
        # 构造 chat 格式（适用于 Instruct / Chat 类模型）
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        out = self._pipeline(
            messages,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            return_full_text=False,
        )
        return out[0]["generated_text"].strip()


# ── DeepSeek MoE 本地模型（特殊架构，需独立适配） ───────────────────────────

class DeepSeekLocalWrapper(HFModelWrapper):
    """DeepSeek-V2-Lite 本地部署，需 flash-attention2。"""

    def _load(self):
        if self._pipeline is not None:
            return
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM

        print(f"    [DeepSeek-Local] 加载 {self.model_id} ...")
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_id, trust_remote_code=True
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="flash_attention_2",
        )

    def generate(self, prompt: str, system: str = "") -> str:
        self._load()
        import torch

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        input_ids = self._tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(self._model.device)

        with torch.no_grad():
            output = self._model.generate(
                input_ids,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        generated = output[0][input_ids.shape[-1]:]
        return self._tokenizer.decode(generated, skip_special_tokens=True).strip()


# ── API 模型（DashScope / 智谱 / OpenAI 兼容） ──────────────────────────────

class DashScopeAPIWrapper(BaseModelWrapper):
    """阿里云 DashScope API（Qwen 系列）"""

    def __init__(self, model_id: str, name: str,
                 api_key: Optional[str] = None,
                 max_tokens: int = 512):
        self.name = name
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.api_key = api_key or os.environ.get("DASHSCOPE_API_KEY", "")

    def generate(self, prompt: str, system: str = "") -> str:
        try:
            import dashscope
            from dashscope import Generation
        except ImportError:
            raise ImportError("请安装 dashscope: pip install dashscope")

        dashscope.api_key = self.api_key
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        resp = Generation.call(
            model=self.model_id,
            messages=messages,
            max_tokens=self.max_tokens,
            result_format="message",
        )
        if resp.status_code != 200:
            raise RuntimeError(f"DashScope API error: {resp.code} {resp.message}")
        return resp.output.choices[0].message.content.strip()


class ZhipuAPIWrapper(BaseModelWrapper):
    """智谱 AI API（GLM-4 系列）"""

    def __init__(self, model_id: str, name: str,
                 api_key: Optional[str] = None,
                 max_tokens: int = 512):
        self.name = name
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.api_key = api_key or os.environ.get("ZHIPU_API_KEY", "")

    def generate(self, prompt: str, system: str = "") -> str:
        try:
            from zhipuai import ZhipuAI
        except ImportError:
            raise ImportError("请安装 zhipuai: pip install zhipuai")

        client = ZhipuAI(api_key=self.api_key)
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        resp = client.chat.completions.create(
            model=self.model_id,
            messages=messages,
            max_tokens=self.max_tokens,
        )
        return resp.choices[0].message.content.strip()


# ── 模型注册表 ───────────────────────────────────────────────────────────────

_REGISTRY: dict[str, BaseModelWrapper] = {}

def _register():
    """注册所有候选模型。本地 vs API 由环境变量 USE_API=1 控制。"""
    use_api = os.environ.get("USE_API", "0") == "1"

    # ChatGLM2-6B（基线，始终本地）
    _REGISTRY["chatglm2-6b"] = HFModelWrapper(
        model_id="THUDM/chatglm2-6b",
        name="chatglm2-6b",
    )

    # Qwen3-8B-Instruct
    if use_api:
        _REGISTRY["qwen3-8b-instruct"] = DashScopeAPIWrapper(
            model_id="qwen3-8b-instruct", name="qwen3-8b-instruct"
        )
    else:
        _REGISTRY["qwen3-8b-instruct"] = HFModelWrapper(
            model_id="Qwen/Qwen3-8B-Instruct", name="qwen3-8b-instruct"
        )

    # Qwen2.5-7B-Instruct
    if use_api:
        _REGISTRY["qwen2.5-7b-instruct"] = DashScopeAPIWrapper(
            model_id="qwen2.5-7b-instruct", name="qwen2.5-7b-instruct"
        )
    else:
        _REGISTRY["qwen2.5-7b-instruct"] = HFModelWrapper(
            model_id="Qwen/Qwen2.5-7B-Instruct", name="qwen2.5-7b-instruct"
        )

    # GLM-4-9B-Chat
    if use_api:
        _REGISTRY["glm-4-9b-chat"] = ZhipuAPIWrapper(
            model_id="glm-4-9b", name="glm-4-9b-chat"
        )
    else:
        _REGISTRY["glm-4-9b-chat"] = HFModelWrapper(
            model_id="THUDM/glm-4-9b-chat", name="glm-4-9b-chat"
        )

    # DeepSeek-V2-Lite（本地 MoE）
    _REGISTRY["deepseek-v2-lite"] = DeepSeekLocalWrapper(
        model_id="deepseek-ai/DeepSeek-V2-Lite-Chat",
        name="deepseek-v2-lite",
    )

    # Yi-1.5-9B-Chat
    _REGISTRY["yi-1.5-9b-chat"] = HFModelWrapper(
        model_id="01-ai/Yi-1.5-9B-Chat", name="yi-1.5-9b-chat"
    )


_register()


def get_model(name: str) -> BaseModelWrapper:
    if name not in _REGISTRY:
        raise KeyError(f"未注册的模型: {name}。已注册: {list(_REGISTRY.keys())}")
    return _REGISTRY[name]


def list_models() -> list[str]:
    return list(_REGISTRY.keys())
