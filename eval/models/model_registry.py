"""
模型注册表：本地 HuggingFace、厂商 API、PAI-EAS（OpenAI 兼容）统一接口。

环境变量：
  USE_API=1        使用 openai 库调用百炼 / 智谱 OpenAI 兼容端点（Qwen、GLM；DeepSeek 见下，可不设）
  USE_EAS=1        使用 PAI-EAS：读取 ZHEN_EAS_CONFIG 或 config/eas_models.json
  ZHEN_EAS_CONFIG  eas_models.json 绝对或相对路径（相对当前工作目录）

  本地 HF + CUDA（勿设 USE_API / 或该模型走 EAS 时无效）：
  ZHEN_DEVICE      auto（默认，有 GPU 则 device_map=auto）| cuda（强制 GPU，无卡则报错）| cpu
  ZHEN_CUDA_FAST   1（默认）开启 matmul/cudnn TF32；0 关闭
  ZHEN_CUDNN_BENCHMARK 1 时启用 cudnn.benchmark（固定 shape 场景可略快）
  CUDA_VISIBLE_DEVICES  指定可见 GPU，例：0 或 0,1
  ZHEN_LOCAL_QWEN3_8B  可选，显式指定 Qwen3-8B 目录（覆盖默认探测）
  ZHEN_LOCAL_LLAMA31_8B 可选，显式指定 Llama-3.1-8B-Instruct 目录（覆盖默认探测）
  ZHEN_LOCAL_DEEPSEEK_V2_LITE 可选，显式指定 DeepSeek-V2-Lite-Chat 本地目录（覆盖默认探测）
  DEEPSEEK_API_KEY 或 ZHEN_DEEPSEEK_API_KEY  若设置（且未 ZHEN_DEEPSEEK_USE_LOCAL=1），
    deepseek-v2-lite / deepseek-v2-lite-chat 走 DeepSeek 官方 OpenAI 兼容 API（默认 base 见下）
  ZHEN_DEEPSEEK_BASE_URL  可选，默认 https://api.deepseek.com/v1
  ZHEN_DEEPSEEK_API_MODEL   可选，默认 deepseek-chat（以控制台实际模型名为准）
  ZHEN_DEEPSEEK_USE_LOCAL   设为 1 时强制本地权重，忽略上述 API 密钥
  ZHEN_LOCAL_CHATGLM2_6B 可选，显式指定 chatglm2-6b 本地目录（覆盖默认探测）
  ZHEN_LOCAL_GLM4_9B 可选，显式指定 GLM-4-9B-Chat 本地目录（覆盖默认探测）
  ZHEN_MODELS_HUB      可选，将默认 ``<AIprojects>/models`` 换为其它绝对路径（多盘挂载）
  ZHEN_EVAL_BATCH_SIZE  本地 HF（text-generation pipeline）评测批大小，默认 4；过大易 OOM
  ZHEN_DEEPSEEK_INT8     设为 1 时 DeepSeek-V2-Lite 使用 bitsandbytes INT8（需 CUDA + pip install bitsandbytes）
  ZHEN_DEEPSEEK_FULL_GPU 默认 1：DeepSeek 加载时禁止权重卸载到 CPU（max_memory 限制仅用当前 GPU）；0 则与 ZHEN_DEVICE 一致用 auto（可能 CPU offload，较慢）
  ZHEN_DEEPSEEK_OFFLOAD_BUFFERS 默认 1：存在磁盘/CPU 卸载时 from_pretrained(offload_buffers=True)，避免「buffer for offloaded layers」警告并降低后续 OOM；0 关闭
  ZHEN_DEEPSEEK_NO_KV_CACHE 设为 1 时 generate 使用 use_cache=False（仅当仍遇 DynamicCache 报错时开）
"""

from __future__ import annotations

import copy
import json
import os
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

from utils.hf_chat_inputs import hf_decode_new_tokens, messages_to_generation_inputs
from utils.model_paths import (
    chatglm2_6b_dir,
    deepseek_v2_lite_dir,
    glm4_9b_chat_dir,
    llama31_8b_instruct_dir,
    models_hub_root,
    qwen3_8b_weights_dir,
)

_CUDA_TUNED = False


def _ensure_hf_cache_dirs() -> None:
    """
    避免默认写 /root/.cache 导致空间不足；未显式设置时将缓存落到 workspace 盘。
    """
    hf_home = os.environ.get("HF_HOME", "").strip()
    if not hf_home:
        hf_home = "/mnt/workspace/.cache/huggingface"
        os.environ["HF_HOME"] = hf_home
    modules = os.environ.get("HF_MODULES_CACHE", "").strip()
    if not modules:
        modules = str(Path(hf_home) / "modules")
        os.environ["HF_MODULES_CACHE"] = modules
    try:
        Path(modules).mkdir(parents=True, exist_ok=True)
    except Exception:
        pass


def _chatglm_patched_pretrain_config(model_id: str) -> Any | None:
    """
    Hub 上 modeling_chatglm 使用 config.max_length；strict PretrainedConfig 加载后常无此字段。
    transformers 的 pipeline → load_model 虽接收 config，但 from_pretrained 时 **不会**把 config
    传进 kwargs，模型会重新读盘得到仍缺 max_length 的实例，故必须在 from_pretrained 显式传 config。

    返回修补后的 PretrainedConfig；非 ChatGLM 返回 None。
    """
    sid = model_id.lower()
    if "chatglm" not in sid and "glm-4" not in sid:
        return None
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    if getattr(config, "model_type", None) != "chatglm":
        return None
    if not hasattr(config, "max_length"):
        seq = getattr(config, "seq_length", None)
        if seq is None:
            seq = 2048
        ml = int(seq) if isinstance(seq, (int, float)) else 2048
        try:
            config.max_length = ml
        except (AttributeError, TypeError):
            object.__setattr__(config, "max_length", ml)
    return config


def _chatglm_clear_config_max_length_after_load(config: Any) -> None:
    """
    为通过 ChatGLM __init__ 而在 config 上设置的 max_length（或与 JSON 中一致）会被新版
    transformers 视为「用 PretrainedConfig 控制生成」，在 generate() 里直接报错。
    模型已在 __init__ 中读取 max_sequence_length，此处将 config.max_length 清空即可。
    """
    if getattr(config, "model_type", None) != "chatglm":
        return
    if getattr(config, "max_length", None) is None:
        return
    try:
        config.max_length = None
    except (AttributeError, TypeError):
        try:
            object.__setattr__(config, "max_length", None)
        except Exception:
            pass


def _patch_transformers_utils_for_remote_code_compat() -> None:
    """
    trust_remote_code 模型（如 DeepSeek-V2-Lite）自带的 modeling 与 transformers 版本
    可能不对齐：缺符号时在 from_pretrained 触发动态 import 前注入到 utils / import_utils。
    （部分符号在新版删除、旧版未加入，均可能导致 ImportError。）
    """
    import transformers.utils as tu
    import transformers.utils.import_utils as iu

    if not hasattr(tu, "is_flash_attn_greater_or_equal_2_10"):
        from transformers.utils import is_flash_attn_greater_or_equal

        def is_flash_attn_greater_or_equal_2_10() -> bool:
            return is_flash_attn_greater_or_equal("2.10.0")

        tu.is_flash_attn_greater_or_equal_2_10 = is_flash_attn_greater_or_equal_2_10

    if not hasattr(iu, "is_torch_fx_available"):

        def is_torch_fx_available() -> bool:
            try:
                import torch

                return hasattr(torch, "fx")
            except Exception:
                return False

        iu.is_torch_fx_available = is_torch_fx_available


def _eval_hf_batch_size() -> int:
    raw = os.environ.get("ZHEN_EVAL_BATCH_SIZE", "4").strip()
    try:
        n = int(raw)
    except ValueError:
        n = 4
    return max(1, n)


def _flatten_pipeline_outputs(raw: list) -> list[dict]:
    """pipeline 对 list 输入时，每步可能产出 [record] 或 record，展平为 dict 列表。"""
    out: list[dict] = []
    for chunk in raw:
        if isinstance(chunk, list):
            for rec in chunk:
                if isinstance(rec, dict):
                    out.append(rec)
        elif isinstance(chunk, dict):
            out.append(chunk)
    return out


def _pipeline_record_to_text(rec: dict) -> str:
    gt = rec.get("generated_text", "")
    if isinstance(gt, str):
        return gt.strip()
    if isinstance(gt, list) and gt:
        last = gt[-1]
        if isinstance(last, dict):
            c = last.get("content")
            if isinstance(c, str):
                return c.strip()
    return ""


def _first_token_id(v: Any) -> Optional[int]:
    """兼容 eos_token_id 可能为 int / [int, ...]。"""
    if isinstance(v, int):
        return v
    if isinstance(v, (list, tuple)) and v:
        x = v[0]
        return x if isinstance(x, int) else None
    return None


def _greedy_eval_generation_config(model: Any, tokenizer: Any, max_new_tokens: int) -> Any:
    """
    评测固定贪心解码：新建 GenerationConfig，不继承 checkpoint 里的 temperature/top_p 等采样字段，
    避免 do_sample=False 时 transformers 提示「generation flags are not valid」。
    """
    from transformers import GenerationConfig

    old = model.generation_config
    pad = getattr(old, "pad_token_id", None)
    eos = getattr(old, "eos_token_id", None)
    bos = getattr(old, "bos_token_id", None)
    if tokenizer is not None:
        if pad is None:
            pad = getattr(tokenizer, "pad_token_id", None)
        if eos is None:
            eos = getattr(tokenizer, "eos_token_id", None)
    cfg_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "max_length": None,
        "do_sample": False,
        "pad_token_id": pad,
        "eos_token_id": eos,
    }
    if bos is not None:
        cfg_kwargs["bos_token_id"] = bos
    mt = getattr(model.config, "model_type", None) or ""
    if mt.startswith("chatglm"):
        cfg_kwargs["use_cache"] = False
    return GenerationConfig(**cfg_kwargs)


def _resolve_qwen3_8b_hf_id(default_hf: str) -> str:
    """USE_API=0 时优先用本地权重目录，避免再走 HuggingFace 拉取。"""
    candidates: list[Path] = []
    env_p = os.environ.get("ZHEN_LOCAL_QWEN3_8B", "").strip()
    if env_p:
        candidates.append(Path(env_p).expanduser().resolve())
    candidates.append(qwen3_8b_weights_dir().resolve())
    for p in candidates:
        if p.is_dir() and (p / "config.json").is_file():
            print(f"    [Qwen3-8B] 使用本地模型目录: {p}")
            return str(p)
    return default_hf


def _resolve_chatglm2_6b_hf_id(default_hf: str) -> str:
    """USE_API=0 时优先用本地 chatglm2-6b 权重目录。"""
    candidates: list[Path] = []
    env_p = os.environ.get("ZHEN_LOCAL_CHATGLM2_6B", "").strip()
    if env_p:
        candidates.append(Path(env_p).expanduser().resolve())
    candidates.append(chatglm2_6b_dir().resolve())
    for p in candidates:
        if p.is_dir() and (p / "config.json").is_file():
            print(f"    [chatglm2-6b] 使用本地模型目录: {p}")
            return str(p)
    return default_hf


def _resolve_glm4_9b_hf_id(default_hf: str) -> str:
    """USE_API=0 且未走 EAS 时优先用本地 GLM-4-9B-Chat 目录。"""
    candidates: list[Path] = []
    env_p = os.environ.get("ZHEN_LOCAL_GLM4_9B", "").strip()
    if env_p:
        candidates.append(Path(env_p).expanduser().resolve())
    candidates.append(glm4_9b_chat_dir().resolve())
    for p in candidates:
        if p.is_dir() and (p / "config.json").is_file():
            print(f"    [GLM-4-9B-Chat] 使用本地模型目录: {p}")
            return str(p)
    return default_hf


def _resolve_llama31_8b_hf_id(default_hf: str) -> str:
    """USE_API=0 时优先用本地 Llama-3.1-8B-Instruct 权重目录。"""
    candidates: list[Path] = []
    env_p = os.environ.get("ZHEN_LOCAL_LLAMA31_8B", "").strip()
    if env_p:
        candidates.append(Path(env_p).expanduser().resolve())
    candidates.append(llama31_8b_instruct_dir().resolve())
    for p in candidates:
        if p.is_dir() and (p / "config.json").is_file():
            print(f"    [Llama3.1-8B] 使用本地模型目录: {p}")
            return str(p)
    return default_hf


def _resolve_deepseek_v2_lite_hf_id(default_hf: str) -> str:
    """USE_API=0 时优先用本地 DeepSeek-V2-Lite 权重目录。"""
    candidates: list[Path] = []
    env_p = os.environ.get("ZHEN_LOCAL_DEEPSEEK_V2_LITE", "").strip()
    if env_p:
        candidates.append(Path(env_p).expanduser().resolve())
    hub = models_hub_root()
    candidates.extend(
        [
            deepseek_v2_lite_dir().resolve(),
            hub / "Deepseek-ai" / "deepseek-v2-lite-chat",
            hub / "deepseek-ai" / "deepseek-v2-lite-chat",
            hub / "deepseek-ai" / "DeepSeek-V2-Lite-Chat",
            hub / "Deepseek-ai" / "DeepSeek-V2-Lite-Chat",
            hub / "DeepSeek-V2-Lite-Chat",
        ]
    )
    seen: set[str] = set()
    for p in candidates:
        try:
            key = str(p.resolve())
        except OSError:
            continue
        if key in seen:
            continue
        seen.add(key)
        if p.is_dir() and (p / "config.json").is_file():
            print(f"    [DeepSeek-V2-Lite] 使用本地模型目录: {p}")
            return str(p)
    return default_hf


def _deepseek_offline_load_hint(load_root: str) -> str:
    return (
        "当前解析路径为 HuggingFace 仓库名，但本机无法访问 huggingface.co（或缓存中无完整文件）。\n"
        "DeepSeek-V2-Lite 需使用本地权重，请任选其一：\n"
        f"  1) export ZHEN_LOCAL_DEEPSEEK_V2_LITE=/你的模型目录   # 内含 config.json\n"
        f"  2) 将模型放到 {deepseek_v2_lite_dir()} 或 "
        f"{models_hub_root() / 'Deepseek-ai' / 'deepseek-v2-lite-chat'}\n"
        "  3) 有代理时设置 HTTPS_PROXY，或配置 HF 镜像（如 HF_ENDPOINT）。\n"
        f"（当前 load_root={load_root!r}）"
    )


def _apply_cuda_inference_tuning() -> None:
    """本地 CUDA 推理时可选开启 TF32 / cudnn.benchmark。"""
    global _CUDA_TUNED
    if _CUDA_TUNED:
        return
    _CUDA_TUNED = True
    if os.environ.get("ZHEN_CUDA_FAST", "1").strip() != "1":
        return
    try:
        import torch
    except ImportError:
        return
    if not torch.cuda.is_available():
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if (
        os.environ.get("ZHEN_CUDNN_BENCHMARK", "0").strip() == "1"
        and torch.backends.cudnn.is_available()
    ):
        torch.backends.cudnn.benchmark = True


def _hf_device_map_for_local() -> str:
    """Transformers 的 device_map：auto 优先占用 GPU；cpu 强制 CPU。"""
    mode = os.environ.get("ZHEN_DEVICE", "auto").strip().lower()
    try:
        import torch
    except ImportError:
        return "cpu"
    has_cuda = torch.cuda.is_available()
    if mode in ("cuda", "gpu"):
        if not has_cuda:
            raise RuntimeError(
                "已设置 ZHEN_DEVICE=cuda，但 PyTorch 未检测到可用 CUDA。"
                "请检查 NVIDIA 驱动、CUDA 与 torch 版本；或改用 ZHEN_DEVICE=auto/cpu。"
            )
        return "auto"
    if mode == "cpu":
        return "cpu"
    return "auto" if has_cuda else "cpu"


def _deepseek_load_device_kwargs() -> tuple[Any, dict[Any, Any] | None]:
    """
    DeepSeek 专用：默认整卡 GPU、不把权重卸到 CPU（避免 auto + offload 导致极慢）。
    返回 (device_map, max_memory)；max_memory 为 None 表示不传入。
    """
    import torch

    if not torch.cuda.is_available():
        return "cpu", None
    full = os.environ.get("ZHEN_DEEPSEEK_FULL_GPU", "1").strip().lower()
    if full in ("0", "false", "no", "off"):
        return _hf_device_map_for_local(), None
    idx = int(torch.cuda.current_device())
    props = torch.cuda.get_device_properties(idx)
    # 留 ~1GiB 给驱动/碎片/瞬时激活，其余给权重；cpu=0 禁止 accelerate 把层卸到内存
    gib = max(1, int(props.total_memory / (1024**3)) - 1)
    max_memory: dict[Any, Any] = {idx: f"{gib}GiB", "cpu": 0}
    return "auto", max_memory


class BaseModelWrapper(ABC):
    name: str

    @abstractmethod
    def generate(self, prompt: str, system: str = "") -> str:
        ...

    def generate_batch(
        self,
        prompts: list[str],
        *,
        systems: Optional[list[str]] = None,
        system: str = "",
    ) -> tuple[list[str], list[float]]:
        """
        默认逐条调用 generate；本地 HF 子类可覆盖为 GPU 批推理。

        返回 (文本列表, 每条样本生成耗时秒数)。批推理路径下同一 micro-batch 内均分该批 wall time。
        """
        if not prompts:
            return [], []
        texts: list[str] = []
        times_s: list[float] = []
        if systems is None:
            for p in prompts:
                t0 = time.perf_counter()
                texts.append(self.generate(p, system=system))
                times_s.append(time.perf_counter() - t0)
        else:
            for p, s in zip(prompts, systems):
                t0 = time.perf_counter()
                texts.append(self.generate(p, system=s))
                times_s.append(time.perf_counter() - t0)
        return texts, times_s

    def __repr__(self):
        return f"<ModelWrapper: {self.name}>"


class HFModelWrapper(BaseModelWrapper):
    """本地 Transformers text-generation pipeline（Chat 消息格式）。"""

    def __init__(
        self,
        model_id: str,
        name: str,
        device: str = "cuda",
        dtype: str = "bfloat16",
        max_new_tokens: int = 512,
    ):
        self.name = name
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self._pipeline = None
        self._device = device
        self._dtype = dtype

    def _load(self):
        if self._pipeline is not None:
            return
        _ensure_hf_cache_dirs()
        import torch
        from transformers import pipeline

        _apply_cuda_inference_tuning()
        device_map = _hf_device_map_for_local()
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        dev_info = ""
        if torch.cuda.is_available():
            dev_info = f" | GPU: {torch.cuda.get_device_name(0)}"
        print(f"    [HF] 加载 {self.model_id} ... device_map={device_map}{dev_info}")
        dtype_value = dtype_map.get(self._dtype, torch.bfloat16)
        glm_cfg = _chatglm_patched_pretrain_config(self.model_id)
        if glm_cfg is not None:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            fm_base: dict[str, Any] = dict(
                config=glm_cfg,
                trust_remote_code=True,
                device_map=device_map,
            )
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    self.model_id, **fm_base, dtype=dtype_value
                )
            except TypeError:
                model = AutoModelForCausalLM.from_pretrained(
                    self.model_id, **fm_base, torch_dtype=dtype_value
                )
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, trust_remote_code=True
            )
            self._pipeline = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                trust_remote_code=True,
            )
        else:
            pipe_kwargs = dict(
                task="text-generation",
                model=self.model_id,
                device_map=device_map,
                trust_remote_code=True,
            )
            try:
                self._pipeline = pipeline(dtype=dtype_value, **pipe_kwargs)
            except TypeError:
                self._pipeline = pipeline(torch_dtype=dtype_value, **pipe_kwargs)
        mdl = getattr(self._pipeline, "model", None)
        if mdl is not None:
            _chatglm_clear_config_max_length_after_load(mdl.config)
        tok = getattr(self._pipeline, "tokenizer", None)
        # 某些模型（如 Llama）默认无 pad_token，pipeline 批推理会报错；兜底设为 eos。
        if tok is not None and getattr(tok, "pad_token_id", None) is None:
            eos_id = _first_token_id(getattr(tok, "eos_token_id", None))
            if eos_id is None and mdl is not None:
                eos_id = _first_token_id(getattr(mdl.config, "eos_token_id", None))
            if eos_id is not None:
                tok.pad_token_id = eos_id
        self._sync_hf_generation_config()

    def _sync_hf_generation_config(self) -> None:
        """
        评测固定贪心解码：用单一 GenerationConfig，避免 checkpoint 里 temperature/top_p 等与
        pipeline 再传 max_new_tokens/do_sample 叠加触发弃用警告及无效参数提示。
        """
        pipe = self._pipeline
        if pipe is None:
            return
        model = pipe.model
        tok = getattr(pipe, "tokenizer", None)
        gc = _greedy_eval_generation_config(model, tok, self.max_new_tokens)
        model.generation_config = gc
        # pipeline() 在 __init__ 里保存了独立的 generation_config，合并后常残留默认
        # max_length=20；与 max_new_tokens 并存会触发 transformers 警告。与模型对齐即可。
        pipe.generation_config = copy.deepcopy(gc)

    def generate(self, prompt: str, system: str = "") -> str:
        self._load()
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        pipe = self._pipeline
        tok = pipe.tokenizer
        if getattr(tok, "chat_template", None):
            out = pipe(messages, return_full_text=False)
            recs = _flatten_pipeline_outputs(out if isinstance(out, list) else [out])
            return _pipeline_record_to_text(recs[0]) if recs else ""

        import torch

        model = pipe.model
        batch = messages_to_generation_inputs(
            tok, messages, add_generation_prompt=True
        )
        dev = next(model.parameters()).device
        input_ids = batch["input_ids"].to(dev)
        gen_kw: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": False,
        }
        am = batch.get("attention_mask")
        if am is not None:
            gen_kw["attention_mask"] = am.to(dev)
        pids = batch.get("position_ids")
        if pids is not None:
            gen_kw["position_ids"] = pids.to(dev)
        with torch.no_grad():
            out = model.generate(input_ids=input_ids, **gen_kw)
        return hf_decode_new_tokens(tok, out, input_ids.shape[-1])

    def generate_batch(
        self,
        prompts: list[str],
        *,
        systems: Optional[list[str]] = None,
        system: str = "",
    ) -> tuple[list[str], list[float]]:
        if not prompts:
            return [], []
        self._load()
        chats: list[list[dict[str, str]]] = []
        for i, p in enumerate(prompts):
            sys_p = systems[i] if systems is not None else system
            messages: list[dict[str, str]] = []
            if sys_p:
                messages.append({"role": "system", "content": sys_p})
            messages.append({"role": "user", "content": p})
            chats.append(messages)
        pipe = self._pipeline
        tok = pipe.tokenizer
        if not getattr(tok, "chat_template", None):
            import torch

            model = pipe.model
            dev = next(model.parameters()).device
            texts: list[str] = []
            times_s: list[float] = []
            for chat in chats:
                batch = messages_to_generation_inputs(
                    tok, chat, add_generation_prompt=True
                )
                input_ids = batch["input_ids"].to(dev)
                gen_kw: dict[str, Any] = {
                    "max_new_tokens": self.max_new_tokens,
                    "do_sample": False,
                }
                am = batch.get("attention_mask")
                if am is not None:
                    gen_kw["attention_mask"] = am.to(dev)
                pids = batch.get("position_ids")
                if pids is not None:
                    gen_kw["position_ids"] = pids.to(dev)
                t0 = time.perf_counter()
                with torch.no_grad():
                    out = model.generate(input_ids=input_ids, **gen_kw)
                times_s.append(time.perf_counter() - t0)
                texts.append(hf_decode_new_tokens(tok, out, input_ids.shape[-1]))
            return texts, times_s
        bs = _eval_hf_batch_size()
        texts: list[str] = []
        times_s: list[float] = []
        for start in range(0, len(chats), bs):
            chunk = chats[start : start + bs]
            t0 = time.perf_counter()
            raw = self._pipeline(chunk, batch_size=bs, return_full_text=False)
            elapsed = time.perf_counter() - t0
            recs = _flatten_pipeline_outputs(raw if isinstance(raw, list) else [raw])
            if len(recs) != len(chunk):
                return super().generate_batch(prompts, systems=systems, system=system)
            share = elapsed / len(chunk) if chunk else 0.0
            times_s.extend([share] * len(chunk))
            texts.extend(_pipeline_record_to_text(r) for r in recs)
        if len(texts) != len(prompts):
            return super().generate_batch(prompts, systems=systems, system=system)
        return texts, times_s


class DeepSeekLocalWrapper(HFModelWrapper):
    """DeepSeek-V2-Lite：本地 trust_remote_code；新版 Transformers 下用 eager 注意力。"""

    def _load(self):
        if self._pipeline is not None:
            return
        _ensure_hf_cache_dirs()
        _patch_transformers_utils_for_remote_code_compat()
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        _apply_cuda_inference_tuning()
        device_map, max_memory = _deepseek_load_device_kwargs()
        # 注册时解析的路径可能已过时（如曾指向 systemDisk）；加载前再解析一次
        load_root = _resolve_deepseek_v2_lite_hf_id("deepseek-ai/DeepSeek-V2-Lite-Chat")
        if load_root != self.model_id:
            print(f"    [DeepSeek-Local] 使用解析目录（覆盖注册路径）: {load_root}")
        self.model_id = load_root
        if torch.cuda.is_available():
            mm = f" max_memory=GPU_only" if max_memory else ""
            print(
                f"    [DeepSeek-Local] 加载 {load_root} ... device_map={device_map}{mm} | GPU: {torch.cuda.get_device_name(0)}"
            )
        else:
            print(f"    [DeepSeek-Local] 加载 {load_root} ... device_map={device_map}")
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                load_root, trust_remote_code=True
            )
        except OSError as e:
            raise RuntimeError(_deepseek_offline_load_hint(load_root)) from e
        except RuntimeError as e:
            if "client has been closed" in str(e).lower():
                raise RuntimeError(_deepseek_offline_load_hint(load_root)) from e
            raise
        # Flash2 / SDPA 在部分版本与 DeepseekV2 不兼容；eager 最稳
        use_int8 = os.environ.get("ZHEN_DEEPSEEK_INT8", "0").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        _fm_kw: dict[str, Any] = {}
        if max_memory is not None:
            _fm_kw["max_memory"] = max_memory
        # 部分层在 disk/cpu 时，Accelerate 默认可能在 GPU 上预留大块 staging buffer；显存紧时易告警或 OOM。
        if torch.cuda.is_available() and device_map != "cpu":
            ob = os.environ.get("ZHEN_DEEPSEEK_OFFLOAD_BUFFERS", "1").strip().lower()
            if ob not in ("0", "false", "no", "off"):
                _fm_kw["offload_buffers"] = True

        def _load_ds_model(**kw):
            try:
                return AutoModelForCausalLM.from_pretrained(load_root, **kw)
            except OSError as e:
                raise RuntimeError(_deepseek_offline_load_hint(load_root)) from e
            except RuntimeError as e:
                if "client has been closed" in str(e).lower():
                    raise RuntimeError(_deepseek_offline_load_hint(load_root)) from e
                raise

        if use_int8:
            if not torch.cuda.is_available() or device_map == "cpu":
                raise RuntimeError(
                    "ZHEN_DEEPSEEK_INT8=1 需要可用 CUDA，且 ZHEN_DEVICE 不能为 cpu。"
                )
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as e:
                raise ImportError(
                    "INT8 量化需要 bitsandbytes：pip install bitsandbytes"
                ) from e
            qcfg = BitsAndBytesConfig(load_in_8bit=True)
            print("    [DeepSeek-Local] INT8 量化 BitsAndBytes load_in_8bit=True")
            self._model = _load_ds_model(
                trust_remote_code=True,
                device_map=device_map,
                attn_implementation="eager",
                quantization_config=qcfg,
                **_fm_kw,
            )
        else:
            kwargs: dict[str, Any] = dict(
                trust_remote_code=True,
                device_map=device_map,
                attn_implementation="eager",
                **_fm_kw,
            )
            try:
                kwargs["dtype"] = torch.bfloat16
                self._model = _load_ds_model(**kwargs)
            except TypeError:
                kwargs.pop("dtype", None)
                kwargs["torch_dtype"] = torch.bfloat16
                self._model = _load_ds_model(**kwargs)

        if getattr(self._tokenizer, "pad_token_id", None) is None:
            eos_id = _first_token_id(getattr(self._tokenizer, "eos_token_id", None))
            if eos_id is None:
                eos_id = _first_token_id(getattr(self._model.config, "eos_token_id", None))
            if eos_id is not None:
                self._tokenizer.pad_token_id = eos_id
        self._model.generation_config = _greedy_eval_generation_config(
            self._model, self._tokenizer, self.max_new_tokens
        )

        self._pipeline = object()

    def generate(self, prompt: str, system: str = "") -> str:
        self._load()
        import torch

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        batch = messages_to_generation_inputs(
            self._tokenizer, messages, add_generation_prompt=True
        )
        try:
            _dev = self._model.get_input_embeddings().weight.device
        except Exception:
            _dev = getattr(self._model, "device", None) or next(
                self._model.parameters()
            ).device
        input_ids = batch["input_ids"].to(_dev)
        no_kv = os.environ.get("ZHEN_DEEPSEEK_NO_KV_CACHE", "0").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        gen_kw: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": False,
            # 默认真 KV cache 加速；若仍遇 DynamicCache 相关报错再 export ZHEN_DEEPSEEK_NO_KV_CACHE=1
            "use_cache": not no_kv,
        }
        am = batch.get("attention_mask")
        if am is not None:
            gen_kw["attention_mask"] = am.to(_dev)
        # 勿传 chat_template 返回的整段 position_ids：generate 会自行维护；否则与旧版
        # prepare_inputs 组合可能在 decode 步出现 q_pe 维度和 input_ids 不一致。
        with torch.no_grad():
            output = self._model.generate(input_ids=input_ids, **gen_kw)
        return hf_decode_new_tokens(self._tokenizer, output, input_ids.shape[-1])

    def generate_batch(
        self,
        prompts: list[str],
        *,
        systems: Optional[list[str]] = None,
        system: str = "",
    ) -> tuple[list[str], list[float]]:
        # 非 pipeline 路径，避免误用 HFModelWrapper.generate_batch
        return BaseModelWrapper.generate_batch(self, prompts, systems=systems, system=system)


class DashScopeAPIWrapper(BaseModelWrapper):
    """阿里云百炼：OpenAI 兼容模式（Qwen 系列）。"""

    BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

    def __init__(
        self,
        model_id: str,
        name: str,
        api_key: Optional[str] = None,
        max_tokens: int = 512,
    ):
        self.name = name
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY", "")

    def generate(self, prompt: str, system: str = "") -> str:
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError("请安装 openai: pip install openai") from e

        client = OpenAI(api_key=self.api_key, base_url=self.BASE_URL)
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        extra: dict[str, Any] = {}
        if str(self.model_id).startswith("qwen3"):
            extra["enable_thinking"] = False

        resp = client.chat.completions.create(
            model=self.model_id,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=0.0,
            **({"extra_body": extra} if extra else {}),
        )
        return (resp.choices[0].message.content or "").strip()


class ZhipuAPIWrapper(BaseModelWrapper):
    """智谱：OpenAI 兼容 Chat Completions（GLM 系列）。"""

    BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"

    def __init__(
        self,
        model_id: str,
        name: str,
        api_key: Optional[str] = None,
        max_tokens: int = 512,
    ):
        self.name = name
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.api_key = api_key or os.getenv("ZHIPU_API_KEY", "")

    def generate(self, prompt: str, system: str = "") -> str:
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError("请安装 openai: pip install openai") from e

        client = OpenAI(api_key=self.api_key, base_url=self.BASE_URL)
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        resp = client.chat.completions.create(
            model=self.model_id,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=0.0,
        )
        return (resp.choices[0].message.content or "").strip()


class OpenAICompatibleWrapper(BaseModelWrapper):
    """
    PAI-EAS / vLLM / 任意 OpenAI Chat Completions 兼容网关。

    base_url 示例：https://xxx.cn-shanghai.pai-eas.aliyuncs.com/v1
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        name: str,
        max_tokens: int = 1024,
    ):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.max_tokens = max_tokens

    def generate(self, prompt: str, system: str = "") -> str:
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError("请安装 openai: pip install openai") from e

        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        resp = client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=0.0,
        )
        return (resp.choices[0].message.content or "").strip()


def _eval_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _deepseek_official_api_config() -> dict[str, str] | None:
    """
    配置了密钥则返回官方 API 连接信息；否则 None（走本地 HF）。

    优先级低于 USE_EAS + eas_models.json 中的 deepseek-v2-lite。
    """
    if os.environ.get("ZHEN_DEEPSEEK_USE_LOCAL", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    ):
        return None
    key = (
        os.environ.get("ZHEN_DEEPSEEK_API_KEY", "").strip()
        or os.environ.get("DEEPSEEK_API_KEY", "").strip()
    )
    if not key:
        return None
    base = (
        os.environ.get("ZHEN_DEEPSEEK_BASE_URL", "").strip()
        or "https://api.deepseek.com/v1"
    ).rstrip("/")
    model = (
        os.environ.get("ZHEN_DEEPSEEK_API_MODEL", "").strip() or "deepseek-chat"
    )
    return {"base_url": base, "api_key": key, "model": model}


def _load_eas_config() -> dict[str, dict[str, str]]:
    """返回 { run_eval_model_key: { base_url, api_key, model } }。"""
    path_env = os.environ.get("ZHEN_EAS_CONFIG", "").strip()
    candidates = []
    if path_env:
        candidates.append(Path(path_env))
    candidates.append(_eval_root() / "config" / "eas_models.json")

    for p in candidates:
        if p.is_file():
            raw = json.loads(p.read_text(encoding="utf-8"))
            out: dict[str, dict[str, str]] = {}
            for k, v in raw.items():
                if k.startswith("_"):
                    continue
                if not isinstance(v, dict):
                    continue
                bu = (v.get("base_url") or "").strip()
                ak = (v.get("api_key") or "").strip()
                md = (v.get("model") or "").strip()
                if bu and ak and md:
                    out[k] = {"base_url": bu, "api_key": ak, "model": md}
            return out
    return {}


_REGISTRY: dict[str, BaseModelWrapper] = {}


def _register() -> None:
    use_api = os.environ.get("USE_API", "0") == "1"
    use_eas = os.environ.get("USE_EAS", "0") == "1"
    eas_cfg = _load_eas_config() if use_eas else {}

    if use_eas and not eas_cfg:
        print(
            "    [WARN] USE_EAS=1 但未找到有效 eas_models.json（或为空），"
            "请复制 config/eas_models.example.json 为 config/eas_models.json 并填写。"
        )

    def eas_or_hf(key: str, hf_id: str, eas_key: Optional[str] = None) -> BaseModelWrapper:
        ek = eas_key or key
        if use_eas and ek in eas_cfg:
            c = eas_cfg[ek]
            return OpenAICompatibleWrapper(
                base_url=c["base_url"],
                api_key=c["api_key"],
                model=c["model"],
                name=key,
            )
        return HFModelWrapper(model_id=hf_id, name=key)

    def eas_or_dash(key: str, hf_id: str, dash_id: str) -> BaseModelWrapper:
        if use_eas and key in eas_cfg:
            c = eas_cfg[key]
            return OpenAICompatibleWrapper(
                base_url=c["base_url"],
                api_key=c["api_key"],
                model=c["model"],
                name=key,
            )
        if use_api:
            return DashScopeAPIWrapper(model_id=dash_id, name=key)
        return HFModelWrapper(model_id=hf_id, name=key)

    def eas_or_zhipu(key: str, hf_id: str, zhipu_id: str) -> BaseModelWrapper:
        if use_eas and key in eas_cfg:
            c = eas_cfg[key]
            return OpenAICompatibleWrapper(
                base_url=c["base_url"],
                api_key=c["api_key"],
                model=c["model"],
                name=key,
            )
        if use_api:
            return ZhipuAPIWrapper(model_id=zhipu_id, name=key)
        return HFModelWrapper(model_id=hf_id, name=key)

    _REGISTRY["chatglm2-6b"] = eas_or_hf(
        "chatglm2-6b", _resolve_chatglm2_6b_hf_id("THUDM/chatglm2-6b")
    )

    _REGISTRY["qwen3-8b-instruct"] = eas_or_dash(
        "qwen3-8b-instruct",
        _resolve_qwen3_8b_hf_id("Qwen/Qwen3-8B-Instruct"),
        "qwen3-8b",
    )

    _REGISTRY["qwen2.5-7b-instruct"] = eas_or_dash(
        "qwen2.5-7b-instruct",
        "Qwen/Qwen2.5-7B-Instruct",
        "qwen2.5-7b-instruct",
    )

    _REGISTRY["llama3.1-8b-instruct"] = eas_or_hf(
        "llama3.1-8b-instruct",
        _resolve_llama31_8b_hf_id("meta-llama/Llama-3.1-8B-Instruct"),
    )

    _REGISTRY["glm-4-9b-chat"] = eas_or_zhipu(
        "glm-4-9b-chat",
        _resolve_glm4_9b_hf_id("THUDM/glm-4-9b-chat"),
        "glm-4-9b",
    )

    if use_eas and "deepseek-v2-lite" in eas_cfg:
        c = eas_cfg["deepseek-v2-lite"]
        _ds_eas = OpenAICompatibleWrapper(
            base_url=c["base_url"],
            api_key=c["api_key"],
            model=c["model"],
            name="deepseek-v2-lite",
        )
        _REGISTRY["deepseek-v2-lite"] = _ds_eas
        _REGISTRY["deepseek-v2-lite-chat"] = _ds_eas
    elif (ds_api := _deepseek_official_api_config()) is not None:
        print(
            f"    [DeepSeek] 使用官方 API：{ds_api['base_url']} model={ds_api['model']!r}"
        )
        _ds_api = OpenAICompatibleWrapper(
            base_url=ds_api["base_url"],
            api_key=ds_api["api_key"],
            model=ds_api["model"],
            name="deepseek-v2-lite",
        )
        _REGISTRY["deepseek-v2-lite"] = _ds_api
        _REGISTRY["deepseek-v2-lite-chat"] = _ds_api
    else:
        _ds_local = DeepSeekLocalWrapper(
            model_id=_resolve_deepseek_v2_lite_hf_id("deepseek-ai/DeepSeek-V2-Lite-Chat"),
            name="deepseek-v2-lite",
        )
        _REGISTRY["deepseek-v2-lite"] = _ds_local
        _REGISTRY["deepseek-v2-lite-chat"] = _ds_local


_register()


def get_model(name: str) -> BaseModelWrapper:
    if name not in _REGISTRY:
        raise KeyError(f"未注册的模型: {name}。已注册: {list(_REGISTRY.keys())}")
    return _REGISTRY[name]


def list_models() -> list[str]:
    return list(_REGISTRY.keys())