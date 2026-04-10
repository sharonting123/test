#!/usr/bin/env python3
# 推理打桩：TTFT（流式首包）、解码 token/s（近似）、CUDA 峰值显存（torch）。
# 依赖与 run_eval 一致；本地 HF 路径需 USE_API=0（或 EAS/API 时用流式 HTTP，无显存）。
#
#   cd eval && USE_API=0 python scripts/benchmark_inference.py --model qwen3-8b-instruct --output results/benchmark_qwen3.json
#
# 合并进报告：
#   python run_eval.py ... --benchmark-json results/benchmark_qwen3.json

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from threading import Thread
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_ROOT = SCRIPT_DIR.parent
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))


def _load_config_env() -> None:
    env_path = EVAL_ROOT / "config" / "env"
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        if not key or key in os.environ:
            continue
        os.environ[key] = val.strip().strip('"').strip("'")


_load_config_env()

from utils.hf_chat_inputs import approx_token_count, messages_to_generation_inputs


def _unpack_chat_inputs(chat_inputs: Any, device: Any) -> tuple[Any, Any | None]:
    """
    兼容 tokenizer.apply_chat_template 的多种返回：
    - Tensor
    - dict / BatchEncoding（含 input_ids / attention_mask）
    """
    if hasattr(chat_inputs, "keys") and "input_ids" in chat_inputs:
        input_ids = chat_inputs["input_ids"].to(device)
        attention_mask = chat_inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        return input_ids, attention_mask
    if hasattr(chat_inputs, "input_ids"):
        input_ids = chat_inputs.input_ids.to(device)
        attention_mask = getattr(chat_inputs, "attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        return input_ids, attention_mask
    return chat_inputs.to(device), None


def _bench_hf_with_streamer(
    model,
    tokenizer,
    input_ids: Any,
    max_new_tokens: int,
    attention_mask: Any | None = None,
    *,
    use_cache: bool | None = None,
) -> tuple[float, float, int]:
    """返回 (ttft_ms, decode_tokens_per_s, approx_new_tokens)。"""
    import torch
    from transformers import TextIteratorStreamer

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    device = input_ids.device
    gen_kwargs = {
        "input_ids": input_ids,
        "streamer": streamer,
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
    }
    if attention_mask is not None:
        gen_kwargs["attention_mask"] = attention_mask
    if use_cache is not None:
        gen_kwargs["use_cache"] = use_cache

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    thread = Thread(target=model.generate, kwargs=gen_kwargs)
    thread.start()
    ttft_ms: float | None = None
    pieces: list[str] = []
    for text in streamer:
        if ttft_ms is None:
            ttft_ms = (time.perf_counter() - t0) * 1000
        pieces.append(text)
    thread.join()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    full = "".join(pieces).strip()
    # 用 tokenizer 近似新 token 数（与 generate 内部计数可能差 1～2）
    approx_new = approx_token_count(tokenizer, full, add_special_tokens=False)
    decode_s = max(t1 - t0 - (ttft_ms or 0) / 1000.0, 1e-6)
    tps = approx_new / decode_s if approx_new else 0.0
    return float(ttft_ms or (t1 - t0) * 1000), float(tps), approx_new


def _vram_peak_gb() -> float | None:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return round(torch.cuda.max_memory_allocated() / 1e9, 3)
    except Exception:
        return None


def bench_hf_model_wrapper(wrapper, user_prompt: str, system: str, max_new_tokens: int, warmup: int) -> dict[str, Any]:
    import torch
    from models.model_registry import HFModelWrapper

    assert isinstance(wrapper, HFModelWrapper)
    wrapper._load()
    pipe = wrapper._pipeline
    model = pipe.model
    tokenizer = pipe.tokenizer

    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user_prompt})

    chat_inputs = messages_to_generation_inputs(
        tokenizer, messages, add_generation_prompt=True
    )
    dev = next(model.parameters()).device
    input_ids, attention_mask = _unpack_chat_inputs(chat_inputs, dev)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    for _ in range(max(0, warmup)):
        with torch.no_grad():
            _ = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=min(8, max_new_tokens),
                do_sample=False,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    ttft_ms, tps, ntok = _bench_hf_with_streamer(
        model, tokenizer, input_ids, max_new_tokens, attention_mask=attention_mask
    )
    vram = _vram_peak_gb()
    return {
        "ttft_ms": round(ttft_ms, 2),
        "decode_tokens_per_s": round(tps, 2),
        "approx_new_tokens": ntok,
        "vram_peak_gb": vram,
        "transformers_ok": True,
    }


def bench_deepseek(wrapper, user_prompt: str, system: str, max_new_tokens: int, warmup: int) -> dict[str, Any]:
    import torch
    from models.model_registry import DeepSeekLocalWrapper

    assert isinstance(wrapper, DeepSeekLocalWrapper)
    wrapper._load()
    model = wrapper._model
    tokenizer = wrapper._tokenizer

    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user_prompt})
    chat_inputs = messages_to_generation_inputs(
        tokenizer, messages, add_generation_prompt=True
    )
    input_ids, attention_mask = _unpack_chat_inputs(chat_inputs, model.device)

    _ds_use_cache = os.environ.get("ZHEN_DEEPSEEK_NO_KV_CACHE", "0").strip().lower() not in (
        "1",
        "true",
        "yes",
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    for _ in range(max(0, warmup)):
        with torch.no_grad():
            _ = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=min(8, max_new_tokens),
                do_sample=False,
                use_cache=_ds_use_cache,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    ttft_ms, tps, ntok = _bench_hf_with_streamer(
        model,
        tokenizer,
        input_ids,
        max_new_tokens,
        attention_mask=attention_mask,
        use_cache=_ds_use_cache,
    )
    vram = _vram_peak_gb()
    return {
        "ttft_ms": round(ttft_ms, 2),
        "decode_tokens_per_s": round(tps, 2),
        "approx_new_tokens": ntok,
        "vram_peak_gb": vram,
        "transformers_ok": True,
    }


def bench_openai_stream(wrapper, user_prompt: str, system: str, max_tokens: int) -> dict[str, Any]:
    """DashScope / 智谱 / EAS 等 OpenAI 兼容流式。"""
    try:
        from openai import OpenAI
    except ImportError as e:
        raise RuntimeError("请安装 openai") from e

    from models.model_registry import (
        DashScopeAPIWrapper,
        OpenAICompatibleWrapper,
        ZhipuAPIWrapper,
    )

    if isinstance(wrapper, OpenAICompatibleWrapper):
        client = OpenAI(api_key=wrapper.api_key, base_url=wrapper.base_url.rstrip("/"))
        mid = wrapper.model
    elif isinstance(wrapper, DashScopeAPIWrapper):
        client = OpenAI(
            api_key=wrapper.api_key or os.getenv("DASHSCOPE_API_KEY", ""),
            base_url=DashScopeAPIWrapper.BASE_URL,
        )
        mid = wrapper.model_id
    elif isinstance(wrapper, ZhipuAPIWrapper):
        client = OpenAI(
            api_key=wrapper.api_key or os.getenv("ZHIPU_API_KEY", ""),
            base_url=ZhipuAPIWrapper.BASE_URL,
        )
        mid = wrapper.model_id
    else:
        raise TypeError(f"不支持的 API wrapper: {type(wrapper)}")

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user_prompt})

    kwargs: dict[str, Any] = dict(
        model=mid,
        messages=messages,
        max_tokens=max_tokens,
        temperature=0.0,
        stream=True,
    )
    if str(mid).startswith("qwen3"):
        kwargs["extra_body"] = {"enable_thinking": False}

    t0 = time.perf_counter()
    stream = client.chat.completions.create(**kwargs)
    ttft_ms = None
    n_chunks = 0
    full = []
    for ev in stream:
        n_chunks += 1
        ch = ev.choices[0].delta.content or ""
        if ch:
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000
            full.append(ch)
    t1 = time.perf_counter()
    text = "".join(full)
    # 无 tokenizer：用字符粗估或略过 tps
    approx_tokens = max(len(text) // 2, 1)  # 中文约 1～2 字/token 量级
    decode_s = max(t1 - t0 - (ttft_ms or 0) / 1000.0, 1e-6)
    tps = approx_tokens / decode_s
    return {
        "ttft_ms": round(ttft_ms or (t1 - t0) * 1000, 2),
        "decode_tokens_per_s": round(tps, 2),
        "approx_new_tokens": approx_tokens,
        "vram_peak_gb": None,
        "transformers_ok": False,
        "note": "API 流式；Token/s 为粗估；无显存",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="推理延迟/吞吐/显存打桩（本地 HF 或 API 流式）")
    parser.add_argument("--model", required=True, help="run_eval 注册名，如 qwen3-8b-instruct")
    parser.add_argument("--output", type=Path, default=None, help="写入 JSON（默认 results/benchmark_<model>.json）")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=1, help="正式计次前 warmup 轮数")
    parser.add_argument(
        "--system",
        default="你是政务助手，请简洁回答。",
        help="system 提示（与评测风格接近即可）",
    )
    parser.add_argument(
        "--prompt",
        default="请用三条要点概括政府采购中公开招标与竞争性谈判的主要区别。",
        help="用户提示，宜足够长以触发稳定解码",
    )
    parser.add_argument("--vllm", default="未测", help="写入报告的 vLLM 支持说明")
    parser.add_argument("--int4", default="未测", help="写入报告的 INT4 说明")
    args = parser.parse_args()

    from models.model_registry import (
        BaseModelWrapper,
        DashScopeAPIWrapper,
        DeepSeekLocalWrapper,
        HFModelWrapper,
        OpenAICompatibleWrapper,
        ZhipuAPIWrapper,
        get_model,
    )

    wrapper = get_model(args.model)
    out: dict[str, Any] = {
        "model": args.model,
        "max_new_tokens": args.max_new_tokens,
        "warmup": args.warmup,
        "vllm_support": args.vllm,
        "int4_note": args.int4,
    }

    if isinstance(wrapper, DeepSeekLocalWrapper):
        m = bench_deepseek(
            wrapper, args.prompt, args.system, args.max_new_tokens, args.warmup
        )
        out.update(m)
        out["transformers_display"] = "是"
    elif isinstance(wrapper, HFModelWrapper):
        m = bench_hf_model_wrapper(
            wrapper, args.prompt, args.system, args.max_new_tokens, args.warmup
        )
        out.update(m)
        out["transformers_display"] = "是"
    elif isinstance(
        wrapper, (DashScopeAPIWrapper, ZhipuAPIWrapper, OpenAICompatibleWrapper)
    ):
        m = bench_openai_stream(wrapper, args.prompt, args.system, args.max_new_tokens)
        out.update(m)
        out["transformers_display"] = "API"
        out["vram_peak_gb"] = None
    else:
        # BaseModelWrapper 逐条 generate：只做粗测
        t0 = time.perf_counter()
        _ = wrapper.generate(args.prompt, system=args.system)
        t1 = time.perf_counter()
        out["ttft_ms"] = round((t1 - t0) * 1000, 2)
        out["decode_tokens_per_s"] = None
        out["approx_new_tokens"] = None
        out["vram_peak_gb"] = _vram_peak_gb()
        out["transformers_ok"] = True
        out["transformers_display"] = "是（非流式粗测）"
        out["note"] = "未实现流式拆分 TTFT/解码，总耗时见 ttft_ms"

    vram = out.get("vram_peak_gb")
    out_path = args.output
    if out_path is None:
        safe = args.model.replace("/", "_")
        out_path = EVAL_ROOT / "results" / "by_model" / safe / f"benchmark_{safe}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bundle = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "models": {args.model: out},
    }
    if out_path.exists():
        try:
            old = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(old.get("models"), dict):
                old["models"].update(bundle["models"])
                old["generated_at"] = bundle["generated_at"]
                bundle = old
        except Exception:
            pass
    out_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\n已写入: {out_path}")
    print("合并报告: python run_eval.py ... --benchmark-json", str(out_path))


if __name__ == "__main__":
    main()
