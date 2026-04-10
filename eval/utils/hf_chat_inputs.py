"""
将 OpenAI 风格 messages 转为模型前向 / generate 所需的 input_ids 等。

部分旧版 trust_remote_code 模型（如 ChatGLM2）未设置 tokenizer.chat_template，
不能调用 apply_chat_template；此处对 ChatGLMTokenizer.build_prompt 做兼容。
"""

from __future__ import annotations

from typing import Any


def _chatglm_query_and_history(
    messages: list[dict[str, str]],
) -> tuple[str, list[tuple[str, str]]]:
    """拆成 ChatGLM build_prompt(query, history) 所需参数。"""
    history: list[tuple[str, str]] = []
    system_parts: list[str] = []
    i = 0
    n = len(messages)
    while i < n:
        role = messages[i]["role"]
        content = messages[i]["content"]
        if role == "system":
            system_parts.append(content)
            i += 1
            continue
        if role == "user":
            if i + 1 < n and messages[i + 1]["role"] == "assistant":
                history.append((content, messages[i + 1]["content"]))
                i += 2
                continue
            query = content
            if system_parts:
                query = "\n\n".join(system_parts) + ("\n\n" + query if query else "")
            return query, history
        i += 1
    return "", history


def _chatglm_encode_prompt_manual(tokenizer: Any, prompt: str) -> dict[str, Any]:
    """
    不经过 tokenizer(...)/pad：新版 transformers 的 pad 会向 _pad 传入 padding_side，
    ChatGLMTokenizer._pad 不接受该参数。与 tokenization_chatglm 中 build_inputs_with_special_tokens
    + attention_mask/position_ids 逻辑一致。
    """
    import torch

    piece_ids = tokenizer.convert_tokens_to_ids(tokenizer.tokenize(prompt))
    sequence = tokenizer.build_inputs_with_special_tokens(piece_ids, None)
    seq_len = len(sequence)
    attention_mask = [1] * seq_len
    position_ids = list(range(seq_len))
    return {
        "input_ids": torch.tensor([sequence], dtype=torch.long),
        "attention_mask": torch.tensor([attention_mask], dtype=torch.long),
        "position_ids": torch.tensor([position_ids], dtype=torch.long),
    }


def messages_to_generation_inputs(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool = True,
) -> dict[str, Any]:
    """
    返回含 input_ids（及可选 attention_mask / position_ids）的 dict，tensor 在 CPU。
    add_generation_prompt 对无 chat_template 的 ChatGLM 路径无单独语义（prompt 已含「答：」）。
    """
    if getattr(tokenizer, "chat_template", None):
        out = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=add_generation_prompt,
            return_tensors="pt",
            return_dict=True,
        )
        return dict(out)

    if hasattr(tokenizer, "build_prompt"):
        query, history = _chatglm_query_and_history(messages)
        prompt = tokenizer.build_prompt(query, history=history)
        return _chatglm_encode_prompt_manual(tokenizer, prompt)

    # 兜底：无模板时拼接文本（效果因模型而异）
    lines: list[str] = []
    for m in messages:
        lines.append(f"{m['role']}: {m['content']}")
    text = "\n".join(lines)
    if add_generation_prompt:
        text = f"{text}\nassistant:"
    enc = tokenizer(text, return_tensors="pt")
    return {k: enc[k] for k in enc.keys()}


def approx_token_count(tokenizer: Any, text: str, *, add_special_tokens: bool = False) -> int:
    """
    统计文本近似 token 数。ChatGLMTokenizer 等旧实现走 encode 会触发带 padding_side 的 pad() 而报错，
    故在失败时退回 tokenize + convert_tokens_to_ids（不经 prepare_for_model）。
    """
    if not text:
        return 0
    try:
        return len(tokenizer.encode(text, add_special_tokens=add_special_tokens))
    except Exception:
        pass
    if hasattr(tokenizer, "tokenize"):
        try:
            return len(tokenizer.convert_tokens_to_ids(tokenizer.tokenize(text)))
        except Exception:
            pass
    return max(1, len(text) // 4)


def hf_decode_new_tokens(tokenizer: Any, sequences: Any, prompt_len: int) -> str:
    """从 generate 输出中截取新增 token 并解码。"""
    row = sequences[0] if sequences.dim() == 2 else sequences
    new_ids = row[prompt_len:]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()
