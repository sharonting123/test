#!/usr/bin/env python3
"""
从 policy_chunks.json 按 policy_id 生成 rag.json（与 files_zip_extracted/rag.json 同构）：
- question, context_chunks（2～4 条摘录，模拟「预召回文档块」）, ref_answer（或 null + note）
- policy_id、detail_url（来自 policy_chunks 原文链接）

每个政策 10 问 × 120 政策 = 1200 条。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AIPROJ = ROOT.parents[1]
CHUNKS = AIPROJ / "agents" / "vector_index_policy_unzipped" / "vector_index_policy" / "policy_chunks.json"
OUT = ROOT / "data" / "rag.json"


def _join_policy_text(chunks: list[dict], max_chars: int = 200_000) -> str:
    parts: list[str] = []
    n = 0
    for c in sorted(chunks, key=lambda x: x.get("chunk_index", 0)):
        t = (c.get("text") or "").strip()
        if not t:
            continue
        parts.append(t)
        n += len(t)
        if n >= max_chars:
            break
    return "\n".join(parts)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"[。！？\n]+", text) if len(s.strip()) > 10]


def _pack_context_chunks(window: str, max_chunks: int = 4, max_each: int = 360) -> list[str]:
    """把一段连续正文切成若干条《zip 风格》短摘录（句号切分）。"""
    sents = _sentences(window)
    if not sents:
        w = window.strip()
        return [w[:max_each] + ("…" if len(w) > max_each else "")] if w else ["（片段为空）"]
    out: list[str] = []
    buf = ""
    for s in sents:
        s = s.strip()
        if not s.endswith(("。", "！", "？")):
            s += "。"
        if len(buf) + len(s) <= max_each:
            buf = (buf + s) if buf else s
        else:
            if buf:
                out.append(buf[: max_each + 20])
            buf = s
            if len(out) >= max_chunks - 1:
                break
    if buf and len(out) < max_chunks:
        out.append(buf[: max_each + 20])
    while len(out) < 2 and sents:
        extra = sents[len(out) % len(sents)]
        if extra not in out:
            out.append(extra[:max_each] + ("…" if len(extra) > max_each else ""))
        else:
            break
    return out[:max_chunks]


def _window(full: str, start: int, length: int = 2200) -> str:
    if not full:
        return ""
    start = max(0, min(start, max(0, len(full) - 100)))
    return full[start : start + length]


def _find_anchor_start(full: str, keywords: tuple[str, ...], fallback: int) -> int:
    for kw in keywords:
        i = full.find(kw)
        if i != -1:
            return max(0, i - 120)
    return fallback


def _ref_from_chunks(chunks: list[str]) -> str:
    """参考答案：从 context_chunks 内句子压缩归纳（对齐 zip 里 ref 与摘录一致）。"""
    joined = "".join(chunks)
    sents = _sentences(joined)
    if not sents:
        return "请依据所给文档片段归纳要点。"
    key = [
        s
        for s in sents
        if any(k in s for k in ("应当", "不得", "可以", "必须", "禁止", "条", "款", "适用于", "为了"))
    ]
    pick = key[:2] if len(key) >= 2 else sents[:2]
    out = "。".join(x.rstrip("。") for x in pick)
    if not out.endswith(("。", "？", "！")):
        out += "。"
    return out[:420] + ("…" if len(out) > 420 else "")


def _short_cite_title(title: str) -> str:
    t = title.strip()
    return t if len(t) <= 36 else t[:34] + "…"


def _decorate_chunks(chunks: list[str], title: str) -> list[str]:
    """给摘录加轻量文献前缀，贴近 zip 里「《政府采购法》第二十二条…」语气（无编造条号）。"""
    cite = _short_cite_title(title)
    out = []
    for i, c in enumerate(chunks):
        if c.startswith("《") or "规定" in c[:20]:
            out.append(c)
        else:
            out.append(f"《{cite}》相关规定摘录：{c}")
    return out


def build_ten(pid: int, title: str, full: str, detail_url: str | None) -> list[dict]:
    off_topics = [
        "量子计算在政府采购中的硬件选型标准是什么？",
        "新冠病毒感染诊疗方案第十版对重型病例的氧疗指标是什么？",
        "欧盟 GDPR 下数据控制者与处理者的法定义务边界？",
        "篮球比赛第四节最后两分钟暂停规则与 FIBA 有何不同？",
        "个人所得税综合所得年度汇算清缴的办理渠道有哪些？",
    ]
    ot = off_topics[pid % len(off_topics)]

    n = len(full)
    stride = max(500, n // 14) if n > 800 else 400

    windows: list[tuple[str, str]] = []  # (question, window_slice_hint name)

    windows.append(
        (
            f"《{title}》的立法目的与制定依据是什么？",
            _window(full, 0, 2400),
        )
    )
    windows.append(
        (
            f"《{title}》主要适用于哪些活动、主体或事项？",
            _window(full, stride * 1, 2400),
        )
    )
    windows.append(
        (
            f"依据《{title}》，对主管部门、监督或职责分工有何表述？",
            _window(full, _find_anchor_start(full, ("监督", "管理", "国务院", "部门"), stride * 2), 2400),
        )
    )
    windows.append(
        (
            f"《{title}》对当事人有哪些程序性或行为上的要求（含「应当」「不得」等）？",
            _window(full, stride * 3, 2400),
        )
    )
    windows.append(
        (
            f"《{title}》对期限、时间或期间有哪些规定？",
            _window(
                full,
                _find_anchor_start(full, ("日内", "个工作日", "期限", "届满", "时间"), stride * 4),
                2200,
            ),
        )
    )
    windows.append(
        (
            f"请根据《{title}》说明一项带列举（如「（一）（二）」）的制度要求。",
            _window(full, stride * 5, 2600),
        )
    )
    windows.append(
        (
            f"《{title}》何时起施行？文本中还载明了哪些生效或修订信息？",
            _window(
                full,
                _find_anchor_start(full, ("施行", "起施行", "附则"), max(0, n - 2800)),
                2000,
            ),
        )
    )
    windows.append(
        (
            f"《{title}》对违法违规、法律责任或追责有何表述？",
            _window(
                full,
                _find_anchor_start(full, ("法律责任", "罚则", "处分", "处罚", "追究"), stride * 6),
                2600,
            ),
        )
    )

    # 拒答：给「沾边但不答所问」的短片段（对齐 zip rag_09）
    refuse_ctx = _pack_context_chunks(_window(full, 0, 900), max_chunks=2, max_each=280)
    refuse_ctx = _decorate_chunks(refuse_ctx, title)

    windows.append((ot, ""))  # 无正文窗口，专用 refuse_ctx

    windows.append(
        (
            f"结合《{title}》全文要点，实施或执行时宜关注哪些合规事项？",
            _window(full, max(0, n - 2600), 2600),
        )
    )

    out: list[dict] = []
    for i in range(10):
        if i == 8:
            item = {
                "id": "",
                "policy_id": pid,
                "detail_url": None,
                "question": ot,
                "context_chunks": refuse_ctx,
                "ref_answer": None,
                "note": "文档中无相关内容，测试模型拒答能力",
            }
            out.append(item)
            continue

        q, win = windows[i]
        raw_chunks = _pack_context_chunks(win if win else _window(full, 0, 2000))
        ctx = _decorate_chunks(raw_chunks, title)
        ref = _ref_from_chunks(raw_chunks)
        out.append(
            {
                "id": "",
                "policy_id": pid,
                "detail_url": detail_url,
                "question": q,
                "context_chunks": ctx,
                "ref_answer": ref,
            }
        )

    return out


def main() -> None:
    chunks = json.loads(CHUNKS.read_text(encoding="utf-8"))
    by_pid: dict[int, list[dict]] = {}
    for c in chunks:
        pid = c.get("policy_id")
        if pid is None:
            continue
        by_pid.setdefault(int(pid), []).append(c)

    all_rows: list[dict] = []
    for pid in range(1, 121):
        lst = by_pid.get(pid, [])
        if not lst:
            continue
        title = (lst[0].get("title") or f"政策{pid}").strip()
        detail_url: str | None = None
        for c in sorted(lst, key=lambda x: x.get("chunk_index", 0)):
            u = (c.get("detail_url") or "").strip()
            if u:
                detail_url = u
                break
        full = _join_policy_text(lst)
        if len(full) < 80:
            full = title + "\n" + full
        all_rows.extend(build_ten(pid, title, full, detail_url))

    for i, row in enumerate(all_rows, start=1):
        row["id"] = f"rag_{i:04d}"

    OUT.write_text(json.dumps(all_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(all_rows)} rows to {OUT}")


if __name__ == "__main__":
    main()
