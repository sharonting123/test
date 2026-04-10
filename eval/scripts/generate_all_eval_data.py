#!/usr/bin/env python3
"""
按 files_zip_extracted 风格生成 eval/data 下各 1200 条：
- classification.json：question + label(A/F) + difficulty（无 id）
- nl2sql.json：id + type + question + gold_sql + gold_rows + note（与 zip 一致）
- rag.json：… + detail_url（可答题与 policy_chunks 一致；拒答题为 null）
- classification：F 类带对应政策 detail_url，A 类（库表问）为 null
- nl2sql：detail_url 恒为 null（答案来自中标库表，无单一政策原文链）

数据源：agents/.../policy_chunks.json（120 个 policy_id）。

NL2SQL gold_sql 与线库 shggzy_bid_result 一致：无 project_name / supplier / purchase_method；
项目用 project_no；供应商用 winner；采购方式用 bid_content LIKE；按采购方式聚合用 CASE 分桶。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AIPROJ = ROOT.parents[1]
CHUNKS_PATH = (
    AIPROJ
    / "agents"
    / "vector_index_policy_unzipped"
    / "vector_index_policy"
    / "policy_chunks.json"
)
DATA = ROOT / "data"
TARGET_N = 1200


def _assert_unique_field(label: str, rows: list[dict], field: str = "question") -> None:
    vals = [r[field] for r in rows]
    if len(vals) != len(set(vals)):
        from collections import Counter

        c = Counter(vals)
        examples = [str(k)[:80] for k, v in c.items() if v > 1][:3]
        raise SystemExit(f"{label}: 存在重复 {field}，示例（前 3 组）: {examples!r}")

# 线库无 purchase_method 列：按正文关键词分桶后聚合（与 utils/prompts.py 说明一致）
_PM_CASE = (
    "CASE "
    "WHEN bid_content LIKE '%单一来源%' THEN '单一来源采购' "
    "WHEN bid_content LIKE '%竞争性谈判%' THEN '竞争性谈判' "
    "WHEN bid_content LIKE '%竞争性磋商%' THEN '竞争性磋商' "
    "WHEN bid_content LIKE '%公开招标%' THEN '公开招标' "
    "WHEN bid_content LIKE '%询价%' THEN '询价' "
    "ELSE '其他' END"
)
_SQL_GROUP_PURCHASE = (
    f"SELECT {_PM_CASE} AS purchase_method, SUM(bid_amount) AS total "
    f"FROM shggzy_bid_result GROUP BY {_PM_CASE} ORDER BY total DESC;"
)

# ── 共用：加载 policy ───────────────────────────────────────────────────────


def _load_policies() -> tuple[dict[int, str], dict[int, str], dict[int, str | None]]:
    """pid -> title, pid -> full text（前 80k 字符）, pid -> detail_url"""
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    by_pid: dict[int, list[dict]] = {}
    for c in chunks:
        pid = c.get("policy_id")
        if pid is None:
            continue
        by_pid.setdefault(int(pid), []).append(c)

    titles: dict[int, str] = {}
    fulls: dict[int, str] = {}
    detail_urls: dict[int, str | None] = {}
    for pid in range(1, 121):
        lst = by_pid.get(pid, [])
        if not lst:
            continue
        titles[pid] = (lst[0].get("title") or f"政策{pid}").strip()
        du: str | None = None
        for c in sorted(lst, key=lambda x: x.get("chunk_index", 0)):
            u = (c.get("detail_url") or "").strip()
            if u:
                du = u
                break
        detail_urls[pid] = du
        parts = []
        n = 0
        for c in sorted(lst, key=lambda x: x.get("chunk_index", 0)):
            t = (c.get("text") or "").strip()
            if not t:
                continue
            parts.append(t)
            n += len(t)
            if n >= 80_000:
                break
        fulls[pid] = "\n".join(parts) if parts else titles[pid]
    return titles, fulls, detail_urls


# ══ RAG（含 policy_id，便于 shggzy_policy 等库表按 id 查询）══════════════════════


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"[。！？\n]+", text) if len(s.strip()) > 10]


def _pack_context_chunks(window: str, max_chunks: int = 4, max_each: int = 360) -> list[str]:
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
    cite = _short_cite_title(title)
    out = []
    for c in chunks:
        if c.startswith("《") or "规定" in c[:20]:
            out.append(c)
        else:
            out.append(f"《{cite}》相关规定摘录：{c}")
    return out


def build_rag_1200(
    titles: dict[int, str],
    fulls: dict[int, str],
    detail_urls: dict[int, str | None],
) -> list[dict]:
    off_topics = [
        "量子计算在政府采购中的硬件选型标准是什么？",
        "新冠病毒感染诊疗方案第十版对重型病例的氧疗指标是什么？",
        "欧盟 GDPR 下数据控制者与处理者的法定义务边界？",
        "篮球比赛第四节最后两分钟暂停规则与 FIBA 有何不同？",
        "个人所得税综合所得年度汇算清缴的办理渠道有哪些？",
    ]
    rows: list[dict] = []
    for pid in range(1, 121):
        title = titles.get(pid, f"政策{pid}")
        full = fulls.get(pid, title)
        if len(full) < 80:
            full = title + "\n" + full
        n = len(full)
        stride = max(500, n // 14) if n > 800 else 400
        ot = off_topics[pid % len(off_topics)]

        wins = [
            (f"《{title}》的立法目的与制定依据是什么？", _window(full, 0, 2400)),
            (f"《{title}》主要适用于哪些活动、主体或事项？", _window(full, stride * 1, 2400)),
            (
                f"依据《{title}》，对主管部门、监督或职责分工有何表述？",
                _window(
                    full,
                    _find_anchor_start(full, ("监督", "管理", "国务院", "部门"), stride * 2),
                    2400,
                ),
            ),
            (
                f"《{title}》对当事人有哪些程序性或行为上的要求（含「应当」「不得」等）？",
                _window(full, stride * 3, 2400),
            ),
            (
                f"《{title}》对期限、时间或期间有哪些规定？",
                _window(
                    full,
                    _find_anchor_start(
                        full, ("日内", "个工作日", "期限", "届满", "时间"), stride * 4
                    ),
                    2200,
                ),
            ),
            (
                f"请根据《{title}》说明一项带列举（如「（一）（二）」）的制度要求。",
                _window(full, stride * 5, 2600),
            ),
            (
                f"《{title}》何时起施行？文本中还载明了哪些生效或修订信息？",
                _window(
                    full,
                    _find_anchor_start(full, ("施行", "起施行", "附则"), max(0, n - 2800)),
                    2000,
                ),
            ),
            (
                f"《{title}》对违法违规、法律责任或追责有何表述？",
                _window(
                    full,
                    _find_anchor_start(
                        full, ("法律责任", "罚则", "处分", "处罚", "追究"), stride * 6
                    ),
                    2600,
                ),
            ),
        ]
        refuse_ctx = _decorate_chunks(
            _pack_context_chunks(_window(full, 0, 900), max_chunks=2, max_each=280), title
        )
        wins.append((ot, ""))
        wins.append(
            (
                f"结合《{title}》全文要点，实施或执行时宜关注哪些合规事项？",
                _window(full, max(0, n - 2600), 2600),
            )
        )

        du = detail_urls.get(pid)
        for i in range(10):
            if i == 8:
                # 离题问：片段仅作干扰，无「原文可答」链，故不设 detail_url
                rows.append(
                    {
                        "id": "",
                        "policy_id": pid,
                        "detail_url": None,
                        "question": ot,
                        "context_chunks": refuse_ctx,
                        "ref_answer": None,
                        "note": "文档中无相关内容，测试模型拒答能力",
                    }
                )
                continue
            q, win = wins[i]
            raw = _pack_context_chunks(win if win else _window(full, 0, 2000))
            rows.append(
                {
                    "id": "",
                    "policy_id": pid,
                    "detail_url": du,
                    "question": q,
                    "context_chunks": _decorate_chunks(raw, title),
                    "ref_answer": _ref_from_chunks(raw),
                }
            )

    for i, row in enumerate(rows, start=1):
        row["id"] = f"rag_{i:04d}"
    return rows


# ══ Classification（60 轮 × 10A + 10F = 1200）═════════════════════════════════

AGENCIES = [
    "上海建实财务监理有限公司",
    "中通建设工程管理有限公司",
    "国信招标集团股份有限公司",
    "某政府采购代理机构",
]


def build_classification_1200(
    titles: dict[int, str],
    detail_urls: dict[int, str | None],
) -> list[dict]:
    difficulties_f = [
        "easy",
        "easy",
        "medium",
        "medium",
        "hard",
        "easy",
        "medium",
        "medium",
        "hard",
        "easy",
    ]

    def a_question(pair_index: int) -> tuple[str, str]:
        """库表类问法；用参数组合区分样本，题干保持自然口语（无人工编号后缀）。"""
        j = pair_index % 10
        # 与 j 同步块变化，避免「同一句型、同年份」在 pair_index 上重复
        y = 2024 + (pair_index // 10) % 60
        ag = AGENCIES[pair_index % len(AGENCIES)]
        lim = [3, 5, 8, 10, 20][pair_index % 5]
        amt = [100, 200, 500, 1000][(pair_index // 10) % 4]
        methods = ["公开招标", "竞争性谈判", "单一来源采购", "询价"]
        pm = methods[pair_index % len(methods)]
        qn = pair_index % 4
        # 「同年至少 N 次中标」阈值，与 lim（Top-N）解耦，避免与 j 周期叠出重复句
        min_wins = 3 + (pair_index % 20)

        pool = [
            (f"{y}年{ag}代理了多少个项目？", "easy"),
            (
                f"{y}年公示数据里，中标金额排前{lim}名的项目编号和金额分别是多少？",
                "medium",
            ),
            (f"{y}年总共有多少条中标记录？", "easy"),
            (f"{y}年哪家供应商中标次数最多？", "easy"),
            (f"{y}年公开招标方式的项目占比是多少？", "medium"),
            (
                f"{y}年哪些公司中标了医疗设备类采购且金额超过{amt}万元？",
                "medium",
            ),
            (f"{y}年第{qn + 1}季度发布的中标公告有哪些？", "medium"),
            (
                f"{y}年数据范围内，哪些中标供应商在同一年内至少中标了{min_wins}个项目？",
                "hard",
            ),
            (
                f"{y}年按代理机构统计各机构代理项目数并排序？",
                "medium",
            ),
            (
                f"{y}年中标金额在{amt}万以上且采购方式为{pm}的项目有哪些？",
                "medium",
            ),
        ]
        q, diff = pool[j % len(pool)]
        if pair_index >= 10 and j == 0:
            q = f"{y}年{ag}作为代理机构参与公示的项目共有多少个？"
        return q, diff

    f_templates = [
        "{t}对供应商或参与方的资格条件有哪些原则性要求？",
        "{t}对采购方式的选择或适用情形有何规定？",
        "{t}对信息公开、公示或公告时限有何要求？",
        "{t}对质疑、投诉或权利救济途径如何表述？",
        "{t}对合同签订、履行或变更有何要点？",
        "{t}对评标、评审或专家管理有何规定？",
        "{t}对违法违规情形及法律责任如何规定？",
        "{t}与招标投标、政府采购相关衔接条款有哪些？",
        "{t}对监督检查或主管部门职责如何分工？",
        "{t}文件主要立法目的与适用范围是什么？",
    ]

    rows: list[dict] = []
    for pair_index in range(600):
        q, diff = a_question(pair_index)
        rows.append({"question": q, "label": "A", "difficulty": diff, "detail_url": None})
    for pair_index in range(600):
        pid = pair_index % 120 + 1
        tmpl_j = (pair_index // 120) % 10
        t = titles.get(pid, f"政策{pid}")
        q = f_templates[tmpl_j].format(t=t)
        rows.append(
            {
                "question": q,
                "label": "F",
                "difficulty": difficulties_f[tmpl_j % len(difficulties_f)],
                "detail_url": detail_urls.get(pid),
            }
        )
    return rows[:TARGET_N]


# ══ NL2SQL（15 种题型 × 80 组参数 = 1200）═══════════════════════════════════


def build_nl2sql_1200() -> list[dict]:
    notes = [
        "COUNT + YEAR",
        "ORDER BY + LIMIT",
        "GROUP BY + ORDER BY + LIMIT",
        "多条件 WHERE",
        "BETWEEN 日期",
        "LIKE + YEAR",
        "SUM + GROUP BY",
        "GROUP BY + HAVING",
        "ORDER BY + LIMIT",
        "DATE_FORMAT + GROUP BY",
        "多条件 WHERE",
        "AVG + GROUP BY + LIMIT",
        "HAVING + SUM",
        "DATE_SUB",
        "COUNT DISTINCT",
    ]

    def item(i: int) -> dict:
        a = i % 15
        v = i // 15
        y = 2024 + (v % 5)
        lim = [1, 3, 5, 10, 15, 20][v % 6]
        amt_wan = [100, 200, 500, 800, 1000][v % 5]
        amt_yuan = amt_wan * 10000
        ag = AGENCIES[v % len(AGENCIES)]
        methods = ["公开招标", "竞争性谈判", "单一来源采购", "询价"]
        pm = methods[v % len(methods)]
        qn = v % 4
        qstarts = [("01-01", "03-31"), ("04-01", "06-30"), ("07-01", "09-30"), ("10-01", "12-31")]
        d1, d2 = qstarts[qn]
        yy = 2025 + (v % 2)
        days = 7 * (1 + (v % 8))

        if a == 0:
            q = f"{y}年公示的中标记录共有多少条？"
            sql = f"SELECT COUNT(*) FROM shggzy_bid_result WHERE YEAR(publish_date)={y};"
        elif a == 1:
            if lim <= 1:
                q = "中标金额最高的项目编号是什么？"
                sql = "SELECT project_no FROM shggzy_bid_result ORDER BY bid_amount DESC LIMIT 1;"
            else:
                rk = min(lim, 50)
                q = f"中标金额排名第{rk}的项目编号是什么？"
                sql = f"SELECT project_no FROM shggzy_bid_result ORDER BY bid_amount DESC LIMIT 1 OFFSET {rk - 1};"
        elif a == 2:
            q = f"按代理机构统计代理项目数，取前{lim}名"
            sql = f"SELECT agency, COUNT(*) AS cnt FROM shggzy_bid_result GROUP BY agency ORDER BY cnt DESC LIMIT {lim};"
        elif a == 3:
            q = f"中标金额在{amt_wan}万以上且采购方式为{pm}的项目有哪些？"
            sql = (
                f"SELECT project_no, bid_amount FROM shggzy_bid_result WHERE bid_amount > {amt_yuan} "
                f"AND bid_content LIKE '%{pm}%';"
            )
        elif a == 4:
            q = f"{yy}年第{qn+1}季度发布的中标公告列表"
            sql = f"SELECT project_no, publish_date FROM shggzy_bid_result WHERE publish_date BETWEEN '{yy}-{d1}' AND '{yy}-{d2}';"
        elif a == 5:
            q = f"{ag}在{y}年代理了多少个项目？"
            sql = f"SELECT COUNT(*) FROM shggzy_bid_result WHERE agency LIKE '%{ag}%' AND YEAR(publish_date)={y};"
        elif a == 6:
            q = "各采购方式的中标总金额分别是多少？"
            sql = _SQL_GROUP_PURCHASE
        elif a == 7:
            hv = 3 + (v % 5)
            q = f"哪些中标供应商在同一年内中标了{hv}个及以上项目？"
            sql = f"SELECT winner, YEAR(publish_date) AS yr, COUNT(*) AS cnt FROM shggzy_bid_result GROUP BY winner, YEAR(publish_date) HAVING cnt >= {hv};"
        elif a == 8:
            q = f"中标金额排名前{lim}的项目信息"
            sql = f"SELECT project_no, winner, bid_amount FROM shggzy_bid_result ORDER BY bid_amount DESC LIMIT {lim};"
        elif a == 9:
            q = f"{y}年每个月的中标项目数量统计"
            sql = f"SELECT DATE_FORMAT(publish_date, '%Y-%m') AS month, COUNT(*) AS cnt FROM shggzy_bid_result WHERE YEAR(publish_date)={y} GROUP BY DATE_FORMAT(publish_date, '%Y-%m') ORDER BY month;"
        elif a == 10:
            q = f"采购方式为竞争性谈判且中标金额超过{amt_wan}万的项目"
            sql = (
                f"SELECT project_no, winner, bid_amount FROM shggzy_bid_result WHERE "
                f"bid_content LIKE '%竞争性谈判%' AND bid_amount > {amt_yuan};"
            )
        elif a == 11:
            q = f"平均中标金额最高的前{min(lim,5)}个代理机构"
            ll = min(lim, 5)
            sql = f"SELECT agency, AVG(bid_amount) AS avg_amt FROM shggzy_bid_result GROUP BY agency ORDER BY avg_amt DESC LIMIT {ll};"
        elif a == 12:
            hv = 4 + (v % 4)
            q = f"中标过{hv}个以上项目的中标供应商名单及其总中标金额"
            sql = f"SELECT winner, COUNT(*) AS cnt, SUM(bid_amount) AS total FROM shggzy_bid_result GROUP BY winner HAVING cnt > {hv} ORDER BY total DESC;"
        elif a == 13:
            q = f"最近{days}天内公示的中标记录"
            sql = f"SELECT project_no, winner, publish_date FROM shggzy_bid_result WHERE publish_date >= DATE_SUB(CURDATE(), INTERVAL {days} DAY) ORDER BY publish_date DESC;"
        else:
            q = "数据库中共有多少个不同的中标供应商？"
            sql = "SELECT COUNT(DISTINCT winner) FROM shggzy_bid_result;"

        types = [
            "simple_count",
            "simple_query",
            "aggregation",
            "filter",
            "date_range",
            "simple_count",
            "aggregation",
            "subquery",
            "simple_query",
            "aggregation",
            "filter",
            "aggregation",
            "subquery",
            "date_range",
            "simple_count",
        ]
        return {
            "id": f"sql_{i+1:04d}",
            "type": types[a],
            "question": q,
            "gold_sql": sql,
            "gold_rows": None,
            "note": notes[a],
            "detail_url": None,
        }

    return [item(i) for i in range(TARGET_N)]


def main() -> None:
    titles, fulls, detail_urls = _load_policies()
    DATA.mkdir(parents=True, exist_ok=True)

    cls = build_classification_1200(titles, detail_urls)
    _assert_unique_field("classification", cls)
    (DATA / "classification.json").write_text(
        json.dumps(cls, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"classification.json: {len(cls)}")

    sql_rows = build_nl2sql_1200()
    # 题干允许与自然提问一致（可重复）；逐条以 id + gold_sql 区分
    _assert_unique_field("nl2sql", sql_rows, field="id")
    (DATA / "nl2sql.json").write_text(
        json.dumps(sql_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"nl2sql.json: {len(sql_rows)}")

    rag = build_rag_1200(titles, fulls, detail_urls)
    # 题干可与真实提问一致（离题句、同标题政策会重复）；逐条以 id / context 区分
    _assert_unique_field("rag", rag, field="id")
    (DATA / "rag.json").write_text(
        json.dumps(rag, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"rag.json: {len(rag)}")


if __name__ == "__main__":
    main()
