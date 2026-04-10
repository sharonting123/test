"""
从 summary 结构与 report 一致的五维雷达图：分类 / NL2SQL / RAG / Prompt可塑性 / 效率与工程综合。
Zero-shot 图：前三维为各任务 Zero-shot 综合分（与报告第一章括号外逻辑一致）；Prompt可塑性轴为 0；
**效率与工程综合** = `RADAR_EFFICIENCY_GEN_TIME_WEIGHT` × 三任务 `avg_gen_time_s` **加和**（须三项齐全）先 **`log(1+加和)`** 再同图 **min–max** 到相对速度分 ∈ [0,1]（越短越高），加上 `RADAR_EFFICIENCY_CH4_WEIGHT` × 第四章归一化分（与报告一致：benchmark 子分恒 1 + 三任务耗时门控）。
Few-shot 图：前三维为有效 Few-shot 综合分；**Prompt可塑性轴仅用于雷达展示**：三章上
「真实 Few-shot 综合分 − Zero-shot 综合分」的**有符号** Δ 取平均（某任务 FS 低于 ZS 时为负），
再按 `PLASTICITY_RADAR_MEAN_DELTA_CAP` 将 Δ 均值**线性缩放到 [0,1]**：均值 ≤0 时为 0，均值 ≥cap 时为 1。
（与报告第一章的 (fs−zs)/(1−zs) 可塑性不同。）
第五轴在 ZS/FS 两图中分别用对应模式的生成耗时参与速度分。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from utils.report import (
    _classification_score,
    _effective_fs_metrics,
    _nl2sql_score,
    _rag_score,
    _sum_avg_gen_time_three_tasks,
    ch4_normalized_from_tasks,
)

RADAR_LABELS = ("分类", "NL2SQL", "RAG", "Prompt可塑性", "效率与工程综合")

# 三章有符号 Δ 的平均值达到该值时，Prompt可塑性 轴画满极径 1（约 5 个百分点平均净变化 ≈ 典型可见区间）。
PLASTICITY_RADAR_MEAN_DELTA_CAP = 0.05
# 旧名兼容（若有外部引用）
PLASTICITY_RADAR_ABS_GAIN_CAP = PLASTICITY_RADAR_MEAN_DELTA_CAP

# 第五轴「效率与工程综合」：一半来自三场景加和经 log(1+x) 后再同图 min–max 的相对快慢，一半来自第四章归一（与报告第四章公式一致）
RADAR_EFFICIENCY_GEN_TIME_WEIGHT = 0.5
RADAR_EFFICIENCY_CH4_WEIGHT = 0.5

# 图下脚注（导出 PNG）：①②③ 小标 + 第5轴下挂「·」分项，便于扫读
_wz = RADAR_EFFICIENCY_GEN_TIME_WEIGHT * 100
_wf = RADAR_EFFICIENCY_CH4_WEIGHT * 100

_RADAR_NOTE_ZS = (
    "① 第1–3轴：分类 / NL2SQL / RAG 的 Zero-shot 综合分（与报告第一章括号外口径一致）。\n"
    "② 第4轴：Prompt 可塑性固定为 0。\n"
    "③ 第5轴「效率与工程综合」= %.0f%%×相对速度 + %.0f%%×第四章归一（0–1）。\n"
    "   · 相对速度：Zero-shot 下三任务 avg_gen_time_s 相加（须齐全）→ ln(1+秒) → 本图各模型间 min-max，越快越高。\n"
    "   · 第四章：同报告「第四章综合」÷0.15（效率含 benchmark 子分恒 1、三任务合计≤10s 门控等）。\n"
    "   · 缺数据：仅一模型有三项耗时则相对速度满分；多模型时某模型缺耗时则该部分记 0。"
    % (_wz, _wf)
)

_RADAR_NOTE_FS = (
    "① 第1–3轴：分类 / NL2SQL / RAG 的 Few-shot 综合分（与报告一致）。\n"
    "② 第4轴：三章(Few-shot−Zero-shot)综合分有符号差取平均，映射到 [0,1]；"
    "平均差约 %.2f 时贴近满分（与报告可塑性算法不同，仅供雷达对比）。\n"
    "③ 第5轴「效率与工程综合」= %.0f%%×相对速度 + %.0f%%×第四章归一（0–1）。\n"
    "   · 相对速度：Few-shot 下三任务 avg_gen_time_s 相加（须齐全）→ ln(1+秒) → 本图各模型间 min-max，越快越高。\n"
    "   · 第四章：同报告「第四章综合」÷0.15（效率含 benchmark 子分恒 1、三任务合计≤10s 门控等）。\n"
    "   · 缺数据：仅一模型有三项耗时则相对速度满分；多模型时某模型缺耗时则该部分记 0。"
    % (PLASTICITY_RADAR_MEAN_DELTA_CAP, _wz, _wf)
)


def _get_metrics(tasks: dict[str, Any], task: str, mode: str) -> dict[str, Any]:
    m = tasks.get(task, {}).get(mode, {}).get("metrics")
    return m if isinstance(m, dict) else {}


def _relative_speed_scores(times_by_model: dict[str, float]) -> dict[str, float]:
    """
    同一张雷达图内：对合计耗时先 ``log(1+t)``（`numpy.log1p`）压缩长尾，再在同图内 min–max：
    越小（越快）→ 分越高 ∈ [0,1]（log 域最小→1，最大→0）。
    仅一个模型有时长数据时记为 1；全体无数据时返回空字典（调用方用中性分）。
    """
    if not times_by_model:
        return {}
    if len(times_by_model) == 1:
        return {next(iter(times_by_model)): 1.0}
    logged = {k: float(np.log1p(v)) for k, v in times_by_model.items()}
    ts = list(logged.values())
    t_lo, t_hi = min(ts), max(ts)
    if t_hi <= t_lo + 1e-12:
        return {k: 1.0 for k in times_by_model}
    out: dict[str, float] = {}
    for name, t_log in logged.items():
        out[name] = max(0.0, min(1.0, 1.0 - (t_log - t_lo) / (t_hi - t_lo)))
    return out


def _efficiency_axis_combined(speed_score: float, ch4_norm: float) -> float:
    """第五轴：耗时相对分与第四章归一分的加权和，clip 到 [0,1]。"""
    v = (
        RADAR_EFFICIENCY_GEN_TIME_WEIGHT * speed_score
        + RADAR_EFFICIENCY_CH4_WEIGHT * ch4_norm
    )
    return max(0.0, min(1.0, v))


def _model_radar_vectors(
    tasks: dict[str, Any],
    *,
    efficiency_axis_zs: float,
    efficiency_axis_fs: float,
) -> tuple[list[float] | None, list[float] | None]:
    """
    若分类 / NL2SQL / RAG 任一无可用指标（zeroshot 与 fewshot 皆空），返回 (None, None)。
    否则返回 (zeroshot_5, fewshot_5)。各维数值均在 [0,1]；第五维由调用方传入（含耗时+第四章）。
    """
    cls_zs_m, cls_fs_m = _get_metrics(tasks, "classification", "zeroshot"), _get_metrics(
        tasks, "classification", "fewshot"
    )
    sql_zs_m, sql_fs_m = _get_metrics(tasks, "nl2sql", "zeroshot"), _get_metrics(
        tasks, "nl2sql", "fewshot"
    )
    rag_zs_m, rag_fs_m = _get_metrics(tasks, "rag", "zeroshot"), _get_metrics(
        tasks, "rag", "fewshot"
    )

    if not (cls_zs_m or cls_fs_m) or not (sql_zs_m or sql_fs_m) or not (rag_zs_m or rag_fs_m):
        return None, None

    def _signed_delta_optional(zs_m: dict, fs_m: dict, score_fn) -> float | None:
        """与报告可塑性同条件：须同时有 ZS/FS 指标；用真实 FS 算分（非 effective 回退）。Δ 可负。"""
        if not zs_m or not fs_m:
            return None
        zs_sc, _ = score_fn(zs_m, zs_m)
        _, fs_sc = score_fn(zs_m, fs_m)
        return fs_sc - zs_sc

    use_cls = cls_zs_m or cls_fs_m
    use_sql = sql_zs_m or sql_fs_m
    use_rag = rag_zs_m or rag_fs_m

    cls_zs, _ = _classification_score(use_cls, use_cls)
    sql_zs, _ = _nl2sql_score(use_sql, use_sql)
    rag_zs, _ = _rag_score(use_rag, use_rag)

    _, cls_fs = _classification_score(use_cls, _effective_fs_metrics(use_cls, cls_fs_m))
    _, sql_fs = _nl2sql_score(use_sql, _effective_fs_metrics(use_sql, sql_fs_m))
    _, rag_fs = _rag_score(use_rag, _effective_fs_metrics(use_rag, rag_fs_m))

    deltas = [
        d
        for d in [
            _signed_delta_optional(cls_zs_m, cls_fs_m, _classification_score),
            _signed_delta_optional(sql_zs_m, sql_fs_m, _nl2sql_score),
            _signed_delta_optional(rag_zs_m, rag_fs_m, _rag_score),
        ]
        if d is not None
    ]
    delta_avg = sum(deltas) / len(deltas) if deltas else 0.0
    plasticity_radar = max(
        0.0,
        min(
            1.0,
            delta_avg / (PLASTICITY_RADAR_MEAN_DELTA_CAP + 1e-12),
        ),
    )

    zs5 = [cls_zs, sql_zs, rag_zs, 0.0, efficiency_axis_zs]
    fs5 = [cls_fs, sql_fs, rag_fs, plasticity_radar, efficiency_axis_fs]
    return zs5, fs5


def _try_import_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["axes.unicode_minus"] = False
        return plt
    except ImportError:
        return None


def _cjk_fontproperties():
    """优先使用系统 TTC/TTF，避免 CJK 标签与脚注回退为方框。"""
    try:
        from matplotlib import font_manager
    except ImportError:
        return None
    candidates: list[Path] = []
    windir = os.environ.get("WINDIR", "").strip()
    if windir:
        fdir = Path(windir) / "Fonts"
        candidates.extend(
            [
                fdir / "msyh.ttc",
                fdir / "msyhbd.ttc",
                fdir / "simhei.ttf",
                fdir / "simsun.ttc",
            ]
        )
    candidates.extend(
        [
            Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
            Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"),
        ]
    )
    for p in candidates:
        if p.is_file():
            return font_manager.FontProperties(fname=str(p))
    return None


def _plot_one_radar(
    plt: Any,
    out_path: Path,
    title: str,
    series: list[tuple[str, list[float]]],
    labels: tuple[str, ...],
    *,
    footer_note: str = "",
) -> None:
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    angles_closed = np.concatenate([angles, angles[:1]])

    fig, ax = plt.subplots(figsize=(6, 7), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticks(angles)
    cjk_fp = _cjk_fontproperties()
    if cjk_fp is not None:
        ax.set_xticklabels(labels, fontproperties=cjk_fp, fontsize=10)
    else:
        ax.set_xticklabels(labels, fontsize=10)

    cmap = plt.get_cmap("tab10")
    for i, (name, vals) in enumerate(series):
        v = np.asarray(vals, dtype=float)
        v = np.clip(v, 0, 1)
        line = np.concatenate([v, v[:1]])
        ax.plot(
            angles_closed,
            line,
            "o-",
            linewidth=1.5,
            label=name,
            color=cmap(i % 10),
        )
        ax.fill(angles_closed, line, alpha=0.12, color=cmap(i % 10))

    if cjk_fp is not None:
        ax.set_title(title, fontproperties=cjk_fp, fontsize=12, pad=12)
    else:
        ax.set_title(title, fontsize=12, pad=12)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1), fontsize=8)

    if footer_note:
        fig.tight_layout(rect=[0, 0.24, 1, 1])
    else:
        fig.tight_layout()
    if footer_note:
        kw: dict[str, Any] = dict(
            fontsize=7,
            ha="left",
            va="bottom",
        )
        if cjk_fp is not None:
            kw["fontproperties"] = cjk_fp
        fig.text(
            0.03,
            0.02,
            footer_note,
            transform=fig.transFigure,
            **kw,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_radar_pngs_for_summary(
    all_results: dict[str, Any],
    out_dir: Path,
    stem: str,
    *,
    png_suffix: str = "",
) -> dict[str, Path | None]:
    """
    在与 report 同级目录写入 {stem}_radar_zeroshot{png_suffix}.png、{stem}_radar_fewshot{png_suffix}.png。
    若某图无任何模型有完整三维任务数据，则不生成该文件。

    png_suffix: 例如 \"_v2\"，与 gen_report_charts 的 CHART_SUFFIX 对齐。
    """
    plt = _try_import_matplotlib()
    if plt is None:
        return {"zeroshot": None, "fewshot": None}

    zs_times: dict[str, float] = {}
    fs_times: dict[str, float] = {}
    tasks_by_name: dict[str, dict[str, Any]] = {}
    for model_name, tasks in all_results.items():
        if not isinstance(tasks, dict):
            continue
        key = str(model_name)
        tasks_by_name[key] = tasks
        tz = _sum_avg_gen_time_three_tasks(tasks, "zeroshot")
        tf = _sum_avg_gen_time_three_tasks(tasks, "fewshot")
        if tz is not None:
            zs_times[key] = tz
        if tf is not None:
            fs_times[key] = tf

    zs_speed = _relative_speed_scores(zs_times)
    fs_speed = _relative_speed_scores(fs_times)

    zs_series: list[tuple[str, list[float]]] = []
    fs_series: list[tuple[str, list[float]]] = []
    for model_name, tasks in tasks_by_name.items():
        if not zs_times:
            sz = 1.0
        elif model_name in zs_speed:
            sz = zs_speed[model_name]
        else:
            sz = 0.0
        if not fs_times:
            sf = 1.0
        elif model_name in fs_speed:
            sf = fs_speed[model_name]
        else:
            sf = 0.0
        ch4_norm = ch4_normalized_from_tasks(tasks)
        eff_zs = _efficiency_axis_combined(sz, ch4_norm)
        eff_fs = _efficiency_axis_combined(sf, ch4_norm)
        zs5, fs5 = _model_radar_vectors(
            tasks,
            efficiency_axis_zs=eff_zs,
            efficiency_axis_fs=eff_fs,
        )
        if zs5 is not None:
            zs_series.append((model_name, zs5))
        if fs5 is not None:
            fs_series.append((model_name, fs5))

    out: dict[str, Path | None] = {"zeroshot": None, "fewshot": None}
    if zs_series:
        p = out_dir / f"{stem}_radar_zeroshot{png_suffix}.png"
        _plot_one_radar(
            plt,
            p,
            "Zero-shot",
            zs_series,
            RADAR_LABELS,
            footer_note=_RADAR_NOTE_ZS,
        )
        out["zeroshot"] = p
    if fs_series:
        p = out_dir / f"{stem}_radar_fewshot{png_suffix}.png"
        _plot_one_radar(
            plt,
            p,
            "Few-shot",
            fs_series,
            RADAR_LABELS,
            footer_note=_RADAR_NOTE_FS,
        )
        out["fewshot"] = p
    return out


def summary_stem_from_path(summary_path: Path) -> str:
    name = summary_path.name
    if name.endswith("_summary.json"):
        return name[: -len("_summary.json")]
    return summary_path.stem
