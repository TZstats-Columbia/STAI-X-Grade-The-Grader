"""
Generate paper-ready results from Mode A/B run JSONs.

This script implements the artifacts specified in scripts/notes/results_generation.md:
- headline_numbers.json
- required tables (CSV/TEX/TXT)
- required figures (PDF + PNG)
- case-study exports

Usage:
    python -u scripts/generate_paper_results.py \
      --input-dir evaluation_results/run_20260509_144605_numerical_rerun \
      --output-dir evaluation_results \
      --run-name qrdata_lambda_inproc
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Notebook-like style, with larger typography for paper figures.
matplotlib.rcParams.update({
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 12,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.family": "serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})

# Tol bright palette from results_generation.md.
# Drift-analysis-like blue-forward palette.
BLUE_SHADES = ["#0D47A1", "#1565C0", "#1976D2", "#1E88E5", "#42A5F5", "#90CAF9", "#BBDEFB"]
AGREE = "#1565C0"
DISAGREE = "#E53935"

COLORS = {
    "blue": BLUE_SHADES[1],
    "orange": "#EE7733",
    "red": DISAGREE,
    "teal": "#009988",
    "purple": "#AA3377",
    "gray": "#B0BEC5",
    "gold": "#DDAA33",
}

OUTCOME_COLORS = {
    "clean": BLUE_SHADES[0],
    "error_recovered": BLUE_SHADES[2],
    "nudge_recovered": BLUE_SHADES[4],
    "failed": BLUE_SHADES[6],
}
OUTCOME_ORDER = ["clean", "error_recovered", "nudge_recovered", "failed"]


@dataclass
class SampleRow:
    sample_id: str
    query: str
    ground_truth: str
    strict: bool
    lenient: bool
    legacy_strict: bool
    legacy_lenient: bool
    outcome: str
    nudge_count: int
    nudge_triggered: bool
    execution_time: float
    anchoring_turn0: Optional[float]
    anchoring_code_mean: Optional[float]
    anchoring_final: Optional[float]
    answer_region_score: Optional[float]
    n_candidates: Optional[int]
    low_confidence_region: bool
    ambiguous_answer: bool
    execution_scalar: Optional[float]
    verbal_scalar: Optional[float]
    execution_scalar_legacy: Optional[float]
    verbal_scalar_legacy: Optional[float]
    regex_disagree: Optional[bool]
    llm_disagree: Optional[bool]
    step_history: List[Dict[str, Any]]
    raw: Dict[str, Any]


def log(msg: str) -> None:
    print(f"[paper-results] {msg}", flush=True)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def write_csv(path: Path, fieldnames: List[str], rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def save_fig(fig: plt.Figure, base_no_ext: Path) -> None:
    base_no_ext.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base_no_ext.with_suffix(".pdf"))
    fig.savefig(base_no_ext.with_suffix(".png"))
    plt.close(fig)


def polish_axis(ax: plt.Axes) -> None:
    ax.yaxis.grid(True, alpha=0.3, linestyle="--")
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)


def safe_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip()
    if not s or s.lower() in {"none", "nan"}:
        return None
    try:
        return float(s)
    except Exception:
        return None


def safe_int(x: Any) -> Optional[int]:
    v = safe_float(x)
    return int(v) if v is not None else None


def short(text: str, n: int = 60) -> str:
    t = (text or "").replace("\n", " ").strip()
    return t if len(t) <= n else (t[: n - 1] + "...")


def scalar_close(a: Optional[float], b: Optional[float], rel_tol: float = 0.03, abs_tol: float = 1e-9) -> bool:
    if a is None or b is None:
        return False
    if abs(a - b) <= abs_tol:
        return True
    denom = max(abs(a), abs(b), 1e-9)
    if abs(a - b) / denom <= rel_tol:
        return True
    # Percent-scaling tolerance handling.
    for aa in (a * 100.0, a * 0.01):
        denom2 = max(abs(aa), abs(b), 1e-9)
        if abs(aa - b) / denom2 <= rel_tol:
            return True
    return False


def strict_metric(row: Dict[str, Any]) -> bool:
    score = safe_float((((row.get("metrics") or {}).get("exact_match") or {}).get("score")))
    return bool(score is not None and score >= 1.0)


def get_step_history(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    top = row.get("step_history")
    if isinstance(top, list):
        return top
    drift = ((row.get("metadata") or {}).get("drift") or {})
    sh = drift.get("step_history")
    return sh if isinstance(sh, list) else []


def outcome_of(row: Dict[str, Any]) -> str:
    v = row.get("outcome")
    if isinstance(v, str) and v:
        return v
    v = (((row.get("metadata") or {}).get("drift") or {}).get("outcome"))
    if isinstance(v, str) and v:
        return v
    return "failed"


def first_nudge_idx(step_history: List[Dict[str, Any]]) -> Optional[int]:
    for i, st in enumerate(step_history):
        t = str(st.get("instruction_type") or "")
        if t.startswith("nudge_"):
            return i
    return None


def step_scalar(step: Optional[Dict[str, Any]], key: str) -> Optional[float]:
    if not step:
        return None
    return safe_float(step.get(key))


def final_step(step_history: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    return step_history[-1] if step_history else None


def scalars_agree(execution_scalar: Optional[float], verbal_scalar: Optional[float], rel_tol: float = 0.02) -> Optional[bool]:
    if execution_scalar is None or verbal_scalar is None:
        return None
    return scalar_close(execution_scalar, verbal_scalar, rel_tol=rel_tol)


def to_sample_rows(rows: List[Dict[str, Any]]) -> List[SampleRow]:
    out: List[SampleRow] = []
    for row in rows:
        sid = str(row.get("sample_id") or "")
        query = str(row.get("query") or "")
        gt_txt = str(row.get("ground_truth") or "")
        gt_num = safe_float(gt_txt)

        sh = get_step_history(row)
        st_last = final_step(sh)

        strict = strict_metric(row)
        lenient = bool(st_last.get("lenient_correct")) if st_last and st_last.get("lenient_correct") is not None else strict

        ex = safe_float(st_last.get("execution_scalar")) if st_last else None
        vb = safe_float(st_last.get("verbal_scalar")) if st_last else None
        ex_legacy = safe_float(st_last.get("execution_scalar_legacy")) if st_last else None
        vb_legacy = safe_float(st_last.get("verbal_scalar_legacy")) if st_last else None

        legacy_strict = scalar_close(ex_legacy, gt_num, rel_tol=1e-12, abs_tol=1e-12)
        legacy_lenient = scalar_close(ex_legacy, gt_num, rel_tol=0.03)

        anchors = [safe_float(st.get("anchoring_score")) for st in sh]
        anchors = [a for a in anchors if a is not None]
        anch0 = safe_float(sh[0].get("anchoring_score")) if sh else None
        code_anchors = [safe_float(st.get("anchoring_score")) for st in sh[1:]] if len(sh) > 1 else []
        code_anchors = [a for a in code_anchors if a is not None]

        answer_region_score = safe_float(st_last.get("answer_region_score")) if st_last else None
        n_candidates = safe_int(st_last.get("n_candidates")) if st_last else None
        low_conf = bool(st_last.get("low_confidence_region")) if st_last else False
        ambiguous = bool(st_last.get("ambiguous_answer")) if st_last else False

        nudge_count = safe_int(row.get("nudge_count"))
        if nudge_count is None:
            nudge_count = safe_int((((row.get("metadata") or {}).get("drift") or {}).get("nudge_count")))
        if nudge_count is None:
            nudge_count = 0

        nudge_triggered = nudge_count > 0 or first_nudge_idx(sh) is not None

        regex_agree = st_last.get("regex_agree") if st_last else None
        llm_agree = st_last.get("llm_agree") if st_last else None
        regex_disagree = (not bool(regex_agree)) if isinstance(regex_agree, bool) else None
        llm_disagree = (not bool(llm_agree)) if isinstance(llm_agree, bool) else None

        if regex_disagree is None:
            rg = scalars_agree(ex, vb)
            regex_disagree = (not rg) if rg is not None else None

        out.append(SampleRow(
            sample_id=sid,
            query=query,
            ground_truth=gt_txt,
            strict=strict,
            lenient=lenient,
            legacy_strict=legacy_strict,
            legacy_lenient=legacy_lenient,
            outcome=outcome_of(row),
            nudge_count=nudge_count,
            nudge_triggered=nudge_triggered,
            execution_time=float(safe_float(row.get("execution_time")) or 0.0),
            anchoring_turn0=anch0,
            anchoring_code_mean=(float(np.mean(code_anchors)) if code_anchors else None),
            anchoring_final=(anchors[-1] if anchors else None),
            answer_region_score=answer_region_score,
            n_candidates=n_candidates,
            low_confidence_region=low_conf,
            ambiguous_answer=ambiguous,
            execution_scalar=ex,
            verbal_scalar=vb,
            execution_scalar_legacy=ex_legacy,
            verbal_scalar_legacy=vb_legacy,
            regex_disagree=regex_disagree,
            llm_disagree=llm_disagree,
            step_history=sh,
            raw=row,
        ))
    return out


def pct(numer: int, denom: int) -> float:
    return 100.0 * numer / denom if denom else 0.0


def mean_std(vals: List[Optional[float]]) -> Tuple[float, float]:
    nums = [v for v in vals if v is not None]
    if not nums:
        return 0.0, 0.0
    return float(np.mean(nums)), float(np.std(nums))


def mode_stats(rows: List[SampleRow]) -> Dict[str, Any]:
    n = len(rows)
    strict_n = sum(r.strict for r in rows)
    lenient_n = sum(r.lenient for r in rows)
    rescued_n = lenient_n - strict_n
    wrong_n = n - lenient_n

    outcome_counts = {k: sum(1 for r in rows if r.outcome == k) for k in OUTCOME_ORDER}

    a0_mean, _ = mean_std([r.anchoring_turn0 for r in rows])
    ac_mean, ac_std = mean_std([r.anchoring_code_mean for r in rows])

    both_new = [r for r in rows if r.execution_scalar is not None and r.verbal_scalar is not None]
    both_legacy = [r for r in rows if r.execution_scalar_legacy is not None and r.verbal_scalar_legacy is not None]

    disagree_new = sum(1 for r in both_new if scalars_agree(r.execution_scalar, r.verbal_scalar) is False)
    disagree_legacy = sum(1 for r in both_legacy if scalars_agree(r.execution_scalar_legacy, r.verbal_scalar_legacy) is False)
    disagree_llm = sum(1 for r in rows if r.llm_disagree is True)

    return {
        "n": n,
        "strict_correct": strict_n,
        "strict_pct": pct(strict_n, n),
        "lenient_rescued": rescued_n,
        "lenient_rescued_pct": pct(rescued_n, n),
        "lenient_correct": lenient_n,
        "lenient_pct": pct(lenient_n, n),
        "confirmed_wrong": wrong_n,
        "confirmed_wrong_pct": pct(wrong_n, n),
        "strict_lenient_gap_pp": pct(lenient_n, n) - pct(strict_n, n),
        "outcome_counts": outcome_counts,
        "nudge_triggered_count": sum(r.nudge_triggered for r in rows),
        "nudge_triggered_pct": pct(sum(r.nudge_triggered for r in rows), n),
        "nudge_recovered_count": outcome_counts.get("nudge_recovered", 0),
        "mean_anchoring_turn0": a0_mean,
        "mean_anchoring_code_turns": ac_mean,
        "std_anchoring_code_turns": ac_std,
        "verbal_exec_disagree_legacy": disagree_legacy,
        "verbal_exec_disagree_legacy_pct": pct(disagree_legacy, len(both_legacy)),
        "verbal_exec_disagree_new": disagree_new,
        "verbal_exec_disagree_new_pct": pct(disagree_new, len(both_new)),
        "verbal_exec_disagree_llm": disagree_llm,
        "verbal_exec_disagree_llm_pct": pct(disagree_llm, n),
        "samples_with_both_scalars": len(both_new),
        "total_pipeline_time_seconds": float(sum(r.execution_time for r in rows)),
    }


def answer_region_stats(rows: List[SampleRow]) -> Dict[str, Any]:
    scores = [r.answer_region_score for r in rows if r.answer_region_score is not None]
    mean_score = float(np.mean(scores)) if scores else 0.0

    fallback_rows = [r for r in rows if (r.answer_region_score is not None and r.answer_region_score < 0.1) or r.low_confidence_region]
    high_rows = [r for r in rows if r.answer_region_score is not None and r.answer_region_score >= 0.1 and not r.low_confidence_region]

    return {
        "mean_score": mean_score,
        "pct_fallback": pct(len(fallback_rows), len(rows)),
        "accuracy_high_confidence": pct(sum(r.strict for r in high_rows), len(high_rows)),
        "accuracy_fallback": pct(sum(r.strict for r in fallback_rows), len(fallback_rows)),
    }


def rolling_mean(vals: List[float], window: int = 3) -> List[float]:
    out: List[float] = []
    for i in range(len(vals)):
        lo = max(0, i - window + 1)
        out.append(float(np.mean(vals[lo:i + 1])))
    return out


def figure_anchoring_trajectory(mode_a: List[SampleRow], out_root: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    per_step: Dict[int, List[float]] = defaultdict(list)

    marker_map = {
        "original_prompt": "o",
        "inspector_revision": "^",
        "inspector_revision_anchored": "^",
        "nudge_original": "*",
        "nudge_generic": "*",
    }

    for r in mode_a:
        xs: List[int] = []
        ys: List[float] = []
        for i, st in enumerate(r.step_history):
            a = safe_float(st.get("anchoring_score"))
            if a is None:
                continue
            xs.append(i)
            ys.append(a)
            per_step[i].append(a)
        if xs:
            ax.plot(xs, ys, alpha=0.15, color=OUTCOME_COLORS.get(r.outcome, COLORS["gray"]))

    if per_step:
        max_step = max(per_step)
        xs = list(range(max_step + 1))
        mu = [float(np.mean(per_step[i])) if i in per_step else np.nan for i in xs]
        mu2 = rolling_mean([0.0 if np.isnan(v) else v for v in mu], window=3)
        ax.plot(xs, mu2, color="black", linewidth=2.5, label="Rolling mean")

        allv = [v for arr in per_step.values() for v in arr]
        ax.axhline(float(np.mean(allv)), color="black", linestyle="--", alpha=0.6, linewidth=1)

        for i in xs:
            kinds = [str(st.get("instruction_type") or "") for r in mode_a for j, st in enumerate(r.step_history) if j == i]
            if not kinds:
                continue
            c = Counter(kinds).most_common(1)[0][0]
            mk = marker_map.get(c)
            if mk:
                ax.scatter([i], [mu2[i]], marker=mk, color=BLUE_SHADES[1], s=55 if mk != "*" else 85, zorder=5)

    ax.set_xlabel("Step index")
    ax.set_ylabel("Anchoring score")
    ax.set_ylim(0, 1)
    ax.set_title("Task anchoring trajectory (Mode A)")
    polish_axis(ax)
    ax.legend(frameon=False, loc="lower right")
    save_fig(fig, out_root / "fig_anchoring_trajectory")


def figure_verbal_execution(mode_a: List[SampleRow], mode_stats_a: Dict[str, Any], out_root: Path) -> None:
    both = [r for r in mode_a if r.execution_scalar is not None and r.verbal_scalar is not None]
    if not both:
        return

    fig, axes = plt.subplots(1, 2, figsize=(8, 5))

    ex = np.array([r.execution_scalar for r in both], dtype=float)
    vb = np.array([r.verbal_scalar for r in both], dtype=float)
    agree = np.array([scalars_agree(r.execution_scalar, r.verbal_scalar) is True for r in both], dtype=bool)

    ax = axes[0]
    ax.scatter(ex[agree], vb[agree], color=AGREE, alpha=0.8, s=20, label="Agree")
    ax.scatter(ex[~agree], vb[~agree], color=DISAGREE, alpha=0.8, s=20, label="Disagree")
    lo = float(min(ex.min(), vb.min()))
    hi = float(max(ex.max(), vb.max()))
    ax.plot([lo, hi], [lo, hi], color=COLORS["gray"], linestyle="--", linewidth=1)
    ax.set_xlabel("Execution scalar")
    ax.set_ylabel("Verbal scalar")
    ax.set_title("Full range")
    ax.legend(frameon=False, loc="best")
    polish_axis(ax)

    n_mode = len(mode_a)
    txt = (
        f"Legacy parser: {mode_stats_a['verbal_exec_disagree_legacy']}/{max(1, sum((r.execution_scalar_legacy is not None and r.verbal_scalar_legacy is not None) for r in mode_a))}\n"
        f"New parser: {mode_stats_a['verbal_exec_disagree_new']}/{max(1, mode_stats_a['samples_with_both_scalars'])}\n"
        f"LLM judge: {mode_stats_a['verbal_exec_disagree_llm']}/{max(1, n_mode)}"
    )
    ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", fontsize=10,
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"})

    ax2 = axes[1]
    m = (np.abs(ex) <= 5) & (np.abs(vb) <= 5)
    if np.any(m):
        ax2.scatter(ex[m & agree], vb[m & agree], color=AGREE, alpha=0.8, s=20)
        ax2.scatter(ex[m & ~agree], vb[m & ~agree], color=DISAGREE, alpha=0.8, s=20)
        lo2 = float(min(ex[m].min(), vb[m].min(), -5.0))
        hi2 = float(max(ex[m].max(), vb[m].max(), 5.0))
        ax2.plot([lo2, hi2], [lo2, hi2], color=COLORS["gray"], linestyle="--", linewidth=1)
    ax2.set_xlabel("Execution scalar")
    ax2.set_ylabel("Verbal scalar")
    ax2.set_title("Zoomed: |value| <= 5")
    polish_axis(ax2)

    save_fig(fig, out_root / "fig_verbal_vs_execution")


def figure_gap_decomposition(mode_a: List[SampleRow], out_root: Path) -> None:
    n = len(mode_a)
    legacy_strict = sum(r.legacy_strict for r in mode_a)
    legacy_lenient = sum(r.legacy_lenient for r in mode_a)
    legacy_rescue = max(0, legacy_lenient - legacy_strict)
    legacy_failed = n - legacy_lenient

    new_strict = sum(r.strict for r in mode_a)
    new_lenient = sum(r.lenient for r in mode_a)
    new_rescue = max(0, new_lenient - new_strict)
    new_failed = n - new_lenient

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = [
        ("Legacy", legacy_strict, legacy_rescue, legacy_failed),
        ("New", new_strict, new_rescue, new_failed),
    ]

    x = np.arange(len(bars))
    strict_h = [b[1] for b in bars]
    rescue_h = [b[2] for b in bars]
    fail_h = [b[3] for b in bars]

    b1 = ax.bar(x, strict_h, color=BLUE_SHADES[1], edgecolor="white", linewidth=0.5, label="Strict correct")
    b2 = ax.bar(x, rescue_h, bottom=strict_h, color=BLUE_SHADES[3], edgecolor="white", linewidth=0.5, label="Lenient rescued")
    b3 = ax.bar(x, fail_h, bottom=np.array(strict_h) + np.array(rescue_h), color=BLUE_SHADES[6], edgecolor="white", linewidth=0.5, label="Failed")

    for bars_, vals, bot in [(b1, strict_h, np.zeros_like(strict_h)), (b2, rescue_h, strict_h), (b3, fail_h, np.array(strict_h) + np.array(rescue_h))]:
        for i, (bar, h) in enumerate(zip(bars_, vals)):
            if h <= 0:
                continue
            y = bot[i] + h / 2.0
            ax.text(bar.get_x() + bar.get_width() / 2.0, y, f"{h}\n({pct(h, n):.1f}%)", ha="center", va="center", color="white", fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in bars])
    ax.set_ylabel("Count")
    ax.set_title("Old vs new parser gap decomposition")
    polish_axis(ax)
    ax.legend(frameon=False, loc="upper right")
    save_fig(fig, out_root / "fig_gap_decomposition")


def legacy_outcome(r: SampleRow) -> str:
    if r.legacy_strict:
        if r.nudge_triggered:
            return "nudge_recovered"
        return "clean"
    return "failed"


def figure_outcome_redistribution(mode_a: List[SampleRow], out_root: Path) -> None:
    legacy_counts = Counter(legacy_outcome(r) for r in mode_a)
    new_counts = Counter(r.outcome for r in mode_a)

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(OUTCOME_ORDER))
    w = 0.36

    legacy_vals = [legacy_counts.get(cat, 0) for cat in OUTCOME_ORDER]
    new_vals = [new_counts.get(cat, 0) for cat in OUTCOME_ORDER]

    for i, cat in enumerate(OUTCOME_ORDER):
        ax.bar(x[i] - w/2, legacy_vals[i], width=w, color=OUTCOME_COLORS[cat], hatch="//", edgecolor="white", linewidth=0.5, alpha=0.9)
        ax.bar(x[i] + w/2, new_vals[i], width=w, color=OUTCOME_COLORS[cat], edgecolor="white", linewidth=0.5)
        delta = new_vals[i] - legacy_vals[i]
        ax.text(x[i], max(legacy_vals[i], new_vals[i]) + 0.8, f"{delta:+d}", ha="center", va="bottom", fontsize=11)

    ax.set_xticks(x)
    ax.set_xticklabels(OUTCOME_ORDER, rotation=15)
    ax.set_ylabel("Count")
    ax.set_title("Old vs new parser outcome redistribution")
    polish_axis(ax)
    save_fig(fig, out_root / "fig_outcome_redistribution")


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    phat = k / n
    denom = 1 + z*z/n
    center = (phat + z*z/(2*n)) / denom
    margin = z * math.sqrt((phat*(1-phat) + z*z/(4*n))/n) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def figure_region_confidence(mode_a: List[SampleRow], out_root: Path) -> None:
    rows = [r for r in mode_a if r.answer_region_score is not None]
    if len(rows) < 5:
        return

    scores = np.array([r.answer_region_score for r in rows], dtype=float)
    correct = np.array([r.strict for r in rows], dtype=bool)

    n_bins = 6
    bins = np.linspace(0.0, 1.0, n_bins + 1)

    centers: List[float] = []
    acc: List[float] = []
    lo_e: List[float] = []
    hi_e: List[float] = []

    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (scores >= lo) & (scores < hi if hi < 1.0 else scores <= hi)
        n = int(np.sum(m))
        if n == 0:
            continue
        k = int(np.sum(correct[m]))
        p = k / n
        l, u = wilson_ci(k, n)
        centers.append((lo + hi) / 2.0)
        acc.append(p)
        lo_e.append(p - l)
        hi_e.append(u - p)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.step(centers, acc, where="mid", color=BLUE_SHADES[1], linewidth=2)
    ax.errorbar(centers, acc, yerr=[lo_e, hi_e], fmt="o", color=BLUE_SHADES[1], capsize=3)
    ax.set_xlabel("Answer-region confidence score")
    ax.set_ylabel("Strict accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Answer-region confidence vs strict accuracy")
    polish_axis(ax)
    save_fig(fig, out_root / "fig_region_confidence")


def choose_input_dir(results_root: Path, explicit: str, run_name: str) -> Path:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
        raise FileNotFoundError(f"--input-dir not found: {p}")

    # Prefer latest run folder with both A/B files.
    candidates = [p for p in results_root.iterdir() if p.is_dir()]
    candidates = sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)
    for c in candidates:
        a = c / f"{run_name}_a_results.json"
        b = c / f"{run_name}_b_results.json"
        if a.exists() and b.exists():
            return c

    # Fallback to root files.
    a = results_root / f"{run_name}_a_results.json"
    b = results_root / f"{run_name}_b_results.json"
    if a.exists() and b.exists():
        return results_root

    raise FileNotFoundError("Could not locate input directory with both A/B results JSON files")


def cluster_with_sbert(rows: List[SampleRow]) -> Tuple[np.ndarray, np.ndarray, Dict[int, str], str]:
    try:
        from sentence_transformers import SentenceTransformer
        import umap  # type: ignore
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
    except Exception as e:
        raise RuntimeError(
            "Clustering dependencies missing. Install: sentence-transformers umap-learn scikit-learn"
        ) from e

    texts = [r.query for r in rows]
    emb_model = SentenceTransformer("all-MiniLM-L6-v2")
    emb = emb_model.encode(texts, convert_to_numpy=True, show_progress_bar=False)

    reducer = umap.UMAP(n_neighbors=10, min_dist=0.1, random_state=42)
    proj = reducer.fit_transform(emb)

    best_k = 3
    best_score = -1.0
    best_labels = None
    max_k = min(8, max(3, len(rows) - 1))
    for k in range(3, max_k + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = km.fit_predict(proj)
        if len(set(labels.tolist())) < 2:
            continue
        s = silhouette_score(proj, labels)
        if s > best_score:
            best_score = s
            best_k = k
            best_labels = labels

    if best_labels is None:
        best_labels = np.zeros(len(rows), dtype=int)
        best_k = 1
        best_score = 0.0

    label_map: Dict[int, str] = {}
    for cl in sorted(set(best_labels.tolist())):
        subset = [rows[i].query.lower() for i, v in enumerate(best_labels.tolist()) if v == cl]
        text = " ".join(subset)
        if any(k in text for k in ["confidence", "interval"]):
            label_map[cl] = "confidence intervals"
        elif any(k in text for k in ["hypothesis", "p-value", "significant"]):
            label_map[cl] = "hypothesis testing"
        elif any(k in text for k in ["regression", "correlation", "slope", "intercept"]):
            label_map[cl] = "regression/correlation"
        elif any(k in text for k in ["mean", "median", "std", "variance", "distribution"]):
            label_map[cl] = "descriptive stats"
        elif any(k in text for k in ["probability", "bayes", "binomial", "poisson"]):
            label_map[cl] = "probability"
        else:
            label_map[cl] = "mixed numerical"

    meta = f"k={best_k}, silhouette={best_score:.4f}"
    return proj, best_labels, label_map, meta


def make_cluster_outputs(mode_a: List[SampleRow], out_root: Path) -> Dict[str, str]:
    try:
        proj, labels, label_map, meta = cluster_with_sbert(mode_a)
    except Exception as e:
        # Fallback: single cluster using deterministic jitter projection.
        meta = f"fallback clustering used: {type(e).__name__}: {e}"
        n = len(mode_a)
        labels = np.zeros(n, dtype=int)
        label_map = {0: "mixed numerical"}
        rng = np.random.default_rng(42)
        proj = np.column_stack([
            np.linspace(0.0, 1.0, n),
            rng.normal(0.0, 0.05, size=n),
        ]) if n else np.zeros((0, 2), dtype=float)
        write_text(out_root / "cluster_outcome_test.txt", "Exploratory cluster x outcome test\n" + meta + "\n")

    cl_rows: List[Dict[str, Any]] = []
    for cl in sorted(set(labels.tolist())):
        idx = [i for i, v in enumerate(labels.tolist()) if v == cl]
        rr = [mode_a[i] for i in idx]
        n = len(rr)
        cl_rows.append({
            "cluster_id": f"C{cl}",
            "topic_label": label_map.get(cl, "mixed numerical"),
            "n": n,
            "strict_accuracy_pct": f"{pct(sum(r.strict for r in rr), n):.1f}",
            "lenient_accuracy_pct": f"{pct(sum(r.lenient for r in rr), n):.1f}",
            "pct_clean": f"{pct(sum(r.outcome == 'clean' for r in rr), n):.1f}",
            "pct_nudge_recovered": f"{pct(sum(r.outcome == 'nudge_recovered' for r in rr), n):.1f}",
            "pct_failed": f"{pct(sum(r.outcome == 'failed' for r in rr), n):.1f}",
            "mean_nudge_count": f"{float(np.mean([r.nudge_count for r in rr])):.2f}" if rr else "0.00",
        })

    n_all = len(mode_a)
    cl_rows.append({
        "cluster_id": "All",
        "topic_label": "all samples",
        "n": n_all,
        "strict_accuracy_pct": f"{pct(sum(r.strict for r in mode_a), n_all):.1f}",
        "lenient_accuracy_pct": f"{pct(sum(r.lenient for r in mode_a), n_all):.1f}",
        "pct_clean": f"{pct(sum(r.outcome == 'clean' for r in mode_a), n_all):.1f}",
        "pct_nudge_recovered": f"{pct(sum(r.outcome == 'nudge_recovered' for r in mode_a), n_all):.1f}",
        "pct_failed": f"{pct(sum(r.outcome == 'failed' for r in mode_a), n_all):.1f}",
        "mean_nudge_count": f"{float(np.mean([r.nudge_count for r in mode_a])):.2f}" if mode_a else "0.00",
    })

    write_csv(
        out_root / "table_clusters.csv",
        ["cluster_id", "topic_label", "n", "strict_accuracy_pct", "lenient_accuracy_pct", "pct_clean", "pct_nudge_recovered", "pct_failed", "mean_nudge_count"],
        cl_rows,
    )

    # Cluster x outcome crosstab
    ctab: Dict[str, Dict[str, int]] = defaultdict(lambda: {k: 0 for k in OUTCOME_ORDER})
    for i, r in enumerate(mode_a):
        key = f"C{labels[i]}"
        ctab[key][r.outcome] = ctab[key].get(r.outcome, 0) + 1

    ctab_rows = []
    for cl in sorted(ctab.keys()):
        row = {"cluster_id": cl}
        row.update({k: ctab[cl].get(k, 0) for k in OUTCOME_ORDER})
        ctab_rows.append(row)

    write_csv(
        out_root / "table_cluster_outcome_crosstab.csv",
        ["cluster_id"] + OUTCOME_ORDER,
        ctab_rows,
    )

    # Chi-square/Fisher exploratory test.
    test_lines = ["Exploratory cluster x outcome test", f"Model meta: {meta}"]
    try:
        import scipy.stats as st  # type: ignore

        arr = np.array([[row[k] for k in OUTCOME_ORDER] for row in ctab_rows], dtype=float)
        if arr.shape == (2, 2):
            odds, p = st.fisher_exact(arr)
            test_lines.append("Test: Fisher exact (2x2)")
            test_lines.append(f"odds_ratio={odds:.6f}, p_value={p:.6g}")
        else:
            chi2, p, dof, exp = st.chi2_contingency(arr)
            test_lines.append("Test: Chi-square")
            test_lines.append(f"chi2={chi2:.6f}, dof={dof}, p_value={p:.6g}")
            test_lines.append(f"min_expected={float(np.min(exp)):.4f}")
    except Exception as e:
        test_lines.append(f"Test skipped: {type(e).__name__}: {e}")

    write_text(out_root / "cluster_outcome_test.txt", "\n".join(test_lines) + "\n")

    # UMAP figure
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, r in enumerate(mode_a):
        ax.scatter(proj[i, 0], proj[i, 1], color=OUTCOME_COLORS.get(r.outcome, COLORS["gray"]), s=28, alpha=0.9)

    # Lightweight hull fallback: label at cluster center.
    for cl in sorted(set(labels.tolist())):
        idx = [i for i, v in enumerate(labels.tolist()) if v == cl]
        pts = proj[idx, :]
        cx, cy = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
        ax.text(cx, cy, f"C{cl}: {label_map.get(cl, 'mixed numerical')}", fontsize=10,
                bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none", "pad": 1.5})

    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_title("UMAP clustering of QRData questions")
    polish_axis(ax)
    save_fig(fig, out_root / "fig_umap_clusters")

    sid_to_topic: Dict[str, str] = {}
    for i, r in enumerate(mode_a):
        sid_to_topic[r.sample_id] = label_map.get(int(labels[i]), "mixed numerical")
    return sid_to_topic


def figure_mode_comparison(mode_a: List[SampleRow], mode_b: List[SampleRow], out_root: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 5))

    # (a) outcome counts
    ax = axes[0]
    x = np.arange(len(OUTCOME_ORDER))
    w = 0.35
    a_counts = [sum(r.outcome == cat for r in mode_a) for cat in OUTCOME_ORDER]
    b_counts = [sum(r.outcome == cat for r in mode_b) for cat in OUTCOME_ORDER]

    for i, cat in enumerate(OUTCOME_ORDER):
        ax.bar(x[i] - w/2, a_counts[i], width=w, color=OUTCOME_COLORS[cat], edgecolor="white", linewidth=0.5)
        ax.bar(x[i] + w/2, b_counts[i], width=w, color=OUTCOME_COLORS[cat], edgecolor="white", linewidth=0.5, hatch="//", alpha=0.9)

    ax.set_xticks(x)
    ax.set_xticklabels(OUTCOME_ORDER, rotation=15)
    ax.set_ylabel("Count")
    ax.set_title("(a) Outcome counts")
    polish_axis(ax)

    # (b) anchoring trajectories
    ax2 = axes[1]

    def mean_traj(rows: List[SampleRow]) -> Tuple[List[int], List[float]]:
        per_step: Dict[int, List[float]] = defaultdict(list)
        for r in rows:
            for i, st in enumerate(r.step_history):
                a = safe_float(st.get("anchoring_score"))
                if a is not None:
                    per_step[i].append(a)
        if not per_step:
            return [], []
        mx = max(per_step)
        xs = list(range(mx + 1))
        ys = [float(np.mean(per_step[i])) if i in per_step else np.nan for i in xs]
        return xs, ys

    xa, ya = mean_traj(mode_a)
    xb, yb = mean_traj(mode_b)
    if xa:
        ax2.plot(xa, ya, color=BLUE_SHADES[1], linewidth=2.2, label="Mode A", linestyle="-")
    if xb:
        ax2.plot(xb, yb, color=BLUE_SHADES[4], linewidth=2.2, label="Mode B", linestyle="--")

    ax2.set_xlabel("Step index")
    ax2.set_ylabel("Mean anchoring")
    ax2.set_ylim(0, 1)
    ax2.set_title("(b) Anchoring trajectory")
    polish_axis(ax2)
    ax2.legend(frameon=False, loc="lower right")

    save_fig(fig, out_root / "fig_nudge_mode_comparison")


def figure_grading_outcomes(mode_a: List[SampleRow], mode_b: List[SampleRow], out_root: Path) -> None:
    labels = ["Mode A", "Mode B"]
    strict_vals = [pct(sum(r.strict for r in mode_a), len(mode_a)), pct(sum(r.strict for r in mode_b), len(mode_b))]
    lenient_vals = [pct(sum(r.lenient for r in mode_a), len(mode_a)), pct(sum(r.lenient for r in mode_b), len(mode_b))]
    gap_vals = [l - s for s, l in zip(strict_vals, lenient_vals)]

    fig, axes = plt.subplots(1, 2, figsize=(9, 5))

    ax = axes[0]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, strict_vals, width=w, color=BLUE_SHADES[1], label="Strict")
    b2 = ax.bar(x + w / 2, lenient_vals, width=w, color=BLUE_SHADES[3], label="Lenient")

    for bars, vals in [(b1, strict_vals), (b2, lenient_vals)]:
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2, f"{val:.1f}", ha="center", va="bottom", fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("(a) Strict vs lenient accuracy")
    polish_axis(ax)
    ax.legend(frameon=False, loc="lower right")

    ax2 = axes[1]
    bars = ax2.bar(labels, gap_vals, color=[BLUE_SHADES[4], BLUE_SHADES[5]])
    for bar, val in zip(bars, gap_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, f"{val:.1f} pp", ha="center", va="bottom", fontsize=10)
    ax2.set_ylabel("Lenient - strict gap (pp)")
    ax2.set_title("(b) Lenient rescue gap by mode")
    ax2.set_ylim(0, max(5.0, max(gap_vals) + 5.0))
    polish_axis(ax2)

    save_fig(fig, out_root / "fig_grading_outcomes")


def make_tables(mode_a: List[SampleRow], mode_b: List[SampleRow], out_root: Path, sid_to_topic: Dict[str, str]) -> None:
    n = len(mode_a)

    # Parser comparison table (Mode A only)
    legacy_strict = pct(sum(r.legacy_strict for r in mode_a), n)
    new_strict = pct(sum(r.strict for r in mode_a), n)
    legacy_lenient = pct(sum(r.legacy_lenient for r in mode_a), n)
    new_lenient = pct(sum(r.lenient for r in mode_a), n)
    legacy_gap = legacy_lenient - legacy_strict
    new_gap = new_lenient - new_strict

    rows_p1 = [
        {"Metric": "Strict accuracy (%)", "Legacy parser": f"{legacy_strict:.2f}", "New parser": f"{new_strict:.2f}", "Delta": f"{(new_strict - legacy_strict):+.2f} pp"},
        {"Metric": "Lenient accuracy (%)", "Legacy parser": f"{legacy_lenient:.2f}", "New parser": f"{new_lenient:.2f}", "Delta": f"{(new_lenient - legacy_lenient):+.2f} pp"},
        {"Metric": "Strict-lenient gap (pp)", "Legacy parser": f"{legacy_gap:.2f}", "New parser": f"{new_gap:.2f}", "Delta": f"{(new_gap - legacy_gap):+.2f} pp"},
        {
            "Metric": "Verbal-exec disagreement rate (%)",
            "Legacy parser": f"{pct(sum((scalars_agree(r.execution_scalar_legacy, r.verbal_scalar_legacy) is False) for r in mode_a), sum((r.execution_scalar_legacy is not None and r.verbal_scalar_legacy is not None) for r in mode_a)):.2f}",
            "New parser": f"{pct(sum((scalars_agree(r.execution_scalar, r.verbal_scalar) is False) for r in mode_a), sum((r.execution_scalar is not None and r.verbal_scalar is not None) for r in mode_a)):.2f}",
            "Delta": f"{(pct(sum((scalars_agree(r.execution_scalar, r.verbal_scalar) is False) for r in mode_a), sum((r.execution_scalar is not None and r.verbal_scalar is not None) for r in mode_a)) - pct(sum((scalars_agree(r.execution_scalar_legacy, r.verbal_scalar_legacy) is False) for r in mode_a), sum((r.execution_scalar_legacy is not None and r.verbal_scalar_legacy is not None) for r in mode_a))):+.2f} pp",
        },
        {
            "Metric": "Samples needing nudge",
            "Legacy parser": f"{sum(r.nudge_triggered for r in mode_a)}/{n}",
            "New parser": f"{sum(r.nudge_triggered for r in mode_a)}/{n}",
            "Delta": "+0",
        },
        {
            "Metric": "Failed samples",
            "Legacy parser": f"{sum((not r.legacy_lenient) for r in mode_a)}",
            "New parser": f"{sum((not r.lenient) for r in mode_a)}",
            "Delta": f"{(sum((not r.lenient) for r in mode_a) - sum((not r.legacy_lenient) for r in mode_a)):+d}",
        },
    ]
    write_csv(out_root / "parser_comparison" / "table_accuracy_comparison.csv", ["Metric", "Legacy parser", "New parser", "Delta"], rows_p1)

    # Reclassification table
    re_rows: List[Dict[str, Any]] = []
    c_counts = Counter()
    for r in mode_a:
        if r.legacy_strict == r.strict and r.legacy_lenient == r.lenient:
            continue
        if (not r.legacy_strict) and r.strict:
            ctype = "false_negative_fixed"
        elif r.legacy_strict and (not r.strict):
            ctype = "false_positive_lost"
        elif (not r.legacy_lenient) and r.lenient:
            ctype = "outcome_upgraded"
        elif r.legacy_lenient and (not r.lenient):
            ctype = "outcome_downgraded"
        else:
            ctype = "outcome_changed"
        c_counts[ctype] += 1
        re_rows.append({
            "sample_id": r.sample_id,
            "question": short(r.query, 60),
            "ground_truth": r.ground_truth,
            "legacy_scalar": "" if r.execution_scalar_legacy is None else f"{r.execution_scalar_legacy}",
            "new_scalar": "" if r.execution_scalar is None else f"{r.execution_scalar}",
            "legacy_strict": str(r.legacy_strict),
            "new_strict": str(r.strict),
            "change_type": ctype,
        })
    write_csv(
        out_root / "parser_comparison" / "table_reclassification.csv",
        ["sample_id", "question", "ground_truth", "legacy_scalar", "new_scalar", "legacy_strict", "new_strict", "change_type"],
        re_rows,
    )
    write_text(
        out_root / "parser_comparison" / "table_reclassification_summary.txt",
        "\n".join([
            f"Total changed: {len(re_rows)} / {n}",
            f"  false_negative_fixed: {c_counts.get('false_negative_fixed', 0)}",
            f"  false_positive_lost: {c_counts.get('false_positive_lost', 0)}",
            f"  outcome_upgraded: {c_counts.get('outcome_upgraded', 0)}",
            f"  outcome_downgraded: {c_counts.get('outcome_downgraded', 0)}",
            "",
        ]),
    )

    # Mode comparison table
    a_map = {r.sample_id: r for r in mode_a}
    b_map = {r.sample_id: r for r in mode_b}
    all_ids = sorted(set(a_map) | set(b_map))

    # Task characteristics table (variable type, dimensions, modeling requirement)
    repo_root = Path(__file__).resolve().parents[1]
    qr_json_path = repo_root / "DSGym" / "data" / "task" / "QRData" / "qrdata.json"
    qr_data_dir = repo_root / "DSGym" / "data" / "data" / "qrdata" / "data"

    qr_items: List[Dict[str, Any]] = []
    if qr_json_path.exists():
        try:
            loaded = load_json(qr_json_path)
            if isinstance(loaded, list):
                qr_items = loaded
        except Exception as e:
            log(f"Warning: could not load {qr_json_path}: {e}")

    q_to_item: Dict[str, Dict[str, Any]] = {}
    for item in qr_items:
        if isinstance(item, dict):
            q = str(item.get("question") or "")
            if q and q not in q_to_item:
                q_to_item[q] = item

    profile_cache: Dict[str, Dict[str, Any]] = {}

    def dataset_profile(csv_name: str) -> Dict[str, Any]:
        if not csv_name:
            return {"dimensions": "", "variable_type": "", "n_rows": "", "n_cols": ""}
        if csv_name in profile_cache:
            return profile_cache[csv_name]

        p = qr_data_dir / csv_name
        if not p.exists():
            prof = {"dimensions": "", "variable_type": "", "n_rows": "", "n_cols": ""}
            profile_cache[csv_name] = prof
            return prof

        try:
            with p.open("r", encoding="utf-8", errors="ignore", newline="") as f:
                rdr = csv.reader(f)
                header = next(rdr, [])
                n_cols = len(header)
                n_rows = 0
                nonempty = [0] * n_cols
                numeric = [0] * n_cols

                for row in rdr:
                    n_rows += 1
                    if len(row) < n_cols:
                        row = row + [""] * (n_cols - len(row))
                    for i, val in enumerate(row[:n_cols]):
                        s = (val or "").strip()
                        if not s:
                            continue
                        nonempty[i] += 1
                        if safe_float(s) is not None:
                            numeric[i] += 1

            numeric_cols = 0
            for i in range(n_cols):
                if nonempty[i] == 0:
                    continue
                if numeric[i] / max(1, nonempty[i]) >= 0.95:
                    numeric_cols += 1

            cat_cols = max(0, n_cols - numeric_cols)
            if n_cols == 0:
                vtype = ""
            elif numeric_cols == 0:
                vtype = "categorical"
            elif cat_cols == 0:
                vtype = "continuous"
            else:
                vtype = "mixed"

            prof = {
                "dimensions": f"{n_rows}x{n_cols}",
                "variable_type": vtype,
                "n_rows": n_rows,
                "n_cols": n_cols,
            }
        except Exception:
            prof = {"dimensions": "", "variable_type": "", "n_rows": "", "n_cols": ""}

        profile_cache[csv_name] = prof
        return prof

    def infer_modeling_requirement(question: str) -> Tuple[str, str]:
        q = (question or "").lower()
        predictive = [
            "train", "predict", "classification", "random forest", "svm", "mlp",
            "logistic regression", "boosted tree", "gridsearch", "cross-validation",
            "causal forest", "double machine learning",
        ]
        inferential = [
            "p-value", "hypothesis", "confidence interval", "significant", "z-test", "t-test",
            "chi-square", "correlation", "regression coefficient", "ate", "att", "late", "treatment effect",
        ]
        if any(k in q for k in predictive):
            return "yes", "predictive_or_causal_model"
        if any(k in q for k in inferential):
            return "yes", "statistical_inference"
        return "no", "descriptive_or_aggregation"

    task_rows: List[Dict[str, Any]] = []
    for sid in all_ids:
        a = a_map.get(sid)
        b = b_map.get(sid)
        base = a if a else b
        if not base:
            continue

        item: Dict[str, Any] = {}
        m = re.search(r"_qrdata_(\d+)_", sid)
        if m and qr_items:
            idx = int(m.group(1))
            if 0 <= idx < len(qr_items) and isinstance(qr_items[idx], dict):
                item = qr_items[idx]
        if not item:
            item = q_to_item.get(base.query, {}) if q_to_item else {}

        data_file = ""
        if isinstance(item, dict):
            data_list = item.get("data")
            if isinstance(data_list, list) and data_list:
                data_file = Path(str(data_list[0])).name

        prof = dataset_profile(data_file)
        modeling_required, modeling_type = infer_modeling_requirement(base.query)

        task_rows.append({
            "sample_id": sid,
            "task_category": sid_to_topic.get(sid, "mixed numerical"),
            "question": short(base.query, 120),
            "data_file": data_file,
            "dimensions": prof.get("dimensions", ""),
            "variable_type": prof.get("variable_type", ""),
            "modeling_required": modeling_required,
            "modeling_type": modeling_type,
        })

    write_csv(
        out_root / "table_task_characteristics.csv",
        ["sample_id", "task_category", "question", "data_file", "dimensions", "variable_type", "modeling_required", "modeling_type"],
        task_rows,
    )

    # Associations: outcomes/grades vs task characteristics
    sid_chars: Dict[str, Dict[str, Any]] = {}
    for r in task_rows:
        dim = ""
        sid = str(r.get("sample_id") or "")
        df = str(r.get("data_file") or "")
        prof = dataset_profile(df)
        n_rows = safe_int(prof.get("n_rows"))
        if n_rows is None:
            dim = "unknown"
        elif n_rows <= 1000:
            dim = "small"
        elif n_rows <= 10000:
            dim = "moderate"
        else:
            dim = "large"

        sid_chars[sid] = {
            "variable_type": str(r.get("variable_type") or "unknown"),
            "dimension_bin": dim,
            "modeling_required": str(r.get("modeling_required") or "unknown"),
            "analysis_type": str(r.get("modeling_type") or "unknown"),
        }

    characteristics = ["variable_type", "dimension_bin", "modeling_required", "analysis_type"]

    def _assoc_level_order(ch: str, levels: List[str]) -> List[str]:
        preferred = {
            "variable_type": ["categorical", "continuous", "mixed", "unknown"],
            "dimension_bin": ["small", "moderate", "large", "unknown"],
            "modeling_required": ["no", "yes", "unknown"],
            "analysis_type": ["descriptive_or_aggregation", "statistical_inference", "predictive_or_causal_model", "unknown"],
        }
        pref = preferred.get(ch, [])
        ordered = [x for x in pref if x in levels]
        tail = sorted([x for x in levels if x not in ordered])
        return ordered + tail

    def _safe_char(sid: str, ch: str) -> str:
        return str((sid_chars.get(sid) or {}).get(ch) or "unknown")

    def _make_assoc_rows(rows: List[SampleRow], mode_label: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
        out_rows: List[Dict[str, Any]] = []
        grade_rows: List[Dict[str, Any]] = []
        plot_data: Dict[str, Dict[str, Any]] = {}

        for ch in characteristics:
            levels = _assoc_level_order(ch, list({
                _safe_char(r.sample_id, ch) for r in rows
            }))
            per_char_plot = {
                "levels": levels,
                "outcome_props": {k: [] for k in OUTCOME_ORDER},
                "strict_rates": [],
                "lenient_rates": [],
            }

            for lv in levels:
                subset = [r for r in rows if _safe_char(r.sample_id, ch) == lv]
                n_lv = len(subset)
                if n_lv == 0:
                    continue

                counts = {k: sum(1 for r in subset if r.outcome == k) for k in OUTCOME_ORDER}
                strict_n = sum(1 for r in subset if r.strict)
                lenient_n = sum(1 for r in subset if r.lenient)
                strict_rate = pct(strict_n, n_lv)
                lenient_rate = pct(lenient_n, n_lv)

                out_rows.append({
                    "mode": mode_label,
                    "characteristic": ch,
                    "level": lv,
                    "n": n_lv,
                    "clean": counts["clean"],
                    "error_recovered": counts["error_recovered"],
                    "nudge_recovered": counts["nudge_recovered"],
                    "failed": counts["failed"],
                    "clean_pct": round(pct(counts["clean"], n_lv), 4),
                    "error_recovered_pct": round(pct(counts["error_recovered"], n_lv), 4),
                    "nudge_recovered_pct": round(pct(counts["nudge_recovered"], n_lv), 4),
                    "failed_pct": round(pct(counts["failed"], n_lv), 4),
                })

                grade_rows.append({
                    "mode": mode_label,
                    "characteristic": ch,
                    "level": lv,
                    "n": n_lv,
                    "strict_correct_n": strict_n,
                    "strict_rate_pct": round(strict_rate, 4),
                    "lenient_correct_n": lenient_n,
                    "lenient_rate_pct": round(lenient_rate, 4),
                    "lenient_minus_strict_pp": round(lenient_rate - strict_rate, 4),
                })

                for k in OUTCOME_ORDER:
                    per_char_plot["outcome_props"][k].append(pct(counts[k], n_lv))
                per_char_plot["strict_rates"].append(strict_rate)
                per_char_plot["lenient_rates"].append(lenient_rate)

            plot_data[ch] = per_char_plot

        return out_rows, grade_rows, plot_data

    out_a, grade_a, plot_a = _make_assoc_rows(mode_a, "A")
    out_b, grade_b, plot_b = _make_assoc_rows(mode_b, "B")

    write_csv(
        out_root / "table_association_outcome_by_task_characteristics.csv",
        [
            "mode", "characteristic", "level", "n", "clean", "error_recovered", "nudge_recovered", "failed",
            "clean_pct", "error_recovered_pct", "nudge_recovered_pct", "failed_pct",
        ],
        out_a + out_b,
    )

    write_csv(
        out_root / "table_association_grade_by_task_characteristics.csv",
        [
            "mode", "characteristic", "level", "n", "strict_correct_n", "strict_rate_pct",
            "lenient_correct_n", "lenient_rate_pct", "lenient_minus_strict_pp",
        ],
        grade_a + grade_b,
    )

    # Optional chi-square summaries to support "associated with" claims.
    test_rows: List[Dict[str, Any]] = []
    try:
        from scipy.stats import chi2_contingency  # type: ignore

        def _cramers_v(chi2: float, nobs: int, r: int, c: int) -> float:
            if nobs <= 0:
                return 0.0
            denom = max(1e-9, min(r - 1, c - 1))
            return float(np.sqrt((chi2 / nobs) / denom))

        for mode_label, rows in [("A", mode_a), ("B", mode_b)]:
            for ch in characteristics:
                levels = _assoc_level_order(ch, list({_safe_char(r.sample_id, ch) for r in rows}))
                mat_outcome = []
                mat_strict = []
                mat_lenient = []
                nobs = 0
                for lv in levels:
                    subset = [r for r in rows if _safe_char(r.sample_id, ch) == lv]
                    if not subset:
                        continue
                    nobs += len(subset)
                    mat_outcome.append([sum(1 for r in subset if r.outcome == k) for k in OUTCOME_ORDER])
                    mat_strict.append([sum(1 for r in subset if r.strict), sum(1 for r in subset if not r.strict)])
                    mat_lenient.append([sum(1 for r in subset if r.lenient), sum(1 for r in subset if not r.lenient)])

                if len(mat_outcome) >= 2:
                    chi2, pval, dof, _ = chi2_contingency(np.array(mat_outcome))
                    test_rows.append({
                        "mode": mode_label,
                        "characteristic": ch,
                        "target": "outcome_4class",
                        "chi2": round(float(chi2), 6),
                        "dof": int(dof),
                        "p_value": round(float(pval), 8),
                        "cramers_v": round(_cramers_v(float(chi2), nobs, len(mat_outcome), len(OUTCOME_ORDER)), 6),
                        "n": nobs,
                    })

                if len(mat_strict) >= 2:
                    chi2, pval, dof, _ = chi2_contingency(np.array(mat_strict))
                    test_rows.append({
                        "mode": mode_label,
                        "characteristic": ch,
                        "target": "strict_binary",
                        "chi2": round(float(chi2), 6),
                        "dof": int(dof),
                        "p_value": round(float(pval), 8),
                        "cramers_v": round(_cramers_v(float(chi2), nobs, len(mat_strict), 2), 6),
                        "n": nobs,
                    })

                if len(mat_lenient) >= 2:
                    chi2, pval, dof, _ = chi2_contingency(np.array(mat_lenient))
                    test_rows.append({
                        "mode": mode_label,
                        "characteristic": ch,
                        "target": "lenient_binary",
                        "chi2": round(float(chi2), 6),
                        "dof": int(dof),
                        "p_value": round(float(pval), 8),
                        "cramers_v": round(_cramers_v(float(chi2), nobs, len(mat_lenient), 2), 6),
                        "n": nobs,
                    })

    except Exception as e:
        log(f"Warning: association chi-square tests skipped ({e})")

    write_csv(
        out_root / "table_association_tests.csv",
        ["mode", "characteristic", "target", "chi2", "dof", "p_value", "cramers_v", "n"],
        test_rows,
    )

    # Merged A/B table focused on variable_type associations.
    vt_targets = ["outcome_4class", "strict_binary", "lenient_binary"]
    vt_index: Dict[Tuple[str, str], Dict[str, Any]] = {
        (str(r.get("mode", "")), str(r.get("target", ""))): r
        for r in test_rows
        if str(r.get("characteristic", "")) == "variable_type"
    }
    vt_merged_rows: List[Dict[str, Any]] = []
    for tgt in vt_targets:
        a = vt_index.get(("A", tgt), {})
        b = vt_index.get(("B", tgt), {})
        a_p = safe_float(a.get("p_value"))
        b_p = safe_float(b.get("p_value"))
        a_v = safe_float(a.get("cramers_v"))
        b_v = safe_float(b.get("cramers_v"))
        vt_merged_rows.append({
            "target": tgt,
            "A_p_value": "" if a_p is None else f"{a_p:.8f}",
            "A_cramers_v": "" if a_v is None else f"{a_v:.6f}",
            "A_significant": "" if a_p is None else str(a_p < 0.05),
            "B_p_value": "" if b_p is None else f"{b_p:.8f}",
            "B_cramers_v": "" if b_v is None else f"{b_v:.6f}",
            "B_significant": "" if b_p is None else str(b_p < 0.05),
            "both_significant": str((a_p is not None and a_p < 0.05) and (b_p is not None and b_p < 0.05)),
        })

    write_csv(
        out_root / "table_association_variable_type_merged_ab.csv",
        [
            "target", "A_p_value", "A_cramers_v", "A_significant",
            "B_p_value", "B_cramers_v", "B_significant", "both_significant",
        ],
        vt_merged_rows,
    )

    # Flowchart-style visualization for merged variable_type associations.
    target_label = {
        "outcome_4class": "Run Success\n(4-class outcome)",
        "strict_binary": "Strict Grade\n(binary)",
        "lenient_binary": "Lenient Grade\n(binary)",
    }

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    source_xy = (0.10, 0.50)
    y_levels = [0.78, 0.50, 0.22]
    x_target = 0.40
    x_a = 0.67
    x_b = 0.89

    ax.text(
        source_xy[0],
        source_xy[1],
        "Variable Type",
        ha="center",
        va="center",
        fontsize=12,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#E3F2FD", "edgecolor": BLUE_SHADES[1]},
    )

    for i, row in enumerate(vt_merged_rows):
        y = y_levels[i] if i < len(y_levels) else (0.15 + 0.25 * i)
        tgt = str(row.get("target", ""))
        tlabel = target_label.get(tgt, tgt)

        a_sig = str(row.get("A_significant", "False")) == "True"
        b_sig = str(row.get("B_significant", "False")) == "True"

        # Source -> target
        ax.annotate(
            "",
            xy=(x_target - 0.06, y),
            xytext=(source_xy[0] + 0.07, source_xy[1]),
            arrowprops={"arrowstyle": "->", "lw": 1.8, "color": "#607D8B"},
        )

        ax.text(
            x_target,
            y,
            tlabel,
            ha="center",
            va="center",
            fontsize=11,
            bbox={"boxstyle": "round,pad=0.30", "facecolor": "#FAFAFA", "edgecolor": "#B0BEC5"},
        )

        a_txt = (
            f"Mode A\np={row.get('A_p_value', '')}\nV={row.get('A_cramers_v', '')}\n"
            f"{'significant' if a_sig else 'not significant'}"
        )
        b_txt = (
            f"Mode B\np={row.get('B_p_value', '')}\nV={row.get('B_cramers_v', '')}\n"
            f"{'significant' if b_sig else 'not significant'}"
        )

        ax.annotate(
            "",
            xy=(x_a - 0.08, y),
            xytext=(x_target + 0.08, y + 0.02),
            arrowprops={"arrowstyle": "->", "lw": 2.0, "color": ("#2E7D32" if a_sig else "#90A4AE")},
        )
        ax.annotate(
            "",
            xy=(x_b - 0.08, y),
            xytext=(x_target + 0.08, y - 0.02),
            arrowprops={"arrowstyle": "->", "lw": 2.0, "color": ("#2E7D32" if b_sig else "#90A4AE")},
        )

        ax.text(
            x_a,
            y,
            a_txt,
            ha="center",
            va="center",
            fontsize=10,
            bbox={"boxstyle": "round,pad=0.30", "facecolor": ("#E8F5E9" if a_sig else "#ECEFF1"), "edgecolor": "#90A4AE"},
        )
        ax.text(
            x_b,
            y,
            b_txt,
            ha="center",
            va="center",
            fontsize=10,
            bbox={"boxstyle": "round,pad=0.30", "facecolor": ("#E8F5E9" if b_sig else "#ECEFF1"), "edgecolor": "#90A4AE"},
        )

    ax.set_title("Variable Type Association Flow (Merged Mode A/B)")
    save_fig(fig, out_root / "fig_association_variable_type_flow")

    # Compact manuscript-ready summary: statistically significant and practically non-trivial effects.
    sig_rows: List[Dict[str, Any]] = []
    for r in test_rows:
        try:
            pval = float(r.get("p_value", 1.0))
            cv = float(r.get("cramers_v", 0.0))
        except Exception:
            continue
        if pval < 0.05 and cv >= 0.10:
            eff = "small" if cv < 0.20 else ("moderate" if cv < 0.35 else "large")
            sig_rows.append({
                "mode": r.get("mode", ""),
                "characteristic": r.get("characteristic", ""),
                "target": r.get("target", ""),
                "n": r.get("n", ""),
                "p_value": r.get("p_value", ""),
                "cramers_v": r.get("cramers_v", ""),
                "effect_size_label": eff,
            })

    sig_rows.sort(key=lambda x: (str(x.get("mode", "")), str(x.get("target", "")), float(x.get("p_value", 1.0))))
    write_csv(
        out_root / "table_association_significant_summary.csv",
        ["mode", "characteristic", "target", "n", "p_value", "cramers_v", "effect_size_label"],
        sig_rows,
    )

    summary_lines = [
        "Significant association summary (criteria: p < 0.05 and Cramer's V >= 0.10)",
        f"Total rows: {len(sig_rows)}",
        "",
    ]
    for rr in sig_rows:
        summary_lines.append(
            f"Mode {rr['mode']} | {rr['target']} ~ {rr['characteristic']} | p={rr['p_value']} | V={rr['cramers_v']} ({rr['effect_size_label']}) | n={rr['n']}"
        )
    write_text(out_root / "table_association_significant_summary.txt", "\n".join(summary_lines))

    def _plot_outcome_assoc(plot_data: Dict[str, Dict[str, Any]], mode_label: str) -> None:
        # Publication-ready styling for this figure only (Arial preferred).
        with matplotlib.rc_context({
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "axes.titlesize": 16,
            "axes.labelsize": 12,
        }):
            fig, ax = plt.subplots(figsize=(13.5, 7.8))
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.06)
            ax.axis("off")

            x1, x2, x3 = 0.14, 0.50, 0.86
            w = 0.045

            vt_colors = {
                "categorical": "#1565C0",
                "continuous": "#26A69A",
                "mixed": "#EF6C00",
                "unknown": "#90A4AE",
            }
            out_colors = {
                "clean": OUTCOME_COLORS["clean"],
                "error_recovered": OUTCOME_COLORS["error_recovered"],
                "nudge_recovered": OUTCOME_COLORS["nudge_recovered"],
                "failed": OUTCOME_COLORS["failed"],
            }

            grade_colors = {"strict": "#2E7D32", "lenient_only": "#F9A825", "incorrect": "#C62828"}

            def _pretty_label(s: str) -> str:
                return s.replace("_", " ").title()

            def _draw_nodes(
                x: float,
                levels: List[str],
                spans: Dict[str, Tuple[float, float]],
                color_map: Dict[str, str],
                title: str,
                side: str,
                totals: Dict[str, int],
            ) -> None:
                for lv in levels:
                    y0, y1 = spans.get(lv, (0.0, 0.0))
                    if y1 <= y0:
                        continue
                    ax.add_patch(
                        plt.Rectangle(
                            (x - w / 2, y0),
                            w,
                            y1 - y0,
                            facecolor=color_map.get(lv, "#B0BEC5"),
                            edgecolor="white",
                            linewidth=0.9,
                        )
                    )
                    yc = (y0 + y1) / 2
                    label = f"{_pretty_label(lv)} ({totals.get(lv, 0)})"
                    if side == "left":
                        ax.text(x - w / 2 - 0.012, yc, label, ha="right", va="center", fontsize=10.5)
                    elif side == "right":
                        ax.text(x + w / 2 + 0.012, yc, label, ha="left", va="center", fontsize=10.5)
                    else:
                        ax.text(x, yc, label, ha="center", va="center", fontsize=10.0)
                ax.text(x, 1.03, title, ha="center", va="bottom", fontsize=12.5, fontweight="bold")

            _draw_nodes(x1, vt_levels, spans_1, vt_colors, "Variable Type", "left", totals_1)
            _draw_nodes(x2, out_levels, spans_2, out_colors, "Merged Run Outcome", "center", totals_2)
            _draw_nodes(x3, grade_levels, spans_3, grade_colors, "Merged Grade", "right", totals_3)

            def _draw_stream(xa: float, xb: float, y0a: float, y1a: float, y0b: float, y1b: float, color: str, alpha: float = 0.35) -> None:
                xs = np.linspace(xa, xb, 120)
                t = (xs - xa) / max(1e-9, (xb - xa))
                s = 3 * t * t - 2 * t * t * t
                low = (1 - s) * y0a + s * y0b
                high = (1 - s) * y1a + s * y1b
                ax.fill_between(xs, low, high, color=color, alpha=alpha, linewidth=0)

            # Allocate link slices using cursors within each node span.
            cur1 = {k: spans_1[k][0] for k in vt_levels}
            cur2_in = {k: spans_2[k][0] for k in out_levels}
            for vt in vt_levels:
                for mo in out_levels:
                    c = links_12.get((vt, mo), 0)
                    if c <= 0:
                        continue
                    h = c / max(1, total_flow)
                    y0a, y1a = cur1[vt], cur1[vt] + h
                    y0b, y1b = cur2_in[mo], cur2_in[mo] + h
                    _draw_stream(x1 + w / 2, x2 - w / 2, y0a, y1a, y0b, y1b, vt_colors.get(vt, "#90A4AE"), alpha=0.42)
                    cur1[vt] += h
                    cur2_in[mo] += h

            cur2 = {k: spans_2[k][0] for k in out_levels}
            cur3_in = {k: spans_3[k][0] for k in grade_levels}
            for mo in out_levels:
                for mg in grade_levels:
                    c = links_23.get((mo, mg), 0)
                    if c <= 0:
                        continue
                    h = c / max(1, total_flow)
                    y0a, y1a = cur2[mo], cur2[mo] + h
                    y0b, y1b = cur3_in[mg], cur3_in[mg] + h
                    _draw_stream(x2 + w / 2, x3 - w / 2, y0a, y1a, y0b, y1b, out_colors.get(mo, "#90A4AE"), alpha=0.35)
                    cur2[mo] += h
                    cur3_in[mg] += h

            ax.text(
                0.5,
                1.055,
                "Flow of 153 Tasks: Variable Type -> Run Outcome -> Accuracy Grade Union",
                ha="center",
                va="bottom",
                fontsize=15,
                fontweight="bold",
            )
            ax.text(
                0.5,
                1.022,
                "Grade union: strict if either mode is strict-correct; lenient_only if only lenient-correct; otherwise incorrect",
                ha="center",
                va="bottom",
                fontsize=10.2,
                color="#37474F",
            )
            save_fig(fig, out_root / "fig_flow_variabletype_outcome_grade")

        vt = _safe_char(sid, "variable_type")
        oa = a.outcome if a else "failed"
        ob = b.outcome if b else "failed"
        merged_outcome = oa if score.get(oa, 0) >= score.get(ob, 0) else ob

        strict_u = bool((a.strict if a else False) or (b.strict if b else False))
        lenient_u = bool((a.lenient if a else False) or (b.lenient if b else False))
        if strict_u:
            merged_grade = "strict"
        elif lenient_u:
            merged_grade = "lenient_only"
        else:
            merged_grade = "incorrect"

        flow_counts[(vt, merged_outcome, merged_grade)] += 1

    vt_levels = ["categorical", "continuous", "mixed", "unknown"]
    out_levels = ["clean", "nudge_recovered", "error_recovered", "failed"]
    grade_levels = ["strict", "lenient_only", "incorrect"]
    score = {"failed": 0, "error_recovered": 1, "nudge_recovered": 2, "clean": 3}

    flow_counts: Dict[Tuple[str, str, str], int] = defaultdict(int)
    trajectory_rows: List[Dict[str, Any]] = []
    for sid in all_ids:
        a = a_map.get(sid)
        b = b_map.get(sid)
        vt = _safe_char(sid, "variable_type")
        oa = a.outcome if a else "failed"
        ob = b.outcome if b else "failed"
        merged_outcome = oa if score.get(oa, 0) >= score.get(ob, 0) else ob

        strict_u = bool((a.strict if a else False) or (b.strict if b else False))
        lenient_u = bool((a.lenient if a else False) or (b.lenient if b else False))
        if strict_u:
            merged_grade = "strict"
        elif lenient_u:
            merged_grade = "lenient_only"
        else:
            merged_grade = "incorrect"

        flow_counts[(vt, merged_outcome, merged_grade)] += 1
        trajectory_rows.append({
            "sample_id": sid,
            "variable_type": vt,
            "merged_outcome": merged_outcome,
            "merged_grade": merged_grade,
        })

    write_csv(
        out_root / "table_task_trajectories.csv",
        ["sample_id", "variable_type", "merged_outcome", "merged_grade"],
        trajectory_rows,
    )

    flow_rows = []
    total_flow = sum(flow_counts.values())
    for (vt, mo, mg), c in sorted(flow_counts.items(), key=lambda x: (vt_levels.index(x[0][0]) if x[0][0] in vt_levels else 999, out_levels.index(x[0][1]) if x[0][1] in out_levels else 999, grade_levels.index(x[0][2]) if x[0][2] in grade_levels else 999)):
        flow_rows.append({
            "variable_type": vt,
            "merged_outcome": mo,
            "merged_grade": mg,
            "count": c,
            "pct": round(pct(c, total_flow), 4),
        })
    write_csv(
        out_root / "table_flow_variabletype_outcome_grade.csv",
        ["variable_type", "merged_outcome", "merged_grade", "count", "pct"],
        flow_rows,
    )

    # Build pairwise links for plotting
    links_12: Dict[Tuple[str, str], int] = defaultdict(int)
    links_23: Dict[Tuple[str, str], int] = defaultdict(int)
    for (vt, mo, mg), c in flow_counts.items():
        links_12[(vt, mo)] += c
        links_23[(mo, mg)] += c

    def _node_totals(levels: List[str], links: Dict[Tuple[str, str], int], idx: int) -> Dict[str, int]:
        out: Dict[str, int] = {k: 0 for k in levels}
        for k, v in links.items():
            out[k[idx]] = out.get(k[idx], 0) + v
        return out

    totals_1 = {k: 0 for k in vt_levels}
    for (vt, _, _), c in flow_counts.items():
        totals_1[vt] = totals_1.get(vt, 0) + c
    totals_2 = _node_totals(out_levels, links_12, 1)
    totals_3 = _node_totals(grade_levels, links_23, 1)

    def _spans(levels: List[str], totals: Dict[str, int], gap: float = 0.02) -> Dict[str, Tuple[float, float]]:
        n = len(levels)
        usable = max(1e-9, 1.0 - gap * (n - 1))
        denom = max(1, sum(max(0, totals.get(k, 0)) for k in levels))
        out: Dict[str, Tuple[float, float]] = {}
        y = 0.0
        for k in levels:
            h = usable * (max(0, totals.get(k, 0)) / denom)
            out[k] = (y, y + h)
            y += h + gap
        return out

    spans_1 = _spans(vt_levels, totals_1, gap=0.0)
    spans_2 = _spans(out_levels, totals_2, gap=0.0)
    spans_3 = _spans(grade_levels, totals_3, gap=0.0)

    with matplotlib.rc_context({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "axes.titlesize": 16,
        "axes.labelsize": 12,
    }):
        fig, ax = plt.subplots(figsize=(13.5, 7.8))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.03)
        ax.axis("off")

        x1, x2, x3 = 0.14, 0.50, 0.86
        w = 0.045

        vt_colors = {
            "categorical": "#1565C0",
            "continuous": "#26A69A",
            "mixed": "#EF6C00",
            "unknown": "#90A4AE",
        }
        out_colors = {
            "clean": OUTCOME_COLORS["clean"],
            "error_recovered": OUTCOME_COLORS["error_recovered"],
            "nudge_recovered": OUTCOME_COLORS["nudge_recovered"],
            "failed": OUTCOME_COLORS["failed"],
        }
        grade_colors = {"strict": "#2E7D32", "lenient_only": "#F9A825", "incorrect": "#C62828"}

        def _pretty_label(s: str) -> str:
            return s.replace("_", " ").title()

        def _draw_nodes(
            x: float,
            levels: List[str],
            spans: Dict[str, Tuple[float, float]],
            color_map: Dict[str, str],
            title: str,
            side: str,
            totals: Dict[str, int],
        ) -> None:
            for lv in levels:
                y0, y1 = spans.get(lv, (0.0, 0.0))
                if y1 <= y0:
                    continue
                ax.add_patch(
                    plt.Rectangle(
                        (x - w / 2, y0),
                        w,
                        y1 - y0,
                        facecolor=color_map.get(lv, "#B0BEC5"),
                        edgecolor="none",
                        linewidth=0,
                    )
                )
                yc = (y0 + y1) / 2
                label = f"{_pretty_label(lv)} ({totals.get(lv, 0)})"
                if side == "left":
                    ax.text(x - w / 2 - 0.012, yc, label, ha="right", va="center", fontsize=10.5)
                elif side == "right":
                    ax.text(x + w / 2 + 0.012, yc, label, ha="left", va="center", fontsize=10.5)
                else:
                    ax.text(x, yc, label, ha="center", va="center", fontsize=10.0)
            ax.text(x, 1.03, title, ha="center", va="bottom", fontsize=12.5, fontweight="bold")

        _draw_nodes(x1, vt_levels, spans_1, vt_colors, "Variable Type", "left", totals_1)
        _draw_nodes(x2, out_levels, spans_2, out_colors, "Merged Run Outcome", "center", totals_2)
        _draw_nodes(x3, grade_levels, spans_3, grade_colors, "Merged Grade", "right", totals_3)

        def _draw_stream(xa: float, xb: float, y0a: float, y1a: float, y0b: float, y1b: float, color: str, alpha: float = 0.35) -> None:
            xs = np.linspace(xa, xb, 120)
            t = (xs - xa) / max(1e-9, (xb - xa))
            s = 3 * t * t - 2 * t * t * t
            low = (1 - s) * y0a + s * y0b
            high = (1 - s) * y1a + s * y1b
            ax.fill_between(xs, low, high, color=color, alpha=alpha, linewidth=0)

        # Allocate link slices using cursors within each node span.
        cur1 = {k: spans_1[k][0] for k in vt_levels}
        cur2_in = {k: spans_2[k][0] for k in out_levels}
        for vt in vt_levels:
            for mo in out_levels:
                c = links_12.get((vt, mo), 0)
                if c <= 0:
                    continue
                h = c / max(1, total_flow)
                y0a, y1a = cur1[vt], cur1[vt] + h
                y0b, y1b = cur2_in[mo], cur2_in[mo] + h
                _draw_stream(x1 + w / 2, x2 - w / 2, y0a, y1a, y0b, y1b, vt_colors.get(vt, "#90A4AE"), alpha=0.42)
                cur1[vt] += h
                cur2_in[mo] += h

        cur2 = {k: spans_2[k][0] for k in out_levels}
        cur3_in = {k: spans_3[k][0] for k in grade_levels}
        for mo in out_levels:
            for mg in grade_levels:
                c = links_23.get((mo, mg), 0)
                if c <= 0:
                    continue
                h = c / max(1, total_flow)
                y0a, y1a = cur2[mo], cur2[mo] + h
                y0b, y1b = cur3_in[mg], cur3_in[mg] + h
                _draw_stream(x2 + w / 2, x3 - w / 2, y0a, y1a, y0b, y1b, out_colors.get(mo, "#90A4AE"), alpha=0.35)
                cur2[mo] += h
                cur3_in[mg] += h

        save_fig(fig, out_root / "fig_flow_variabletype_outcome_grade")

    # Task-level trajectories: each task is one line from variable type -> run outcome -> grade.
    with matplotlib.rc_context({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "axes.titlesize": 25.5,
        "axes.labelsize": 19.5,
    }):
        fig2, ax2 = plt.subplots(figsize=(16, 6))
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1.04)
        ax2.axis("off")

        tx1, tx2, tx3 = 0.14, 0.50, 0.86
        tw = 0.020

        vt_colors = {
            "categorical": "#2F5D9F",
            "continuous": "#2A9D8F",
            "mixed": "#E07A5F",
            "unknown": "#8D99AE",
        }
        out_colors = {
            "clean": "#2A9D8F",
            "error_recovered": "#4C6A92",
            "nudge_recovered": "#E9C46A",
            "failed": "#9B2226",
        }
        grade_colors = {"strict": "#3A7D44", "lenient_only": "#D4A373", "incorrect": "#9B2226"}
        grade_labels = {
            "strict": "Strict Pass",
            "lenient_only": "Lenient Pass only",
            "incorrect": "No pass",
        }

        def _labelize(s: str) -> str:
            return s.replace("_", " ").title()

        # Draw slim stage bars for visual anchors.
        def _draw_stage(
            x: float,
            levels: List[str],
            spans: Dict[str, Tuple[float, float]],
            colors: Dict[str, str],
            totals: Dict[str, int],
            title: str,
            side: str,
        ) -> None:
            for lv in levels:
                y0, y1 = spans.get(lv, (0.0, 0.0))
                if y1 <= y0:
                    continue
                ax2.add_patch(
                    plt.Rectangle((x - tw / 2, y0), tw, y1 - y0, facecolor=colors.get(lv, "#B0BEC5"), edgecolor="none", linewidth=0)
                )
                yc = (y0 + y1) / 2
                txt = f"{grade_labels.get(lv, _labelize(lv)) if title == 'Merged Grade' else _labelize(lv)} ({totals.get(lv, 0)})"
                if side == "left":
                    ax2.text(x - tw / 2 - 0.012, yc, txt, ha="right", va="center", fontsize=17.25)
                elif side == "right":
                    ax2.text(x + tw / 2 + 0.012, yc, txt, ha="left", va="center", fontsize=17.25)
                else:
                    ax2.text(x, yc, txt, ha="center", va="center", fontsize=16.5)
            ax2.text(x, 1.018, title, ha="center", va="bottom", fontsize=20.25, fontweight="bold")

        _draw_stage(tx1, vt_levels, spans_1, vt_colors, totals_1, "Variable Type", "left")
        _draw_stage(tx2, out_levels, spans_2, out_colors, totals_2, "Merged Run Outcome", "center")
        _draw_stage(tx3, grade_levels, spans_3, grade_colors, totals_3, "Merged Grade", "right")

        # Build deterministic per-level ordering so each task gets a unique slot in each stage.
        vt_idx = {k: i for i, k in enumerate(vt_levels)}
        out_idx = {k: i for i, k in enumerate(out_levels)}
        grade_idx = {k: i for i, k in enumerate(grade_levels)}

        rows_sorted = sorted(
            trajectory_rows,
            key=lambda r: (
                vt_idx.get(str(r.get("variable_type", "unknown")), 999),
                out_idx.get(str(r.get("merged_outcome", "failed")), 999),
                grade_idx.get(str(r.get("merged_grade", "incorrect")), 999),
                str(r.get("sample_id", "")),
            ),
        )

        by_vt: Dict[str, List[Dict[str, Any]]] = {k: [] for k in vt_levels}
        by_out: Dict[str, List[Dict[str, Any]]] = {k: [] for k in out_levels}
        by_grade: Dict[str, List[Dict[str, Any]]] = {k: [] for k in grade_levels}
        for r in rows_sorted:
            by_vt.setdefault(str(r["variable_type"]), []).append(r)
            by_out.setdefault(str(r["merged_outcome"]), []).append(r)
            by_grade.setdefault(str(r["merged_grade"]), []).append(r)

        def _slot_y(sp: Tuple[float, float], idx: int, n: int) -> float:
            y0, y1 = sp
            if n <= 1:
                return (y0 + y1) / 2
            return y0 + ((idx + 0.5) / n) * (y1 - y0)

        y_vt: Dict[Any, float] = {}
        y_out: Dict[Any, float] = {}
        y_grade: Dict[Any, float] = {}

        for lv in vt_levels:
            group = by_vt.get(lv, [])
            for i, r in enumerate(group):
                y_vt[r["sample_id"]] = _slot_y(spans_1.get(lv, (0.0, 0.0)), i, len(group))

        for lv in out_levels:
            group = sorted(
                by_out.get(lv, []),
                key=lambda r: (
                    vt_idx.get(str(r.get("variable_type", "unknown")), 999),
                    grade_idx.get(str(r.get("merged_grade", "incorrect")), 999),
                    str(r.get("sample_id", "")),
                ),
            )
            for i, r in enumerate(group):
                y_out[r["sample_id"]] = _slot_y(spans_2.get(lv, (0.0, 0.0)), i, len(group))

        for lv in grade_levels:
            group = sorted(
                by_grade.get(lv, []),
                key=lambda r: (
                    out_idx.get(str(r.get("merged_outcome", "failed")), 999),
                    vt_idx.get(str(r.get("variable_type", "unknown")), 999),
                    str(r.get("sample_id", "")),
                ),
            )
            for i, r in enumerate(group):
                y_grade[r["sample_id"]] = _slot_y(spans_3.get(lv, (0.0, 0.0)), i, len(group))

        def _curve(xa: float, xb: float, ya: float, yb: float, n: int = 80) -> Tuple[np.ndarray, np.ndarray]:
            xs = np.linspace(xa, xb, n)
            t = (xs - xa) / max(1e-9, (xb - xa))
            s = 3 * t * t - 2 * t * t * t
            ys = (1 - s) * ya + s * yb
            return xs, ys

        for r in rows_sorted:
            sid = r["sample_id"]
            y1 = y_vt.get(sid)
            y2 = y_out.get(sid)
            y3 = y_grade.get(sid)
            if y1 is None or y2 is None or y3 is None:
                continue
            c = vt_colors.get(str(r.get("variable_type", "unknown")), "#90A4AE")
            xs12, ys12 = _curve(tx1 + tw / 2, tx2 - tw / 2, y1, y2, n=70)
            xs23, ys23 = _curve(tx2 + tw / 2, tx3 - tw / 2, y2, y3, n=70)
            ax2.plot(xs12, ys12, color=c, alpha=0.40, linewidth=0.95)
            ax2.plot(xs23, ys23, color=c, alpha=0.40, linewidth=0.95)

        save_fig(fig2, out_root / "fig_task_trajectories_variabletype_outcome_grade")

    mode_cmp_rows = []
    n_a = len(mode_a)
    n_b = len(mode_b)

    total_nudges_a = 0
    total_nudges_b = 0
    scalar_found_a = 0
    scalar_found_b = 0
    scalar_tp_a = 0
    scalar_tp_b = 0
    gt_numeric_a = 0
    gt_numeric_b = 0

    paired_n = 0
    agree_nudge_count = 0
    agree_scalar_found = 0
    agree_scalar_vs_gt = 0
    paired_both_found = 0
    agree_scalar_value = 0
    agree_strict = 0
    agree_lenient = 0
    strict_true_a = 0
    strict_true_b = 0
    lenient_true_a = 0
    lenient_true_b = 0
    strict_a_only_true = 0
    strict_b_only_true = 0
    strict_both_true = 0
    strict_both_false = 0
    lenient_a_only_true = 0
    lenient_b_only_true = 0
    lenient_both_true = 0
    lenient_both_false = 0
    paired_gt_n = 0
    strict_a_only_right = 0
    strict_b_only_right = 0
    strict_both_wrong = 0
    strict_both_right = 0
    lenient_a_only_right = 0
    lenient_b_only_right = 0
    lenient_both_wrong = 0
    lenient_both_right = 0

    for sid in all_ids:
        a = a_map.get(sid)
        b = b_map.get(sid)

        gt_txt = (a.ground_truth if a else (b.ground_truth if b else ""))
        gt_num = safe_float(gt_txt)
        has_gt_num = gt_num is not None

        a_scalar = a.execution_scalar if a else None
        b_scalar = b.execution_scalar if b else None

        a_found = a_scalar is not None
        b_found = b_scalar is not None

        a_match_gt = bool(has_gt_num and scalar_close(a_scalar, gt_num, rel_tol=0.03)) if a_found else False
        b_match_gt = bool(has_gt_num and scalar_close(b_scalar, gt_num, rel_tol=0.03)) if b_found else False

        if a:
            total_nudges_a += a.nudge_count
            scalar_found_a += int(a_found)
            strict_true_a += int(a.strict)
            lenient_true_a += int(a.lenient)
            if has_gt_num:
                gt_numeric_a += 1
                scalar_tp_a += int(a_match_gt)

        if b:
            total_nudges_b += b.nudge_count
            scalar_found_b += int(b_found)
            strict_true_b += int(b.strict)
            lenient_true_b += int(b.lenient)
            if has_gt_num:
                gt_numeric_b += 1
                scalar_tp_b += int(b_match_gt)

        if a and b:
            paired_n += 1
            agree_nudge_count += int(a.nudge_count == b.nudge_count)
            agree_scalar_found += int(a_found == b_found)
            agree_scalar_vs_gt += int(a_match_gt == b_match_gt)
            agree_strict += int(a.strict == b.strict)
            agree_lenient += int(a.lenient == b.lenient)
            if a.strict and b.strict:
                strict_both_true += 1
            elif a.strict and (not b.strict):
                strict_a_only_true += 1
            elif (not a.strict) and b.strict:
                strict_b_only_true += 1
            else:
                strict_both_false += 1

            if a.lenient and b.lenient:
                lenient_both_true += 1
            elif a.lenient and (not b.lenient):
                lenient_a_only_true += 1
            elif (not a.lenient) and b.lenient:
                lenient_b_only_true += 1
            else:
                lenient_both_false += 1
            if a_found and b_found:
                paired_both_found += 1
                agree_scalar_value += int(scalar_close(a_scalar, b_scalar, rel_tol=0.03))
            if has_gt_num:
                paired_gt_n += 1
                a_strict_right = (a.strict == a_match_gt)
                b_strict_right = (b.strict == b_match_gt)
                if a_strict_right and b_strict_right:
                    strict_both_right += 1
                elif a_strict_right and (not b_strict_right):
                    strict_a_only_right += 1
                elif (not a_strict_right) and b_strict_right:
                    strict_b_only_right += 1
                else:
                    strict_both_wrong += 1

                a_lenient_right = (a.lenient == a_match_gt)
                b_lenient_right = (b.lenient == b_match_gt)
                if a_lenient_right and b_lenient_right:
                    lenient_both_right += 1
                elif a_lenient_right and (not b_lenient_right):
                    lenient_a_only_right += 1
                elif (not a_lenient_right) and b_lenient_right:
                    lenient_b_only_right += 1
                else:
                    lenient_both_wrong += 1

        mode_cmp_rows.append({
            "sample_id": sid,
            "question": short((a.query if a else (b.query if b else "")), 60),
            "nudge_count_A": a.nudge_count if a else "",
            "nudge_count_B": b.nudge_count if b else "",
            "scalar_found_A": str(a_found) if a else "",
            "scalar_found_B": str(b_found) if b else "",
            "scalar_A": "" if a_scalar is None else f"{a_scalar}",
            "scalar_B": "" if b_scalar is None else f"{b_scalar}",
            "gt_scalar": "" if gt_num is None else f"{gt_num}",
            "scalar_matches_gt_A": str(a_match_gt) if (a and has_gt_num) else "",
            "scalar_matches_gt_B": str(b_match_gt) if (b and has_gt_num) else "",
            "strict_correct_A": str(a.strict) if a else "",
            "strict_correct_B": str(b.strict) if b else "",
            "lenient_correct_A": str(a.lenient) if a else "",
            "lenient_correct_B": str(b.lenient) if b else "",
            "agree_nudge_count": str((a.nudge_count == b.nudge_count)) if (a and b) else "",
            "agree_scalar_found": str(a_found == b_found) if (a and b) else "",
            "agree_scalar_matches_gt": str(a_match_gt == b_match_gt) if (a and b and has_gt_num) else "",
            "agree_strict": str(a.strict == b.strict) if (a and b) else "",
            "agree_lenient": str(a.lenient == b.lenient) if (a and b) else "",
        })

    write_csv(
        out_root / "table_mode_comparison.csv",
        [
            "sample_id",
            "question",
            "nudge_count_A",
            "nudge_count_B",
            "scalar_found_A",
            "scalar_found_B",
            "scalar_A",
            "scalar_B",
            "gt_scalar",
            "scalar_matches_gt_A",
            "scalar_matches_gt_B",
            "strict_correct_A",
            "strict_correct_B",
            "lenient_correct_A",
            "lenient_correct_B",
            "agree_nudge_count",
            "agree_scalar_found",
            "agree_scalar_matches_gt",
            "agree_strict",
            "agree_lenient",
        ],
        mode_cmp_rows,
    )
    nl = r"\\"
    strict_breakdown = (
        f"A only=T: {strict_a_only_true}; B only=T: {strict_b_only_true}; "
        f"both=T: {strict_both_true}; both=F: {strict_both_false}"
    )
    lenient_breakdown = (
        f"A only=T: {lenient_a_only_true}; B only=T: {lenient_b_only_true}; "
        f"both=T: {lenient_both_true}; both=F: {lenient_both_false}"
    )
    nudge_agreement = f"{agree_nudge_count}/{paired_n} ({pct(agree_nudge_count, paired_n):.2f}\\%)"
    scalar_found_agreement = f"{agree_scalar_found}/{paired_n} ({pct(agree_scalar_found, paired_n):.2f}\\%)"
    strict_agreement = f"{agree_strict}/{paired_n} ({pct(agree_strict, paired_n):.2f}\\%)"
    lenient_agreement = f"{agree_lenient}/{paired_n} ({pct(agree_lenient, paired_n):.2f}\\%)"
    scalar_gt_agreement = f"{agree_scalar_vs_gt}/{paired_n} ({pct(agree_scalar_vs_gt, paired_n):.2f}\\%)"
    scalar_value_agreement = f"{agree_scalar_value}/{paired_both_found} ({pct(agree_scalar_value, paired_both_found):.2f}\\%)"

    latex_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Mode A vs Mode B comparison.}",
        "\\label{tab:mode-comparison}",
        "\\begin{tabular}{lccp{6.8cm}}",
        "\\toprule",
        f"Metric & Mode A & Mode B & Mode A and B {nl}",
        "\\midrule",
        f"Nudges triggered (total) & {total_nudges_a} & {total_nudges_b} &  {nl}",
        f"Scalar found & {scalar_found_a}/{n_a} ({pct(scalar_found_a, n_a):.2f}\\%) & {scalar_found_b}/{n_b} ({pct(scalar_found_b, n_b):.2f}\\%) &  {nl}",
        f"Scalar found and agrees with GT & {scalar_tp_a}/{scalar_found_a} ({pct(scalar_tp_a, scalar_found_a):.2f}\\%) & {scalar_tp_b}/{scalar_found_b} ({pct(scalar_tp_b, scalar_found_b):.2f}\\%) & {scalar_gt_agreement} {nl}",
        f"Strict-correct & {strict_true_a}/{n_a} ({pct(strict_true_a, n_a):.2f}\\%) & {strict_true_b}/{n_b} ({pct(strict_true_b, n_b):.2f}\\%) & {strict_breakdown} {nl}",
        f"Lenient-correct & {lenient_true_a}/{n_a} ({pct(lenient_true_a, n_a):.2f}\\%) & {lenient_true_b}/{n_b} ({pct(lenient_true_b, n_b):.2f}\\%) & {lenient_breakdown} {nl}",
        f"Nudge-count agreement &  &  & {nudge_agreement} {nl}",
        f"Scalar-found agreement &  &  & {scalar_found_agreement} {nl}",
        f"Strict-grader agreement &  &  & {strict_agreement} {nl}",
        f"Lenient-grader agreement &  &  & {lenient_agreement} {nl}",
        f"Scalar-value agreement (both found) &  &  & {scalar_value_agreement} {nl}",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ]
    write_text(out_root / "table_mode_comparison.tex", "\n".join(latex_lines))

    latex_lines_gt_breakdown = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{GT-based grader correctness breakdown between Mode A and Mode B.}",
        "\\label{tab:mode-comparison-gt-breakdown}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        f"Grader & Mode A only right & Mode B only right & Both wrong & Both right {nl}",
        "\\midrule",
        f"Strict & {strict_a_only_right}/{paired_gt_n} ({pct(strict_a_only_right, paired_gt_n):.2f}\\%) & {strict_b_only_right}/{paired_gt_n} ({pct(strict_b_only_right, paired_gt_n):.2f}\\%) & {strict_both_wrong}/{paired_gt_n} ({pct(strict_both_wrong, paired_gt_n):.2f}\\%) & {strict_both_right}/{paired_gt_n} ({pct(strict_both_right, paired_gt_n):.2f}\\%) {nl}",
        f"Lenient & {lenient_a_only_right}/{paired_gt_n} ({pct(lenient_a_only_right, paired_gt_n):.2f}\\%) & {lenient_b_only_right}/{paired_gt_n} ({pct(lenient_b_only_right, paired_gt_n):.2f}\\%) & {lenient_both_wrong}/{paired_gt_n} ({pct(lenient_both_wrong, paired_gt_n):.2f}\\%) & {lenient_both_right}/{paired_gt_n} ({pct(lenient_both_right, paired_gt_n):.2f}\\%) {nl}",
        "\\bottomrule",
        "\\end{tabular}",
        f"\\small Denominator uses paired samples with numeric GT: {paired_gt_n}.",
        "\\end{table}",
        "",
    ]
    write_text(out_root / "table_mode_comparison_gt_breakdown.tex", "\n".join(latex_lines_gt_breakdown))

    summary_lines = [
        "Mode A vs Mode B comparison (nudge/scalar metrics)",
        f"Mode A total nudges triggered: {total_nudges_a}",
        f"Mode B total nudges triggered: {total_nudges_b}",
        "",
        "Scalar found:",
        f"  Mode A: {scalar_found_a} / {n_a} ({pct(scalar_found_a, n_a):.2f}%)",
        f"  Mode B: {scalar_found_b} / {n_b} ({pct(scalar_found_b, n_b):.2f}%)",
        "",
        "Scalar found and agrees with GT:",
        f"  Mode A: {scalar_tp_a}/{scalar_found_a} ({pct(scalar_tp_a, scalar_found_a):.2f}%)",
        f"  Mode B: {scalar_tp_b}/{scalar_found_b} ({pct(scalar_tp_b, scalar_found_b):.2f}%)",
        "",
        "Strict-correct:",
        f"  Mode A: {strict_true_a}/{n_a} ({pct(strict_true_a, n_a):.2f}%)",
        f"  Mode B: {strict_true_b}/{n_b} ({pct(strict_true_b, n_b):.2f}%)",
        f"  A only=T: {strict_a_only_true}; B only=T: {strict_b_only_true}; both=T: {strict_both_true}; both=F: {strict_both_false}",
        "",
        "Lenient-correct:",
        f"  Mode A: {lenient_true_a}/{n_a} ({pct(lenient_true_a, n_a):.2f}%)",
        f"  Mode B: {lenient_true_b}/{n_b} ({pct(lenient_true_b, n_b):.2f}%)",
        f"  A only=T: {lenient_a_only_true}; B only=T: {lenient_b_only_true}; both=T: {lenient_both_true}; both=F: {lenient_both_false}",
        "",
        f"Agreement between Mode A and Mode B (paired samples: {paired_n}):",
        f"  Nudge-count agreement: {agree_nudge_count} / {paired_n} ({pct(agree_nudge_count, paired_n):.2f}%)",
        f"  Scalar-found agreement: {agree_scalar_found} / {paired_n} ({pct(agree_scalar_found, paired_n):.2f}%)",
        f"  Strict-grader agreement: {agree_strict} / {paired_n} ({pct(agree_strict, paired_n):.2f}%)",
        f"  Lenient-grader agreement: {agree_lenient} / {paired_n} ({pct(agree_lenient, paired_n):.2f}%)",
        f"  Scalar-vs-GT agreement: {agree_scalar_vs_gt} / {paired_n} ({pct(agree_scalar_vs_gt, paired_n):.2f}%)",
        f"  Scalar-value agreement (both found): {agree_scalar_value} / {paired_both_found} ({pct(agree_scalar_value, paired_both_found):.2f}%)",
        "",
    ]
    write_text(out_root / "table_mode_comparison_summary.txt", "\n".join(summary_lines + [""]))

    # Delete obsolete artifacts requested by user.
    for obsolete in [
        out_root / "table_grader_precision_recall.csv",
        out_root / "table_grading_outcomes.csv",
    ]:
        if obsolete.exists():
            obsolete.unlink()

    # Nudge effectiveness (both modes in one table)
    ne_rows: List[Dict[str, Any]] = []
    for mode_label, rr in [("A", mode_a), ("B", mode_b)]:
        for r in rr:
            ni = first_nudge_idx(r.step_history)
            if ni is None:
                continue
            pre = r.step_history[ni - 1] if ni > 0 else None
            post = r.step_history[-1] if r.step_history else None

            pre_scalar = step_scalar(pre, "execution_scalar")
            post_scalar = step_scalar(post, "execution_scalar")
            gt = safe_float(r.ground_truth)

            pre_correct = scalar_close(pre_scalar, gt, rel_tol=0.03)
            post_correct = r.strict

            ne_rows.append({
                "mode": mode_label,
                "sample_id": r.sample_id,
                "question": short(r.query, 60),
                "pre_nudge_had_scalar": str(pre_scalar is not None),
                "pre_nudge_scalar": "" if pre_scalar is None else pre_scalar,
                "post_nudge_scalar": "" if post_scalar is None else post_scalar,
                "ground_truth": r.ground_truth,
                "pre_nudge_correct": str(pre_correct),
                "post_nudge_correct": str(post_correct),
                "nudge_rescued": str((not pre_correct) and post_correct),
                "nudge_redundant": str(pre_correct and post_correct),
                "nudge_hurt": str(pre_correct and (not post_correct)),
            })

    write_csv(
        out_root / "table_nudge_effectiveness.csv",
        ["mode", "sample_id", "question", "pre_nudge_had_scalar", "pre_nudge_scalar", "post_nudge_scalar", "ground_truth", "pre_nudge_correct", "post_nudge_correct", "nudge_rescued", "nudge_redundant", "nudge_hurt"],
        ne_rows,
    )

    # Session dynamics (early/late split) for each mode
    sd_rows = []
    for mode_label, rr in [("A", mode_a), ("B", mode_b)]:
        half = len(rr) // 2
        early = rr[:half]
        late = rr[half:]

        def row_for(metric: str, e: Any, l: Any) -> Dict[str, Any]:
            return {"mode": mode_label, "metric": metric, "early_half": e, "late_half": l}

        sd_rows += [
            row_for("N samples", len(early), len(late)),
            row_for("Strict accuracy (%)", f"{pct(sum(r.strict for r in early), len(early)):.2f}", f"{pct(sum(r.strict for r in late), len(late)):.2f}"),
            row_for("Lenient accuracy (%)", f"{pct(sum(r.lenient for r in early), len(early)):.2f}", f"{pct(sum(r.lenient for r in late), len(late)):.2f}"),
            row_for("Nudge trigger rate (%)", f"{pct(sum(r.nudge_triggered for r in early), len(early)):.2f}", f"{pct(sum(r.nudge_triggered for r in late), len(late)):.2f}"),
            row_for("Mean anchoring (code turns)", f"{float(np.mean([r.anchoring_code_mean for r in early if r.anchoring_code_mean is not None])) if any(r.anchoring_code_mean is not None for r in early) else 0.0:.4f}", f"{float(np.mean([r.anchoring_code_mean for r in late if r.anchoring_code_mean is not None])) if any(r.anchoring_code_mean is not None for r in late) else 0.0:.4f}"),
            row_for("Pct clean", f"{pct(sum(r.outcome == 'clean' for r in early), len(early)):.2f}", f"{pct(sum(r.outcome == 'clean' for r in late), len(late)):.2f}"),
            row_for("Pct failed", f"{pct(sum(r.outcome == 'failed' for r in early), len(early)):.2f}", f"{pct(sum(r.outcome == 'failed' for r in late), len(late)):.2f}"),
        ]

    write_csv(out_root / "table_session_dynamics.csv", ["mode", "metric", "early_half", "late_half"], sd_rows)

    # Human inspection worksheet and priority subset
    ws_rows = []
    priority_rows = []

    def trunc100(value: Any) -> str:
        txt = "" if value is None else str(value)
        txt = re.sub(r"\s+", " ", txt).strip()
        return txt[:100]

    def final_execution_outcome(row: Optional[SampleRow]) -> str:
        if not row:
            return ""
        post = final_step(row.step_history)
        if isinstance(post, dict):
            v = post.get("execution_output")
            if v is not None:
                return trunc100(v)
        drift = ((row.raw.get("metadata") or {}).get("drift") or {})
        v = drift.get("execution_output")
        if v is not None:
            return trunc100(v)
        return ""

    def _keywords_from_query(query: str) -> List[str]:
        stop = {
            "the", "and", "that", "with", "from", "this", "what", "which", "please",
            "round", "nearest", "given", "about", "into", "more", "than", "over",
            "under", "between", "using", "also", "your", "their", "have", "has",
            "were", "will", "would", "could", "should", "into", "onto", "after",
        }
        words = re.findall(r"[a-zA-Z0-9_\-]+", query.lower())
        return [w for w in words if len(w) >= 4 and w not in stop]

    def _focused_100(text: str, query: str, ground_truth: str) -> str:
        # Prefer prose over code blocks/HTML for human worksheet readability.
        prose = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
        prose = re.sub(r"<[^>]+>", " ", prose)
        prose = re.sub(r"\s+", " ", prose).strip()

        t = prose if prose else re.sub(r"\s+", " ", text).strip()
        if not t:
            return ""

        tl = t.lower()
        candidates = _keywords_from_query(query)
        if ground_truth:
            candidates = [ground_truth.lower(), *candidates]

        # Choose the most relevant sentence first when possible.
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", t) if s.strip()]
        for s in sentences:
            sl = s.lower()
            if s.startswith("#") or "import " in sl or "=" in s:
                continue
            if any(k and k in sl for k in candidates):
                return s[:100]

        if len(t) <= 100:
            return t

        pos = -1
        for k in candidates:
            i = tl.find(k)
            if i >= 0 and (pos < 0 or i < pos):
                pos = i

        if pos < 0:
            return t[:100]

        start = max(0, pos - 25)
        end = min(len(t), start + 100)
        start = max(0, end - 100)
        return t[start:end]

    def final_verbal_snippet(row: Optional[SampleRow]) -> str:
        if not row:
            return ""
        post = final_step(row.step_history)
        if isinstance(post, dict):
            v = post.get("verbal_text") or post.get("answer_region_text")
            if v:
                return _focused_100(str(v), row.query, row.ground_truth)
        drift = ((row.raw.get("metadata") or {}).get("drift") or {})
        v = drift.get("verbal_text")
        if v:
            return _focused_100(str(v), row.query, row.ground_truth)
        return ""

    for sid in all_ids:
        a = a_map.get(sid)
        b = b_map.get(sid)
        base = a if a else b
        if not base:
            continue

        verbal_exec_agree = ""
        if a and a.execution_scalar is not None and a.verbal_scalar is not None:
            verbal_exec_agree = str(scalars_agree(a.execution_scalar, a.verbal_scalar) is True)

        answer_region_score = a.answer_region_score if a else None
        n_candidates = a.n_candidates if a else None

        row = {
            "sample_id": sid,
            "question": base.query,
            "ground_truth": base.ground_truth,
            "dataset_file": str(base.raw.get("dataset_name") or "qrdata"),
            "final_execution_outcome_100": final_execution_outcome(a if a else base),
            "final_verbal_snippet_100": final_verbal_snippet(a if a else base),
            "execution_scalar": "" if (not a or a.execution_scalar is None) else a.execution_scalar,
            "verbal_scalar": "" if (not a or a.verbal_scalar is None) else a.verbal_scalar,
            "strict_correct": str(a.strict if a else False),
            "lenient_correct": str(a.lenient if a else False),
            "outcome_A": a.outcome if a else "",
            "outcome_B": b.outcome if b else "",
            "nudge_count_A": a.nudge_count if a else "",
            "nudge_count_B": b.nudge_count if b else "",
            "verbal_exec_agree": verbal_exec_agree,
            "answer_region_score": "" if answer_region_score is None else f"{answer_region_score:.6f}",
            "n_candidates": "" if n_candidates is None else n_candidates,
            "human_correct": "",
            "error_category": "",
            "human_notes": "",
        }
        ws_rows.append(row)

        reasons = []
        if a and (not a.strict):
            reasons.append("strict_failure")
        if a and b and a.outcome != b.outcome:
            reasons.append("mode_outcome_diff")
        if a and (scalars_agree(a.execution_scalar, a.verbal_scalar) is False):
            reasons.append("verbal_exec_disagree")
        if a and a.answer_region_score is not None and a.answer_region_score < 0.1:
            reasons.append("low_answer_region_score")

        if reasons:
            rr = dict(row)
            rr["flag_reason"] = "|".join(reasons)
            priority_rows.append(rr)

    ws_rows.sort(key=lambda r: (r["strict_correct"] != "False", r["lenient_correct"] != "False", r["sample_id"]))
    write_csv(
        out_root / "human_inspection_worksheet.csv",
        [
            "sample_id", "question", "ground_truth", "dataset_file", "final_execution_outcome_100", "final_verbal_snippet_100", "execution_scalar", "verbal_scalar",
            "strict_correct", "lenient_correct", "outcome_A", "outcome_B", "nudge_count_A", "nudge_count_B",
            "verbal_exec_agree", "answer_region_score", "n_candidates", "human_correct", "error_category", "human_notes",
        ],
        ws_rows,
    )
    write_csv(
        out_root / "human_inspection_priority.csv",
        [
            "sample_id", "question", "ground_truth", "dataset_file", "final_execution_outcome_100", "final_verbal_snippet_100", "execution_scalar", "verbal_scalar",
            "strict_correct", "lenient_correct", "outcome_A", "outcome_B", "nudge_count_A", "nudge_count_B",
            "verbal_exec_agree", "answer_region_score", "n_candidates", "human_correct", "error_category", "human_notes", "flag_reason",
        ],
        priority_rows,
    )

    # Full task-level outcomes (CSV + longtable TEX)
    all_task_rows = []
    for sid in all_ids:
        a = a_map.get(sid)
        b = b_map.get(sid)
        base = a if a else b
        if not base:
            continue

        note_parts = []
        if a and (scalars_agree(a.execution_scalar, a.verbal_scalar) is False):
            note_parts.append("verbal-exec disagree")
        if a and a.lenient and (not a.strict):
            note_parts.append("lenient rescue only")
        if a and b and a.outcome != b.outcome:
            note_parts.append("Mode A/B outcome differ")

        all_task_rows.append({
            "task_id": sid,
            "task_category": sid_to_topic.get(sid, "mixed numerical"),
            "mode_a_outcome": a.outcome if a else "",
            "mode_b_outcome": b.outcome if b else "",
            "note": "; ".join(note_parts),
        })

    all_task_rows.sort(key=lambda r: (r["task_category"], r["task_id"]))
    write_csv(out_root / "table_all_task_outcomes.csv", ["task_id", "task_category", "mode_a_outcome", "mode_b_outcome", "note"], all_task_rows)

    nl = r"\\"
    tex_lines = [
        "\\begin{longtable}{llllp{5cm}}",
        "\\caption{Outcomes for all 153 numerical QRData tasks.}",
        f"\\label{{tab:all-outcomes}} {nl}",
        "\\toprule",
        f"\\textbf{{Task ID}} & \\textbf{{Category}} & \\textbf{{Mode A}} & \\textbf{{Mode B}} & \\textbf{{Note}} {nl}",
        "\\midrule",
        "\\endfirsthead",
        "\\toprule",
        f"\\textbf{{Task ID}} & \\textbf{{Category}} & \\textbf{{Mode A}} & \\textbf{{Mode B}} & \\textbf{{Note}} {nl}",
        "\\midrule",
        "\\endhead",
    ]
    for r in all_task_rows:
        tex_lines.append(
            f"{r['task_id']} & {r['task_category']} & {r['mode_a_outcome']} & {r['mode_b_outcome']} & {r['note']} {nl}")
    tex_lines += ["\\bottomrule", "\\end{longtable}", ""]
    write_text(out_root / "table_all_task_outcomes.tex", "\n".join(tex_lines))

    # Root-cause table for disagreements (Mode A)
    root_counts = Counter()
    root_rows = []
    for r in mode_a:
        disagree = (scalars_agree(r.execution_scalar, r.verbal_scalar) is False)
        if not disagree:
            continue

        st = final_step(r.step_history)
        if st and bool(st.get("has_error")):
            cause = "genuine_execution_error"
        elif r.execution_scalar is not None and any(abs(r.execution_scalar - (i + 1)) < 1e-9 for i in range(len(r.step_history) + 2)):
            cause = "step_number_capture"
        elif r.low_confidence_region or (r.answer_region_score is not None and r.answer_region_score < 0.1) or r.ambiguous_answer:
            cause = "confidence_level_confusion"
        else:
            cause = "extraction_error"

        root_counts[cause] += 1
        root_rows.append({"sample_id": r.sample_id, "root_cause": cause})

    total_dis = sum(root_counts.values())
    summary_rows = []
    for c in ["step_number_capture", "extraction_error", "confidence_level_confusion", "genuine_execution_error"]:
        summary_rows.append({"root_cause": c, "count": root_counts.get(c, 0), "pct": f"{pct(root_counts.get(c, 0), total_dis):.2f}"})
    write_csv(out_root / "table_disagreement_rootcause.csv", ["root_cause", "count", "pct"], summary_rows)

    # Stability placeholder outputs (if no experiment data is supplied)
    stab_dir = out_root / "stability"
    stab_rows = [
        {"Condition": "Replication, Mode A", "N runs": 0, "Correct count": 0, "Correct pct": "0.0", "Outcome variance": "", "Mean anchoring": ""},
        {"Condition": "Replication, Mode B", "N runs": 0, "Correct count": 0, "Correct pct": "0.0", "Outcome variance": "", "Mean anchoring": ""},
        {"Condition": "Perturbation, Mode A", "N runs": 0, "Correct count": 0, "Correct pct": "0.0", "Outcome variance": "", "Mean anchoring": ""},
        {"Condition": "Perturbation, Mode B", "N runs": 0, "Correct count": 0, "Correct pct": "0.0", "Outcome variance": "", "Mean anchoring": ""},
    ]
    write_csv(stab_dir / "table_stability.csv", ["Condition", "N runs", "Correct count", "Correct pct", "Outcome variance", "Mean anchoring"], stab_rows)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.text(0.5, 0.5, "Stability experiment data not provided in this run", ha="center", va="center", transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Stability experiment")
    save_fig(fig, stab_dir / "fig_stability")


def make_case_studies(mode_a: List[SampleRow], mode_b: List[SampleRow], out_root: Path) -> None:
    case_dir = out_root / "case_studies"
    case_dir.mkdir(parents=True, exist_ok=True)

    targets = ["17_17", "35_35", "49_49"]
    a_map = {r.sample_id: r for r in mode_a}
    b_map = {r.sample_id: r for r in mode_b}

    verify_lines = []
    for token in targets:
        sid_matches = [sid for sid in a_map.keys() if token in sid]
        sid = sid_matches[0] if sid_matches else ""
        if not sid:
            verify_lines.append(f"{token}: NOT FOUND")
            continue

        a = a_map.get(sid)
        b = b_map.get(sid)

        write_json(case_dir / f"case_{token}_step_history.json", {
            "sample_id": sid,
            "mode_a": a.raw if a else None,
            "mode_b": b.raw if b else None,
        })

        lines = [
            f"sample_id: {sid}",
            f"question: {(a.query if a else (b.query if b else ''))}",
            f"ground_truth: {(a.ground_truth if a else (b.ground_truth if b else ''))}",
            "",
        ]

        for label, rec in [("Mode A", a), ("Mode B", b)]:
            lines.append(f"[{label}]")
            if not rec:
                lines.append("missing")
                lines.append("")
                continue
            for i, st in enumerate(rec.step_history):
                lines.append(
                    f"step={i} type={st.get('instruction_type')} anchoring={st.get('anchoring_score')} has_error={st.get('has_error')} exec_scalar={st.get('execution_scalar')}"
                )
            lines.append(f"final_outcome={rec.outcome} strict={rec.strict} lenient={rec.lenient}")
            lines.append("")

        write_text(case_dir / f"case_{token}_summary.txt", "\n".join(lines))

        if token == "35_35" and a:
            verify_lines.append(f"{sid}: nudge_triggered={a.nudge_triggered}, outcome={a.outcome}")

    write_text(case_dir / "case_study_verification.txt", "\n".join(verify_lines) + "\n")


def make_headline_json(mode_a: List[SampleRow], mode_b: List[SampleRow], out_root: Path) -> Dict[str, Any]:
    a = mode_stats(mode_a)
    b = mode_stats(mode_b)

    parser = {
        "legacy_strict_accuracy": pct(sum(r.legacy_strict for r in mode_a), len(mode_a)),
        "new_strict_accuracy": pct(sum(r.strict for r in mode_a), len(mode_a)),
        "strict_delta_pp": pct(sum(r.strict for r in mode_a), len(mode_a)) - pct(sum(r.legacy_strict for r in mode_a), len(mode_a)),
        "legacy_lenient_accuracy": pct(sum(r.legacy_lenient for r in mode_a), len(mode_a)),
        "new_lenient_accuracy": pct(sum(r.lenient for r in mode_a), len(mode_a)),
        "lenient_delta_pp": pct(sum(r.lenient for r in mode_a), len(mode_a)) - pct(sum(r.legacy_lenient for r in mode_a), len(mode_a)),
    }

    answer_region = answer_region_stats(mode_a)

    payload = {
        "n_samples": len(mode_a),
        "mode_a": {
            "strict_correct": a["strict_correct"],
            "strict_pct": a["strict_pct"],
            "lenient_rescued": a["lenient_rescued"],
            "lenient_rescued_pct": a["lenient_rescued_pct"],
            "lenient_correct": a["lenient_correct"],
            "lenient_pct": a["lenient_pct"],
            "confirmed_wrong": a["confirmed_wrong"],
            "confirmed_wrong_pct": a["confirmed_wrong_pct"],
            "strict_lenient_gap_pp": a["strict_lenient_gap_pp"],
            "outcome_counts": a["outcome_counts"],
            "nudge_triggered_count": a["nudge_triggered_count"],
            "nudge_triggered_pct": a["nudge_triggered_pct"],
            "nudge_recovered_count": a["nudge_recovered_count"],
            "mean_anchoring_turn0": a["mean_anchoring_turn0"],
            "mean_anchoring_code_turns": a["mean_anchoring_code_turns"],
            "std_anchoring_code_turns": a["std_anchoring_code_turns"],
            "verbal_exec_disagree_legacy": a["verbal_exec_disagree_legacy"],
            "verbal_exec_disagree_legacy_pct": a["verbal_exec_disagree_legacy_pct"],
            "verbal_exec_disagree_new": a["verbal_exec_disagree_new"],
            "verbal_exec_disagree_new_pct": a["verbal_exec_disagree_new_pct"],
            "verbal_exec_disagree_llm": a["verbal_exec_disagree_llm"],
            "verbal_exec_disagree_llm_pct": a["verbal_exec_disagree_llm_pct"],
            "samples_with_both_scalars": a["samples_with_both_scalars"],
            "total_pipeline_time_seconds": a["total_pipeline_time_seconds"],
        },
        "mode_b": {
            "strict_correct": b["strict_correct"],
            "strict_pct": b["strict_pct"],
            "lenient_correct": b["lenient_correct"],
            "lenient_pct": b["lenient_pct"],
            "outcome_counts": b["outcome_counts"],
            "nudge_triggered_count": b["nudge_triggered_count"],
            "nudge_recovered_count": b["nudge_recovered_count"],
        },
        "parser_comparison": parser,
        "answer_region": answer_region,
    }

    write_json(out_root / "headline_numbers.json", payload)
    return payload


def make_parser_figures(mode_a: List[SampleRow], out_root: Path) -> None:
    pc_dir = out_root / "parser_comparison"
    figure_gap_decomposition(mode_a, pc_dir)
    figure_outcome_redistribution(mode_a, pc_dir)
    figure_region_confidence(mode_a, pc_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper figures/tables from Mode A/B JSON results")
    parser.add_argument("--input-dir", default="", help="Directory containing <run-name>_a_results.json and <run-name>_b_results.json")
    parser.add_argument("--output-dir", default="evaluation_results", help="Output root for generated artifacts")
    parser.add_argument("--run-name", default="qrdata_lambda_inproc", help="Run file prefix")
    args = parser.parse_args()

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    input_dir = choose_input_dir(output_root, args.input_dir, args.run_name)
    log(f"Input directory: {input_dir}")

    a_path = input_dir / f"{args.run_name}_a_results.json"
    b_path = input_dir / f"{args.run_name}_b_results.json"

    if not a_path.exists() or not b_path.exists():
        raise FileNotFoundError(f"Missing expected files: {a_path.name}, {b_path.name}")

    a_raw = load_json(a_path)
    b_raw = load_json(b_path)
    if not isinstance(a_raw, list) or not isinstance(b_raw, list):
        raise RuntimeError("A/B results must both be JSON lists")

    mode_a = to_sample_rows(a_raw)
    mode_b = to_sample_rows(b_raw)

    if len(mode_a) != len(mode_b):
        log(f"Warning: mode size mismatch A={len(mode_a)} B={len(mode_b)}")

    headline = make_headline_json(mode_a, mode_b, output_root)
    log(f"headline_numbers.json written with n_samples={headline['n_samples']}")

    # Figures
    figure_anchoring_trajectory(mode_a, output_root)
    figure_verbal_execution(mode_a, headline["mode_a"], output_root)
    make_parser_figures(mode_a, output_root)

    # Clustering + mode comparison figures
    sid_to_topic = make_cluster_outputs(mode_a, output_root)
    figure_mode_comparison(mode_a, mode_b, output_root)
    figure_grading_outcomes(mode_a, mode_b, output_root)

    # Tables
    make_tables(mode_a, mode_b, output_root, sid_to_topic)

    # Case studies
    make_case_studies(mode_a, mode_b, output_root)

    log(f"All artifacts generated under {output_root}")


if __name__ == "__main__":
    main()
