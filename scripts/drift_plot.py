"""
Plot drift trajectories and divergence stats from drift_analysis.py output.

Reads CSVs under drift_analysis/ (auto-discovered from the current workspace)
and writes PNGs under drift_analysis/figures/.

Run AFTER drift_analysis.py:
    python scripts/drift_analysis.py
    python scripts/drift_plot.py

Figures produced:
    fig_drift_trajectory_turn.png       per-turn anchoring (line graph)
    fig_drift_trajectory_tokens.png     anchoring vs cumulative tokens
    fig_drift_trajectory_seconds.png    anchoring vs elapsed seconds
    fig_o_p_disagreement.png            O→P disagreement distribution
    fig_drift_onset_hist.png            distribution of drift onset turns
    fig_drift_onset_tokens_hist.png     drift onset by tokens
    fig_recovery_by_reason.png          recovery rate by trigger reason
    fig_category_breakdown.png          drift category × nudge_mode
    fig_verbal_vs_execution.png         verbal-execution disagreement bars
"""
from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np

FONT_SCALE = 2.0


def _fs(size: float) -> float:
    return size * FONT_SCALE

def _find_dir(name: str) -> Path:
    here = Path.cwd()
    for p in [here, *here.parents]:
        direct = p / name
        if direct.is_dir():
            return direct
        nested = p / "DSGym" / name
        if nested.is_dir():
            return nested
    return here / name


ANALYSIS_DIR = _find_dir("drift_analysis")
RESULTS_DIR = _find_dir("evaluation_results")
FIG_DIR = ANALYSIS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.figsize": (8, 5),
    "figure.dpi": 130,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": _fs(10),
    "axes.titlesize": _fs(11),
    "axes.labelsize": _fs(10),
    "xtick.labelsize": _fs(10),
    "ytick.labelsize": _fs(10),
    "legend.fontsize": _fs(8),
})


# ---------------------------------------------------------------------------
def _read_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def _to_float(x: Any) -> Optional[float]:
    if x is None or x == "" or x == "None":
        return None
    try:
        return float(x)
    except (ValueError, TypeError):
        return None


def _to_bool(x: Any) -> Optional[bool]:
    if x is None or x == "" or x == "None":
        return None
    return str(x).strip().lower() in {"true", "1", "yes"}


def _save(fig, name: str) -> None:
    out = FIG_DIR / name
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[plots] {out}")


def _iter_samples(result_doc: Any) -> List[Dict[str, Any]]:
    if isinstance(result_doc, dict):
        for key in ("predictions", "samples", "results", "data"):
            if key in result_doc and isinstance(result_doc[key], list):
                return [x for x in result_doc[key] if isinstance(x, dict)]
        if "metadata" in result_doc or "solution" in result_doc:
            return [result_doc]
        return []
    if isinstance(result_doc, list):
        return [x for x in result_doc if isinstance(x, dict)]
    return []


def _pick_latest_mode_b_results() -> Optional[Path]:
    direct = sorted(RESULTS_DIR.glob("*_b_results.json"))
    if direct:
        return direct[-1]

    run_dirs = sorted(p for p in RESULTS_DIR.glob("run_*") if p.is_dir())
    for run_dir in reversed(run_dirs):
        files = sorted(run_dir.glob("*_b_results.json"))
        if files:
            return files[-1]
    return None


def _pick_latest_mode_results(mode: str) -> Optional[Path]:
    mode = mode.upper()
    direct = sorted(RESULTS_DIR.glob(f"*_{mode.lower()}_results.json"))
    if direct:
        return direct[-1]

    run_dirs = sorted(p for p in RESULTS_DIR.glob("run_*") if p.is_dir())
    for run_dir in reversed(run_dirs):
        files = sorted(run_dir.glob(f"*_{mode.lower()}_results.json"))
        if files:
            return files[-1]
    return None


def _strict_label(sample: Dict[str, Any]) -> Optional[float]:
    metrics = sample.get("metrics")
    if isinstance(metrics, dict):
        em = metrics.get("exact_match")
        if isinstance(em, dict):
            score = _to_float(em.get("score"))
            if score is not None:
                return 1.0 if score >= 1.0 else 0.0

    for key in ("exact_match", "is_correct", "correct", "score"):
        if key in sample:
            v = sample.get(key)
            if isinstance(v, bool):
                return 1.0 if v else 0.0
            fv = _to_float(v)
            if fv is not None:
                return 1.0 if fv >= 0.5 else 0.0
    return None


def _lenient_label(sample: Dict[str, Any], strict: Optional[float]) -> Optional[float]:
    drift = ((sample.get("metadata") or {}).get("drift") or {})
    step_history = drift.get("step_history")
    if isinstance(step_history, list) and step_history:
        final_step = step_history[-1]
        if isinstance(final_step, dict) and final_step.get("lenient_correct") is not None:
            return 1.0 if bool(final_step.get("lenient_correct")) else 0.0

    if sample.get("lenient_correct") is not None:
        return 1.0 if bool(sample.get("lenient_correct")) else 0.0

    judge = sample.get("judge_result") or sample.get("gemini_judgment")
    if isinstance(judge, dict):
        verdict = str(judge.get("verdict", "")).strip().lower()
        if verdict in {"correct", "incorrect"}:
            return 1.0 if verdict == "correct" else 0.0

    return strict


def _rolling_mean(values: List[Optional[float]], window: int = 7) -> List[Optional[float]]:
    out: List[Optional[float]] = []
    half = max(window // 2, 0)
    n = len(values)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        chunk = [v for v in values[lo:hi] if v is not None]
        out.append(float(np.mean(chunk)) if chunk else None)
    return out


def _avg_pair(a: Optional[float], b: Optional[float]) -> Optional[float]:
    vals = [v for v in (a, b) if v is not None]
    if not vals:
        return None
    return float(np.mean(vals))


def _load_no_nudge_maps() -> Tuple[Dict[str, float], Dict[str, float]]:
    strict_map: Dict[str, float] = {}
    lenient_map: Dict[str, float] = {}
    no_nudge_dir = RESULTS_DIR / "no_nudge"
    if not no_nudge_dir.is_dir():
        return strict_map, lenient_map

    strict_path = no_nudge_dir / "pre_nudge_states.json"
    if strict_path.exists():
        try:
            with open(strict_path) as f:
                strict_rows = json.load(f)
            if isinstance(strict_rows, list):
                for r in strict_rows:
                    if not isinstance(r, dict):
                        continue
                    sid = r.get("sample_id")
                    val = r.get("pre_nudge_strict_correct")
                    if sid is not None and val is not None:
                        strict_map[str(sid)] = 1.0 if bool(val) else 0.0
        except Exception:
            pass

    lenient_path = no_nudge_dir / "lenient_on_prenudge.json"
    if lenient_path.exists():
        try:
            with open(lenient_path) as f:
                lenient_rows = json.load(f)
            if isinstance(lenient_rows, list):
                for r in lenient_rows:
                    if not isinstance(r, dict):
                        continue
                    sid = r.get("sample_id")
                    val = r.get("pre_nudge_lenient_correct")
                    if sid is not None and val is not None:
                        lenient_map[str(sid)] = 1.0 if bool(val) else 0.0
        except Exception:
            pass

    return strict_map, lenient_map


def _collect_mode_label_maps(samples: List[Dict[str, Any]]) -> Tuple[
    List[str], Dict[str, Optional[float]], Dict[str, Optional[float]], set[str]
]:
    order: List[str] = []
    strict_map: Dict[str, Optional[float]] = {}
    lenient_map: Dict[str, Optional[float]] = {}
    nudge_ids: set[str] = set()

    for i, sample in enumerate(samples):
        sid = str(sample.get("sample_id") or sample.get("id") or sample.get("idx") or i)
        order.append(sid)
        s = _strict_label(sample)
        strict_map[sid] = s
        lenient_map[sid] = _lenient_label(sample, s)
        drift = ((sample.get("metadata") or {}).get("drift") or {})
        if bool(drift.get("nudge_triggered")):
            nudge_ids.add(sid)

    return order, strict_map, lenient_map, nudge_ids


def _plot_panel_a_variant(
    order: List[str],
    strict_with_nudge: List[Optional[float]],
    lenient_with_nudge: List[Optional[float]],
    strict_no_nudge: List[Optional[float]],
    lenient_no_nudge: List[Optional[float]],
    nudge_ids: set[str],
    fname: str,
    with_nudge_label_suffix: str,
) -> None:
    series_strict_with_nudge = _rolling_mean(strict_with_nudge, window=7)
    series_lenient_with_nudge = _rolling_mean(lenient_with_nudge, window=7)
    series_strict_no_nudge = _rolling_mean(strict_no_nudge, window=7)
    series_lenient_no_nudge = _rolling_mean(lenient_no_nudge, window=7)

    x = np.arange(1, len(order) + 1)
    fig, ax = plt.subplots(figsize=(18, 4.8))

    for i, sid in enumerate(order, start=1):
        if sid in nudge_ids:
            ax.axvline(i, color="#C39BD3", linewidth=1.0, alpha=0.35, zorder=0)

    curves = [
        (series_lenient_with_nudge, f"Lenient with nudging ({with_nudge_label_suffix})", "#1B9E77", "-", 2.8),
        (series_strict_with_nudge, f"Strict with nudging ({with_nudge_label_suffix})", "#1F78B4", "-", 2.8),
        (series_lenient_no_nudge, "Lenient without nudging", "#E67E22", "--", 2.6),
        (series_strict_no_nudge, "Strict without nudging", "#C0392B", "--", 2.6),
    ]
    for ys, label, color, linestyle, lw in curves:
        xs = [xi for xi, yi in zip(x, ys) if yi is not None]
        vals = [yi for yi in ys if yi is not None]
        if xs and vals:
            ax.plot(xs, vals, color=color, linestyle=linestyle, linewidth=lw, label=label)

    ax.plot([], [], color="#C39BD3", linewidth=1.2, alpha=0.55,
            label=f"Nudge events (n={len(nudge_ids)})")

    ax.set_xlabel("Sample index (evaluation order)")
    ax.set_ylabel("Smoothed grades (0-1)")
    ax.set_xlim(1, len(order))
    ax.set_ylim(-0.05, 1.15)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0),
              title="Smoothed grades", frameon=True, borderaxespad=0.0)
    _save(fig, fname)


def plot_panel_a_mode_single(mode: str) -> None:
    mode = mode.upper()
    if mode not in {"A", "B"}:
        print(f"[plots] unsupported mode '{mode}' for panel A single-mode plot")
        return

    path = _pick_latest_mode_results(mode)
    if path is None:
        print(f"[plots] missing Mode {mode} result JSON; skip")
        return

    try:
        with open(path) as f:
            doc = json.load(f)
    except Exception as e:
        print(f"[plots] failed loading mode {mode} results: {e}")
        return

    samples = _iter_samples(doc)
    if not samples:
        print(f"[plots] empty mode {mode} samples; skip")
        return

    order, strict_map, lenient_map, nudge_ids = _collect_mode_label_maps(samples)
    strict_no_nudge_map, lenient_no_nudge_map = _load_no_nudge_maps()

    strict_with_nudge = [strict_map.get(sid) for sid in order]
    lenient_with_nudge = [lenient_map.get(sid) for sid in order]
    strict_no_nudge = [strict_no_nudge_map.get(sid) for sid in order]
    lenient_no_nudge = [lenient_no_nudge_map.get(sid) for sid in order]

    _plot_panel_a_variant(
        order=order,
        strict_with_nudge=strict_with_nudge,
        lenient_with_nudge=lenient_with_nudge,
        strict_no_nudge=strict_no_nudge,
        lenient_no_nudge=lenient_no_nudge,
        nudge_ids=nudge_ids,
        fname=f"fig_panel_a_mode_{mode.lower()}_standalone.png",
        with_nudge_label_suffix=f"Mode {mode}",
    )


def plot_panel_a_mode_ab_combined() -> None:
    path_a = _pick_latest_mode_results("A")
    path_b = _pick_latest_mode_results("B")
    if path_a is None or path_b is None:
        print("[plots] missing Mode A or Mode B result JSON; skip fig_panel_a_mode_ab_combined.png")
        return

    try:
        with open(path_a) as f:
            doc_a = json.load(f)
        with open(path_b) as f:
            doc_b = json.load(f)
    except Exception as e:
        print(f"[plots] failed loading mode A/B results: {e}")
        return

    samples_a = _iter_samples(doc_a)
    samples_b = _iter_samples(doc_b)
    if not samples_a or not samples_b:
        print("[plots] empty mode A/B samples; skip fig_panel_a_mode_ab_combined.png")
        return

    order, strict_a_map, lenient_a_map, nudge_a_ids = _collect_mode_label_maps(samples_a)
    _, strict_b_map, lenient_b_map, nudge_b_ids = _collect_mode_label_maps(samples_b)
    nudge_any_ids = nudge_a_ids | nudge_b_ids

    strict_no_nudge_map, lenient_no_nudge_map = _load_no_nudge_maps()

    strict_with_nudge = [
        _avg_pair(strict_a_map.get(sid), strict_b_map.get(sid))
        for sid in order
    ]
    lenient_with_nudge = [
        _avg_pair(lenient_a_map.get(sid), lenient_b_map.get(sid))
        for sid in order
    ]
    strict_no_nudge = [strict_no_nudge_map.get(sid) for sid in order]
    lenient_no_nudge = [lenient_no_nudge_map.get(sid) for sid in order]

    _plot_panel_a_variant(
        order=order,
        strict_with_nudge=strict_with_nudge,
        lenient_with_nudge=lenient_with_nudge,
        strict_no_nudge=strict_no_nudge,
        lenient_no_nudge=lenient_no_nudge,
        nudge_ids=nudge_any_ids,
        fname="fig_panel_a_mode_ab_combined.png",
        with_nudge_label_suffix="A/B avg",
    )


def plot_panel_a_all_variants() -> None:
    plot_panel_a_mode_single("A")
    plot_panel_a_mode_single("B")
    plot_panel_a_mode_ab_combined()


def _load_mode_b_trajectory_rows() -> List[Dict[str, Any]]:
    path = _pick_latest_mode_b_results()
    if path is None:
        return []

    try:
        with open(path) as f:
            doc = json.load(f)
    except Exception:
        return []

    rows: List[Dict[str, Any]] = []
    samples = _iter_samples(doc)
    for i, sample in enumerate(samples):
        sid = str(sample.get("sample_id") or sample.get("id") or sample.get("idx") or i)
        drift = ((sample.get("metadata") or {}).get("drift") or {})
        turns = drift.get("agent_turns") or []
        if not isinstance(turns, list):
            continue

        mode = str(drift.get("nudge_mode") or "B")
        trial_id = drift.get("trial_id")
        for t in turns:
            if not isinstance(t, dict):
                continue
            rows.append({
                "sample_id": sid,
                "nudge_mode": mode,
                "trial_id": trial_id,
                "turn_index": t.get("turn_index"),
                "elapsed_sec": t.get("elapsed_sec"),
                "cumulative_tokens": t.get("cumulative_tokens"),
                "task_anchoring": t.get("task_anchoring"),
            })

    return rows


# ===========================================================================
# 1. Drift trajectory line graph (3 versions: turn / tokens / seconds)
# ===========================================================================
def _trajectory_axes(traj: List[Dict[str, Any]],
                     x_key: str) -> Dict[Tuple[str, str], List[Tuple[float, float]]]:
    """Return {(nudge_mode, sample_id|trial): [(x, anchoring), ...]}."""
    series: Dict[Tuple[str, str], List[Tuple[float, float]]] = defaultdict(list)
    for r in traj:
        x = _to_float(r.get(x_key))
        y = _to_float(r.get("task_anchoring"))
        if x is None or y is None:
            continue
        key = (
            r.get("nudge_mode") or "?",
            f"{r.get('sample_id')}::trial{r.get('trial_id')}",
        )
        series[key].append((x, y))
    for k in series:
        series[k].sort(key=lambda t: t[0])
    return series


def _plot_trajectory(
    x_key: str,
    x_label: str,
    fname: str,
    mode_filter: Optional[str] = None,
) -> None:
    traj = _read_csv(ANALYSIS_DIR / "drift_trajectory.csv")
    if mode_filter == "B":
        has_mode_b = any((r.get("nudge_mode") or "?") == "B" for r in traj)
        if not has_mode_b:
            mode_b_rows = _load_mode_b_trajectory_rows()
            if mode_b_rows:
                traj = mode_b_rows

    if not traj:
        print(f"[plots] no trajectory data for {fname}")
        return

    if mode_filter is not None:
        traj = [r for r in traj if (r.get("nudge_mode") or "?") == mode_filter]
        if not traj:
            print(f"[plots] no trajectory data for {fname} (mode={mode_filter})")
            return

    series = _trajectory_axes(traj, x_key)
    if not series:
        print(f"[plots] no usable points for {fname}")
        return

    # Keep trajectory figures consistent across modes/runs.
    fig, ax = plt.subplots(figsize=(8, 5))

    # Group by nudge_mode → color
    modes = sorted({k[0] for k in series})
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(modes), 1)))
    color_for = {m: colors[i] for i, m in enumerate(modes)}

    # 1. Faded individual sample lines
    for (mode, _sid), pts in series.items():
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, color=color_for[mode], alpha=0.20, linewidth=0.7)

    # 2. Mean trajectory per mode (binned along x)
    for mode in modes:
        mode_series = [pts for (m, _), pts in series.items() if m == mode]
        if not mode_series:
            continue
        all_x = [p[0] for s in mode_series for p in s]
        if not all_x:
            continue
        x_max = max(all_x)
        n_bins = 12
        bins = np.linspace(0, x_max, n_bins + 1)
        bin_vals: List[List[float]] = [[] for _ in range(n_bins)]
        for s in mode_series:
            for x, y in s:
                if x_max == 0:
                    bin_idx = 0
                else:
                    bin_idx = min(int((x / x_max) * n_bins), n_bins - 1)
                bin_vals[bin_idx].append(y)
        bin_centers = [(bins[i] + bins[i + 1]) / 2 for i in range(n_bins)]
        bin_means = [statistics.mean(v) if v else None for v in bin_vals]
        bin_stds = [statistics.stdev(v) if len(v) > 1 else 0.0 for v in bin_vals]
        xs = [c for c, m in zip(bin_centers, bin_means) if m is not None]
        ys = [m for m in bin_means if m is not None]
        sds = [s for s, m in zip(bin_stds, bin_means) if m is not None]
        if xs:
            ax.plot(xs, ys, color=color_for[mode], linewidth=2.5,
                    label=f"{mode} (mean, n={len(mode_series)})")
            lo = [y - s for y, s in zip(ys, sds)]
            hi = [y + s for y, s in zip(ys, sds)]
            ax.fill_between(xs, lo, hi, color=color_for[mode], alpha=0.15)

    ax.set_xlabel(x_label)
    ax.set_ylabel("Task-anchoring score")
    ax.set_ylim(0.8, 1.02)
    ax.legend(loc="best")
    _save(fig, fname)


# ===========================================================================
# 2. O→P disagreement distribution
# ===========================================================================
def plot_o_p_disagreement() -> None:
    rows = _read_csv(ANALYSIS_DIR / "per_sample.csv")
    if not rows:
        return
    by_mode: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        v = _to_float(r.get("o_p_disagreement"))
        if v is not None:
            by_mode[r.get("nudge_mode") or "?"].append(v)
    if not by_mode:
        print("[plots] no o_p_disagreement values")
        return

    fig, ax = plt.subplots()
    modes = sorted(by_mode.keys())
    data = [by_mode[m] for m in modes]
    bp = ax.boxplot(data, labels=modes, showmeans=True, patch_artist=True)
    for patch, c in zip(bp["boxes"],
                        plt.cm.tab10(np.linspace(0, 1, max(len(modes), 1)))):
        patch.set_facecolor(c)
        patch.set_alpha(0.4)
    ax.set_ylabel("O → P disagreement (1 − plan-code alignment)")
    ax.set_xlabel("Nudge mode")
    ax.set_title("Orchestrator–programmer disagreement by mode")
    ax.set_ylim(-0.02, 1.02)

    # Mean labels
    for i, m in enumerate(modes, start=1):
        mean = statistics.mean(by_mode[m])
        ax.text(i, mean + 0.03, f"μ={mean:.2f}",
            ha="center", fontsize=_fs(8), color="black")
    _save(fig, "fig_o_p_disagreement.png")


# ===========================================================================
# 3. Drift onset histograms
# ===========================================================================
def plot_drift_onset(field: str, label: str, fname: str) -> None:
    rows = _read_csv(ANALYSIS_DIR / "per_sample.csv")
    if not rows:
        return
    by_mode: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        v = _to_float(r.get(field))
        if v is not None:
            by_mode[r.get("nudge_mode") or "?"].append(v)
    if not any(by_mode.values()):
        print(f"[plots] no values for {fname}")
        return

    fig, ax = plt.subplots()
    modes = sorted(by_mode.keys())
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(modes), 1)))
    all_vals = [v for vs in by_mode.values() for v in vs]
    if not all_vals:
        return
    bins = np.histogram_bin_edges(all_vals, bins=12)
    for m, c in zip(modes, colors):
        if by_mode[m]:
            ax.hist(by_mode[m], bins=bins, alpha=0.55, label=f"{m} (n={len(by_mode[m])})",
                    color=c, edgecolor="white")
    ax.set_xlabel(label)
    ax.set_ylabel("Count of samples")
    ax.set_title(f"Drift onset distribution — {label}")
    ax.legend()
    _save(fig, fname)


# ===========================================================================
# 4. Recovery rate by reason
# ===========================================================================
def plot_recovery_by_reason() -> None:
    rows = _read_csv(ANALYSIS_DIR / "recovery_rate.csv")
    rows = [r for r in rows if r.get("nudge_reason") != "ALL"]
    if not rows:
        return
    fig, ax = plt.subplots()
    by_reason: Dict[str, Dict[str, Tuple[int, float]]] = defaultdict(dict)
    for r in rows:
        rate = _to_float(r["recovery_rate"]) or 0.0
        n = int(_to_float(r["n_nudged"]) or 0)
        by_reason[r["nudge_reason"]][r["nudge_mode"]] = (n, rate)

    reasons = list(by_reason.keys())
    modes = sorted({m for d in by_reason.values() for m in d})
    width = 0.8 / max(len(modes), 1)
    x = np.arange(len(reasons))
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(modes), 1)))
    for i, m in enumerate(modes):
        ys = [by_reason[r].get(m, (0, 0))[1] for r in reasons]
        ns = [by_reason[r].get(m, (0, 0))[0] for r in reasons]
        bars = ax.bar(x + i * width - 0.4 + width / 2, ys,
                      width, label=m, color=colors[i], alpha=0.8)
        for bar, n in zip(bars, ns):
            if n > 0:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.02,
                        f"n={n}", ha="center", fontsize=_fs(7))
    ax.set_xticks(x)
    ax.set_xticklabels(reasons, rotation=15, ha="right")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Recovery rate")
    ax.set_title("Nudge recovery by trigger reason")
    ax.legend()
    _save(fig, "fig_recovery_by_reason.png")


# ===========================================================================
# 5. Category breakdown
# ===========================================================================
def plot_category_breakdown() -> None:
    rows = _read_csv(ANALYSIS_DIR / "per_sample.csv")
    if not rows:
        return
    cat_order = ["clean", "early_exit_recovered", "early_exit_failed",
                 "verbal_execution_divergence", "crash", "other_failure", "unknown"]
    by_mode: Dict[str, Dict[str, int]] = defaultdict(lambda: {c: 0 for c in cat_order})
    for r in rows:
        m = r.get("nudge_mode") or "?"
        c = r.get("category") or "unknown"
        if c not in by_mode[m]:
            by_mode[m][c] = 0
        by_mode[m][c] += 1

    modes = sorted(by_mode.keys())
    fig, ax = plt.subplots()
    bottom = np.zeros(len(modes))
    colors = plt.cm.Set2(np.linspace(0, 1, len(cat_order)))
    for i, c in enumerate(cat_order):
        vals = np.array([by_mode[m].get(c, 0) for m in modes], dtype=float)
        if vals.sum() == 0:
            continue
        ax.bar(modes, vals, bottom=bottom, label=c,
               color=colors[i], edgecolor="white")
        bottom = bottom + vals
    ax.set_ylabel("Number of samples")
    ax.set_title("Drift category breakdown by nudge mode")
    ax.legend(loc="upper right", fontsize=_fs(7), framealpha=0.9)
    _save(fig, "fig_category_breakdown.png")


# ===========================================================================
# 6. Verbal-vs-execution disagreement
# ===========================================================================
def plot_verbal_vs_execution() -> None:
    rows = _read_csv(ANALYSIS_DIR / "divergence.csv")
    if not rows:
        return
    fig, ax = plt.subplots()
    modes = [r["nudge_mode"] for r in rows]
    rates = [_to_float(r["disagreement_rate"]) or 0.0 for r in rows]
    n_with = [int(_to_float(r["n_with_both_scalars"]) or 0) for r in rows]
    bars = ax.bar(modes, rates,
                  color=plt.cm.tab10(np.linspace(0, 1, max(len(modes), 1))),
                  alpha=0.8, edgecolor="white")
    for b, n, r in zip(bars, n_with, rates):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02,
                f"{r:.2f}\n(n={n})", ha="center", fontsize=_fs(8))
    ax.set_ylim(0, max(rates + [0.3]) * 1.4)
    ax.set_ylabel("Disagreement rate")
    ax.set_title("Verbal-vs-execution disagreement (samples with both scalars)")
    _save(fig, "fig_verbal_vs_execution.png")


# ===========================================================================
def main() -> None:
    print(f"[plots] writing to {FIG_DIR}/")

    traj_rows = _read_csv(ANALYSIS_DIR / "drift_trajectory.csv")
    modes = {((r.get("nudge_mode") or "?").upper()) for r in traj_rows}
    turn_mode_filter = "A" if "A" in modes else None

    _plot_trajectory("turn_index", "Turn index",
                     "fig_drift_trajectory_turn.png",
                     mode_filter=turn_mode_filter)

    _plot_trajectory("turn_index", "Turn index",
                     "fig_drift_trajectory_turn_mode_b.png",
                     mode_filter="B")

    _plot_trajectory("cumulative_tokens", "Cumulative tokens",
                     "fig_drift_trajectory_tokens.png")
    _plot_trajectory("elapsed_sec", "Elapsed seconds",
                     "fig_drift_trajectory_seconds.png")
    plot_o_p_disagreement()
    plot_drift_onset("drift_onset_turn", "Drift onset turn",
                     "fig_drift_onset_hist.png")
    plot_drift_onset("drift_onset_tokens", "Drift onset tokens",
                     "fig_drift_onset_tokens_hist.png")
    plot_recovery_by_reason()
    plot_category_breakdown()
    plot_verbal_vs_execution()
    plot_panel_a_all_variants()
    print(f"\nFigures in {FIG_DIR}/")


if __name__ == "__main__":
    main()