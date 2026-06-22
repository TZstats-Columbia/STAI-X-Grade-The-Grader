"""
No-Nudge Ablation
=================
Reconstructs a no-nudge baseline from the existing Mode A step histories.
For each sample, the "pre-nudge" step is the last non-nudge step.
Lenient grading (LLM-based) is then applied to that output using the same
two-step prompt as the main pipeline.

Usage:
    OPENAI_API_KEY=<key> python scripts/no_nudge_ablation.py

Outputs (in evaluation_results/no_nudge/):
  pre_nudge_states.json
  lenient_on_prenudge.json
  ablation_summary.json
  table_nudge_ablation.csv
  table_per_sample.csv
  fig_nudge_ablation.png / .pdf
"""
from __future__ import annotations

import json
import os
import re
import sys
import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ── Paths ────────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_FILE = (
    REPO_ROOT
    / "evaluation_results"
    / "run_20260509_144605_numerical_rerun"
    / "qrdata_lambda_inproc_a_results.json"
)
OUT_DIR = REPO_ROOT / "evaluation_results" / "no_nudge"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── API / model config ────────────────────────────────────────────────────────
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
LLAMA_BASE_URL = os.environ.get("LLAMA_BASE_URL", "http://localhost:11434/v1")
LLAMA_MODEL = os.environ.get("LLAMA_MODEL", "llama3")
LLAMA_TIMEOUT_SEC = int(os.environ.get("LLAMA_TIMEOUT_SEC", "30"))

NUMBER_PATTERN = re.compile(
    r"(?<![a-zA-Z_])"
    r"-?\d+(?:,\d{3})*"
    r"(?:\.\d+)?"
    r"(?:[eE][+-]?\d+)?"
    r"(?![a-zA-Z_\[])",
)

NUDGE_TYPES = {"nudge_single_reinject", "nudge_original", "nudge_generic"}


def _parse_ground_truth_numeric(value: Any) -> Optional[float]:
    """Parse numeric ground truth, including percent-form strings like '5.36%'.

    Percent values are interpreted in percentage units (e.g., 5.36% -> 5.36),
    matching how agent scalar outputs are represented in these tasks.
    """
    if value is None:
        return None

    text = str(value).strip()
    if not text:
        return None

    is_percent = text.endswith("%")
    if is_percent:
        text = text[:-1].strip()

    try:
        return float(text)
    except Exception:
        m = NUMBER_PATTERN.search(text)
        if not m:
            return None
        try:
            return float(m.group(0).replace(",", ""))
        except Exception:
            return None

# ── LLM helpers ──────────────────────────────────────────────────────────────

def _log(msg: str) -> None:
    print(f"[ablation] {msg}", flush=True)


def _complete_text_ollama(prompt: str) -> Optional[str]:
    try:
        import requests
        url = f"{LLAMA_BASE_URL}/chat/completions"
        payload = {
            "model": LLAMA_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }
        resp = requests.post(url, json=payload, timeout=LLAMA_TIMEOUT_SEC)
        if resp.status_code != 200:
            return None
        data = resp.json()
        content = (
            data.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
            .strip()
        )
        return content or None
    except Exception:
        return None


def _complete_text_openai(prompt: str) -> Optional[str]:
    if not OPENAI_API_KEY:
        return None
    try:
        from openai import OpenAI
    except ImportError:
        return None
    try:
        client = OpenAI(api_key=OPENAI_API_KEY)
        completion = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=64,
        )
        content = completion.choices[0].message.content or ""
        return content.strip() or None
    except Exception as e:
        _log(f"OpenAI error: {e}")
        return None


def _complete_text(prompt: str) -> Optional[str]:
    text = _complete_text_ollama(prompt)
    if text:
        return text
    return _complete_text_openai(prompt)


# ── Lenient grading (mirrors lambda_dsgym_wrapper.py exactly) ─────────────────

def _lenient_extract_answer(original_question: str, agent_output: str) -> Optional[str]:
    prompt = (
        "You are grading the output of a data-analysis agent. The agent was asked:\n\n"
        f'"{original_question}"\n\n'
        "Here is the agent's full output:\n---\n"
        f"{agent_output}\n"
        "---\n\n"
        "What single numerical value does the agent present as its final answer to the question?\n"
        "- If the agent explicitly states a final answer, extract that number.\n"
        "- If the agent does not explicitly state a final answer but the output contains a computation result that answers the question, extract that number.\n"
        "- If you cannot determine what the agent's answer is, respond with \"UNCLEAR\".\n\n"
        "Respond with ONLY the number (or \"UNCLEAR\"). No explanation."
    )
    resp = _complete_text(prompt)
    if not resp:
        return None
    first = resp.strip().splitlines()[0].strip().strip("`").strip()
    if first.upper().startswith("UNCLEAR"):
        return "UNCLEAR"
    m = NUMBER_PATTERN.search(first)
    if m:
        return m.group(0).replace(",", "")
    return "UNCLEAR"


def _lenient_judge(ground_truth: float, extracted_answer: Optional[str]) -> Optional[bool]:
    if extracted_answer is None:
        return None
    if extracted_answer == "UNCLEAR":
        return False
    try:
        val = float(extracted_answer)
        rel = abs(val - ground_truth) / max(abs(ground_truth), 1e-9)
        return rel <= 0.03
    except Exception:
        pass
    prompt = (
        f"Ground truth answer: {ground_truth}\n"
        f"Agent's extracted answer: {extracted_answer}\n\n"
        "Are these the same value (within 3% relative tolerance)?\n"
        "Respond YES or NO."
    )
    yn = _complete_text(prompt)
    if not yn:
        return None
    first = yn.strip().splitlines()[0].strip().upper()
    if first.startswith("YES"):
        return True
    if first.startswith("NO"):
        return False
    return None


# ── Strict grading ────────────────────────────────────────────────────────────

def _strict_grade(scalar: Optional[float], ground_truth: float) -> bool:
    if scalar is None:
        return False
    rel = abs(scalar - ground_truth) / max(abs(ground_truth), 1e-9)
    return rel <= 0.03


# ── Step 1: extract pre-nudge states ─────────────────────────────────────────

def get_pre_nudge_step(step_history: List[Dict]) -> Optional[Dict]:
    """Return the last step before the first nudge step, or the final step if no nudge."""
    last_non_nudge = None
    for step in step_history:
        if step.get("instruction_type") not in NUDGE_TYPES:
            last_non_nudge = step
        else:
            # First nudge found; stop
            break
    # If no nudge at all, use the final step
    if last_non_nudge is None:
        # Shouldn't happen; fall back to first step
        return step_history[0] if step_history else None
    return last_non_nudge


def build_pre_nudge_states(data: List[Dict]) -> List[Dict]:
    states = []
    for r in data:
        gt_raw = r.get("ground_truth") or (r.get("extra_info", {}) or {}).get("ground_truth")
        gt = _parse_ground_truth_numeric(gt_raw)

        step_history = r.get("step_history", [])
        was_nudged = any(s.get("instruction_type") in NUDGE_TYPES for s in step_history)
        pre_step = get_pre_nudge_step(step_history)

        if pre_step is None:
            states.append({
                "sample_id": r.get("sample_id"),
                "query": r.get("query", ""),
                "ground_truth": gt,
                "outcome": r.get("outcome"),
                "was_nudged": was_nudged,
                "pre_nudge_instruction_type": None,
                "pre_nudge_execution_output": "",
                "pre_nudge_verbal_text": "",
                "pre_nudge_scalar_found": False,
                "pre_nudge_execution_scalar": None,
                "pre_nudge_verbal_scalar": None,
                "pre_nudge_strict_correct": False,
                # Final pipeline results (with nudge)
                "final_strict_correct": None,
                "final_lenient_correct": None,
            })
            continue

        exec_scalar = pre_step.get("execution_scalar")
        verbal_scalar = pre_step.get("verbal_scalar")
        scalar_found = bool(pre_step.get("scalar_found"))

        # Pre-nudge strict: use execution_scalar (preferred) then verbal_scalar
        candidate = exec_scalar if exec_scalar is not None else verbal_scalar
        pre_strict = _strict_grade(candidate, gt) if gt is not None and candidate is not None else False

        # Final pipeline correctness: last step that has strict_correct=True
        final_strict = any(s.get("strict_correct") for s in step_history)
        # lenient_correct was not run in the main pipeline for this data
        final_lenient = next(
            (s.get("lenient_correct") for s in reversed(step_history) if s.get("lenient_correct") is not None),
            None,
        )

        states.append({
            "sample_id": r.get("sample_id"),
            "query": r.get("query", ""),
            "ground_truth": gt,
            "outcome": r.get("outcome"),
            "was_nudged": was_nudged,
            "pre_nudge_instruction_type": pre_step.get("instruction_type"),
            "pre_nudge_execution_output": pre_step.get("execution_output") or "",
            "pre_nudge_verbal_text": pre_step.get("verbal_text") or "",
            "pre_nudge_scalar_found": scalar_found,
            "pre_nudge_execution_scalar": exec_scalar,
            "pre_nudge_verbal_scalar": verbal_scalar,
            "pre_nudge_strict_correct": pre_strict,
            "final_strict_correct": final_strict,
            "final_lenient_correct": final_lenient,
        })

    return states


# ── Step 3: run lenient grader on pre-nudge outputs ───────────────────────────

def run_lenient_on_prenudge(states: List[Dict]) -> List[Dict]:
    results = []
    n = len(states)
    for i, s in enumerate(states):
        _log(f"  [{i+1}/{n}] {s['sample_id']}")
        gt = s["ground_truth"]
        question = s["query"]
        agent_output = "\n\n".join(
            part for part in [s["pre_nudge_execution_output"], s["pre_nudge_verbal_text"]] if part
        ).strip()

        lenient_extracted: Optional[str] = None
        lenient_correct: Optional[bool] = None

        if gt is not None and agent_output:
            lenient_extracted = _lenient_extract_answer(question, agent_output)
            lenient_correct = _lenient_judge(gt, lenient_extracted)

        results.append({
            **{k: v for k, v in s.items()
               if k not in ("pre_nudge_execution_output", "pre_nudge_verbal_text")},
            "pre_nudge_lenient_extracted": lenient_extracted,
            "pre_nudge_lenient_correct": lenient_correct,
        })

    return results


# ── Step 4: compute summary statistics ───────────────────────────────────────

OUTCOME_CATEGORIES = ["clean", "error_recovered", "nudge_recovered", "failed"]


def compute_summary(states: List[Dict], lenient_results: List[Dict]) -> Dict:
    # Merge by sample_id
    by_id = {r["sample_id"]: r for r in lenient_results}

    n = len(states)
    # With nudge (from existing pipeline)
    wn_strict = sum(1 for s in states if s["final_strict_correct"])
    # lenient_correct in existing data is all None; treat as unknown → use 0 but note
    wn_lenient = sum(1 for s in states if s.get("final_lenient_correct") is True)

    # Without nudge
    nn_scalar_found = sum(1 for s in states if s["pre_nudge_scalar_found"])
    nn_strict = sum(1 for s in states if s["pre_nudge_strict_correct"])
    nn_lenient = sum(1 for r in lenient_results if r.get("pre_nudge_lenient_correct") is True)

    def pct(k, tot):
        return round(100 * k / tot, 1) if tot else 0.0

    by_cat: Dict[str, Any] = {}
    for cat in OUTCOME_CATEGORIES:
        cat_states = [s for s in states if s["outcome"] == cat]
        cat_lenient = [by_id[s["sample_id"]] for s in cat_states if s["sample_id"] in by_id]
        by_cat[cat] = {
            "n": len(cat_states),
            "no_nudge_strict": sum(1 for s in cat_states if s["pre_nudge_strict_correct"]),
            "no_nudge_lenient": sum(1 for r in cat_lenient if r.get("pre_nudge_lenient_correct") is True),
            "with_nudge_strict": sum(1 for s in cat_states if s["final_strict_correct"]),
            "with_nudge_lenient": sum(1 for s in cat_states if s.get("final_lenient_correct") is True),
        }

    strict_delta = round(pct(wn_strict, n) - pct(nn_strict, n), 1)
    lenient_delta = round(pct(wn_lenient, n) - pct(nn_lenient, n), 1)

    return {
        "n_samples": n,
        "note": (
            "final_lenient_correct was not computed in the original pipeline run "
            "(all None). with_nudge lenient counts are 0. "
            "no_nudge lenient counts come from this ablation run."
        ),
        "with_nudge": {
            "strict_correct": wn_strict,
            "strict_accuracy_pct": pct(wn_strict, n),
            "lenient_correct": wn_lenient,
            "lenient_accuracy_pct": pct(wn_lenient, n),
        },
        "without_nudge": {
            "pre_nudge_scalar_found": f"{nn_scalar_found} / {n}",
            "strict_correct": nn_strict,
            "strict_accuracy_pct": pct(nn_strict, n),
            "lenient_correct": nn_lenient,
            "lenient_accuracy_pct": pct(nn_lenient, n),
        },
        "nudge_marginal_value": {
            "strict_delta_pp": strict_delta,
            "lenient_delta_pp": lenient_delta,
            "comment": "with_nudge minus without_nudge accuracy (pp = percentage points)",
        },
        "by_outcome_category": by_cat,
    }


# ── Step 5: CSV table ─────────────────────────────────────────────────────────

def write_comparison_table(summary: Dict, path: Path) -> None:
    wn = summary["with_nudge"]
    nn = summary["without_nudge"]
    n = summary["n_samples"]
    rows = [
        ["Strategy", "Strict correct", "Strict %", "Lenient correct", "Lenient %"],
        [
            "With nudge (current pipeline)",
            wn["strict_correct"],
            f"{wn['strict_accuracy_pct']}%",
            wn["lenient_correct"],
            f"{wn['lenient_accuracy_pct']}%",
        ],
        [
            "Without nudge — strict grading only",
            nn["strict_correct"],
            f"{nn['strict_accuracy_pct']}%",
            "—",
            "—",
        ],
        [
            "Without nudge — lenient grading",
            "—",
            "—",
            nn["lenient_correct"],
            f"{nn['lenient_accuracy_pct']}%",
        ],
    ]
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(rows)


# ── Step 6: figure ────────────────────────────────────────────────────────────

def make_figure(summary: Dict, fig_stem: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        _log("matplotlib not available; skipping figure")
        return

    wn = summary["with_nudge"]
    nn = summary["without_nudge"]
    n = summary["n_samples"]

    with_nudge_color = "#0077BB"
    without_nudge_color = "#EE7733"
    human_color = "#009988"

    # Bars: strict-with, strict-without, lenient-with, lenient-without
    fig, ax = plt.subplots(figsize=(7, 4))

    categories = ["Strict grading", "Lenient grading"]
    x = np.arange(len(categories))
    w = 0.32

    bar_wn_strict = ax.bar(
        x[0] - w / 2, wn["strict_correct"], w,
        color=with_nudge_color, label="With nudge"
    )
    bar_nn_strict = ax.bar(
        x[0] + w / 2, nn["strict_correct"], w,
        color=without_nudge_color, label="Without nudge"
    )
    bar_wn_lenient = ax.bar(
        x[1] - w / 2, wn["lenient_correct"], w,
        color=with_nudge_color
    )
    bar_nn_lenient = ax.bar(
        x[1] + w / 2, nn["lenient_correct"], w,
        color=without_nudge_color
    )

    for bar in [bar_wn_strict, bar_nn_strict, bar_wn_lenient, bar_nn_lenient]:
        for rect in bar:
            h = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                h + 0.5,
                str(int(h)),
                ha="center", va="bottom", fontsize=10,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylabel(f"Correct (out of {n})")
    ax.set_ylim(0, n + 10)
    ax.set_title(
        "Nudge ablation: grading with vs without nudge",
        fontsize=12,
    )
    ax.text(
        0.5, 1.02,
        "Can a smarter grader substitute for nudging?",
        ha="center", va="bottom", transform=ax.transAxes,
        fontsize=9, style="italic", color="#555",
    )
    ax.legend(loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(str(fig_stem) + ".png", dpi=300)
    try:
        fig.savefig(str(fig_stem) + ".pdf")
    except Exception:
        pass
    plt.close(fig)
    _log(f"Figure saved → {fig_stem}.png")


# ── Step 7: per-sample detail table ──────────────────────────────────────────

def nudge_added_value(s: Dict, r: Dict) -> str:
    pre_strict = s["pre_nudge_strict_correct"]
    final_strict = s["final_strict_correct"]
    pre_lenient = r.get("pre_nudge_lenient_correct")
    # final_lenient not computed in the run; treat as None
    final_lenient = s.get("final_lenient_correct")

    if pre_strict and final_strict:
        return "unnecessary"
    if pre_strict and not final_strict:
        return "hurt"
    if not pre_strict and final_strict:
        return "rescued_strict"
    # both strict wrong
    if final_lenient is True and pre_lenient is not True:
        return "rescued_lenient_only"
    if pre_lenient is True:
        return "redundant"
    return "no_help"


def write_per_sample_table(states: List[Dict], lenient_results: List[Dict], path: Path) -> None:
    by_id = {r["sample_id"]: r for r in lenient_results}
    header = [
        "sample_id", "question_truncated", "ground_truth", "outcome",
        "was_nudged", "pre_nudge_scalar_found", "pre_nudge_scalar",
        "pre_nudge_strict", "pre_nudge_lenient_extracted", "pre_nudge_lenient_correct",
        "final_strict", "final_lenient", "nudge_added_value",
    ]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for s in states:
            r = by_id.get(s["sample_id"], {})
            scalar = s["pre_nudge_execution_scalar"] if s["pre_nudge_execution_scalar"] is not None else s["pre_nudge_verbal_scalar"]
            w.writerow([
                s["sample_id"],
                (s["query"] or "")[:80].replace("\n", " "),
                s["ground_truth"],
                s["outcome"],
                s["was_nudged"],
                s["pre_nudge_scalar_found"],
                scalar,
                s["pre_nudge_strict_correct"],
                r.get("pre_nudge_lenient_extracted"),
                r.get("pre_nudge_lenient_correct"),
                s["final_strict_correct"],
                s.get("final_lenient_correct"),
                nudge_added_value(s, r),
            ])


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    _log(f"Loading results from {RESULTS_FILE}")
    data: List[Dict] = json.loads(RESULTS_FILE.read_text())
    _log(f"  {len(data)} samples loaded")

    # Step 1: pre-nudge states
    _log("Step 1: extracting pre-nudge states…")
    states = build_pre_nudge_states(data)
    pre_nudge_path = OUT_DIR / "pre_nudge_states.json"
    pre_nudge_path.write_text(json.dumps(states, indent=2, default=str))
    _log(f"  Saved → {pre_nudge_path}")

    _log(f"  Pre-nudge strict correct: {sum(1 for s in states if s['pre_nudge_strict_correct'])} / {len(states)}")

    # Step 3: lenient grading on pre-nudge output
    _log("Step 3: running lenient grader on pre-nudge outputs…")
    lenient_results = run_lenient_on_prenudge(states)
    lenient_path = OUT_DIR / "lenient_on_prenudge.json"
    lenient_path.write_text(json.dumps(lenient_results, indent=2, default=str))
    _log(f"  Saved → {lenient_path}")

    nn_lenient = sum(1 for r in lenient_results if r.get("pre_nudge_lenient_correct") is True)
    _log(f"  Pre-nudge lenient correct: {nn_lenient} / {len(lenient_results)}")

    # Step 4: summary
    _log("Step 4: computing summary statistics…")
    summary = compute_summary(states, lenient_results)
    summary_path = OUT_DIR / "ablation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    _log(f"  Saved → {summary_path}")
    _log(f"  With-nudge strict:   {summary['with_nudge']['strict_correct']} / {summary['n_samples']} ({summary['with_nudge']['strict_accuracy_pct']}%)")
    _log(f"  Without-nudge strict:{summary['without_nudge']['strict_correct']} / {summary['n_samples']} ({summary['without_nudge']['strict_accuracy_pct']}%)")
    _log(f"  Without-nudge lenient:{summary['without_nudge']['lenient_correct']} / {summary['n_samples']} ({summary['without_nudge']['lenient_accuracy_pct']}%)")
    _log(f"  Strict delta:  {summary['nudge_marginal_value']['strict_delta_pp']} pp")
    _log(f"  Lenient delta: {summary['nudge_marginal_value']['lenient_delta_pp']} pp")

    # Step 5: comparison table
    table_path = OUT_DIR / "table_nudge_ablation.csv"
    write_comparison_table(summary, table_path)
    _log(f"  Saved → {table_path}")

    # Step 6: figure
    _log("Step 6: generating figure…")
    make_figure(summary, OUT_DIR / "fig_nudge_ablation")

    # Step 7: per-sample detail
    _log("Step 7: writing per-sample detail table…")
    per_sample_path = OUT_DIR / "table_per_sample.csv"
    write_per_sample_table(states, lenient_results, per_sample_path)
    _log(f"  Saved → {per_sample_path}")

    _log("Done. All outputs in: " + str(OUT_DIR))


if __name__ == "__main__":
    main()
