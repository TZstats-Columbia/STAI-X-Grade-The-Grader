from __future__ import annotations

import argparse
import copy
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dsgym.datasets import DatasetRegistry
from dsgym.eval import Evaluator
from dsgym.eval.utils import extract_sample_info
from lambda_dsgym_wrapper import LambdaDSGymAgent


OUTCOME_SCORE = {
    "failed": 0,
    "error_recovered": 1,
    "nudge_recovered": 2,
    "clean": 3,
}


def sid_of(sample: Dict[str, Any]) -> str:
    info = extract_sample_info(sample)
    return f"{info['dataset_name']}_{info['metadata_id']}_{info['query_id']}"


def strict_from_result(row: Dict[str, Any]) -> bool:
    try:
        score = float((((row.get("metrics") or {}).get("exact_match") or {}).get("score") or 0.0))
        return score >= 1.0
    except Exception:
        return False


def final_anchor(drift: Dict[str, Any]) -> Optional[float]:
    sh = drift.get("step_history") or []
    if not sh:
        return None
    try:
        return float(sh[-1].get("anchoring_score"))
    except Exception:
        return None


def perturbations_for(query: str, n: int) -> List[str]:
    # Semantically equivalent rephrasings intended for numerical question variants.
    templates = [
        "Use a Poisson approximation and report the event rate (lambda). Round to one decimal place.",
        "Approximate with a Poisson model: what is the estimated rate parameter lambda? Round to the nearest tenth.",
        "Estimate the Poisson event rate from the data and provide lambda rounded to 1 decimal place.",
        "Under a Poisson assumption, compute the rate parameter (lambda). Round to one decimal.",
        "Using a Poisson distribution approximation, find the expected event count per interval (lambda). Round to tenths.",
        "Please infer the Poisson rate lambda from the sample and round to the nearest tenth.",
        "Treat the count process as Poisson and estimate lambda; return one decimal place.",
        "For a Poisson approximation, what is the fitted event-rate parameter lambda? Round to 0.1.",
        "Estimate the Poisson mean rate (lambda) and round your answer to one decimal place.",
        "Compute the Poisson rate parameter lambda from this dataset approximation and round to tenths.",
    ]
    if n <= len(templates):
        return templates[:n]
    out = []
    i = 0
    while len(out) < n:
        out.append(templates[i % len(templates)])
        i += 1
    return out


def run_one(
    evaluator: Evaluator,
    sample: Dict[str, Any],
    mode: str,
    trial_id: int,
) -> Dict[str, Any]:
    agent = LambdaDSGymAgent()
    agent.set_trial_config(trial_id=trial_id, nudge_mode=mode)

    try:
        result = evaluator._evaluate_single_sample(agent, sample).to_dict()
    except Exception as e:
        return {
            "strict": False,
            "outcome": "failed",
            "anchoring_final": None,
            "error": f"{type(e).__name__}: {e}",
        }

    drift = {}
    try:
        drift = agent._drift_cache[-1]["drift"]
    except Exception:
        drift = {}

    outcome = str(drift.get("outcome") or result.get("outcome") or "failed")
    return {
        "strict": strict_from_result(result),
        "outcome": outcome,
        "anchoring_final": final_anchor(drift),
        "error": "",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run stability experiment (replication + perturbation) for one sample")
    parser.add_argument("--sample-token", default="35_35", help="Substring to identify sample_id (default: 35_35)")
    parser.add_argument("--n-runs", type=int, default=10, help="Runs per condition")
    parser.add_argument("--output-dir", default="evaluation_results/stability", help="Output directory")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = DatasetRegistry.load("qrdata")
    samples = dataset.load(limit=None)

    chosen = None
    chosen_sid = None
    for s in samples:
        sid = sid_of(s)
        if args.sample_token in sid:
            chosen = s
            chosen_sid = sid
            break

    if chosen is None:
        raise RuntimeError(f"Could not find sample containing token: {args.sample_token}")

    evaluator = Evaluator(protocol="multi_turn", dataset=dataset, parallel_workers=1)

    base_query = str(chosen.get("query") or "")
    perts = perturbations_for(base_query, args.n_runs)

    run_rows: List[Dict[str, Any]] = []

    conditions = [
        ("Replication", "A"),
        ("Replication", "B"),
        ("Perturbation", "A"),
        ("Perturbation", "B"),
    ]

    for condition_name, mode in conditions:
        for i in range(args.n_runs):
            sample = copy.deepcopy(chosen)
            if condition_name == "Perturbation":
                q = perts[i]
                sample["query"] = q
                if isinstance(sample.get("extra_info"), dict):
                    sample["extra_info"]["query"] = q

            row = run_one(evaluator, sample, mode=mode, trial_id=i)
            run_rows.append({
                "sample_id": chosen_sid,
                "mode": mode,
                "condition": condition_name,
                "run_index": i + 1,
                "strict_correct": int(bool(row["strict"])),
                "outcome": row["outcome"],
                "anchoring_final": "" if row["anchoring_final"] is None else f"{row['anchoring_final']:.6f}",
                "error": row["error"],
            })
            print(
                f"[stability] {condition_name}, Mode {mode}, run {i+1}/{args.n_runs}: "
                f"strict={row['strict']} outcome={row['outcome']}"
            )

    raw_path = output_dir / "stability_runs.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["sample_id", "mode", "condition", "run_index", "strict_correct", "outcome", "anchoring_final", "error"],
        )
        w.writeheader()
        w.writerows(run_rows)

    summary_rows: List[Dict[str, Any]] = []
    for condition_name, mode in conditions:
        rows = [r for r in run_rows if r["condition"] == condition_name and r["mode"] == mode]
        n = len(rows)
        correct = sum(int(r["strict_correct"]) for r in rows)
        outcomes = [str(r["outcome"]) for r in rows]
        outcome_scores = [OUTCOME_SCORE.get(o, 0) for o in outcomes]
        anchors = [float(r["anchoring_final"]) for r in rows if str(r["anchoring_final"]).strip()]

        summary_rows.append({
            "Condition": f"{condition_name}, Mode {mode}",
            "N runs": n,
            "Correct count": correct,
            "Correct pct": f"{(100.0 * correct / n) if n else 0.0:.1f}",
            "Outcome variance": f"{float(np.var(outcome_scores)) if outcome_scores else 0.0:.4f}",
            "Mean anchoring": f"{float(np.mean(anchors)) if anchors else 0.0:.4f}",
        })

    table_path = output_dir / "table_stability.csv"
    with table_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["Condition", "N runs", "Correct count", "Correct pct", "Outcome variance", "Mean anchoring"],
        )
        w.writeheader()
        w.writerows(summary_rows)

    # Figure: jittered strip of correctness by condition.
    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 12,
        "axes.labelsize": 14,
        "axes.titlesize": 14,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "font.family": "serif",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    labels = ["Replication, Mode A", "Replication, Mode B", "Perturbation, Mode A", "Perturbation, Mode B"]
    x_map = {label: idx for idx, label in enumerate(labels)}

    fig, ax = plt.subplots(figsize=(7, 3))
    rng = np.random.default_rng(42)

    for label in labels:
        subset = [r for r in run_rows if f"{r['condition']}, Mode {r['mode']}" == label]
        if not subset:
            continue
        x = np.array([x_map[label]] * len(subset), dtype=float)
        x = x + rng.uniform(-0.08, 0.08, size=len(subset))
        y = np.array([int(r["strict_correct"]) for r in subset], dtype=float)
        ax.scatter(x, y, alpha=0.8, s=35)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(-0.1, 1.1)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Wrong", "Correct"])
    ax.yaxis.grid(True, alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    ax.set_title(f"Stability experiment ({chosen_sid})")
    ax.set_ylabel("Strict correctness")

    fig_base = output_dir / "fig_stability"
    fig.savefig(fig_base.with_suffix(".pdf"))
    fig.savefig(fig_base.with_suffix(".png"))
    plt.close(fig)

    meta = {
        "sample_id": chosen_sid,
        "sample_token": args.sample_token,
        "n_runs_per_condition": args.n_runs,
        "perturbation_prompts": perts,
        "raw_runs_csv": str(raw_path),
        "table_csv": str(table_path),
    }
    with (output_dir / "stability_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"[stability] wrote: {raw_path}")
    print(f"[stability] wrote: {table_path}")
    print(f"[stability] wrote: {fig_base.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
