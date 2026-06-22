"""
Single-stage DSGym evaluation of LAMBDA, in-process (no Gradio).

Features
--------
* Per-task checkpointing  — results are saved after every sample; resume a
  killed run by re-running the same command (already-finished samples are
  skipped automatically).
* Hard per-task timeout   — a background thread enforces TASK_TIMEOUT_SEC;
  timed-out tasks are logged as errors and the run continues.
* Informative console output — per-task summary line shows step count, final
  answer, ground truth, and strict-match result.  Verbose LAMBDA internals
  are suppressed from the summary view (they still go to stderr).

Run:
    python -u scripts/main.py

Environment variables (all optional):
    EVAL_LIMIT            max tasks per mode (0 = all)
    QUESTION_TYPE_FILTER  comma-separated question types to keep
    NUDGE_MODES           comma-separated modes, e.g. A,B
    RUN_NAME              prefix for output files
    RUN_DIR               subfolder inside RESULTS_DIR
    RESULTS_DIR           root output directory
    TASK_TIMEOUT_SEC      hard per-task wall-clock timeout (default 360)
"""
import concurrent.futures
import io
import json
import os
import sys
import time
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime
from pathlib import Path

os.environ["PYTHONUNBUFFERED"] = "1"

# ── coloured / structured console helpers ───────────────────────────────────
_COL = {
    "reset":  "\033[0m",
    "bold":   "\033[1m",
    "green":  "\033[32m",
    "yellow": "\033[33m",
    "red":    "\033[31m",
    "cyan":   "\033[36m",
    "gray":   "\033[90m",
}

def _c(text: str, *codes: str) -> str:
    prefix = "".join(_COL.get(c, "") for c in codes)
    return f"{prefix}{text}{_COL['reset']}"

def log(msg: str) -> None:
    print(msg, flush=True)

def task_banner(idx: int, total: int, mode: str, sample_id: str) -> None:
    bar = "─" * 72
    print(f"\n{bar}", flush=True)
    print(
        _c(f"  Task {idx+1}/{total}", "bold", "cyan") +
        f"  mode={_c(mode, 'bold')}  id={_c(sample_id, 'gray')}",
        flush=True,
    )
    print(bar, flush=True)

def task_summary(
    idx: int,
    total: int,
    mode: str,
    sample_id: str,
    n_steps: int,
    final_answer: str,
    ground_truth: str,
    strict: bool,
    elapsed: float,
    outcome: str,
    timed_out: bool = False,
) -> None:
    status = _c("TIMEOUT", "bold", "red") if timed_out else (
        _c("✓ CORRECT", "bold", "green") if strict else _c("✗ wrong", "bold", "red")
    )
    gt_short   = (ground_truth or "")[:60]
    ans_short  = (final_answer or "")[:60]
    print(
        f"\n  {_c('RESULT', 'bold')} [{idx+1}/{total}] mode={mode}  {status}  "
        f"steps={n_steps}  outcome={_c(outcome or '?', 'yellow')}  "
        f"elapsed={elapsed:.1f}s",
        flush=True,
    )
    print(f"  GT    : {_c(gt_short, 'gray')}", flush=True)
    print(f"  Answer: {_c(ans_short, 'cyan')}", flush=True)

def mode_summary(mode: str, results_so_far: list) -> None:
    n = len(results_so_far)
    if n == 0:
        return
    strict_n = sum(
        1 for r in results_so_far
        if float((r.get("metrics") or {})
                 .get("exact_match", {})
                 .get("score", 0) or 0) >= 1.0
    )
    timeout_n = sum(1 for r in results_so_far if r.get("_timed_out"))
    print(
        f"\n{'═'*72}\n"
        f"  {_c(f'MODE {mode} PROGRESS', 'bold', 'cyan')}"
        f"  {strict_n}/{n} strict ({100*strict_n//n if n else 0}%)"
        f"  timeouts={timeout_n}\n"
        f"{'═'*72}\n",
        flush=True,
    )

# ── imports ──────────────────────────────────────────────────────────────────
log("[main] starting")
from dsgym.datasets import DatasetRegistry
log("[main] DatasetRegistry imported")
from dsgym.eval import Evaluator, EvaluationConfig
log("[main] Evaluator imported")
from lambda_dsgym_wrapper import LambdaDSGymAgent
log("[main] wrapper imported")

# ── config ───────────────────────────────────────────────────────────────────
DATASET_NAME         = "qrdata"
LIMIT                = int(os.environ.get("EVAL_LIMIT", "50"))
RESULTS_ROOT         = os.environ.get("RESULTS_DIR", "./evaluation_results")
RUN_NAME             = os.environ.get("RUN_NAME", f"{DATASET_NAME}_lambda_inproc")
RUN_DIR              = os.environ.get("RUN_DIR", "").strip()
TASK_TIMEOUT_SEC     = int(os.environ.get("TASK_TIMEOUT_SEC", "360"))
QUESTION_TYPE_FILTER = [
    q.strip() for q in os.environ.get("QUESTION_TYPE_FILTER", "").split(",") if q.strip()
]
NUDGE_MODES = [m.strip() for m in os.environ.get("NUDGE_MODES", "A,B").split(",") if m.strip()]

if not RUN_DIR:
    RUN_DIR = datetime.now().strftime("run_%Y%m%d_%H%M%S")

OUTPUT_DIR = Path(RESULTS_ROOT) / RUN_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "figures").mkdir(exist_ok=True)
(OUTPUT_DIR / "tables").mkdir(exist_ok=True)

def normalized_mode(mode: str) -> str:
    m = {"targeted": "A", "generic": "B", "none": "B"}.get(mode, mode)
    if m not in {"A", "B"}:
        raise ValueError(f"Unsupported nudge mode: {mode}")
    return m

# ── helpers ───────────────────────────────────────────────────────────────────
def _strict(result_dict: dict) -> bool:
    try:
        return float(
            (result_dict.get("metrics") or {})
            .get("exact_match", {})
            .get("score", 0) or 0
        ) >= 1.0
    except (TypeError, ValueError):
        return False

def _drift_of(agent: LambdaDSGymAgent, cache_idx: int) -> dict:
    try:
        return agent._drift_cache[cache_idx]["drift"]
    except (IndexError, KeyError, TypeError):
        return {}

def _enrich(row: dict, drift: dict) -> dict:
    """Attach drift fields to a saved result row (mutates in-place)."""
    meta = row.get("metadata") or {}
    if not isinstance(meta, dict):
        meta = {}
    meta["drift"] = drift
    row["metadata"] = meta
    for key in ("original_prompt", "nudge_mode", "step_history",
                 "final_answer", "nudge_count", "total_runs", "outcome"):
        row[key] = drift.get(key)
    return row

def _checkpoint_path(mode: str) -> Path:
    return OUTPUT_DIR / f"{RUN_NAME}_{mode.lower()}_checkpoint.json"

def _load_checkpoint(mode: str) -> list:
    p = _checkpoint_path(mode)
    if p.exists():
        try:
            with p.open() as f:
                data = json.load(f)
            log(f"[main] checkpoint loaded: {len(data)} completed task(s) for mode {mode}")
            return data
        except Exception as e:
            log(f"[main] WARNING: could not read checkpoint ({e}); starting fresh")
    return []

def _save_checkpoint(mode: str, rows: list) -> None:
    with _checkpoint_path(mode).open("w") as f:
        json.dump(rows, f, indent=2, default=str)

# ── dataset ───────────────────────────────────────────────────────────────────
log(f"[main] output folder: {OUTPUT_DIR}")
log(f"[main] loading dataset {DATASET_NAME}")
dataset = DatasetRegistry.load(DATASET_NAME)
load_limit = None if QUESTION_TYPE_FILTER else (LIMIT if LIMIT > 0 else None)
samples = dataset.load(limit=load_limit)

if QUESTION_TYPE_FILTER:
    before = len(samples)
    samples = [
        s for s in samples
        if (s.get("extra_info") or {}).get("question_type") in QUESTION_TYPE_FILTER
    ]
    log(f"[main] filtered by question_type={QUESTION_TYPE_FILTER} ({before} -> {len(samples)} sample(s))")

if QUESTION_TYPE_FILTER and LIMIT > 0:
    samples = samples[:LIMIT]

log(f"[main] loaded {len(samples)} sample(s)")

evaluator = Evaluator(protocol="multi_turn", dataset=dataset, parallel_workers=1)

# ── per-mode evaluation loop ──────────────────────────────────────────────────
for raw_mode in NUDGE_MODES:
    mode          = normalized_mode(raw_mode)
    run_name_mode = f"{RUN_NAME}_{mode.lower()}"

    # ── resume: find already-completed sample_ids ──────────────────────────
    completed_rows    = _load_checkpoint(mode)
    completed_ids     = {r["sample_id"] for r in completed_rows if "sample_id" in r}
    remaining_samples = [
        s for s in samples
        if evaluator._evaluate_single_sample.__func__  # keep evaluator warm
        or True
    ]
    # Build sample_id the same way the evaluator does so we can match.
    from dsgym.eval.utils import extract_sample_info
    def _sid(s):
        info = extract_sample_info(s)
        return f"{info['dataset_name']}_{info['metadata_id']}_{info['query_id']}"

    remaining_samples = [s for s in samples if _sid(s) not in completed_ids]

    skipped = len(samples) - len(remaining_samples)
    if skipped:
        log(f"[main] mode {mode}: resuming — skipping {skipped} already-done task(s), {len(remaining_samples)} remaining")
    else:
        log(f"[main] mode {mode}: starting fresh — {len(remaining_samples)} task(s)")

    if not remaining_samples:
        log(f"[main] mode {mode}: all tasks already complete, skipping")
        mode_summary(mode, completed_rows)
        continue

    # ── fresh agent for this mode ─────────────────────────────────────────
    log(f"[main] constructing agent (nudge_mode={mode})")
    agent = LambdaDSGymAgent()
    agent.set_trial_config(trial_id=0, nudge_mode=mode)

    config = EvaluationConfig(
        model_name="lambda",
        backend_type="lambda_inproc",
        dataset_name=DATASET_NAME,
        output_dir=str(OUTPUT_DIR),
        run_name=run_name_mode,
    )

    all_rows = list(completed_rows)  # start with any already-done rows

    for task_idx_global, sample in enumerate(remaining_samples):
        sid        = _sid(sample)
        abs_idx    = skipped + task_idx_global
        task_banner(abs_idx, len(samples), mode, sid)

        t0       = time.time()
        timed_out = False
        result_row: dict = {}

        # ── run with hard thread timeout ──────────────────────────────────
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(evaluator._evaluate_single_sample, agent, sample)
            try:
                # suppress LAMBDA's noisy stdout inside the thread is not
                # straightforward — we print a clean summary after instead.
                eval_result = fut.result(timeout=TASK_TIMEOUT_SEC)
                result_row  = eval_result.to_dict()
            except concurrent.futures.TimeoutError:
                timed_out = True
                fut.cancel()
                log(f"[main] ⚠ TIMEOUT after {TASK_TIMEOUT_SEC}s — task {sid} skipped")
                # Build a minimal error row so the checkpoint stays intact.
                from dsgym.eval.utils import EvaluationResult, extract_sample_info
                info = extract_sample_info(sample)
                result_row = EvaluationResult(
                    sample_id=sid,
                    dataset_name=info.get("dataset_name", ""),
                    query=info.get("query", ""),
                    ground_truth=info.get("ground_truth"),
                    success=False,
                    error_info={
                        "error_type": "TimeoutError",
                        "error_message": f"Exceeded {TASK_TIMEOUT_SEC}s",
                        "error_category": "TIMEOUT",
                    },
                ).to_dict()
                result_row["_timed_out"] = True
                # Rebuild agent after timeout (kernel may be wedged).
                log("[main] rebuilding agent after timeout")
                try:
                    agent = LambdaDSGymAgent()
                    agent.set_trial_config(trial_id=0, nudge_mode=mode)
                except Exception as rebuild_err:
                    log(f"[main] WARNING: agent rebuild failed: {rebuild_err}")
            except Exception as exc:
                log(f"[main] ✗ task error: {type(exc).__name__}: {exc}")
                from dsgym.eval.utils import EvaluationResult, extract_sample_info
                info = extract_sample_info(sample)
                result_row = EvaluationResult(
                    sample_id=sid,
                    dataset_name=info.get("dataset_name", ""),
                    query=info.get("query", ""),
                    ground_truth=info.get("ground_truth"),
                    success=False,
                    error_info={
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                        "error_category": "AGENT_ERROR",
                    },
                ).to_dict()

        elapsed = time.time() - t0

        # ── attach drift metadata ─────────────────────────────────────────
        cache_idx = len(all_rows)  # approximate; exact if no skipped tasks
        drift     = _drift_of(agent, len(agent._drift_cache) - 1) if not timed_out else {}
        _enrich(result_row, drift)

        all_rows.append(result_row)

        # ── per-task summary printout ─────────────────────────────────────
        drift_data   = result_row.get("metadata", {}).get("drift") or {}
        step_history = drift_data.get("step_history") or []
        final_answer = str(drift_data.get("final_answer") or result_row.get("prediction") or "")
        ground_truth = str(result_row.get("ground_truth") or "")
        n_steps      = len(step_history)
        strict       = _strict(result_row)
        outcome      = str(drift_data.get("outcome") or ("correct" if strict else "wrong"))

        task_summary(
            abs_idx, len(samples), mode, sid,
            n_steps, final_answer, ground_truth,
            strict, elapsed, outcome, timed_out,
        )

        # ── checkpoint after every task ──────────────────────────────────
        _save_checkpoint(mode, all_rows)

    # ── write final results file (same format as before) ─────────────────
    results_path = OUTPUT_DIR / f"{run_name_mode}_results.json"
    with results_path.open("w") as f:
        json.dump(all_rows, f, indent=2, default=str)
    log(f"[main] results written: {results_path}")

    # ── compute + display mode-level metrics ──────────────────────────────
    mode_summary(mode, all_rows)
    strict_n = sum(1 for r in all_rows if _strict(r))
    n        = len(all_rows)
    log(
        f"[main] DSGym strict score ({mode}): "
        f"{strict_n/n:.2f} ({strict_n}/{n})"
    )

log(f"\n[main] All modes complete. Results under: {OUTPUT_DIR}")
log("[main] Next step: python scripts/judge.py  (re-grades failures with GPT-5.4)")