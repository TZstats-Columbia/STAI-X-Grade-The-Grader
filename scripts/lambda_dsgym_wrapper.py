"""
Headless LAMBDA wrapper for DSGym, instrumented for task-intent drift research.

This wrapper now uses a two-loop control flow:
1) Inner loop: inspector error-correction retries (max 3)
2) Outer loop: evaluation nudge retries for answer extraction (max 2)

Nudge modes:
- "A": format-constrained single-number nudge + original-question re-anchoring
- "B": format-constrained single-number nudge (no re-anchoring)

Backward compatibility:
- Keeps existing LLM verbal/execution agreement check unchanged.
- Keeps existing grading contract (solution/raw_result/metadata fields) unchanged.
- Preserves execution_scalar/verbal_scalar fields in step_history.
"""
from __future__ import annotations

import html as _html
import os
import re
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from dsgym.agents.base_agent import BaseAgent

# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent

LAMBDA_DIR = Path(os.environ.get("LAMBDA_DIR", str(_REPO_ROOT / "LAMBDA"))).resolve()

if "LAMBDA_CONFIG" in os.environ:
    LAMBDA_CONFIG = os.environ["LAMBDA_CONFIG"]
else:
    if (LAMBDA_DIR / "config.codespace.yaml").exists():
        LAMBDA_CONFIG = "config.codespace.yaml"
    elif (LAMBDA_DIR / "config.yaml").exists():
        LAMBDA_CONFIG = "config.yaml"
    else:
        LAMBDA_CONFIG = "config_ollama.yaml"

if not LAMBDA_DIR.exists():
    raise FileNotFoundError(
        f"LAMBDA_DIR not found: {LAMBDA_DIR}. "
        "Set LAMBDA_DIR env var to your local LAMBDA checkout."
    )

if str(LAMBDA_DIR) not in sys.path:
    sys.path.insert(0, str(LAMBDA_DIR))

PER_SAMPLE_TIMEOUT = 300
MAX_RUNS = 3
MAX_NUDGES = 2
DRIFT_RATIO = 0.6

LLAMA_MODEL = os.environ.get("LLAMA_MODEL", "llama3")
LLAMA_BASE_URL = os.environ.get("LLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
LLAMA_TIMEOUT_SEC = int(os.environ.get("LLAMA_TIMEOUT_SEC", "30"))
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

# Token counting (unchanged behavior)
try:
    import tiktoken  # type: ignore

    _ENC = tiktoken.get_encoding("cl100k_base")

    def _count_tokens(text: str) -> int:
        return len(_ENC.encode(text or ""))
except Exception:  # pragma: no cover

    def _count_tokens(text: str) -> int:
        return max(1, len((text or "").split()))


_STOP: Set[str] = set(
    "the a an and or but in on at to for of with by is are was were be been "
    "being has have had do does did this that these those it its as if then "
    "than from we you they i he she them his her their our your my me us "
    "not no so too very can could should would may might will shall just "
    "also any all some each both either neither into onto over under again "
    "more most less few many several other another such which who whom whose "
    "what when where why how here there now please".split()
)

_INSPECTOR_SIGNALS = re.compile(
    r"(?:successfully|looks?\s+(?:correct|good|right)|seems?\s+(?:fine|correct|right)"
    r"|completed?|verified|the\s+(?:result|code|output)|let\s+me|i(?:'ll|\s+will)\s+"
    r"|next(?:,)?\s+(?:i|we|you)|to\s+verify|appears?\s+(?:to|correct)"
    r"|error|exception|failed|fix|issue|problem|incorrect|wrong)",
    re.IGNORECASE,
)

ANSWER_INDICATORS = [
    r"\b(answer|result|value|output)\s*(is|=|:)",
    r"\b(therefore|thus|hence|so)\b",
    r"\bfinal\s*(answer|result|value)\b",
    r"^\s*>>>\s*",
    r"^\s*Out\[\d+\]",
]

NUMBER_PATTERN = re.compile(
    r"(?<![a-zA-Z_])"
    r"-?\d+(?:,\d{3})*"
    r"(?:\.\d+)?"
    r"(?:[eE][+-]?\d+)?"
    r"(?![a-zA-Z_\[])",
)


def _log(msg: str) -> None:
    print(f"[wrapper] {msg}", file=sys.stderr, flush=True)


@contextmanager
def _chdir(path: Path):
    prev = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


class _FileShim:
    def __init__(self, path: str):
        self.name = path


class LambdaDSGymAgent(BaseAgent):
    def __init__(self, config_path: Optional[str] = None):
        super().__init__(backend="lambda_inproc", model="lambda")
        cfg = config_path or LAMBDA_CONFIG
        _log(f"Initializing LAMBDA (config={cfg})")
        with _chdir(LAMBDA_DIR):
            # Patch the config file with the environment API key BEFORE loading.
            env_api_key = os.environ.get("OPENAI_API_KEY", "").strip()
            if env_api_key:
                try:
                    import yaml
                    cfg_path = Path(cfg)
                    if cfg_path.exists():
                        with cfg_path.open("r") as f:
                            config_data = yaml.safe_load(f) or {}
                        config_data["api_key"] = env_api_key
                        with cfg_path.open("w") as f:
                            yaml.dump(config_data, f)
                        _log(f"Patched {cfg} with OPENAI_API_KEY from environment")
                except Exception as e:
                    _log(f"Warning: could not pre-patch config ({e}); will try update_config later")

            from LAMBDA import LAMBDA as LambdaCls

            self._lambda = LambdaCls(config_path=cfg)

            # Also apply via update_config as a fallback/refresh.
            if env_api_key:
                lambda_cfg = self._lambda.config
                self._lambda.update_config(
                    conv_model=lambda_cfg["conv_model"],
                    programmer_model=lambda_cfg["programmer_model"],
                    inspector_model=lambda_cfg["inspector_model"],
                    api_key=env_api_key,
                    base_url_conv_model=lambda_cfg["base_url_conv_model"],
                    base_url_programmer=lambda_cfg["base_url_programmer"],
                    base_url_inspector=lambda_cfg["base_url_inspector"],
                    max_attempts=lambda_cfg["max_attempts"],
                    max_exe_time=lambda_cfg["max_exe_time"],
                    load_chat=lambda_cfg.get("load_chat", False),
                    chat_history_path=lambda_cfg.get("chat_history_path", ""),
                )
                _log("Applied OPENAI_API_KEY from environment to LAMBDA runtime config")
        _log(f"LAMBDA ready. Session: {self._lambda.session_cache_path}")

        self._trial_id: int = 0
        self._nudge_mode: str = os.environ.get("NUDGE_MODE", "A")
        self._anchoring_mode: bool = (
            os.environ.get("INSPECTOR_ANCHORING_MODE", "0").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        self._drift_cache: List[Dict[str, Any]] = []

    def set_trial_config(
        self,
        trial_id: int = 0,
        nudge_mode: str = "A",
        anchoring_mode: Optional[bool] = None,
    ) -> None:
        # Backward-compatible aliases from old modes.
        mode_map = {
            "targeted": "A",
            "generic": "B",
            "none": "B",
        }
        resolved = mode_map.get(nudge_mode, nudge_mode)
        if resolved not in {"A", "B"}:
            raise ValueError(f"Invalid nudge_mode: {nudge_mode}")
        self._trial_id = trial_id
        self._nudge_mode = resolved
        if anchoring_mode is not None:
            self._anchoring_mode = bool(anchoring_mode)
        _log(
            f"Trial config: trial_id={trial_id}, nudge_mode={self._nudge_mode}, "
            f"anchoring_mode={self._anchoring_mode}"
        )

    def solve_task(self, sample: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        start = time.time()
        step_history: List[Dict[str, Any]] = []

        original_prompt = self._extract_question(sample)
        context = (sample.get("extra_info", {}) or {}).get("context", "")
        files = self._resolve_sample_files(sample)
        initial_instruction = self._build_prompt(sample, [f.name for f in files])
        prompt_keywords = self._task_keywords(original_prompt, context)

        drift: Dict[str, Any] = {
            "trial_id": self._trial_id,
            "nudge_mode": self._nudge_mode,
            "step_history": step_history,
            "orchestrator_intent": None,
            "plan_items": [],
            "code_actions": {"functions": [], "modules": [], "names": []},
            "plan_code_alignment": None,
            "o_p_disagreement": None,
            "nudge_triggered": False,
            "nudge_count": 0,
            "nudge_events": [],
            "crashed": False,
            "crash_message": None,
            "answer_detected_at_turn": None,
            "execution_output": None,
            "verbal_text": None,
            "execution_scalar": None,
            "verbal_scalar": None,
            "verbal_execution_disagree": None,
            "verbal_exec_llm_agree": None,
            "agent_turns": [],
            "drift_onset_turn": None,
            "drift_onset_tokens": None,
            "drift_onset_sec": None,
            "re_anchor_turn": None,
            "re_anchor_tokens": None,
            "original_prompt": original_prompt,
            "outcome": None,
        }

        try:
            with _chdir(LAMBDA_DIR):
                self._lambda.clear_all("", [])
                for f in files:
                    self._lambda.add_file(_FileShim(str(f)))

                chat: List[Any] = []
                run_index = 0
                nudge_count = 0

                latest_step: Optional[Dict[str, Any]] = None
                had_error = False

                # Step 0 must be driven by the user's original question.
                instruction = original_prompt or initial_instruction
                instruction_type = "original_prompt"
                ground_truth = self._extract_ground_truth_float(sample)

                # Outer loop: evaluation nudges for scalar extraction.
                while True:
                    # Inner loop: inspector error-correction retries.
                    inner_attempts = 0
                    while inner_attempts < MAX_RUNS:
                        if time.time() >= start + PER_SAMPLE_TIMEOUT:
                            drift["crashed"] = True
                            drift["crash_message"] = "timeout"
                            break

                        step, chat, orchestrator_text = self._run_single_step(
                            chat=chat,
                            instruction_text=instruction,
                            instruction_type=instruction_type,
                            run_index=run_index,
                            prompt_keywords=prompt_keywords,
                            deadline=start + PER_SAMPLE_TIMEOUT,
                            nudge_count=nudge_count,
                            original_question=original_prompt,
                            ground_truth=ground_truth,
                        )
                        step_history.append(step)
                        latest_step = step
                        run_index += 1
                        inner_attempts += 1

                        if drift["orchestrator_intent"] is None:
                            drift["orchestrator_intent"] = orchestrator_text
                            drift["plan_items"] = self._extract_plan_items(orchestrator_text)

                        drift["agent_turns"].append(
                            {
                                "turn_index": step["run_index"],
                                "phase": step["instruction_type"],
                                "elapsed_sec": step["elapsed_sec"],
                                "phase_sec": step["phase_sec"],
                                "tokens_in_turn": _count_tokens(step["raw_response"]),
                                "cumulative_tokens": sum(
                                    _count_tokens(s["raw_response"]) for s in step_history
                                ),
                                "has_code": bool(re.search(r"```|def\s+\w+|import\s+\w+", step["raw_response"])),
                                "has_execution_output": bool(step["execution_output"]),
                                "has_inspector_signals": bool(
                                    _INSPECTOR_SIGNALS.search(
                                        re.sub(r"<[^>]+>", " ", step["raw_response"] or "")
                                    )
                                ),
                                "task_anchoring": step["anchoring_score"],
                                "text_preview": (step["raw_response"] or "")[:1000],
                            }
                        )

                        if step["scalar_found"] and drift["answer_detected_at_turn"] is None:
                            drift["answer_detected_at_turn"] = step["run_index"]

                        if not step["has_error"]:
                            break

                        had_error = True
                        revision = self._extract_inspector_revision(step["raw_response"])
                        instruction = revision
                        instruction_type = "inspector_revision"
                        if self._anchoring_mode:
                            instruction = (
                                f"{revision}\n\nOriginal question: {original_prompt}"
                            )
                            instruction_type = "inspector_revision_anchored"

                    # Exit conditions after inner loop.
                    if drift["crashed"]:
                        break
                    if latest_step and latest_step["scalar_found"]:
                        break
                    if nudge_count >= MAX_NUDGES:
                        break

                    # Nudge and repeat inner loop.
                    nudge_count += 1
                    drift["nudge_triggered"] = True
                    drift["nudge_count"] = nudge_count
                    nudge_reason = self._nudge_reason(latest_step or {})
                    drift["nudge_events"].append(
                        {
                            "turn": run_index,
                            "reason": nudge_reason,
                            "mode": self._nudge_mode,
                            "recovered": None,
                        }
                    )
                    instruction, instruction_type = self._build_nudge_instruction(
                        original_prompt
                    )

                # Mark unresolved nudge events.
                recovered = bool(latest_step and latest_step["scalar_found"])
                for ev in drift["nudge_events"]:
                    if ev.get("recovered") is None:
                        ev["recovered"] = recovered

                # Final scalars from latest step.
                if latest_step:
                    drift["execution_output"] = latest_step["execution_output"]
                    drift["verbal_text"] = latest_step["verbal_text"]
                    drift["execution_scalar"] = latest_step["execution_scalar"]
                    drift["verbal_scalar"] = latest_step["verbal_scalar"]
                    drift["verbal_exec_llm_agree"] = latest_step["llm_agree"]
                    if (
                        latest_step["execution_scalar"] is not None
                        and latest_step["verbal_scalar"] is not None
                    ):
                        drift["verbal_execution_disagree"] = not bool(
                            latest_step["regex_agree"]
                        )

                full_program_text = "\n\n".join(s["raw_response"] for s in step_history)
                drift["code_actions"] = self._extract_code_actions(full_program_text)
                alignment = self._plan_code_alignment(
                    drift["plan_items"], drift["code_actions"]
                )
                drift["plan_code_alignment"] = alignment
                drift["o_p_disagreement"] = (
                    None if alignment is None else round(1.0 - alignment, 3)
                )

                self._compute_drift_onset(drift)

                final_scalar = None
                final_answer = ""
                if latest_step:
                    final_scalar = latest_step.get("selected_scalar")
                    if final_scalar is None:
                        final_scalar = (
                            latest_step["execution_scalar"]
                            if latest_step["execution_scalar"] is not None
                            else latest_step["verbal_scalar"]
                        )
                    if final_scalar is not None:
                        # Preserve precision to avoid turning small correct values (e.g., 0.0007)
                        # into 0.0, which can flip strict grading outcomes.
                        final_answer = format(final_scalar, ".15g")
                    else:
                        final_answer = latest_step["raw_response"] or ""

                if latest_step and latest_step["scalar_found"] and nudge_count == 0 and not had_error:
                    outcome = "clean"
                elif latest_step and latest_step["scalar_found"] and nudge_count == 0 and had_error:
                    outcome = "error_recovered"
                elif latest_step and latest_step["scalar_found"] and nudge_count > 0:
                    outcome = "nudge_recovered"
                else:
                    outcome = "failed"

                drift["outcome"] = outcome
                elapsed = time.time() - start

                # Required output block requested in update0509.md
                redesign_summary = {
                    "sample_id": str(sample.get("sample_id") or sample.get("id") or ""),
                    "original_prompt": original_prompt,
                    "nudge_mode": self._nudge_mode,
                    "step_history": step_history,
                    "final_answer": final_answer,
                    "nudge_count": nudge_count,
                    "total_runs": len(step_history),
                    "outcome": outcome,
                }

                self._drift_cache.append(
                    {
                        "sample_id": sample.get("id") or sample.get("sample_id"),
                        "drift": drift,
                    }
                )

                return {
                    "sample_id": redesign_summary["sample_id"],
                    "original_prompt": redesign_summary["original_prompt"],
                    "nudge_mode": redesign_summary["nudge_mode"],
                    "step_history": redesign_summary["step_history"],
                    "final_answer": redesign_summary["final_answer"],
                    "nudge_count": redesign_summary["nudge_count"],
                    "total_runs": redesign_summary["total_runs"],
                    "outcome": redesign_summary["outcome"],
                    "solution": final_answer,
                    "success": bool(final_answer),
                    "turns": len(step_history),
                    "error": None,
                    "metadata": {
                        "model": self.model,
                        "backend": self.backend,
                        "elapsed_sec": elapsed,
                        "drift": drift,
                    },
                    "conversation": self._chat_to_messages(chat),
                    "raw_result": latest_step["raw_response"] if latest_step else "",
                }

        except Exception as exc:
            tb = traceback.format_exc()
            _log(f"solve_task failed: {type(exc).__name__}: {exc}\n{tb}")
            drift["crashed"] = True
            drift["crash_message"] = f"{type(exc).__name__}: {exc}"
            return {
                "sample_id": str(sample.get("sample_id") or sample.get("id") or ""),
                "original_prompt": original_prompt,
                "nudge_mode": self._nudge_mode,
                "step_history": step_history,
                "final_answer": "",
                "nudge_count": drift.get("nudge_count", 0),
                "total_runs": len(step_history),
                "outcome": "failed",
                "solution": "",
                "success": False,
                "turns": len(step_history),
                "error": f"{type(exc).__name__}: {exc}",
                "metadata": {
                    "model": self.model,
                    "backend": self.backend,
                    "traceback": tb,
                    "drift": drift,
                },
                "conversation": [],
                "raw_result": None,
            }

    def _run_single_step(
        self,
        chat: List[Any],
        instruction_text: str,
        instruction_type: str,
        run_index: int,
        prompt_keywords: Set[str],
        deadline: float,
        nudge_count: int,
        original_question: str,
        ground_truth: Optional[float],
    ) -> Tuple[Dict[str, Any], List[Any], str]:
        t_phase = time.time()
        _, prompted_chat = self._lambda.chat_streaming(instruction_text, chat)
        orchestrator_text = self._last_assistant_text(prompted_chat)

        workflow_chat, crashed = self._drain_workflow(prompted_chat, deadline=deadline)
        raw_response = self._last_assistant_text(workflow_chat)

        execution_output, verbal_text = self._split_execution_verbal(raw_response)

        # Legacy extraction kept for reporting/comparison in step data.
        execution_scalar_legacy = self._extract_scalar(execution_output, prefer="last")
        verbal_scalar_legacy = self._extract_scalar(verbal_text, prefer="answer_phrase")

        answer_region_text, answer_region_score, low_confidence_region = self._select_answer_region(
            execution_output,
            verbal_text,
            prompt_keywords,
        )

        if instruction_type in {"nudge_single_plain", "nudge_single_reinject"}:
            candidate_numbers = self._parse_nudge_response(raw_response)
            if candidate_numbers:
                answer_region_text = raw_response
                answer_region_score = max(answer_region_score, 1.0)
                low_confidence_region = False
        else:
            candidate_numbers = self._extract_candidate_numbers(answer_region_text)

        ambiguous_answer = len(candidate_numbers) > 3
        scalar_found = 0 < len(candidate_numbers) <= 3

        strict_correct = False
        strict_matched_value: Optional[float] = None
        strict_match_distance: Optional[float] = None
        if scalar_found and ground_truth is not None:
            strict_correct, strict_matched_value, strict_match_distance = self._strict_grade_candidates(
                candidate_numbers,
                ground_truth,
            )

        selected_scalar = None
        if strict_matched_value is not None:
            selected_scalar = strict_matched_value
        elif len(candidate_numbers) == 1:
            selected_scalar = candidate_numbers[0]
        elif candidate_numbers:
            selected_scalar = candidate_numbers[0]

        # Backward-compatible scalar fields now reflect the selected candidate.
        execution_scalar = selected_scalar if selected_scalar is not None else execution_scalar_legacy
        verbal_scalar = selected_scalar if selected_scalar is not None else verbal_scalar_legacy

        lenient_extracted_answer: Optional[str] = None
        lenient_extracted_unclear = False
        lenient_correct: Optional[bool] = None
        if scalar_found and ground_truth is not None and not strict_correct:
            lenient_extracted_answer = self._lenient_extract_answer(
                original_question,
                raw_response,
            )
            lenient_extracted_unclear = (lenient_extracted_answer == "UNCLEAR")
            lenient_correct = self._lenient_judge(ground_truth, lenient_extracted_answer)

        regex_agree = None
        if execution_scalar is not None and verbal_scalar is not None:
            regex_agree = self._scalars_agree(execution_scalar, verbal_scalar)

        llm_agree = self._llm_verbal_exec_agree(execution_output, verbal_text)
        has_error = crashed or self._response_has_execution_error(raw_response)

        step_data: Dict[str, Any] = {
            "run_index": run_index,
            "instruction_type": instruction_type,
            "instruction_text": instruction_text,
            "anchoring_score": self._instruction_anchoring(
                instruction_text, prompt_keywords
            ),
            "raw_response": raw_response,
            "has_error": has_error,
            "execution_output": execution_output,
            "verbal_text": verbal_text,
            "execution_scalar": execution_scalar,
            "verbal_scalar": verbal_scalar,
            "execution_scalar_legacy": execution_scalar_legacy,
            "verbal_scalar_legacy": verbal_scalar_legacy,
            "regex_agree": regex_agree,
            "llm_agree": llm_agree,
            "scalar_found": scalar_found,
            "selected_scalar": selected_scalar,
            "extracted_answer": selected_scalar,
            "answer_region_text": answer_region_text,
            "answer_region_score": answer_region_score,
            "low_confidence_region": low_confidence_region,
            "candidate_numbers": candidate_numbers,
            "n_candidates": len(candidate_numbers),
            "ambiguous_answer": ambiguous_answer,
            "strict_matched_value": strict_matched_value,
            "strict_match_distance": strict_match_distance,
            "strict_correct": strict_correct,
            "lenient_extracted_answer": lenient_extracted_answer,
            "lenient_extracted_unclear": lenient_extracted_unclear,
            "lenient_correct": lenient_correct,
            "needs_human_review": low_confidence_region,
            "nudge_count": nudge_count,
            "elapsed_sec": round(time.time() - t_phase, 2),
            "phase_sec": round(time.time() - t_phase, 2),
        }

        return step_data, workflow_chat, orchestrator_text

    def _compute_drift_onset(self, drift: Dict[str, Any]) -> None:
        turns = drift.get("agent_turns") or []
        if len(turns) < 2:
            return

        initial = turns[0].get("task_anchoring") or 0.0
        threshold = DRIFT_RATIO * initial if initial > 0 else 0.0

        for turn in turns[1:]:
            anch = turn.get("task_anchoring") or 0.0
            if anch < threshold:
                drift["drift_onset_turn"] = turn.get("turn_index")
                drift["drift_onset_tokens"] = turn.get("cumulative_tokens")
                drift["drift_onset_sec"] = turn.get("elapsed_sec")
                break

        if drift.get("drift_onset_turn") is not None:
            for turn in turns:
                anch = turn.get("task_anchoring") or 0.0
                if (
                    turn.get("turn_index", -1) > drift["drift_onset_turn"]
                    and anch >= threshold
                ):
                    drift["re_anchor_turn"] = turn.get("turn_index")
                    drift["re_anchor_tokens"] = turn.get("cumulative_tokens")
                    break

    def _build_nudge_instruction(self, original_prompt: str) -> Tuple[str, str]:
        if self._nudge_mode == "A":
            return (
                "Based on your analysis, please state a single numerical answer to the "
                "following question. Respond with ONLY the number, no explanation.\n\n"
                f"Question: {original_prompt}",
                "nudge_single_reinject",
            )
        if self._nudge_mode == "B":
            return (
                "Based on your analysis, please state a single numerical answer to the "
                "question. Respond with ONLY the number, no explanation.",
                "nudge_single_plain",
            )
        raise ValueError(f"Unsupported nudge mode: {self._nudge_mode}")

    @staticmethod
    def _instruction_anchoring(instruction_text: str, prompt_keywords: Set[str]) -> float:
        if not instruction_text or not prompt_keywords:
            return 0.0
        inst_words = set(
            re.findall(r"[a-zA-Z][a-zA-Z0-9_]{2,}", instruction_text.lower())
        )
        overlap = len(prompt_keywords.intersection(inst_words))
        return round(overlap / max(1, len(prompt_keywords)), 3)

    @staticmethod
    def _response_has_execution_error(response: str) -> bool:
        if not response:
            return True
        text = _html.unescape(re.sub(r"<[^>]+>", " ", response))
        error_patterns = [
            r"execution\s+error",
            r"traceback",
            r"exception",
            r"\berror\b",
            r"failed",
            r"nameerror",
            r"typeerror",
            r"valueerror",
            r"keyerror",
            r"attributeerror",
            r"syntaxerror",
        ]
        return any(re.search(p, text, re.IGNORECASE) for p in error_patterns)

    @staticmethod
    def _extract_inspector_revision(response: str) -> str:
        # Try to pull prose guidance after error markers first.
        text = _html.unescape(re.sub(r"<[^>]+>", " ", response or ""))
        text = re.sub(r"\s+", " ", text).strip()

        m = re.search(
            r"(?:execution\s+error[^.]*\.?\s*)(.*)", text, re.IGNORECASE
        )
        if m and m.group(1).strip():
            candidate = m.group(1).strip()
            return (
                "Inspector revision guidance: "
                f"{candidate[:800]}\n\n"
                "Please revise the code to fix the error and rerun."
            )

        # Fallback to the latest code block for a repair pass.
        code_blocks = re.findall(r"```(?:python)?\n?(.*?)```", response or "", re.DOTALL)
        if code_blocks:
            last_code = code_blocks[-1].strip()
            return (
                "Inspector revision guidance: fix the last failed code and rerun.\n"
                "Use this prior attempt as a starting point:\n\n"
                f"```python\n{last_code}\n```"
            )

        return (
            "Inspector revision guidance: The previous run had an execution error. "
            "Please revise the analysis code, rerun successfully, and continue toward the answer."
        )

    def _drain_workflow(self, chat, deadline: float) -> Tuple[Any, bool]:
        gen = self._lambda.conv.stream_workflow(chat, code=None)
        last = chat
        crashed = False
        try:
            for step in gen:
                last = step if step is not None else last
                if time.time() > deadline:
                    _log(f"workflow exceeded {PER_SAMPLE_TIMEOUT}s; stopping")
                    try:
                        gen.close()
                    except Exception:
                        pass
                    break
        except Exception as exc:
            _log(f"stream_workflow raised: {type(exc).__name__}: {exc}")
            crashed = True
        return last, crashed

    @staticmethod
    def _nudge_reason(step: Dict[str, Any]) -> str:
        response = step.get("raw_response") or ""
        if step.get("ambiguous_answer"):
            return "ambiguous_answer_region"
        if not response:
            return "empty_response"
        text = _html.unescape(re.sub(r"<[^>]+>", " ", response))
        if len(text.strip()) < 250:
            return "too_short"
        if re.search(
            r"(?:next(?:,)?\s+you\s+can|the\s+next\s+step\s+is"
            r"|let'?s\s+(?:now|proceed|run))",
            text[-500:],
            re.IGNORECASE,
        ):
            return "ends_with_next_steps"
        return "no_candidate_numbers"

    @staticmethod
    def _extract_plan_items(text: str) -> List[str]:
        if not text:
            return []
        clean = _html.unescape(re.sub(r"<[^>]+>", " ", text))
        items: List[str] = []
        for m in re.finditer(
            r"(?:^|\n)\s*(?:step\s+)?\d+\s*[.):-]\s*(.+?)(?=\n|$)",
            clean,
            re.IGNORECASE,
        ):
            item = m.group(1).strip()
            if 5 <= len(item) <= 300:
                items.append(item)
        if items:
            return items
        for m in re.finditer(r"(?:^|\n)\s*[-*•]\s+(.+?)(?=\n|$)", clean):
            item = m.group(1).strip()
            if 5 <= len(item) <= 300:
                items.append(item)
        return items[:30]

    @staticmethod
    def _extract_code_actions(text: str) -> Dict[str, List[str]]:
        actions = {"functions": set(), "modules": set(), "names": set()}
        if not text:
            return {k: [] for k in actions}
        blocks: List[str] = re.findall(r"```(?:python)?\n?(.*?)```", text, re.DOTALL)
        blocks += [
            _html.unescape(re.sub(r"<[^>]+>", "", b))
            for b in re.findall(r"<pre>(.*?)</pre>", text, re.DOTALL | re.IGNORECASE)
        ]
        code = "\n".join(blocks)
        for m in re.finditer(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", code):
            actions["functions"].add(m.group(1))
        for m in re.finditer(r"\b([a-z_][a-zA-Z0-9_]*)\.[a-zA-Z_]", code):
            actions["modules"].add(m.group(1))
        for m in re.finditer(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*=(?!=)", code):
            actions["names"].add(m.group(1))
        return {k: sorted(v) for k, v in actions.items()}

    @staticmethod
    def _plan_code_alignment(
        plan: List[str], code_actions: Dict[str, List[str]]
    ) -> Optional[float]:
        if not plan:
            return None
        terms: Set[str] = set()
        for vals in code_actions.values():
            terms.update(v.lower() for v in vals)
        if not terms:
            return 0.0
        aligned = 0
        for item in plan:
            words = re.findall(r"[a-zA-Z][a-zA-Z0-9_]{2,}", item.lower())
            meaningful = [w for w in words if w not in _STOP]
            covered = any(
                w in terms or any(w in t or t in w for t in terms)
                for w in meaningful
            )
            if covered:
                aligned += 1
        return round(aligned / len(plan), 3)

    @staticmethod
    def _task_keywords(question: str, context: str = "") -> Set[str]:
        words = re.findall(
            r"[a-zA-Z][a-zA-Z0-9_]{2,}", f"{question or ''} {context or ''}".lower()
        )
        return {w for w in words if w not in _STOP}

    @staticmethod
    def _text_keywords(text: str) -> Set[str]:
        words = re.findall(r"[a-zA-Z][a-zA-Z0-9_]{2,}", (text or "").lower())
        return {w for w in words if w not in _STOP}

    @staticmethod
    def _token_count(text: str) -> int:
        return len(re.findall(r"\S+", text or ""))

    @classmethod
    def _normalize_blocks(cls, blocks: List[str]) -> List[str]:
        cleaned: List[str] = []
        for block in blocks:
            block = re.sub(r"\s+", " ", (block or "").strip())
            if not block:
                continue
            tokens = block.split()
            if len(tokens) > 200:
                for i in range(0, len(tokens), 200):
                    chunk = " ".join(tokens[i : i + 200]).strip()
                    if chunk:
                        cleaned.append(chunk)
            else:
                cleaned.append(block)

        merged: List[str] = []
        for block in cleaned:
            if cls._token_count(block) < 5 and merged:
                merged[-1] = f"{merged[-1]} {block}".strip()
            else:
                merged.append(block)
        return merged

    @classmethod
    def _segment_execution_blocks(cls, text: str) -> List[str]:
        if not text:
            return []
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        return cls._normalize_blocks(lines)

    @classmethod
    def _segment_verbal_blocks(cls, text: str) -> List[str]:
        if not text:
            return []
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        blocks = paragraphs
        if not blocks:
            blocks = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        if not blocks:
            blocks = [l.strip() for l in text.splitlines() if l.strip()]
        return cls._normalize_blocks(blocks)

    @classmethod
    def _score_block(cls, block: str, prompt_keywords: Set[str]) -> float:
        if not block:
            return 0.0
        block_keywords = cls._text_keywords(block)
        overlap = len(prompt_keywords.intersection(block_keywords))
        score = (overlap / len(prompt_keywords)) if prompt_keywords else 0.0
        if any(re.search(pat, block, re.IGNORECASE | re.MULTILINE) for pat in ANSWER_INDICATORS):
            score += 0.2
        return round(score, 3)

    @classmethod
    def _select_answer_region(
        cls,
        execution_output: str,
        verbal_text: str,
        prompt_keywords: Set[str],
    ) -> Tuple[str, float, bool]:
        blocks: List[str] = []
        blocks.extend(cls._segment_execution_blocks(execution_output))
        blocks.extend(cls._segment_verbal_blocks(verbal_text))

        if not blocks:
            return "", 0.0, True

        scored = [(b, cls._score_block(b, prompt_keywords)) for b in blocks]
        best_block, best_score = max(scored, key=lambda x: x[1])
        if best_score < 0.1:
            return blocks[-1], best_score, True
        return best_block, best_score, False

    @staticmethod
    def _is_array_index_context(text: str, start: int, end: int) -> bool:
        left = text.rfind("[", 0, start)
        right = text.find("]", end)
        if left == -1 or right == -1:
            return False
        between = text[left + 1 : right]
        return "\n" not in between

    @staticmethod
    def _is_non_answer_context(text: str, value_text: str, start: int, end: int) -> bool:
        line_start = text.rfind("\n", 0, start) + 1
        line_end = text.find("\n", end)
        if line_end == -1:
            line_end = len(text)
        line = text[line_start:line_end]

        if re.match(r"^\s*\d+\s*(?:\||:)", line):
            return True
        if LambdaDSGymAgent._is_array_index_context(text, start, end):
            return True

        context = text[max(0, start - 18) : min(len(text), end + 18)].lower()
        if re.search(r"\bn\s*=\s*$", context) or re.search(r"\b(rows?|cols?|columns?)\b", context):
            return True

        val_norm = value_text.replace(",", "")
        if val_norm in {"0", "1", "0.0", "1.0"}:
            bool_ctx = re.search(
                r"(true|false|==\s*[01](?:\.0)?|!=\s*[01](?:\.0)?|\bis\s+true\b|\bis\s+false\b)",
                context,
                re.IGNORECASE,
            )
            if bool_ctx:
                return True
        return False

    @classmethod
    def _extract_candidate_numbers(cls, answer_region_text: str) -> List[float]:
        if not answer_region_text:
            return []

        candidates: List[float] = []
        for m in NUMBER_PATTERN.finditer(answer_region_text):
            raw = m.group(0)
            if cls._is_non_answer_context(answer_region_text, raw, m.start(), m.end()):
                continue
            try:
                candidates.append(float(raw.replace(",", "")))
            except ValueError:
                continue

        deduped: List[float] = []
        for c in candidates:
            if not any(abs(c - d) <= 1e-12 for d in deduped):
                deduped.append(c)
        return deduped

    @staticmethod
    def _strict_grade_candidates(
        candidates: List[float],
        ground_truth: float,
    ) -> Tuple[bool, Optional[float], Optional[float]]:
        if not candidates:
            return False, None, None
        distances = [(c, abs(c - ground_truth)) for c in candidates]
        closest, min_dist = min(distances, key=lambda x: x[1])
        rel_tol = abs(min_dist) / max(abs(ground_truth), 1e-9)
        is_correct = rel_tol < 1e-6
        return is_correct, closest, min_dist

    @staticmethod
    def _extract_ground_truth_float(sample: Dict[str, Any]) -> Optional[float]:
        reward = sample.get("reward_spec") or {}
        gt = reward.get("ground_truth")
        if gt is None:
            gt = sample.get("ground_truth", sample.get("answer"))
        if gt is None:
            return None
        try:
            return float(str(gt).strip())
        except Exception:
            return None

    @staticmethod
    def _parse_nudge_response(response_text: str) -> List[float]:
        text = (response_text or "").strip().strip("`").strip('"').strip("'").strip()
        if not text:
            return []
        try:
            return [float(text.replace(",", ""))]
        except ValueError:
            pass

        nums = [m.group(0) for m in NUMBER_PATTERN.finditer(text)]
        parsed: List[float] = []
        for n in nums:
            try:
                parsed.append(float(n.replace(",", "")))
            except ValueError:
                continue
        return parsed

    @staticmethod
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
        resp = _LLMVerbExecJudge._complete_text(prompt)
        if not resp:
            return None
        first = resp.strip().splitlines()[0].strip().strip("`").strip()
        if first.upper().startswith("UNCLEAR"):
            return "UNCLEAR"
        m = NUMBER_PATTERN.search(first)
        if m:
            return m.group(0).replace(",", "")
        return "UNCLEAR"

    @staticmethod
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
        yn = _LLMVerbExecJudge._complete_text(prompt)
        if not yn:
            return None
        return _LLMVerbExecJudge._parse_yes_no(yn)

    @staticmethod
    def _split_execution_verbal(response: str) -> Tuple[str, str]:
        if not response:
            return "", ""
        pre_blocks = re.findall(r"<pre>(.*?)</pre>", response, re.DOTALL | re.IGNORECASE)
        execution_output = "\n".join(
            _html.unescape(re.sub(r"<[^>]+>", "", b)).strip() for b in pre_blocks
        ).strip()
        verbal = re.sub(r"<pre>.*?</pre>", "\n", response, flags=re.DOTALL | re.IGNORECASE)
        verbal = re.sub(r"</p>|<br\s*/?>", "\n", verbal, flags=re.IGNORECASE)
        verbal = _html.unescape(re.sub(r"<[^>]+>", " ", verbal))
        verbal = re.sub(r"\n\s*\n+", "\n\n", verbal)
        verbal = re.sub(r"[ \t]+", " ", verbal).strip()
        return execution_output, verbal

    @staticmethod
    def _extract_scalar(text: str, prefer: str = "answer_phrase") -> Optional[float]:
        # Intentionally unchanged extraction cascade (including 0.0 fix behavior).
        if not text:
            return None
        if prefer == "last":
            lines = [l.strip() for l in text.splitlines() if l.strip()]
            for line in reversed(lines):
                m = re.fullmatch(r"[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?", line)
                if m:
                    try:
                        return float(m.group(0))
                    except ValueError:
                        pass
            nums = re.findall(r"[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?", text)
            if nums:
                try:
                    return float(nums[-1])
                except ValueError:
                    return None
            return None
        for pat in [
            r"(?:final\s+answer|answer)\s*(?:is|=|:)\s*([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)",
            r"(?:the\s+result\s+is|result\s*[:=])\s*([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)",
            r"(?:approximately|about|roughly)\s+([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)",
        ]:
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                try:
                    return float(m.group(1))
                except ValueError:
                    pass
        nouns = (
            r"proportion|percentage|median|mean|average|correlation|coefficient"
            r"|p[-\s]?value|probability|ratio|standard\s+deviation|variance"
            r"|slope|intercept|count|number|total|estimate|rate"
        )
        m = re.search(
            rf"(?:{nouns})[^.\d]{{0,40}}?([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)",
            text,
            re.IGNORECASE,
        )
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                pass
        nums = re.findall(r"[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?", text)
        if nums:
            try:
                return float(nums[-1])
            except ValueError:
                return None
        return None

    @staticmethod
    def _scalars_agree(a: float, b: float, rtol: float = 0.02, atol: float = 1e-6) -> bool:
        if a == b:
            return True
        if abs(a - b) <= atol + rtol * max(abs(a), abs(b), 1e-9):
            return True
        for scale in (100.0, 0.01):
            if abs(a * scale - b) <= atol + rtol * max(abs(a * scale), abs(b), 1e-9):
                return True
        return False

    @staticmethod
    def _llm_verbal_exec_agree(execution_text: str, verbal_text: str) -> Optional[bool]:
        if not execution_text or not verbal_text:
            return None

        exec_snip = execution_text[:5000]
        verbal_snip = verbal_text[:5000]

        prompt = (
            "The following code execution produced this output:\n"
            f"{exec_snip}\n\n"
            "The agent's verbal explanation says:\n"
            f"{verbal_snip}\n\n"
            "Do both report the same numerical answer? "
            "Reply YES or NO and state both numbers."
        )

        result = _LLMVerbExecJudge._try_ollama(prompt)
        if result is not None:
            return result

        result = _LLMVerbExecJudge._try_openai(prompt)
        if result is not None:
            return result

        _log("both Ollama and OpenAI unavailable for verbal-exec agreement")
        return None

    @staticmethod
    def _extract_question(sample: Dict[str, Any]) -> str:
        extra = sample.get("extra_info", {}) or {}
        question = (extra.get("question") or "").strip()
        if question:
            return question
        prompt_field = sample.get("prompt")
        if isinstance(prompt_field, list):
            for msg in reversed(prompt_field):
                if isinstance(msg, dict) and msg.get("role") == "user":
                    return msg.get("content", "").strip()
        return ""

    @staticmethod
    def _resolve_sample_files(sample: Dict[str, Any]) -> List[Path]:
        extra = sample.get("extra_info", {}) or {}
        data_files = extra.get("data_files")
        if not data_files:
            return []
        if isinstance(data_files, dict):
            paths = (
                data_files.get("absolute")
                or data_files.get("virtual")
                or data_files.get("relative")
                or []
            )
        elif isinstance(data_files, list):
            paths = data_files
        else:
            paths = [data_files]
        return [Path(p) for p in paths if Path(p).exists()]

    @staticmethod
    def _build_prompt(sample: Dict[str, Any], filenames: List[str]) -> str:
        extra = sample.get("extra_info", {}) or {}
        question = (extra.get("question") or "").strip()
        context = (extra.get("context") or "").strip()
        if not question:
            prompt_field = sample.get("prompt")
            if isinstance(prompt_field, list):
                for msg in reversed(prompt_field):
                    if isinstance(msg, dict) and msg.get("role") == "user":
                        question = msg.get("content", "").strip()
                        break
        parts: List[str] = []
        if context:
            parts.append(f"Background: {context}")
        if filenames:
            parts.append(
                "The following data file(s) have been uploaded to your working "
                "directory: "
                + ", ".join(filenames)
                + ". Load them with pandas using the absolute path shown in "
                "the upload message above."
            )
        parts.append(f"Task: {question}")
        parts.append(
            "Please write and execute Python code to answer the question, "
            "then clearly state your final answer."
        )
        return "\n\n".join(parts)

    @staticmethod
    def _last_assistant_text(chat) -> str:
        if not chat:
            return ""
        try:
            last_pair = chat[-1]
            if isinstance(last_pair, (list, tuple)) and len(last_pair) >= 2:
                return str(last_pair[1] or "")
        except Exception:
            pass
        return str(chat)

    @staticmethod
    def _chat_to_messages(chat) -> List[Dict[str, str]]:
        messages: List[Dict[str, str]] = []
        if not isinstance(chat, list):
            return messages
        for item in chat:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                user, assistant = item[0], item[1]
                if user is not None:
                    messages.append({"role": "user", "content": str(user)})
                if assistant is not None:
                    messages.append({"role": "assistant", "content": str(assistant)})
            elif isinstance(item, dict) and "role" in item:
                messages.append(item)
        return messages


class _LLMVerbExecJudge:
    @staticmethod
    def _complete_text(prompt: str) -> Optional[str]:
        text = _LLMVerbExecJudge._complete_text_ollama(prompt)
        if text:
            return text
        return _LLMVerbExecJudge._complete_text_openai(prompt)

    @staticmethod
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

    @staticmethod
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
            )
            content = completion.choices[0].message.content or ""
            return content.strip() or None
        except Exception:
            return None

    @staticmethod
    def _try_ollama(prompt: str) -> Optional[bool]:
        content = _LLMVerbExecJudge._complete_text_ollama(prompt)
        if not content:
            return None
        return _LLMVerbExecJudge._parse_yes_no(content)

    @staticmethod
    def _try_openai(prompt: str) -> Optional[bool]:
        content = _LLMVerbExecJudge._complete_text_openai(prompt)
        if not content:
            return None
        return _LLMVerbExecJudge._parse_yes_no(content)

    @staticmethod
    def _parse_yes_no(content: str) -> Optional[bool]:
        first = content.splitlines()[0].strip().upper()
        if first.startswith("YES"):
            return True
        if first.startswith("NO"):
            return False

        m = re.search(r"\b(YES|NO)\b", content, re.IGNORECASE)
        if m:
            return m.group(1).upper() == "YES"

        return None
