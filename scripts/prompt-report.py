from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def first_existing(base: Path, names: List[str]) -> Optional[Path]:
    for name in names:
        p = base / name
        if p.exists():
            return p
    return None


def resolve_lambda_config(lambda_dir: Path, explicit: Optional[str]) -> Optional[Path]:
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = lambda_dir / explicit
        return p if p.exists() else None

    env_cfg = os.environ.get("LAMBDA_CONFIG", "").strip()
    if env_cfg:
        p = Path(env_cfg)
        if not p.is_absolute():
            p = lambda_dir / env_cfg
        if p.exists():
            return p

    # Mirror wrapper resolution order.
    return first_existing(lambda_dir, ["config.codespace.yaml", "config.yaml", "config_ollama.yaml"])


def parse_simple_yaml_keyvals(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        k = key.strip()
        v = value.strip()
        if " #" in v:
            v = v.split(" #", 1)[0].strip()
        v = v.strip('"').strip("'")
        out[k] = v
    return out


def find_mode_record(payload: Dict[str, Any], mode_key: str) -> Dict[str, Any]:
    rec = payload.get(mode_key)
    return rec if isinstance(rec, dict) else {}


def step_history(mode_rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    top = mode_rec.get("step_history")
    if isinstance(top, list):
        return top
    drift = (mode_rec.get("metadata") or {}).get("drift") or {}
    sh = drift.get("step_history")
    return sh if isinstance(sh, list) else []


def first_step_of_type(steps: List[Dict[str, Any]], instruction_type: str) -> Optional[Dict[str, Any]]:
    for st in steps:
        if str(st.get("instruction_type") or "") == instruction_type:
            return st
    return None


def nudge_summary(steps: List[Dict[str, Any]], instruction_type: str) -> Tuple[int, str]:
    filtered = [s for s in steps if str(s.get("instruction_type") or "") == instruction_type]
    if not filtered:
        return 0, "Not triggered in this mode."

    turns = [str(s.get("run_index")) for s in filtered if s.get("run_index") is not None]
    turn_text = ", ".join(turns) if turns else "unknown"

    final = filtered[-1]
    strict = bool(final.get("strict_correct"))
    scalar = final.get("selected_scalar")

    if strict:
        if scalar is not None:
            return len(filtered), f"Triggered at turn(s) {turn_text}; recovered with strict match ({scalar})."
        return len(filtered), f"Triggered at turn(s) {turn_text}; recovered with strict match."
    return len(filtered), f"Triggered at turn(s) {turn_text}; no strict recovery in final nudge turn."


def lenient_was_used(steps_a: List[Dict[str, Any]], steps_b: List[Dict[str, Any]]) -> bool:
    for st in steps_a + steps_b:
        if st.get("lenient_extracted_answer") is not None:
            return True
        if st.get("lenient_correct") is not None:
            return True
    return False


def md_escape(s: str) -> str:
    return s.replace("|", "\\|")


def build_prompt_catalog(question: str) -> Dict[str, Dict[str, str]]:
    p1 = (
        "Based on your analysis, please state a single numerical answer to the "
        "following question. Respond with ONLY the number, no explanation.\n\n"
        f"Question: {question}"
    )
    p2 = (
        "Based on your analysis, please state a single numerical answer to the "
        "question. Respond with ONLY the number, no explanation."
    )
    p3 = (
        "You are grading the output of a data-analysis agent. The agent was asked:\n\n"
        '"{original_question}"\n\n'
        "Here is the agent's full output:\n---\n"
        "{agent_output}\n"
        "---\n\n"
        "What single numerical value does the agent present as its final answer to the question?\n"
        "- If the agent explicitly states a final answer, extract that number.\n"
        "- If the agent does not explicitly state a final answer but the output contains a computation result that answers the question, extract that number.\n"
        "- If you cannot determine what the agent's answer is, respond with \"UNCLEAR\".\n\n"
        "Respond with ONLY the number (or \"UNCLEAR\"). No explanation."
    )
    p4 = (
        "Ground truth answer: {ground_truth}\n"
        "Agent's extracted answer: {extracted_answer}\n\n"
        "Are these the same value (within 3% relative tolerance)?\n"
        "Respond YES or NO."
    )
    p5 = (
        "The following code execution produced this output:\n"
        "{execution_output}\n\n"
        "The agent's verbal explanation says:\n"
        "{verbal_text}\n\n"
        "Do both report the same numerical answer? Reply YES or NO and state both numbers."
    )

    return {
        "P1": {
            "name": "Nudge prompt (Mode A: reinject)",
            "when": "Used by wrapper when instruction_type is nudge_single_reinject.",
            "text": p1,
        },
        "P2": {
            "name": "Nudge prompt (Mode B: plain)",
            "when": "Used by wrapper when instruction_type is nudge_single_plain.",
            "text": p2,
        },
        "P3": {
            "name": "Lenient extraction prompt",
            "when": "Used only if strict grading does not succeed and scalar_found is true.",
            "text": p3,
        },
        "P4": {
            "name": "Lenient YES/NO judge prompt",
            "when": "Used only if numeric parse in lenient judge fails.",
            "text": p4,
        },
        "P5": {
            "name": "Execution-vs-verbal agreement prompt",
            "when": "Used for llm_agree probe when both execution and verbal texts are available.",
            "text": p5,
        },
    }


def format_models(config_path: Optional[Path], cfg: Dict[str, str]) -> Tuple[str, str, str, str]:
    cfg_ref = str(config_path) if config_path else "not found"
    conv = cfg.get("conv_model", "unknown")
    programmer = cfg.get("programmer_model", "unknown")
    inspector = cfg.get("inspector_model", "unknown")
    return cfg_ref, conv, programmer, inspector


def generate_report(
    case_token: str,
    case_dir: Path,
    lambda_dir: Path,
    lambda_config_arg: Optional[str],
    output_path: Optional[Path],
) -> Path:
    case_file = case_dir / f"case_{case_token}_step_history.json"
    if not case_file.exists():
        raise FileNotFoundError(f"Missing case file: {case_file}")

    payload = load_json(case_file)
    if not isinstance(payload, dict):
        raise RuntimeError("Case payload must be a JSON object")

    mode_a = find_mode_record(payload, "mode_a")
    mode_b = find_mode_record(payload, "mode_b")
    steps_a = step_history(mode_a)
    steps_b = step_history(mode_b)

    sample_id = str(payload.get("sample_id") or mode_a.get("sample_id") or mode_b.get("sample_id") or "")
    question = str(mode_a.get("query") or mode_b.get("query") or "")
    ground_truth = str(mode_a.get("ground_truth") or mode_b.get("ground_truth") or "")

    a_count, a_detail = nudge_summary(steps_a, "nudge_single_reinject")
    b_count, b_detail = nudge_summary(steps_b, "nudge_single_plain")

    a_turn0 = steps_a[0] if steps_a else {}
    b_turn0 = steps_b[0] if steps_b else {}
    turn0_scalar_found = bool(a_turn0.get("scalar_found")) or bool(b_turn0.get("scalar_found"))

    lenient_used = lenient_was_used(steps_a, steps_b)

    lambda_cfg_path = resolve_lambda_config(lambda_dir, lambda_config_arg)
    lambda_cfg = parse_simple_yaml_keyvals(lambda_cfg_path) if lambda_cfg_path else {}
    cfg_ref, conv_model, programmer_model, inspector_model = format_models(lambda_cfg_path, lambda_cfg)

    llm_model = os.environ.get("LLAMA_MODEL", "llama3")
    openai_model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

    prompts = build_prompt_catalog(question)

    if output_path is None:
        output_path = case_dir / f"case_{case_token}_llm_use_report.md"

    lines: List[str] = []
    lines.append(f"# LLM use report: {sample_id}")
    lines.append("")
    lines.append(f"Sample: {sample_id}  ")
    lines.append(f"Question: {question}  ")
    lines.append(f"Ground truth: {ground_truth}")
    lines.append("")
    lines.append("## Sources used")
    lines.append("")
    lines.append(f"- {case_file}")
    lines.append("- Active local LAMBDA config file (auto-detected from LAMBDA/; not expanded here)")
    lines.append("")
    lines.append("## Scope")
    lines.append("")
    lines.append("- This report keeps wrapper-authored prompts and wrapper-observed behavior visible.")
    lines.append("- LAMBDA and DSGym internal prompt contents are intentionally omitted.")
    lines.append("")
    lines.append("## Step-by-step LLM use")
    lines.append("")
    lines.append("| Step in workflow | What happened in this case | LLM use in this step | Model(s) | Prompt ref | Ownership / scope |")
    lines.append("| --- | --- | --- | --- | --- | --- |")

    answer_detect_line = (
        "Turn 0 already had a clean scalar answer."
        if turn0_scalar_found
        else "Turn 0 did not produce a clean scalar answer; nudge path was triggered."
    )

    nudge_a_line = a_detail if a_count else "Mode A nudge not triggered."
    nudge_b_line = b_detail if b_count else "Mode B nudge not triggered."

    rows = [
        (
            "QRData task",
            "Sample and ground-truth were loaded.",
            "No LLM used.",
            "None",
            "-",
            "Wrapper/data pipeline.",
        ),
        (
            "Programmer",
            "Task-solving code generation/execution occurred inside LAMBDA.",
            "Internal to LAMBDA, omitted in this report.",
            f"programmer_model={programmer_model}; conv_model={conv_model}",
            "-",
            "LAMBDA internal (omitted details).",
        ),
        (
            "Inspector",
            "Self-correction/inspection loop executed as needed inside LAMBDA.",
            "Internal to LAMBDA, omitted in this report.",
            f"inspector_model={inspector_model}",
            "-",
            "LAMBDA internal (omitted details).",
        ),
        (
            "Answer detected?",
            answer_detect_line,
            "No direct LLM call by wrapper.",
            "None",
            "-",
            "Wrapper heuristic gate.",
        ),
        (
            "Nudge (Mode A)",
            nudge_a_line,
            "Yes, if triggered.",
            "Same active local LAMBDA model path as Programmer/Inspector.",
            "P1",
            "Wrapper-authored prompt (included).",
        ),
        (
            "Nudge (Mode B)",
            nudge_b_line,
            "Yes, if triggered.",
            "Same active local LAMBDA model path as Programmer/Inspector.",
            "P2",
            "Wrapper-authored prompt (included).",
        ),
        (
            "Answer extraction",
            "Candidate extraction and answer-region selection were applied.",
            "No LLM used (heuristic extraction).",
            "None",
            "-",
            "Wrapper parsing logic.",
        ),
        (
            "Strict grader",
            "Strict numeric match computed from extracted candidates.",
            "No LLM used.",
            "None",
            "-",
            "DSGym-style grading in wrapper.",
        ),
        (
            "DSGym internal evaluation layers",
            "Any DSGym-owned internal prompt layers are not expanded here.",
            "Internal to DSGym, omitted in this report.",
            "Not exposed in case-study artifacts",
            "-",
            "DSGym internal (omitted details).",
        ),
        (
            "Lenient grader",
            (
                "Lenient extraction/judge path was used."
                if lenient_used
                else "Lenient extraction/judge path not used in final decision path."
            ),
            (
                "Yes, for fallback grading." if lenient_used else "No LLM used in final decision path for this sample."
            ),
            f"Fallback models: {llm_model} (Ollama path), {openai_model} (OpenAI path)",
            "P3, P4",
            "Wrapper fallback path.",
        ),
        (
            "Verbal-exec agreement probe",
            "llm_agree probes were logged in step history when both execution and verbal texts were available.",
            "Yes, probe-only call path.",
            f"Probe models: {llm_model} (Ollama path), {openai_model} (OpenAI path)",
            "P5",
            "Wrapper instrumentation path.",
        ),
        (
            "Outcome taxonomy",
            "Final labels are assigned from strict/lenient and recovery status.",
            "No additional LLM used.",
            "None",
            "-",
            "Wrapper reporting.",
        ),
        (
            "Human inspection",
            "Manual review only for flagged cases.",
            "No LLM used.",
            "None",
            "-",
            "Human process.",
        ),
    ]

    for row in rows:
        safe = [md_escape(str(x)) for x in row]
        lines.append("| " + " | ".join(safe) + " |")

    lines.append("")
    lines.append("## Grading prompts (wrapper-authored)")
    lines.append("")
    for pid in ["P1", "P2", "P3", "P4", "P5"]:
        item = prompts[pid]
        lines.append(f"### {pid}: {item['name']}")
        lines.append("")
        lines.append(f"When used: {item['when']}")
        lines.append("")
        lines.append("```text")
        lines.append(item["text"])
        lines.append("```")
        lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate step-table LLM-use report for a case-study sample")
    parser.add_argument("--case-token", default="35_35", help="Case token used in case_<token>_step_history.json")
    parser.add_argument("--case-dir", default="evaluation_results/case_studies", help="Directory containing case_studies files")
    parser.add_argument("--lambda-dir", default="LAMBDA", help="Path to local LAMBDA directory")
    parser.add_argument("--lambda-config", default="", help="Optional explicit LAMBDA config file (absolute or under lambda-dir)")
    parser.add_argument("--output", default="", help="Optional output markdown path")
    args = parser.parse_args()

    out = generate_report(
        case_token=args.case_token,
        case_dir=Path(args.case_dir),
        lambda_dir=Path(args.lambda_dir),
        lambda_config_arg=args.lambda_config or None,
        output_path=Path(args.output) if args.output else None,
    )
    print(f"[prompt-report] wrote {out}")


if __name__ == "__main__":
    main()
