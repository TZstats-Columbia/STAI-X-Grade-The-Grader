# Prompt transparency design note

This note follows Figure 1 and explains, step by step, where LLMs are used in the "DSGym evaluating LAMBDA" workflow. The main point is that LLM use appears in more than one layer: LAMBDA itself, DSGym’s evaluation code, and the wrapper we added for this study.

## Figure 1 walkthrough

| Step in Figure 1 | What happens | LLM use | Who uses it |
| --- | --- | --- | --- |
| QRData task | A question and data file are prepared for the run. | No LLM yet. This is just the input to the workflow. | Our wrapper and dataset setup. |
| Programmer | LAMBDA writes and executes Python code. | Yes. The programmer agent uses a system prompt, the uploaded files, and optional knowledge helpers. | LAMBDA. |
| Inspector | LAMBDA checks the code for execution errors and repairs it when needed. | Yes. The inspector loop uses prompts to diagnose errors and revise code. | LAMBDA. |
| Answer detected? | The wrapper decides whether the run produced a usable scalar answer. | No direct LLM call. This step is heuristic and looks at the observed output. | Our wrapper. |
| Nudge | If the answer is missing, ambiguous, or low-confidence, the wrapper re-prompts LAMBDA. | Yes. The same task is reissued in one of two modes: one repeats the question, the other only asks for a single number. | Our wrapper. |
| Answer extraction | The wrapper locates the most likely conclusion sentence and extracts numeric candidates. | Usually no. This is a local heuristic step that scores answer regions and uses regex/context rules. | Our wrapper. |
| Strict grader | The extracted candidate is compared against the ground truth. | No. Strict grading uses the extracted numbers and exact-match-style logic. | DSGym-style grading inside our wrapper. |
| Lenient grader | If strict matching does not succeed, the wrapper re-checks the answer. | Yes. The wrapper asks an LLM to extract the final numerical answer or return `UNCLEAR`, then applies the 3% relative tolerance rule. | Our wrapper. |
| Outcome taxonomy | The run is assigned a strict or lenient outcome label. | No additional LLM call. This is just bookkeeping and reporting. | Our wrapper. |
| Human inspection | Some cases are set aside for manual review. | No. This is a human-labeled step, not an LLM step. | Our evaluation process. |
| Instrumentation | The wrapper logs task anchoring, code actions, scalar agreement, and related analysis fields. | No. These are measurement probes, not LLM calls. | Our wrapper. |

## What is LLM-driven and what is not

The code uses three distinct LLM layers:

1. LAMBDA’s own runtime prompts for coding, repair, and optional knowledge integration.
2. DSGym’s own evaluation prompts and equivalence-checking code.
3. Our wrapper’s task re-prompts, result-extraction prompt, and lenient grading prompt.

The parts that are not LLM-driven are the answer-detection gate, the strict candidate extraction logic, the strict exact-match grading, the outcome labeling, and the instrumentation probes.

## What the file should make explicit

The point of the transparency note is not that all prompts are the same. It is that the workflow contains multiple prompt sources with different purposes:

- LAMBDA prompts answer the user task and repair code.
- DSGym prompts support evaluation and comparison.
- Our wrapper prompts control the study-specific nudge, parsing, and lenient grading behavior.

That separation is what makes the evaluation transparent.

## Design note: scripts/prompt-report.py

Purpose:
- Generate a case-level LLM-use transparency report in a Figure 1 style step table.
- Keep internal LAMBDA and DSGym layers as single-line omitted rows.
- Include a dedicated section that lists Grading wrapper-authored prompts and link them from the table via prompt IDs.

Inputs:
- `evaluation_results/case_studies/case_<token>_step_history.json`
- Active local LAMBDA config file in `LAMBDA/` (auto-detected by wrapper-compatible priority)

Output:
- `evaluation_results/case_studies/case_<token>_llm_use_report.md`

How to run:
- `python scripts/prompt-report.py --case-token 35_35`
- Optional output path:
	- `python scripts/prompt-report.py --case-token 35_35 --output evaluation_results/case_studies/case_35_35_llm_use_report.md`

Report structure produced by the script:
- Metadata header (`sample`, `question`, `ground_truth`)
- Step table with columns:
	- step
	- what happened in this case
	- LLM use in this step
	- model(s)
	- prompt ref
	- ownership/scope
- `Grading prompts` appendix with verbatim prompt texts:
	- Mode A nudge template
	- Mode B nudge template
	- lenient extraction template
	- lenient judge template
	- verbal-vs-execution agreement template

Notes:
- The script uses local repository paths only.
- It does not require a codespace-specific environment to interpret the report.