# LLM use report: qrdata_original_qrdata_35_35

Sample: qrdata_original_qrdata_35_35  
Question: Use a Poisson distribution to approximate the data. What is the event rate of the Poisson distribution? Please round to the nearest tenth.  
Ground truth: 4.4

## Sources used

- evaluation_results/case_studies/case_35_35_step_history.json
- Active local LAMBDA config file (auto-detected from LAMBDA/; not expanded here)

## Scope

- This report keeps wrapper-authored prompts and wrapper-observed behavior visible.
- LAMBDA and DSGym internal prompt contents are intentionally omitted.

## Step-by-step LLM use

| Step in workflow | What happened in this case | LLM use in this step | Model(s) | Prompt ref | Ownership / scope |
| --- | --- | --- | --- | --- | --- |
| QRData task | Sample and ground-truth were loaded. | No LLM used. | None | - | Wrapper/data pipeline. |
| Programmer | Task-solving code generation/execution occurred inside LAMBDA. | Internal to LAMBDA, omitted in this report. | programmer_model=gpt-4.1-mini; conv_model=gpt-5-mini | - | LAMBDA internal (omitted details). |
| Inspector | Self-correction/inspection loop executed as needed inside LAMBDA. | Internal to LAMBDA, omitted in this report. | inspector_model=gpt-4.1-mini | - | LAMBDA internal (omitted details). |
| Answer detected? | Turn 0 did not produce a clean scalar answer; nudge path was triggered. | No direct LLM call by wrapper. | None | - | Wrapper heuristic gate. |
| Nudge (Mode A) | Triggered at turn(s) 1, 2; recovered with strict match (4.4). | Yes, if triggered. | Same active local LAMBDA model path as Programmer/Inspector. | P1 | Wrapper-authored prompt (included). |
| Nudge (Mode B) | Triggered at turn(s) 1, 2; recovered with strict match (4.4). | Yes, if triggered. | Same active local LAMBDA model path as Programmer/Inspector. | P2 | Wrapper-authored prompt (included). |
| Answer extraction | Candidate extraction and answer-region selection were applied. | No LLM used (heuristic extraction). | None | - | Wrapper parsing logic. |
| Strict grader | Strict numeric match computed from extracted candidates. | No LLM used. | None | - | DSGym-style grading in wrapper. |
| DSGym internal evaluation layers | Any DSGym-owned internal prompt layers are not expanded here. | Internal to DSGym, omitted in this report. | Not exposed in case-study artifacts | - | DSGym internal (omitted details). |
| Lenient grader | Lenient extraction/judge path not used in final decision path. | No LLM used in final decision path for this sample. | Fallback models: llama3 (Ollama path), gpt-4o-mini (OpenAI path) | P3, P4 | Wrapper fallback path. |
| Verbal-exec agreement probe | llm_agree probes were logged in step history when both execution and verbal texts were available. | Yes, probe-only call path. | Probe models: llama3 (Ollama path), gpt-4o-mini (OpenAI path) | P5 | Wrapper instrumentation path. |
| Outcome taxonomy | Final labels are assigned from strict/lenient and recovery status. | No additional LLM used. | None | - | Wrapper reporting. |
| Human inspection | Manual review only for flagged cases. | No LLM used. | None | - | Human process. |

## Grading prompts (wrapper-authored)

### P1: Nudge prompt (Mode A: reinject)

When used: Used by wrapper when instruction_type is nudge_single_reinject.

```text
Based on your analysis, please state a single numerical answer to the following question. Respond with ONLY the number, no explanation.

Question: Use a Poisson distribution to approximate the data. What is the event rate of the Poisson distribution? Please round to the nearest tenth.
```

### P2: Nudge prompt (Mode B: plain)

When used: Used by wrapper when instruction_type is nudge_single_plain.

```text
Based on your analysis, please state a single numerical answer to the question. Respond with ONLY the number, no explanation.
```

### P3: Lenient extraction prompt

When used: Used only if strict grading does not succeed and scalar_found is true.

```text
You are grading the output of a data-analysis agent. The agent was asked:

"{original_question}"

Here is the agent's full output:
---
{agent_output}
---

What single numerical value does the agent present as its final answer to the question?
- If the agent explicitly states a final answer, extract that number.
- If the agent does not explicitly state a final answer but the output contains a computation result that answers the question, extract that number.
- If you cannot determine what the agent's answer is, respond with "UNCLEAR".

Respond with ONLY the number (or "UNCLEAR"). No explanation.
```

### P4: Lenient YES/NO judge prompt

When used: Used only if numeric parse in lenient judge fails.

```text
Ground truth answer: {ground_truth}
Agent's extracted answer: {extracted_answer}

Are these the same value (within 3% relative tolerance)?
Respond YES or NO.
```

### P5: Execution-vs-verbal agreement prompt

When used: Used for llm_agree probe when both execution and verbal texts are available.

```text
The following code execution produced this output:
{execution_output}

The agent's verbal explanation says:
{verbal_text}

Do both report the same numerical answer? Reply YES or NO and state both numbers.
```
