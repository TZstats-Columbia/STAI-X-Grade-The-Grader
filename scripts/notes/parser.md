# Parser design note

This note captures the intended improvements for answer extraction, grading, and nudge logic in the LAMBDA-DSGym wrapper.

## Improve answer extraction, grading, and nudge logic

This prompt describes three linked improvements to the LAMBDA-DSGym wrapper. Implement them in order — each builds on the previous one. All changes go in `lambda_dsgym_wrapper.py` (or a new `answer_extraction.py` module if cleaner). Do NOT change how LAMBDA itself is called; only change how we process its output and decide whether to nudge.

---

### PART 1: Answer-region extraction (replace last-number heuristic)

**Problem.** The current execution-scalar extractor scans backward for the last standalone number. This grabs step indices, confidence levels, or loop counters that happen to appear at the end of the output — not the actual answer. The verbal-scalar cascade has a similar issue: lower tiers match numbers in incidental context.

**New approach: keyword-anchored answer-region extraction.**

For BOTH the execution output and the verbal output, do the following:

#### Step 1a: Segment the output into blocks

Split the full output into blocks. A "block" is one of:
- A `print(...)` statement's output (for execution output — match lines that were printed by the code)
- A paragraph or sentence (for verbal output — split on double newlines or sentence boundaries)
- A line of stdout (fallback: split on `\n`)

Each block should be at least one token and at most ~200 tokens. Merge very short adjacent blocks (< 5 tokens) upward into the previous block.

#### Step 1b: Score each block by keyword overlap with the original prompt

Use the existing keyword extraction logic (lowercased, stopwords removed) on the original prompt to get `prompt_keywords`.

For each block, compute:
```python
block_keywords = extract_keywords(block_text)
overlap = len(prompt_keywords & block_keywords)
score = overlap / len(prompt_keywords) if prompt_keywords else 0
```

Also give a bonus (+0.2) to blocks that contain answer-indicator phrases:
```python
ANSWER_INDICATORS = [
    r'\b(answer|result|value|output)\s*(is|=|:)',
    r'\b(therefore|thus|hence|so)\b',
    r'\bfinal\s*(answer|result|value)\b',
    r'^\s*>>>\s*',        # Python REPL output marker
    r'^\s*Out\[\d+\]',    # Jupyter output marker
]
```

Select the block with the highest score. If the top score is below 0.1 (very weak match), fall back to the LAST block as a heuristic (but flag this as `low_confidence_region=True`).

Call this the **answer region**.

#### Step 1c: Extract ALL numerical values from the answer region

From the selected answer region, extract every number using:
```python
import re

NUMBER_PATTERN = re.compile(
    r'(?<![a-zA-Z_])'           # not preceded by a letter/underscore (avoid variable names)
    r'-?\d+(?:,\d{3})*'         # integer part with optional comma grouping
    r'(?:\.\d+)?'               # optional decimal
    r'(?:[eE][+-]?\d+)?'        # optional scientific notation
    r'(?![a-zA-Z_\[])'          # not followed by letter/underscore/bracket
)
```

Filter out numbers that are clearly not answers:
- Remove numbers that match common non-answer patterns: line numbers (e.g., numbers at the start of a line followed by `|` or `:`), array indices (inside `[...]`), sample sizes that echo the data dimensions (e.g., if the dataset has 100 rows and "100" appears as "n=100" or "100 rows")
- Remove `0` and `1` ONLY if they appear in boolean context (e.g., `True`, `False`, `== 0`, `== 1`, `if x:`)

Store the result as `candidate_numbers: List[float]`.

#### Step 1d: Decision logic

```
if len(candidate_numbers) == 0:
    scalar_found = False
    → proceed to nudge (same as current behavior)

elif len(candidate_numbers) <= 3:
    scalar_found = True
    extracted_numbers = candidate_numbers
    → proceed to grading (Part 2)

elif len(candidate_numbers) > 3:
    scalar_found = False
    ambiguous_answer = True
    → trigger nudge with format constraint (Part 3)
```

#### Step 1e: Record everything

In the `step_data` dict, record:
```python
{
    # ... existing fields ...
    "answer_region_text": answer_region_text,          # the selected block
    "answer_region_score": answer_region_score,         # keyword overlap score
    "low_confidence_region": low_confidence_region,     # True if score < 0.1
    "candidate_numbers": candidate_numbers,             # all numbers found
    "n_candidates": len(candidate_numbers),
    "ambiguous_answer": ambiguous_answer,               # True if > 3 numbers
}
```

---

### PART 2: Closest-match grading (replace single-number comparison)

**Problem.** The current strict grader compares ONE extracted scalar to the ground truth. If the parser picked the wrong number, the sample is marked wrong even though the correct answer may be present in the output.

**New approach: closest-match grading with guard rails.**

#### Step 2a: Strict grading (DSGym exact_match on closest candidate)

Given `candidate_numbers` (1–3 values) and `ground_truth`:

```python
def strict_grade(candidates, ground_truth):
    """
    Grade by closest match. Return (is_correct, matched_value, match_distance).
    """
    if not candidates:
        return False, None, None
    
    gt = float(ground_truth)
    
    # Find the candidate closest to ground truth
    distances = [(c, abs(c - gt)) for c in candidates]
    closest, min_dist = min(distances, key=lambda x: x[1])
    
    # DSGym exact_match: the matched value must be exactly equal
    # (or within floating-point tolerance: |c - gt| / max(|gt|, 1e-9) < 1e-6)
    rel_tol = abs(min_dist) / max(abs(gt), 1e-9)
    is_correct = rel_tol < 1e-6
    
    return is_correct, closest, min_dist
```

#### Step 2b: Guard against closest-match being too generous

The risk: if the output contains many numbers, one might be "close" to the ground truth by coincidence. Mitigations:

1. **We already limit to ≤ 3 candidates** (> 3 triggers a nudge instead of grading). This is the main guard.
2. **Require the matched number to come from the answer region** (already guaranteed by Part 1).
3. **If `low_confidence_region == True`** (the answer region was selected by fallback, not by keyword match), flag the result as `needs_human_review = True` in the step data.

#### Step 2c: Lenient grading (semantic extraction first)

**Problem.** The current lenient grader (LLaMA-3) receives the raw output and ground truth and judges correctness. But it sometimes gets confused by outputs that contain the right number in a sea of other numbers.

**New approach:** Before sending to the lenient judge, extract the intended answer semantically.

```python
LENIENT_EXTRACTION_PROMPT = """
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
"""
```

Then send the extracted answer (not the full output) to the lenient judge:

```python
LENIENT_JUDGE_PROMPT = """
Ground truth answer: {ground_truth}
Agent's extracted answer: {extracted_answer}

Are these the same value (within 3% relative tolerance)?
Respond YES or NO.
"""
```

This two-step approach means the lenient judge compares two numbers, not a number against a wall of text.

#### Step 2d: Record grading details

```python
{
    # ... existing fields ...
    "strict_matched_value": closest_value,
    "strict_match_distance": min_dist,
    "strict_correct": is_correct,
    "lenient_extracted_answer": extracted_answer,  # from LLM extraction
    "lenient_extracted_unclear": extracted_answer == "UNCLEAR",
    "lenient_correct": lenient_result,
    "needs_human_review": low_confidence_region,
}
```

---

### PART 3: Current nudge behavior (implemented)

The wrapper currently supports two nudge modes:
- Mode A (`nudge_single_reinject`): format-constrained single-number response plus original-question reinjection.
- Mode B (`nudge_single_plain`): format-constrained single-number response only.

Nudge trigger conditions:
1. `scalar_found == False` and `ambiguous_answer == False` (no answer found).
2. `ambiguous_answer == True` (too many candidate numbers in the answer region).

---

### INTEGRATION: How the parts connect in the wrapper

The updated flow for each step in the wrapper:

```
1. Send instruction to LAMBDA programmer → get response

2. ANSWER EXTRACTION (Part 1):
   a. Segment output into blocks
   b. Score blocks by keyword overlap with original prompt
   c. Select best-scoring block as answer region
   d. Extract all numbers from answer region → candidate_numbers

3. DECISION:
   if len(candidate_numbers) == 0:
       → nudge (no answer found)
   elif len(candidate_numbers) > 3:
       → nudge (ambiguous, too many numbers)
   else:
       → proceed to grading

4. GRADING (Part 2):
   a. Strict: closest-match among candidate_numbers vs ground truth
   b. If strict fails: lenient (LLM extracts intended answer, then compares)

5. NUDGE (Part 3, if triggered):
    Use the configured nudge mode (A or B)
   After nudge response: re-run steps 2–4 on the new response
```

---

### WHAT NOT TO CHANGE

- Do not change how LAMBDA is called (the `send_to_programmer` / API call logic)
- Do not change the inner loop (inspector error-correction) — it stays the same
- Do not change the outer loop structure (max 2 nudges) — just change the trigger logic and nudge prompt
- Do not change the step_history recording structure — just add the new fields listed above
- Keep backward compatibility: the existing `execution_scalar` and `verbal_scalar` fields should still be populated (set to the closest-match value, or the single candidate if only one)

### TESTING

After implementing, run a quick sanity check on the three case-study samples:
- `qrdata_original_qrdata_17_17` — should still extract correct answer
- `qrdata_original_qrdata_35_35` — nudge-recovered case, check that answer region is correctly identified
- `qrdata_original_qrdata_49_49` — failed case, check whether the new parser finds the correct answer buried in the output

Also run on 10 samples that were previously flagged as verbal-execution disagreements to see if the new parser resolves them.

### OUTPUT

Save a brief report (`evaluation_results/parser_improvement_sanity_check.md`) with:
- For each test sample: old extraction result vs new extraction result
- Number of previously-flagged disagreements resolved by the new parser
- Any new edge cases discovered
