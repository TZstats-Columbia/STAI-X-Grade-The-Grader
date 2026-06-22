# No-nudge design note

This note records the baseline design for comparing nudged and non-nudged runs under lenient grading.

## No-nudge ablation with lenient grading

## Goal

Reconstruct a **no-nudge baseline** from existing step histories, then run the lenient grader on the pre-nudge outputs. This tests whether a smarter grader (LLM judge on verbose first-pass output) can substitute for the nudge mechanism (making the agent restate its answer cleanly).

No new LAMBDA runs are needed — everything is reconstructed from the existing Mode A results.

## Data source

```
evaluation_results/run_20260509_144605_numerical_rerun/qrdata_lambda_inproc_a_results.json
```

This is a list of 153 items. Each item has:
- `sample_id`, `extra_info.ground_truth`, `outcome`, `prediction`
- `step_history`: list of steps, each with `instruction_type`, `execution_output`, `verbal_text`, `scalar_found`, `execution_scalar`, `verbal_scalar`, `strict_correct`, `lenient_correct`, `anchoring_score`, `has_error`, `nudge_count`

## Step 1: Identify pre-nudge state for each sample

For each of the 153 samples:
1. Walk the `step_history` in order.
2. Find the **last step before the first nudge** — i.e., the last step where `instruction_type` is NOT `nudge_single_reinject` and NOT `nudge_single_plain`. This could be `original_prompt`, `inspector_revision`, or `inspector_revision_anchored`.
   - If no nudge was ever triggered (outcome is `clean` or `error_recovered` and `nudge_count == 0`), the pre-nudge state is the final step.
3. Record for that step:
   - `pre_nudge_execution_output`: the `execution_output` field
   - `pre_nudge_verbal_text`: the `verbal_text` field
   - `pre_nudge_execution_scalar`: the `execution_scalar` field
   - `pre_nudge_verbal_scalar`: the `verbal_scalar` field
   - `pre_nudge_scalar_found`: the `scalar_found` field
   - `pre_nudge_strict_correct`: whether the extracted scalar (if any) matches ground truth under strict grading

Save this intermediate result to `evaluation_results/nudge_ablation/pre_nudge_states.json`.

## Step 2: Apply strict grading to pre-nudge output

For each sample, check if `pre_nudge_scalar_found == True`. If so, grade the `pre_nudge_execution_scalar` against ground truth using the same tolerance as DSGym `exact_match` (numeric comparison with relative tolerance 0.03, matching the extraction pipeline's closest-match logic).

Compute:
- `no_nudge_strict_correct`: number of samples where the pre-nudge scalar matches ground truth
- `no_nudge_strict_accuracy`: percentage

## Step 3: Run lenient grader on pre-nudge outputs

For each of the 153 samples, run the **same two-step lenient grading process** used in the main pipeline:

1. **Semantic extraction call**: Send the full pre-nudge output (concatenation of `pre_nudge_execution_output` and `pre_nudge_verbal_text`) to LLaMA-3 with the prompt:
   ```
   The following is the output of an AI data-science agent answering a question.
   
   Question: {question}
   
   Agent output:
   {pre_nudge_execution_output}
   
   {pre_nudge_verbal_text}
   
   What single numerical answer does the agent give to the question? 
   Extract ONLY the final numerical answer. If the agent gives multiple numbers, 
   pick the one that directly answers the question. 
   Respond with just the number, nothing else.
   ```

2. **Comparison call**: Send the extracted number and ground truth to LLaMA-3:
   ```
   Question: {question}
   Ground truth answer: {ground_truth}
   Agent's extracted answer: {lenient_extracted}
   
   Are these answers equivalent? Consider that:
   - Rounding differences are acceptable (e.g., 0.20 vs 0.2, 4.40 vs 4.4)
   - Percentage vs decimal is acceptable (e.g., 0.23 vs 23%)
   - Minor floating point differences within 3% relative tolerance are acceptable
   
   Respond with just YES or NO.
   ```

Use the same LLaMA-3 model and Ollama setup as the main pipeline. Temperature = 0.

Save per-sample results to `evaluation_results/nudge_ablation/lenient_on_prenudge.json`.

## Step 4: Compute summary statistics

Save to `evaluation_results/nudge_ablation/ablation_summary.json`:

```json
{
  "n_samples": 153,
  "with_nudge": {
    "strict_correct": 62,
    "strict_accuracy_pct": 40.5,
    "lenient_correct": 70,
    "lenient_accuracy_pct": 45.8,
    "human_correct": 72,
    "human_accuracy_pct": 47.1
  },
  "without_nudge": {
    "pre_nudge_scalar_found": "X / 153",
    "strict_correct": null,
    "strict_accuracy_pct": null,
    "lenient_correct": null,
    "lenient_accuracy_pct": null,
    "comment": "Lenient grading applied to pre-nudge output for ALL 153 samples"
  },
  "nudge_marginal_value": {
    "strict_delta_pp": null,
    "lenient_delta_pp": null,
    "comment": "with_nudge minus without_nudge accuracy"
  },
  "by_outcome_category": {
    "clean": {
      "n": 31,
      "no_nudge_strict": null,
      "no_nudge_lenient": null,
      "with_nudge_strict": 2,
      "with_nudge_lenient": 4
    },
    "error_recovered": {
      "n": 24,
      "no_nudge_strict": null,
      "no_nudge_lenient": null,
      "with_nudge_strict": 9,
      "with_nudge_lenient": 13
    },
    "nudge_recovered": {
      "n": 94,
      "no_nudge_strict": null,
      "no_nudge_lenient": null,
      "with_nudge_strict": 51,
      "with_nudge_lenient": 53
    },
    "failed": {
      "n": 4,
      "no_nudge_strict": null,
      "no_nudge_lenient": null,
      "with_nudge_strict": 0,
      "with_nudge_lenient": 0
    }
  }
}
```

Fill in all null values from the actual computation.

## Step 5: Create comparison table

Save to `evaluation_results/nudge_ablation/table_nudge_ablation.csv`:

```
Strategy,Strict correct,Strict %,Lenient correct,Lenient %
With nudge (current pipeline),62,40.5,70,45.8
Without nudge + strict grading only,X,X%,—,—
Without nudge + lenient grading,—,—,X,X%
```

## Step 6: Create figure

Save to `evaluation_results/nudge_ablation/fig_nudge_ablation.pdf` and `.png`.

**Grouped bar chart** with three clusters:
- Cluster 1: "Strict grading" — two bars: with nudge (62) vs without nudge (X)
- Cluster 2: "Lenient grading" — two bars: with nudge (70) vs without nudge on pre-nudge output (X)  
- Cluster 3: "Human verified" — single bar: 72

Use the style requirements from `copilot_prompt_results_v2.md`:
- Colorblind-safe palette: `#0077BB` for with-nudge, `#EE7733` for without-nudge, `#009988` for human
- `figsize=(7, 4)`, serif font, 300 DPI
- Value labels on each bar
- Subtitle: "Can a smarter grader substitute for nudging?"

## Interpretation guide

The key comparison is:

| Scenario | What it tests |
|----------|--------------|
| **Without nudge, lenient ≈ with nudge, strict** | The lenient grader can recover answers from verbose output → nudge is about extraction convenience, not information |
| **Without nudge, lenient << with nudge, strict** | The verbose first-pass output genuinely lacks the answer → nudge elicits new computation |
| **Without nudge, lenient ≈ with nudge, lenient** | The nudge adds no information; it only helps the strict extractor → invest in grader quality instead of nudging |

Report whichever pattern emerges. This directly informs the paper's recommendation about evaluation design.

## Step 7: Per-sample detail table

Save to `evaluation_results/nudge_ablation/table_per_sample.csv`:

Columns: `sample_id, question_truncated, ground_truth, outcome, was_nudged, pre_nudge_scalar_found, pre_nudge_scalar, pre_nudge_strict, pre_nudge_lenient_extracted, pre_nudge_lenient_correct, final_strict, final_lenient, nudge_added_value`

Where `nudge_added_value` is one of:
- `unnecessary`: correct both with and without nudge
- `rescued_strict`: wrong without nudge, correct with nudge (strict)
- `rescued_lenient_only`: wrong strict both ways, but lenient catches it with nudge and not without
- `redundant`: lenient catches it without nudge already
- `no_help`: wrong both ways
- `hurt`: correct without nudge, wrong with nudge (hopefully rare)

This table is the most informative output — it tells us exactly which samples the nudge helped and which it didn't.
