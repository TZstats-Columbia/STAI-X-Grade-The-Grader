# Rebuttal analysis design note

This note captures the compute tasks used for the rebuttal and how their outputs should be organized.

## Copilot prompts: rebuttal compute tasks

Three compute tasks required for the minor revision. All outputs go to `evaluation_results/rebuttal/`.

**Run order:** Task 4 → Task 3 → Task 5.

---

## Primary data source

```
evaluation_results/run_20260509_144605_numerical_rerun/qrdata_lambda_inproc_a_results.json
```

153 items. Each has `sample_id`, `extra_info.ground_truth`, `outcome`, `prediction`, and `step_history`.

---

## Task 4: Rule-of-three bound on precision (R3) — ~5 min

**Goal.** Report an explicit upper bound on the true false-positive rate given 0 observed false positives in 153 tasks.

Calculation: `3 / 153 = 0.01961 ≈ 2.0%` (rule of three: 97.5% one-sided upper bound).

**Add to `evaluation_results/rebuttal/binomial_cis.json`** (created in Task 3):
```json
"precision": {
  "observed_fp": 0,
  "n": 153,
  "observed_precision": 1.0,
  "rule_of_three_upper_bound_97_5pct": 0.0196,
  "rule_of_three_upper_bound_pct": 2.0,
  "note": "97.5% one-sided upper bound on true FP rate: 3/153 ≈ 2.0%"
}
```

Verify: `3 / 153 = 0.01961`. The paper revision will report: "100% observed precision (0/153 false positives; 97.5% one-sided upper bound on the true false-positive rate: 2.0%)."

---

## Task 3: Exact binomial CIs on key estimates (R1, R3) — ~15 min

**Goal.** Add 95% Clopper-Pearson confidence intervals to the headline accuracy numbers for Table 1 and in-text claims.

**Compute and save to `evaluation_results/rebuttal/binomial_cis.json`:**

```python
from scipy.stats import beta
import json

def clopper_pearson(k, n, alpha=0.05):
    """Exact two-sided 95% CI for a proportion k/n."""
    lo = beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return round(lo * 100, 1), round(hi * 100, 1)

n = 153
```

Compute CIs for each estimate below. Extract counts from the Mode A JSON — do not use hardcoded numbers from the paper draft; recompute from the data.

| Estimate | Numerator | Denominator |
|----------|-----------|-------------|
| Strict-pass rate | count where final strict grading passes | 153 |
| Lenient-pass rate | count where lenient passes | 153 |
| Human-verified rate | count where human label = correct | 153 |
| Grading-run success | count where any scalar was extracted (nudging included) | 153 |
| Recall (lenient vs. human) | TP = lenient_pass AND human_correct | TP + FN = human_correct count |

For recall: define TP = lenient grader says pass AND human says correct; FN = lenient grader says fail AND human says correct. Recall = TP / (TP + FN).

**Output format:**
```json
{
  "n": 153,
  "alpha": 0.05,
  "strict_pass":        {"k": null, "pct": null, "ci_lo": null, "ci_hi": null},
  "lenient_pass":       {"k": null, "pct": null, "ci_lo": null, "ci_hi": null},
  "human_verified":     {"k": null, "pct": null, "ci_lo": null, "ci_hi": null},
  "grading_run_success":{"k": null, "pct": null, "ci_lo": null, "ci_hi": null},
  "recall_lenient": {
    "tp": null, "fn": null, "n_denom": null,
    "pct": null, "ci_lo": null, "ci_hi": null
  },
  "precision": {
    "observed_fp": 0,
    "n": 153,
    "observed_precision": 1.0,
    "rule_of_three_upper_bound_97_5pct": 0.0196,
    "rule_of_three_upper_bound_pct": 2.0
  }
}
```

**Also save `evaluation_results/rebuttal/binomial_cis_table.tex`** — LaTeX snippet for the paper:

```latex
\begin{tabular}{lcc}
\toprule
Metric & Estimate (\%) & 95\% CI \\
\midrule
Grading-run success & X.X & (X.X,\ X.X) \\
Strict-pass rate    & X.X & (X.X,\ X.X) \\
Lenient-pass rate   & X.X & (X.X,\ X.X) \\
Human-verified rate & X.X & (X.X,\ X.X) \\
Recall (lenient vs.\ human) & X.X & (X.X,\ X.X) \\
Precision (observed) & 100.0 & ($\geq$98.0, 100.0)$^*$ \\
\bottomrule
\multicolumn{3}{l}{$^*$97.5\% one-sided upper bound on true FP rate: $3/153 \approx 2.0\%$.}
\end{tabular}
```

---

## Task 5: Pre-nudge answer presence table (R3) — ~30–60 min

**Goal.** For the 94 nudge-recovered tasks, produce a dedicated supplementary table decomposing whether the correct scalar was (a) already present pre-nudge but not extractable, (b) produced/changed after nudging (new computation), or (c) already correct pre-nudge (nudge redundant). This directly tests the format-cue vs. analytical-correction claim.

**Background.** The paper already reports that the lenient grader returns `unmatched` on 77/94 (82%) of pre-nudge outputs (Section 4.2). This task makes that result more precise by checking strict grading and doing a raw numerical scan, not just lenient grading.

### Step 1: Extract pre-nudge state for nudge-recovered samples

Filter to `outcome == "nudge_recovered"` (n = 94). For each:

1. Walk `step_history` in order. Find the **last step before the first nudge** — last step where `instruction_type` is not `nudge_single_reinject` and not `nudge_single_plain`.
2. Record `pre_nudge_scalar_found`, `pre_nudge_execution_scalar`, `pre_nudge_verbal_scalar`, `pre_nudge_execution_output`, `pre_nudge_verbal_text`.
3. Strict-grade the pre-nudge scalar against ground truth (rtol = 0.02, atol = 1e-6).

### Step 2: Raw numerical scan of pre-nudge output

Even if the parser didn't extract a scalar, the correct value may be present in the raw text. Scan the full pre-nudge output (concatenation of `execution_output` and `verbal_text`) for any number within 3% of the ground truth:

```python
import re

NUMBER_PATTERN = re.compile(
    r'(?<![a-zA-Z_])-?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?(?![a-zA-Z_\[])'
)

def correct_value_in_raw_output(text, ground_truth, rtol=0.03):
    gt = float(ground_truth)
    numbers = NUMBER_PATTERN.findall(text)
    for n_str in numbers:
        try:
            n = float(n_str.replace(',', ''))
            if abs(n - gt) / max(abs(gt), 1e-9) < rtol:
                return True
        except ValueError:
            pass
    return False
```

### Step 3: Classify each nudge-recovered sample

| Category | Condition |
|----------|-----------|
| `answer_present_not_extracted` | `pre_nudge_strict == False` AND `correct_value_in_raw_output == True` |
| `already_correct_pre_nudge` | `pre_nudge_strict == True` (nudge was redundant) |
| `answer_absent_recomputed` | `pre_nudge_strict == False` AND `correct_value_in_raw_output == False` |

### Step 4: Save outputs

**`evaluation_results/rebuttal/table_prenudge_presence.csv`:**
```
sample_id, ground_truth, pre_nudge_scalar_found, pre_nudge_scalar, pre_nudge_strict, correct_in_raw_output, category, post_nudge_scalar, post_nudge_strict
```

**`evaluation_results/rebuttal/prenudge_summary.json`:**
```json
{
  "n_nudge_recovered": 94,
  "lenient_unmatched_on_prenudge": 77,
  "lenient_unmatched_pct": 81.9,
  "answer_present_not_extracted": {"n": null, "pct": null},
  "already_correct_pre_nudge":    {"n": null, "pct": null},
  "answer_absent_recomputed":     {"n": null, "pct": null}
}
```

**`evaluation_results/rebuttal/table_prenudge_presence.tex`** — supplementary table:

```latex
\begin{tabular}{lrr}
\toprule
Category & $n$ & \% of nudge-recovered \\
\midrule
Answer present in output, not extracted by parser & X & X\% \\
Answer absent: new computation after nudge        & X & X\% \\
Already correct pre-nudge (nudge redundant)       & X & X\% \\
\midrule
Total nudge-recovered & 94 & 100\% \\
\bottomrule
\end{tabular}
```

**Interpretation.** If `answer_present_not_extracted` dominates, this confirms nudging as a format cue — consistent with the 77/94 lenient-unmatched result already in the paper. If `answer_absent_recomputed` is substantial, report it straightforwardly; it means nudging triggers genuine recomputation in some cases.

---

## Checklist

- [ ] `binomial_cis.json` has no null values
- [ ] Rule-of-three: `3 / 153 = 0.01961` verified
- [ ] Pre-nudge categories sum to 94
- [ ] LaTeX snippets compile without errors
- [ ] All outputs in `evaluation_results/rebuttal/`