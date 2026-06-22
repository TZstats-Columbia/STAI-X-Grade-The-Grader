# Results generation design note

This note captures the plan for turning the run outputs into paper-ready tables, figures, and summary numbers.

## Generate all results (v2 — updated to match current paper)

This is the master prompt for generating all figures, tables, and summary numbers needed to fill in the paper. Run this after the full 153-sample run (Mode A and Mode B) is complete.

Save everything to `evaluation_results/`. Within that folder, use subfolders as indicated.

---

## STYLE REQUIREMENTS (apply to ALL figures)

```python
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 14,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'font.family': 'serif',
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# Colorblind-safe palette (Tol bright)
COLORS = {
    'blue': '#0077BB',
    'orange': '#EE7733',
    'red': '#CC3311',
    'teal': '#009988',
    'purple': '#AA3377',
    'gray': '#BBBBBB',
    'gold': '#DDAA33',
}

OUTCOME_COLORS = {
    'clean': COLORS['blue'],
    'error_recovered': COLORS['teal'],
    'nudge_recovered': COLORS['orange'],
    'failed': COLORS['red'],
}
```

**Figure polish (apply everywhere):**
- Subtle y-axis grid: `ax.yaxis.grid(True, alpha=0.3, linestyle='--')` with `ax.set_axisbelow(True)`
- Bar plots: `edgecolor='white'`, `linewidth=0.5`; value labels (white inside tall bars, black above short ones)
- Legends: `frameon=False`
- Titles: sentence case, not redundant with axis labels
- Save as both PDF and PNG at 300 DPI
- `figsize=(7, 4)` for full-width, `figsize=(7, 3)` for half-height

---

## DATA SOURCES

The run produces a JSON per sample with full step history. Each step has:
- `instruction_type`: `original_prompt`, `inspector_revision`, `inspector_revision_anchored`, `nudge_single_reinject`, `nudge_single_plain`
- `elapsed_sec`, `phase_sec`, `has_error`
- `scalar_found`, `execution_scalar`, `verbal_scalar`
- `execution_scalar_legacy`, `verbal_scalar_legacy` (old parser, for comparison)
- `anchoring_score` (keyword overlap with original question)
- `answer_region_text`, `answer_region_score`, `candidate_numbers`, `n_candidates`, `ambiguous_answer`

Ground truth is in the QRData split. Grading uses DSGym `exact_match` (strict) and LLaMA-3 (lenient).

---

## PART 1: HEADLINE NUMBERS (for \todo{} placeholders in main.tex)

Compute and save to `evaluation_results/headline_numbers.json`:

```json
{
  "n_samples": 153,
  "mode_a": {
    "strict_correct": null,
    "strict_pct": null,
    "lenient_rescued": null,
    "lenient_rescued_pct": null,
    "lenient_correct": null,
    "lenient_pct": null,
    "confirmed_wrong": null,
    "confirmed_wrong_pct": null,
    "strict_lenient_gap_pp": null,
    "outcome_counts": {
      "clean": null,
      "error_recovered": null,
      "nudge_recovered": null,
      "failed": null
    },
    "nudge_triggered_count": null,
    "nudge_triggered_pct": null,
    "nudge_recovered_count": null,
    "mean_anchoring_turn0": null,
    "mean_anchoring_code_turns": null,
    "std_anchoring_code_turns": null,
    "verbal_exec_disagree_legacy": null,
    "verbal_exec_disagree_legacy_pct": null,
    "verbal_exec_disagree_new": null,
    "verbal_exec_disagree_new_pct": null,
    "verbal_exec_disagree_llm": null,
    "verbal_exec_disagree_llm_pct": null,
    "samples_with_both_scalars": null,
    "total_pipeline_time_seconds": null
  },
  "mode_b": {
    "strict_correct": null,
    "strict_pct": null,
    "lenient_correct": null,
    "lenient_pct": null,
    "outcome_counts": {
      "clean": null,
      "error_recovered": null,
      "nudge_recovered": null,
      "failed": null
    },
    "nudge_triggered_count": null,
    "nudge_recovered_count": null
  },
  "parser_comparison": {
    "legacy_strict_accuracy": null,
    "new_strict_accuracy": null,
    "strict_delta_pp": null,
    "legacy_lenient_accuracy": null,
    "new_lenient_accuracy": null,
    "lenient_delta_pp": null
  },
  "answer_region": {
    "mean_score": null,
    "pct_fallback": null,
    "accuracy_high_confidence": null,
    "accuracy_fallback": null
  }
}
```

These numbers fill the following placeholders in the paper — map each field to the corresponding `\todo{}`:

| Paper location | Field |
|---|---|
| Abstract: "old-vs-new parser accuracy delta" | `parser_comparison.strict_delta_pp` |
| Contribution 1: "percentage-point gap" | `mode_a.strict_lenient_gap_pp` |
| Contribution 2: "delta" | `parser_comparison.strict_delta_pp` |
| Methodology: "total pipeline time" | `mode_a.total_pipeline_time_seconds` |
| Nudge design: "recovery rates under each mode" | `mode_a.nudge_recovered_count` vs `mode_b.nudge_recovered_count` |
| Methodology verbal-exec: "disagreement rates" | `mode_a.verbal_exec_disagree_*` |
| Table 1 (accuracy summary) | `mode_a.strict_*`, `lenient_*`, `confirmed_wrong_*` |
| Outcome taxonomy counts | `mode_a.outcome_counts.*` |
| Task anchoring means | `mode_a.mean_anchoring_turn0`, `mean_anchoring_code_turns`, `std_anchoring_code_turns` |
| Nudge recovery counts | `mode_a.nudge_triggered_*`, `nudge_recovered_*` |
| Answer-extraction: "accuracy by confidence band" | `answer_region.*` |
| Verbal-exec divergence counts | `mode_a.verbal_exec_disagree_*` |
| Conclusion: "XX percentage points" | `parser_comparison.strict_delta_pp` |
| Limitations: "fallback rate X%" | `answer_region.pct_fallback` |

---

## PART 2: TABLES

### Table 1: Accuracy summary (main text, Table~\ref{tab:accuracy})

Already structured in the paper. Just fill in from `headline_numbers.json`. No separate file needed — the numbers go directly into the LaTeX.

### Table P1: Old vs new parser head-to-head

**File:** `evaluation_results/parser_comparison/table_accuracy_comparison.csv`

| Metric | Legacy parser | New parser | Delta |
|--------|--------------|------------|-------|
| Strict accuracy (%) | X | X | +X pp |
| Lenient accuracy (%) | X | X | +X pp |
| Strict–lenient gap (pp) | X | X | −X pp |
| Verbal–exec disagreement rate (%) | X | X | −X pp |
| Samples needing nudge | X/153 | X/153 | −X |
| Failed samples | X | X | −X |

Compute for Mode A. If Mode B differs interestingly, add a second version.

To reconstruct legacy results: apply DSGym `exact_match` to `execution_scalar_legacy` vs ground truth.

### Table P2: Sample-level reclassification (old → new parser)

**File:** `evaluation_results/parser_comparison/table_reclassification.csv`

For every sample where the grading outcome CHANGED between legacy and new parser:

| sample_id | question (truncated 60 chars) | ground_truth | legacy_scalar | new_scalar | legacy_strict | new_strict | change_type |

Where `change_type` is: `false_negative_fixed`, `false_positive_lost`, `outcome_upgraded`, `outcome_downgraded`.

Print a summary header:
```
Total changed: X / 153
  false_negative_fixed: X
  false_positive_lost: X
  outcome_upgraded: X
  outcome_downgraded: X
```

### Table: Cluster summary

**File:** `evaluation_results/table_clusters.csv`

| cluster_id | topic_label | n | strict_accuracy_pct | lenient_accuracy_pct | pct_clean | pct_nudge_recovered | pct_failed | mean_nudge_count |

One row per cluster + an "All" row. Topic labels: read the questions in each cluster and assign a 2–3 word label (e.g., "descriptive stats", "hypothesis testing", "confidence intervals", "regression/correlation").

### Table: Cluster × outcome cross-tabulation

**File:** `evaluation_results/table_cluster_outcome_crosstab.csv`

Contingency table: rows = clusters, columns = outcome categories, cells = counts.

Run Fisher exact test (or chi-squared if expected counts are large enough). Save test result to `evaluation_results/cluster_outcome_test.txt`. Since n=153, treat as exploratory.

### Table: Mode A vs Mode B comparison

**File:** `evaluation_results/table_mode_comparison.csv`

| sample_id | question (truncated) | outcome_A | outcome_B | nudge_count_A | nudge_count_B | anchoring_final_A | anchoring_final_B | changed |

Flag samples where outcome differs — these are the key evidence for whether re-anchoring matters.

Summary at top:
```
Same outcome: X / 153
Different outcome: X / 153
  A better than B: X
  B better than A: X
```

### Table: Nudge effectiveness

**File:** `evaluation_results/table_nudge_effectiveness.csv`

For every nudged sample (Mode A):

| sample_id | question (truncated) | pre_nudge_had_scalar | pre_nudge_scalar | post_nudge_scalar | ground_truth | pre_nudge_correct | post_nudge_correct | nudge_rescued | nudge_redundant | nudge_hurt |

Summary:
```
Total nudged: X / 153
  Nudge was necessary (no scalar before): X
  Nudge rescued (wrong/missing → correct): X
  Nudge redundant (already correct): X
  Nudge hurt (correct → wrong): X
```

Repeat for Mode B.

### Table: Session-level dynamics (early vs late)

**File:** `evaluation_results/table_session_dynamics.csv`

Split 153 samples by index: early (1–76) vs late (77–153).

| metric | early_half | late_half |
|--------|-----------|----------|
| N samples | 76 | 77 |
| Strict accuracy (%) | X | X |
| Lenient accuracy (%) | X | X |
| Nudge trigger rate (%) | X | X |
| Mean anchoring (code turns) | X | X |
| Pct clean | X | X |
| Pct failed | X | X |

### Table: Human inspection worksheet

**File:** `evaluation_results/human_inspection_worksheet.csv`

This is the worksheet Kai uses to manually inspect all 153 samples. Pre-fill all columns from the automated run; leave `human_correct`, `human_notes`, and `error_category` blank for Kai to fill in.

| sample_id | question (full text) | ground_truth | dataset_file | execution_scalar | verbal_scalar | strict_correct | lenient_correct | outcome_A | outcome_B | nudge_count_A | nudge_count_B | verbal_exec_agree | answer_region_score | n_candidates | human_correct | error_category | human_notes |

Where:
- `human_correct`: Kai fills in TRUE/FALSE after reading the agent's full output
- `error_category`: one of `correct`, `parsing_error`, `drift`, `statistical_error`, `data_error`, `ambiguous_question`, `other`
- `human_notes`: free text for anything notable

Sort by: strict_correct ASC (failures first), then lenient_correct ASC, then sample_id. This puts the most important samples to inspect at the top.

Also generate a priority-flagged version (`human_inspection_priority.csv`) with only the samples most in need of inspection:
1. All strict failures (lenient-only or confirmed wrong)
2. All samples where Mode A and Mode B outcomes differ
3. All samples where verbal and execution scalars disagree
4. All samples where `answer_region_score < 0.1` (fallback)

Mark each with a `flag_reason` column explaining why it was flagged.

### Table: Full task-level outcomes (for online supplement)

**File:** `evaluation_results/table_all_task_outcomes.csv`

This table will appear in the online supplement as a complete record of all 153 tasks. Every row is one task.

| task_id | task_category | mode_a_outcome | mode_b_outcome | note |

Where:
- `task_id`: the QRData sample ID (e.g., `qrdata_17_17`)
- `task_category`: a brief category label from the Sentence-BERT clustering (e.g., "descriptive stats", "hypothesis testing", "confidence interval", "regression", "probability"). Use the cluster topic labels assigned during clustering.
- `mode_a_outcome`: one of `clean`, `error_recovered`, `nudge_recovered`, `failed`
- `mode_b_outcome`: same categories
- `note`: brief annotation for notable cases — e.g., "verbal-exec disagree", "lenient rescue only", "Mode A recovered but Mode B failed", "statistical error (wrong tail)", or blank if unremarkable

Sort by task_category, then task_id.

Also generate a LaTeX version (`table_all_task_outcomes.tex`) formatted as a `longtable` ready to paste into `supplement-body.tex`:

```latex
\begin{longtable}{llllp{5cm}}
\caption{Outcomes for all 153 numerical QRData tasks.}
\label{tab:all-outcomes} \\
\toprule
\textbf{Task ID} & \textbf{Category} & \textbf{Mode A} & \textbf{Mode B} & \textbf{Note} \\
\midrule
\endfirsthead
\toprule
\textbf{Task ID} & \textbf{Category} & \textbf{Mode A} & \textbf{Mode B} & \textbf{Note} \\
\midrule
\endhead
...rows...
\bottomrule
\end{longtable}
```

### Table: Stability experiment (replication + perturbation)

**File:** `evaluation_results/stability/table_stability.csv`

This comes from a separate run (not the main 153-sample run). One task, run under four conditions:

| Condition | N runs | Correct count | Correct pct | Outcome variance | Mean anchoring |
|-----------|--------|--------------|-------------|-----------------|---------------|
| Replication, Mode A | 10 | X | X% | X | X |
| Replication, Mode B | 10 | X | X% | X | X |
| Perturbation, Mode A | 10 | X | X% | X | X |
| Perturbation, Mode B | 10 | X | X% | X | X |

"Perturbation" = 10 semantically equivalent rephrasings of the same question.

---

## PART 3: FIGURES

### Figure 2: Task-anchoring trajectory (replaces current placeholder)

**File:** `evaluation_results/fig_anchoring_trajectory.pdf`

X-axis: step index (0, 1, 2, ...). Y-axis: anchoring score [0, 1].
- Faint lines (alpha=0.15) per sample, colored by outcome (OUTCOME_COLORS)
- Bold black line: rolling mean
- Optional: mark step types with different markers (●=original, ▲=revision, ★=nudge)
- Horizontal dashed line at overall mean anchoring

Use Mode A data.

### Figure 3: Verbal–execution scatter (replaces current placeholder)

**File:** `evaluation_results/fig_verbal_vs_execution.pdf`

Two-panel figure:
- Left: full-range scatter of verbal scalar vs execution scalar
- Right: zoomed to |value| ≤ 5

Color: agree (COLORS['blue']) vs disagree (COLORS['red']). Diagonal y=x line in gray.

Report the three disagreement rates in a text annotation on the figure:
- Legacy parser: X/N
- New parser: X/N
- LLM judge: X/N

### Figure: Old vs new parser — gap decomposition (main text)

**File:** `evaluation_results/parser_comparison/fig_gap_decomposition.pdf`

Two stacked bars (legacy pipeline, new pipeline), each summing to 153:
- Strict correct (COLORS['blue'])
- Lenient rescued (COLORS['gold'])
- Failed (COLORS['red'])

The gold segment should shrink from legacy to new. Add count + percentage annotations on each segment.

### Figure: Old vs new parser — outcome redistribution

**File:** `evaluation_results/parser_comparison/fig_outcome_redistribution.pdf`

Grouped bar chart (simpler than Sankey):
- x-axis: outcome categories (clean, error_recovered, nudge_recovered, failed)
- Two bars per category: legacy (hatched) vs new (solid)
- Use OUTCOME_COLORS
- Annotate net change ("+5", "−3") above each pair

### Figure: UMAP clustering

**File:** `evaluation_results/fig_umap_clusters.pdf`

1. Embed 153 questions with Sentence-BERT (`all-MiniLM-L6-v2`)
2. UMAP to 2D (n_neighbors=10, min_dist=0.1, random_state=42)
3. k-means with k chosen by silhouette (k=3..8); HDBSCAN as robustness check
4. Scatter colored by outcome (OUTCOME_COLORS), light convex hulls per cluster
5. Label each cluster with a 2–3 word topic label

Also produce a companion cluster-level summary table (see Tables above).

### Figure: Mode A vs Mode B nudge comparison

**File:** `evaluation_results/fig_nudge_mode_comparison.pdf`

Two panels:
- (a) Paired bar chart: outcome category counts under Mode A vs Mode B (OUTCOME_COLORS, hatching to distinguish modes)
- (b) Anchoring trajectory comparison: Mode A mean (solid) vs Mode B mean (dashed) across steps. Look for an anchoring spike at the nudge step under Mode A.

### Figure: Answer-region confidence vs accuracy

**File:** `evaluation_results/parser_comparison/fig_region_confidence.pdf`

Binned line plot: divide `answer_region_score` into 5–8 bins, compute strict accuracy per bin, plot as step function with Wilson CI error bars. Shows whether higher confidence → higher accuracy.

### Figure: Stability experiment

**File:** `evaluation_results/stability/fig_stability.pdf`

Strip plot or box plot: x-axis = condition (replication A, replication B, perturbation A, perturbation B), y-axis = correctness (0/1) or anchoring score. Show individual runs as jittered dots.

---

## PART 4: CASE STUDY VERIFICATION

**Folder:** `evaluation_results/case_studies/`

For each of the three case-study samples (qrdata_17_17, qrdata_35_35, qrdata_49_49):
- `case_<id>_step_history.json` — full step history
- `case_<id>_summary.txt` — plain-text summary: question, ground truth, each step's instruction type + anchoring + error + scalar, final outcome, grading

These verify the case-study narratives in the paper and supplement.

---

## PART 5: SUPPLEMENT-SPECIFIC

### Supplement S.5: Verbal–execution disagreement table

Update the disagreement examples table in `supplement-body.tex` with counts from the 153-sample run:
- How many disagreements are step-number capture?
- How many are extraction error?
- How many are confidence-level confusion?
- How many are genuine execution errors?

Save the breakdown to `evaluation_results/table_disagreement_rootcause.csv`.

### Supplement S.4: Verify nudge case study

Confirm that sample qrdata_35_35 still triggers a nudge and recovers under the 153-sample run. If the sample ID changed, identify the best replacement.

### Supplement: Full task-level outcomes table (new section S.7)

Add a new section to `supplement-body.tex` after S.6 (Full Agent Transcripts):

```latex
\section{Full Task-Level Outcomes}
\label{supp:all-outcomes}

Table~\ref{tab:all-outcomes} lists the outcome for each of the $153$ numerical QRData tasks under both nudge modes.

\input{evaluation_results/table_all_task_outcomes.tex}
```

This uses the `longtable` generated above. Make sure `\usepackage{longtable}` is added to the preamble of both `main.tex` and `supplement.tex`.

---

## EXECUTION ORDER

1. **Load data**: read all 153 × 2 mode JSON results + QRData ground truths
2. **Headline numbers**: compute and save `headline_numbers.json`
3. **Tables**: generate all CSV tables
4. **Figures**: generate all figures (PDF + PNG)
5. **Case studies**: extract and verify
6. **Supplement updates**: compute disagreement root-cause breakdown
7. **Stability** (separate run): generate stability table + figure

Steps 1–6 use the main 153-sample run. Step 7 is a separate experiment.

---

## CHECKLIST

- [ ] All figures use Tol colorblind-safe palette
- [ ] All figures: top/right spines removed, value labels on bars
- [ ] All figures saved as PDF + PNG at 300 DPI
- [ ] All CSVs: headers, UTF-8
- [ ] `headline_numbers.json` has no null values
- [ ] Legacy parser results reconstructed from `_legacy` fields
- [ ] Reclassification table covers all changed samples
- [ ] UMAP uses Sentence-BERT (not TF-IDF)
- [ ] Mode A and Mode B both processed
- [ ] Fisher exact test on cluster × outcome saved
- [ ] Session dynamics (early vs late) computed
- [ ] Nudge effectiveness computed for both modes
- [ ] All counts sum to 153
- [ ] Case studies verified against step histories
- [ ] Stability experiment (if run is complete) processed separately
- [ ] Human inspection worksheet generated with all 153 rows, priority-flagged version included
- [ ] Full task-level outcomes table generated (CSV + LaTeX longtable)
- [ ] Supplement S.7 section added to supplement-body.tex
