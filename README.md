# Grade the Grader: Lessons from Evaluating an Agentic Data Analysis System

> **Published:** Accepted for publication and poster presentation at the **Proceedings of STAI-X 2026** ([statsupai.org/STAIX2026](https://statsupai.org/STAIX2026/index.html)).
> **arXiv:** [https://arxiv.org/abs/2606.24839](https://arxiv.org/abs/2606.24839)

This repository is a contributor-focused evaluation harness for analyzing how multi-agent data-science outputs are graded. It evaluates LAMBDA on DSGym QRData (153 numerical tasks), and helps you separate true model failures from grading artifacts.

## Contributor Summary

Use this repo to:

1. Run two intervention modes (targeted re-anchoring vs generic nudge) on the same benchmark.
2. Regenerate headline metrics, paper tables, and case-study outputs from a run directory.
3. Debug parsing noise vs task-intent drift using per-turn traces and drift exports.

Current headline metrics (from `evaluation_results/headline_numbers.json`):

- Mode A strict: 62/153 (40.52%), lenient: 70/153 (45.75%)
- Mode B strict: 66/153 (43.14%), lenient: 71/153 (46.41%)
- Parser fix (Mode A strict): 12.42% -> 40.52% (+28.10 pp)

## Fast Workflow

1. Run benchmark execution with `scripts/main.py`.
2. Build paper artifacts with `scripts/generate_paper_results.py`.
3. Export drift datasets and figures with `scripts/drift_analysis.py` and `scripts/drift_plot.py`.
4. (Optional) Generate case-level grading prompt report with `scripts/prompt-report.py --case-token 35_35`.

## Core Scripts

- `scripts/main.py`: benchmark runner, checkpoint/resume, mode control
- `scripts/lambda_dsgym_wrapper.py`: LAMBDA adapter and per-turn instrumentation
- `scripts/generate_paper_results.py`: headline numbers, summary tables, case studies
- `scripts/drift_analysis.py`: drift taxonomy and CSV exports
- `scripts/drift_plot.py`: drift figures, including Panel A variants (`mode_a`, `mode_b`, `mode_ab_combined`)
- `scripts/reprocess_results.py`: optional re-score pass for legacy outputs with updated extraction logic
- `scripts/prompt-report.py`: case-level prompt transparency report generator (step table + grading prompt appendix)

For script status and recommended run order, see `scripts/README.md`.

## Outputs

- `evaluation_results/`: run outputs, headline metrics, summary tables, parser comparisons, case studies
- `drift_analysis/`: per-sample/per-turn drift exports and figures

Common artifact files:

- `evaluation_results/headline_numbers.json`
- `evaluation_results/table_mode_comparison.csv`
- `evaluation_results/table_mode_comparison_summary.txt`
- `evaluation_results/table_all_task_outcomes.csv`
- `evaluation_results/table_nudge_effectiveness.csv`
- `evaluation_results/parser_comparison/`
- `evaluation_results/case_studies/`
- `evaluation_results/case_studies/case_35_35_llm_use_report.md`
- `drift_analysis/per_sample.csv`
- `drift_analysis/drift_trajectory.csv`
- `drift_analysis/figures/`

## Reproduce The Current Results

Environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r LAMBDA/requirements.txt
pip install -e ./DSGym
python scripts/setup_lambda_config.py --allow-missing-key --silent
```

Run benchmark (all samples):

```bash
export EVAL_LIMIT=0
export NUDGE_MODES=A,B
export RESULTS_DIR=./evaluation_results
export RUN_NAME=qrdata_lambda_inproc
python -u scripts/main.py
```

Generate paper artifacts from a run folder:

```bash
python -u scripts/generate_paper_results.py \
  --input-dir evaluation_results/<run_dir> \
  --output-dir evaluation_results \
  --run-name qrdata_lambda_inproc
```

Refresh drift exports:

```bash
python -u scripts/drift_analysis.py
python -u scripts/drift_plot.py
```

Reproduce Panel A variant figures only (mode A, mode B, and A+B combined):

```bash
python -c "import scripts.drift_plot as p; p.plot_panel_a_all_variants()"
```

Reproducibility note for Panel A variants:

- The script auto-selects the latest `*_a_results.json` and `*_b_results.json` under `evaluation_results/` (including latest matching `run_*` subdirectory).
- The "without nudging" baselines are read from `evaluation_results/no_nudge/pre_nudge_states.json` and `evaluation_results/no_nudge/lenient_on_prenudge.json`.
- If those no-nudge files are missing, the baseline curves will be sparse/empty; regenerate them with `scripts/no_nudge_ablation.py` before plotting.
- Output files are written to `drift_analysis/figures/` as `fig_panel_a_mode_a_standalone.png`, `fig_panel_a_mode_b_standalone.png`, and `fig_panel_a_mode_ab_combined.png`.

## Configuration Knobs

Evaluation (`scripts/main.py`):

- `EVAL_LIMIT` (`0` means full split)
- `QUESTION_TYPE_FILTER`
- `NUDGE_MODES` (typically `A,B`)
- `TASK_TIMEOUT_SEC`
- `RUN_NAME`, `RUN_DIR`, `RESULTS_DIR`

Judging (`scripts/judge.py`):

- `MODEL_PROVIDER` (`openai`, `gemini`, `llama`)
- Provider credentials and model/base-url variables

## Repository Structure

```text
.
├── scripts/
├── evaluation_results/
├── drift_analysis/
├── DSGym/
└── LAMBDA/
```

## Citation

If you use this repository or artifacts, please cite:

- TZstats-Columbia (2026), *Grade the Grader: Evaluating LLM-Based Grading of Data Science Agents*, Proceedings of STAI-X 2026. arXiv: [2606.24839](https://arxiv.org/abs/2606.24839)

And the underlying systems:

- Sun et al. (2026), LAMBDA: A Large Model Based Data Agent
- Nie et al. (2026), DSGym: A Holistic Framework for Evaluating and Training Data Science Agents
- Kapoor et al. (2025), Holistic Agent Leaderboard
