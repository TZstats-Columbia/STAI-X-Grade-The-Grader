# scripts status and reproducibility guide

This file tracks which scripts are part of the current reproducible workflow, which are optional analyses, and which are utility or legacy helpers.

Status labels:
- core: used in the main benchmark and paper-artifact workflow
- analysis: used for downstream analysis or ablation, not required for a basic run
- utility: setup or inspection helper
- legacy/manual: standalone or ad hoc; not part of the main reproducible pipeline

## recommended reproducible path

1. Run setup helpers:
   - `python scripts/setup_lambda_config.py --allow-missing-key --silent`
   - `python scripts/check_qrdata_updates.py --silent-up-to-date`
2. Run benchmark:
   - `python -u scripts/main.py`
3. Generate paper artifacts:
   - `python -u scripts/generate_paper_results.py --input-dir <run_dir> --output-dir evaluation_results --run-name qrdata_lambda_inproc`
4. Generate drift exports and plots:
   - `python -u scripts/drift_analysis.py`
   - `python -u scripts/drift_plot.py`
   - (Optional, Panel A variants only) `python -c "import scripts.drift_plot as p; p.plot_panel_a_all_variants()"`
5. (Optional) Generate case-level grading prompt transparency report:
   - `python scripts/prompt-report.py --case-token 35_35`
   - Canonical output: `evaluation_results/case_studies/case_35_35_llm_use_report.md`

## script inventory

| Script | Status | Purpose | Typical dependency/order |
| --- | --- | --- | --- |
| `scripts/main.py` | core | Main DSGym evaluation runner with checkpoint/resume | Primary entry point |
| `scripts/lambda_dsgym_wrapper.py` | core | LAMBDA adapter, nudge logic, parser/grading instrumentation | Used by `scripts/main.py` |
| `scripts/setup_lambda_config.py` | utility | Generates local LAMBDA config from environment key | Run before `scripts/main.py` |
| `scripts/check_qrdata_updates.py` | utility | Compares local QRData copy to upstream DSGym | Optional preflight check |
| `scripts/generate_paper_results.py` | core | Builds headline numbers, tables, and figures from run outputs | Run after `scripts/main.py` |
| `scripts/drift_analysis.py` | core | Exports drift taxonomy CSVs from evaluation results | Run after `scripts/main.py` |
| `scripts/drift_plot.py` | core | Generates drift figures from `drift_analysis` CSVs and Panel A variant PNGs (`mode_a`, `mode_b`, `mode_ab_combined`) | Run after `scripts/drift_analysis.py` |
| `scripts/judge.py` | analysis | Optional re-grading pass for strict failures using external model providers | Run after `scripts/main.py` |
| `scripts/reprocess_results.py` | analysis | Reprocesses existing result JSONs with extraction/judge logic | Run on prior outputs |
| `scripts/no_nudge_ablation.py` | analysis | Reconstructs pre-nudge baseline and computes no-nudge ablation outputs | Run after Mode A results exist |
| `scripts/process_nudging.py` | analysis | Processes `evaluation_results/no_nudge/` outputs into rebuttal summary artifacts (`table_prenudge_presence.csv` and `table_prenudge_presence.tex`) | Run after `scripts/no_nudge_ablation.py` |
| `scripts/run_stability_analysis.py` | analysis | Targeted replication/perturbation study for one sample | Independent analysis run |
| `scripts/build_report.py` | legacy/manual | Converts judged JSON to a markdown report | Depends on `scripts/judge.py` output |
| `scripts/prompt-report.py` | utility | Generates case-level prompt transparency report with step table + wrapper prompt appendix | Run after case studies exist in `evaluation_results/case_studies` |
| `scripts/inspect_qrdata.py` | utility | Quick dataset schema/record preview helper | Standalone inspection |
| `scripts/run_lambda.py` | legacy/manual | Local Gradio client loop for repeated runs (contains local path assumptions) | Not used by main DSGym pipeline |
| `scripts/rubric_scorer.py` | legacy/manual | Scores `results/run_*.md` logs from `run_lambda.py` workflow | Not used by current main pipeline |
| `scripts/test.py` | legacy/manual | Ad hoc Kaggle submission/downloader test script | Standalone test utility |

## notebooks

- `scripts/lambda_drift_analysis.ipynb` and `scripts/rebuttal_analysis.ipynb` are exploratory notebooks.
- They are not required to reproduce the main pipeline outputs.

## panel a variants reproducibility note

- Entry point: `plot_panel_a_all_variants()` in `scripts/drift_plot.py`.
- Required inputs:
   - latest Mode A and Mode B result files under `evaluation_results/` (or latest `run_*` subfolder),
   - `evaluation_results/no_nudge/pre_nudge_states.json`,
   - `evaluation_results/no_nudge/lenient_on_prenudge.json`.
- Outputs:
   - `drift_analysis/figures/fig_panel_a_mode_a_standalone.png`
   - `drift_analysis/figures/fig_panel_a_mode_b_standalone.png`
   - `drift_analysis/figures/fig_panel_a_mode_ab_combined.png`
