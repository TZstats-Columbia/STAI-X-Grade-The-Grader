"""
Process no-nudge outputs to produce table_prenudge_presence artifacts.

This script processes no-nudge outputs and writes:
- evaluation_results/rebuttal/table_prenudge_presence.csv
- evaluation_results/rebuttal/table_prenudge_presence.tex

Default behavior:
- Read no-nudge table: evaluation_results/no_nudge/table_per_sample.csv
- Read Mode A results JSON for post-nudge scalar export
- Keep only outcome == nudge_recovered
- Produce table_prenudge_presence fields directly from no_nudge outputs
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_NO_NUDGE_CSV = REPO_ROOT / "evaluation_results" / "no_nudge" / "table_per_sample.csv"
DEFAULT_RESULTS_JSON = (
    REPO_ROOT
    / "evaluation_results"
    / "run_20260509_144605_numerical_rerun"
    / "qrdata_lambda_inproc_a_results.json"
)
DEFAULT_OUTPUT_CSV = REPO_ROOT / "evaluation_results" / "rebuttal" / "table_prenudge_presence.csv"
DEFAULT_OUTPUT_TEX = REPO_ROOT / "evaluation_results" / "rebuttal" / "table_prenudge_presence.tex"
DEFAULT_OUTCOME = "nudge_recovered"

OUTPUT_FIELDS = [
    "sample_id",
    "ground_truth",
    "pre_nudge_scalar_found",
    "pre_nudge_scalar",
    "pre_nudge_strict",
    "correct_in_raw_output",
    "category",
    "post_nudge_scalar",
    "post_nudge_strict",
]

NUMBER_PATTERN = re.compile(
    r"(?<![a-zA-Z_])"
    r"-?\d+(?:,\d{3})*"
    r"(?:\.\d+)?"
    r"(?:[eE][+-]?\d+)?"
    r"(?![a-zA-Z_\[])",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Process no_nudge outputs and produce table_prenudge_presence CSV/TeX"
    )
    parser.add_argument("--no-nudge-csv", type=Path, default=DEFAULT_NO_NUDGE_CSV)
    parser.add_argument("--results-json", type=Path, default=DEFAULT_RESULTS_JSON)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--output-tex", type=Path, default=DEFAULT_OUTPUT_TEX)
    parser.add_argument("--outcome", default=DEFAULT_OUTCOME)
    return parser.parse_args()


def parse_number(value: Any) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.upper() in {"UNCLEAR", "NA", "NONE", "NULL"}:
        return None

    is_percent = text.endswith("%")
    if is_percent:
        text = text[:-1].strip()

    try:
        number = float(text.replace(",", ""))
    except ValueError:
        match = NUMBER_PATTERN.search(text)
        if not match:
            return None
        try:
            number = float(match.group(0).replace(",", ""))
        except ValueError:
            return None

    if is_percent:
        number /= 100.0
    return number


def within_three_percent(pred: Optional[float], truth: Optional[float]) -> bool:
    if pred is None or truth is None:
        return False
    if truth == 0:
        return abs(pred - truth) <= 0.03
    return abs(pred - truth) <= 0.03 * abs(truth)


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def load_json(path: Path) -> Any:
    with path.open() as f:
        return json.load(f)


def extract_post_nudge_scalar(result: Dict[str, Any]) -> str:
    for step in reversed(result.get("step_history", [])):
        exec_scalar = step.get("execution_scalar")
        if exec_scalar is not None:
            return str(exec_scalar)
        verbal_scalar = step.get("verbal_scalar")
        if verbal_scalar is not None:
            return str(verbal_scalar)

    prediction = result.get("prediction")
    if prediction is not None and str(prediction).strip() != "":
        return str(prediction).strip()
    return ""


def build_rows(
    no_nudge_rows: List[Dict[str, str]],
    results_by_id: Dict[str, Dict[str, Any]],
    outcome_filter: str,
) -> List[Dict[str, str]]:
    out_rows: List[Dict[str, str]] = []

    filtered = [r for r in no_nudge_rows if r.get("outcome") == outcome_filter]
    filtered.sort(key=lambda r: r.get("sample_id", ""))

    for row in filtered:
        sample_id = row.get("sample_id", "")
        ground_truth = row.get("ground_truth", "")

        extracted = (row.get("pre_nudge_lenient_extracted") or "").strip()
        found = extracted != "" and extracted.upper() != "UNCLEAR"
        pre_scalar = extracted if found else ""

        if not found:
            correct = "NA"
            category = "answer_absent"
        else:
            agrees = within_three_percent(parse_number(pre_scalar), parse_number(ground_truth))
            correct = "TRUE" if agrees else "FALSE"
            category = (
                "answer_present_already_correct"
                if agrees
                else "answer_present_not_already_correct"
            )

        result = results_by_id.get(sample_id, {})
        post_scalar = extract_post_nudge_scalar(result)

        out_rows.append(
            {
                "sample_id": sample_id,
                "ground_truth": ground_truth,
                "pre_nudge_scalar_found": "True" if found else "False",
                "pre_nudge_scalar": pre_scalar,
                "pre_nudge_strict": "True"
                if str(row.get("pre_nudge_strict", "")).strip().lower() == "true"
                else "False",
                "correct_in_raw_output": correct,
                "category": category,
                "post_nudge_scalar": post_scalar,
                "post_nudge_strict": "True"
                if str(row.get("final_strict", "")).strip().lower() == "true"
                else "False",
            }
        )

    return out_rows


def write_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    if not rows:
        raise ValueError("No rows to write")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _pct(k: int, n: int) -> float:
    return round(100.0 * k / n, 1) if n else 0.0


def write_tex_summary(path: Path, rows: List[Dict[str, str]]) -> None:
    total = len(rows)
    absent = sum(1 for r in rows if r.get("category") == "answer_absent")
    present_already = sum(
        1 for r in rows if r.get("category") == "answer_present_already_correct"
    )
    present_not_already = sum(
        1 for r in rows if r.get("category") == "answer_present_not_already_correct"
    )
    present_total = present_already + present_not_already

    row_end = r"\\"
    lines = [
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Category & $n$ & \% of nudge-recovered \\",
        r"\midrule",
        f"Answer absent (lenient scalar not found pre-nudge) & {absent} & {_pct(absent, total):.1f}\\% {row_end}",
        f"Answer present in raw output (total)               & {present_total} & {_pct(present_total, total):.1f}\\% {row_end}",
        f"\\quad of which already correct pre-nudge           & {present_already} & {_pct(present_already, total):.1f}\\% {row_end}",
        f"\\quad of which present but not already correct     & {present_not_already} & {_pct(present_not_already, total):.1f}\\% {row_end}",
        r"\midrule",
        f"Total nudge-recovered & {total} & 100\\% {row_end}",
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def main() -> None:
    args = parse_args()

    no_nudge_rows = load_csv(args.no_nudge_csv)
    results = load_json(args.results_json)
    results_by_id = {r.get("sample_id"): r for r in results if r.get("sample_id")}

    out_rows = build_rows(no_nudge_rows, results_by_id, args.outcome)
    write_csv(args.output_csv, out_rows)
    write_tex_summary(args.output_tex, out_rows)

    print(f"Wrote {len(out_rows)} rows to {args.output_csv}")
    print(f"Wrote TeX summary to {args.output_tex}")


if __name__ == "__main__":
    main()
