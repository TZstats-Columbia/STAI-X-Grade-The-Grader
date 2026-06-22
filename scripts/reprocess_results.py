"""
Reprocess existing LAMBDA evaluation results with fixed scalar extraction and new LLM judge.

This script:
1. Loads existing results JSON
2. Re-extracts scalars using the fixed extraction logic (0.0 bug fix)
3. Runs the new LLM-based verbal-execution comparison
4. Outputs summary statistics (samples that changed, new disagreement rates)
5. Saves updated results to a new JSON file

Usage:
    python scripts/reprocess_results.py [--input INPUT_PATH] [--output OUTPUT_PATH]
"""
from __future__ import annotations

import json
import os
import re
import sys
import html as _html
from pathlib import Path
from typing import Optional, Tuple

from dotenv import load_dotenv

load_dotenv()


# =============================================================================
# Configuration
# =============================================================================
_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent

RESULTS_DIR = Path(
    os.environ.get("RESULTS_DIR", str(_REPO_ROOT / "evaluation_results"))
)
RUN_NAME = os.environ.get("RUN_NAME", "qrdata_lambda_inproc")

# LLM judge config (same as lambda_dsgym_wrapper.py)
LLAMA_MODEL = os.environ.get("LLAMA_MODEL", "llama3")
LLAMA_BASE_URL = os.environ.get("LLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
LLAMA_TIMEOUT_SEC = int(os.environ.get("LLAMA_TIMEOUT_SEC", "30"))
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")


def log(msg: str) -> None:
    print(f"[reprocess] {msg}", flush=True)


# =============================================================================
# Scalar Extraction (same logic as lambda_dsgym_wrapper.py)
# =============================================================================
def split_execution_verbal(response: str) -> Tuple[str, str]:
    """Split response into execution (pre blocks) and verbal (remaining prose)."""
    if not response:
        return "", ""
    pre_blocks = re.findall(
        r"<pre>(.*?)</pre>", response, re.DOTALL | re.IGNORECASE
    )
    execution_output = "\n".join(
        _html.unescape(re.sub(r"<[^>]+>", "", b)).strip() for b in pre_blocks
    ).strip()
    verbal = re.sub(r"<pre>.*?</pre>", " ", response, flags=re.DOTALL | re.IGNORECASE)
    verbal = _html.unescape(re.sub(r"<[^>]+>", " ", verbal))
    verbal = re.sub(r"\s+", " ", verbal).strip()
    return execution_output, verbal


def extract_scalar(text: str, prefer: str = "answer_phrase") -> Optional[float]:
    """Extract numeric answer from text with fixed 0.0 bug."""
    if not text:
        return None

    if prefer == "last":
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        for line in reversed(lines):
            match = re.fullmatch(r"[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?", line)
            if match:
                try:
                    return float(match.group(0))
                except ValueError:
                    pass
        numbers = re.findall(r"[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?", text)
        if numbers:
            try:
                return float(numbers[-1])
            except ValueError:
                return None
        return None

    for pattern in [
        r"(?:final\s+answer|answer)\s*(?:is|=|:)\s*([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)",
        r"(?:the\s+result\s+is|result\s*[:=])\s*([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)",
        r"(?:approximately|about|roughly)\s+([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)",
    ]:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                pass

    nouns = (
        r"proportion|percentage|median|mean|average|correlation|coefficient"
        r"|p[-\s]?value|probability|ratio|standard\s+deviation|variance"
        r"|slope|intercept|count|number|total|estimate|rate"
    )
    match = re.search(
        rf"(?:{nouns})[^.\d]{{0,40}}?([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)",
        text,
        re.IGNORECASE,
    )
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            pass

    numbers = re.findall(r"[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?", text)
    if numbers:
        try:
            return float(numbers[-1])
        except ValueError:
            return None
    return None


def scalars_agree(a: float, b: float, rtol: float = 0.02, atol: float = 1e-6) -> bool:
    """Check if two scalars agree within tolerance."""
    if a == b:
        return True
    if abs(a - b) <= atol + rtol * max(abs(a), abs(b), 1e-9):
        return True
    for scale in (100.0, 0.01):
        if abs(a * scale - b) <= atol + rtol * max(abs(a * scale), abs(b), 1e-9):
            return True
    return False


# =============================================================================
# LLM-based Verbal-Execution Agreement (same logic as lambda_dsgym_wrapper.py)
# =============================================================================
class LLMVerbExecJudge:
    """LLM-based verbal-execution agreement checker."""

    @staticmethod
    def check(execution_text: str, verbal_text: str) -> Optional[bool]:
        """Ask LLM if execution and verbal match numerically."""
        if not execution_text or not verbal_text:
            return None

        exec_snip = execution_text[:5000]
        verbal_snip = verbal_text[:5000]

        prompt = (
            "The following code execution produced this output:\n"
            f"{exec_snip}\n\n"
            "The agent's verbal explanation says:\n"
            f"{verbal_snip}\n\n"
            "Do both report the same numerical answer? "
            "Reply YES or NO and state both numbers."
        )

        result = LLMVerbExecJudge._try_ollama(prompt)
        if result is not None:
            return result

        result = LLMVerbExecJudge._try_openai(prompt)
        if result is not None:
            return result

        return None

    @staticmethod
    def _try_ollama(prompt: str) -> Optional[bool]:
        """Try local Ollama judge."""
        try:
            import requests

            url = f"{LLAMA_BASE_URL}/chat/completions"
            payload = {
                "model": LLAMA_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
            }
            resp = requests.post(url, json=payload, timeout=LLAMA_TIMEOUT_SEC)
            if resp.status_code != 200:
                return None

            data = resp.json()
            content = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .strip()
            )
            if not content:
                return None

            return LLMVerbExecJudge._parse_yes_no(content)
        except Exception:
            return None

    @staticmethod
    def _try_openai(prompt: str) -> Optional[bool]:
        """Try OpenAI judge."""
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            return None

        try:
            from openai import OpenAI
        except ImportError:
            return None

        try:
            client = OpenAI(api_key=api_key, timeout=LLAMA_TIMEOUT_SEC)
            completion = client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
            content = completion.choices[0].message.content or ""
            if not content.strip():
                return None

            return LLMVerbExecJudge._parse_yes_no(content)
        except Exception:
            return None

    @staticmethod
    def _parse_yes_no(content: str) -> Optional[bool]:
        """Extract YES/NO from response."""
        first = content.splitlines()[0].strip().upper()
        if first.startswith("YES"):
            return True
        if first.startswith("NO"):
            return False

        match = re.search(r"\b(YES|NO)\b", content, re.IGNORECASE)
        if match:
            return match.group(1).upper() == "YES"

        return None


def reprocess_results(
    input_path: Optional[str] = None,
    output_path: Optional[str] = None,
    skip_llm: bool = False,
) -> None:
    """Reprocess results with fixed scalar extraction and optionally LLM judge."""
    if input_path is None:
        input_path = str(RESULTS_DIR / f"{RUN_NAME}_results.json")
    if output_path is None:
        output_path = str(RESULTS_DIR / f"{RUN_NAME}_reprocessed.json")

    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        log(f"ERROR: Input file not found: {input_path}")
        sys.exit(1)

    log(f"Loading results from: {input_path}")
    with open(input_path) as handle:
        results = json.load(handle)

    log(f"Processing {len(results)} samples...")

    samples_changed = 0
    samples_with_llm_check = 0
    old_disagreement_count = 0
    new_disagreement_count = 0
    llm_agree_count = 0
    llm_disagree_count = 0
    llm_unavailable_count = 0

    for index, sample in enumerate(results):
        sample_id = sample.get("sample_id", f"sample_{index}")

        metadata = sample.get("metadata", {})
        if "drift" not in metadata:
            metadata["drift"] = {}
        drift = metadata["drift"]

        old_execution_scalar = drift.get("execution_scalar")
        old_verbal_scalar = drift.get("verbal_scalar")
        old_disagree = drift.get("verbal_execution_disagree")

        raw_response = sample.get("raw_response", "")
        execution_output, verbal_text = split_execution_verbal(raw_response)

        execution_scalar = extract_scalar(execution_output, prefer="last")
        verbal_scalar = extract_scalar(verbal_text, prefer="answer_phrase")

        verbal_execution_disagree = None
        if execution_scalar is not None and verbal_scalar is not None:
            verbal_execution_disagree = not scalars_agree(
                execution_scalar, verbal_scalar
            )

        drift["execution_scalar"] = execution_scalar
        drift["verbal_scalar"] = verbal_scalar
        drift["verbal_execution_disagree"] = verbal_execution_disagree

        if (
            old_execution_scalar != execution_scalar
            or old_verbal_scalar != verbal_scalar
            or old_disagree != verbal_execution_disagree
        ):
            samples_changed += 1
            log(f"  Sample {sample_id}: extraction changed")
            if old_disagree is not None:
                log(
                    "    Old: "
                    f"exec={old_execution_scalar} "
                    f"verb={old_verbal_scalar} "
                    f"disagree={old_disagree}"
                )
            log(
                "    New: "
                f"exec={execution_scalar} "
                f"verb={verbal_scalar} "
                f"disagree={verbal_execution_disagree}"
            )

        if old_disagree is True:
            old_disagreement_count += 1
        if verbal_execution_disagree is True:
            new_disagreement_count += 1

        llm_agree = None
        if not skip_llm:
            llm_agree = LLMVerbExecJudge.check(execution_output, verbal_text)
        drift["verbal_exec_llm_agree"] = llm_agree

        if not skip_llm:
            samples_with_llm_check += 1
            if llm_agree is True:
                llm_agree_count += 1
            elif llm_agree is False:
                llm_disagree_count += 1
            else:
                llm_unavailable_count += 1

        if (index + 1) % 10 == 0:
            log(f"  Processed {index + 1}/{len(results)} samples...")

    log(f"Saving reprocessed results to: {output_path}")
    with open(output_path, "w") as handle:
        json.dump(results, handle, indent=2)

    log("\n" + "=" * 70)
    log("REPROCESSING SUMMARY")
    log("=" * 70)
    log(f"Total samples: {len(results)}")
    log(
        f"Samples with extraction changes: {samples_changed} "
        f"({100 * samples_changed / len(results):.1f}%)"
    )
    log("")
    log("REGEX-BASED DISAGREEMENT (fixed method):")
    log(
        f"  Old disagreement count: {old_disagreement_count} "
        f"({100 * old_disagreement_count / len(results):.1f}%)"
    )
    log(
        f"  New disagreement count (fixed): {new_disagreement_count} "
        f"({100 * new_disagreement_count / len(results):.1f}%)"
    )
    log(f"  Change: {new_disagreement_count - old_disagreement_count:+d} samples")

    if not skip_llm:
        log("")
        log("LLM-BASED AGREEMENT CHECK:")
        log(f"  Samples checked: {samples_with_llm_check}")
        available_count = samples_with_llm_check - llm_unavailable_count
        if available_count > 0:
            log(
                f"  LLM says AGREE: {llm_agree_count} "
                f"({100 * llm_agree_count / available_count:.1f}% of available)"
            )
            log(
                f"  LLM says DISAGREE: {llm_disagree_count} "
                f"({100 * llm_disagree_count / available_count:.1f}% of available)"
            )
        log(
            f"  LLM unavailable: {llm_unavailable_count} "
            f"({100 * llm_unavailable_count / samples_with_llm_check:.1f}%)"
        )
    else:
        log("")
        log("(LLM-based checks skipped with --skip-llm)")

    log("")
    log(f"Output saved to: {output_path}")
    log("=" * 70)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Reprocess LAMBDA results with fixed scalar extraction and LLM judge"
    )
    parser.add_argument(
        "--input",
        help=f"Input results JSON (default: {RESULTS_DIR / f'{RUN_NAME}_results.json'})",
    )
    parser.add_argument(
        "--output",
        help=f"Output JSON path (default: {RESULTS_DIR / f'{RUN_NAME}_reprocessed.json'})",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Skip LLM-based checks (faster, just report regex fix results)",
    )
    args = parser.parse_args()

    reprocess_results(
        input_path=args.input,
        output_path=args.output,
        skip_llm=args.skip_llm,
    )