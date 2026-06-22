#!/usr/bin/env python3
"""Generate a local LAMBDA config from OPENAI_API_KEY.

By default this writes `LAMBDA/config.codespace.yaml` so tracked
`LAMBDA/config.yaml` stays clean in git.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml


def setup_lambda_config(output_name: str, allow_missing_key: bool, silent: bool) -> int:
    api_key = os.environ.get("OPENAI_API_KEY")

    if not api_key:
        if allow_missing_key:
            if not silent:
                print("[setup] OPENAI_API_KEY not set; skipping config generation.")
            return 0
        print("ERROR: OPENAI_API_KEY environment variable not set.")
        return 1

    lambda_dir = Path(__file__).parent.parent / "LAMBDA"
    source_path = lambda_dir / "config.yaml"
    output_path = lambda_dir / output_name

    if not source_path.exists():
        print(f"ERROR: Source config not found: {source_path}")
        return 1

    with source_path.open("r", encoding="utf-8") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    config["api_key"] = api_key

    with output_path.open("w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    if not silent:
        print("[setup] Generated LAMBDA config from OPENAI_API_KEY")
        print(f"[setup] Source: {source_path}")
        print(f"[setup] Output: {output_path}")
        print(
            f"[setup] Models: conv={config.get('conv_model')}, "
            f"prog={config.get('programmer_model')}"
        )

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate local LAMBDA config")
    parser.add_argument(
        "--output",
        default="config.codespace.yaml",
        help="Output filename under LAMBDA/ (default: config.codespace.yaml)",
    )
    parser.add_argument(
        "--allow-missing-key",
        action="store_true",
        help="Exit 0 if OPENAI_API_KEY is missing",
    )
    parser.add_argument(
        "--silent",
        action="store_true",
        help="Suppress non-error output",
    )
    args = parser.parse_args()

    return setup_lambda_config(
        output_name=args.output,
        allow_missing_key=args.allow_missing_key,
        silent=args.silent,
    )


if __name__ == "__main__":
    sys.exit(main())
