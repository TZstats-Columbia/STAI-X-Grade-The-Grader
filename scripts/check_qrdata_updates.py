#!/usr/bin/env python3
"""Check whether local QRData files match upstream DSGym main.

This script compares:
1) data/task/QRData/qrdata.json
2) all files under data/data/qrdata/data

It is safe to run repeatedly and is intended for launch-time checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple


UPSTREAM_OWNER = "fannie1208"
UPSTREAM_REPO = "DSGym"
UPSTREAM_REF = "main"
UPSTREAM_QRDATA_JSON_PATH = "data/task/QRData/qrdata.json"
UPSTREAM_QRDATA_DATA_PATH = "data/data/qrdata/data"


def github_json(path: str) -> object:
    url = (
        "https://api.github.com/repos/"
        f"{UPSTREAM_OWNER}/{UPSTREAM_REPO}/contents/{path}?ref={UPSTREAM_REF}"
    )
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "lambda-qrdata-checker",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def list_remote_files_recursive(path: str) -> Dict[str, str]:
    """Return mapping: relative_path_under_qrdata_data -> blob_sha."""
    out: Dict[str, str] = {}
    payload = github_json(path)

    if isinstance(payload, dict):
        if payload.get("type") != "file":
            return out
        full = str(payload["path"])
        rel = (
            full[len(UPSTREAM_QRDATA_DATA_PATH) + 1 :]
            if full.startswith(UPSTREAM_QRDATA_DATA_PATH + "/")
            else full
        )
        out[rel] = str(payload["sha"])
        return out

    if not isinstance(payload, list):
        return out

    for item in payload:
        item_type = item.get("type")
        item_path = str(item.get("path", ""))
        if item_type == "file":
            rel = (
                item_path[len(UPSTREAM_QRDATA_DATA_PATH) + 1 :]
                if item_path.startswith(UPSTREAM_QRDATA_DATA_PATH + "/")
                else item_path
            )
            out[rel] = str(item.get("sha", ""))
        elif item_type == "dir":
            out.update(list_remote_files_recursive(item_path))
    return out


def git_blob_sha1(file_path: Path) -> str:
    raw = file_path.read_bytes()
    prefix = f"blob {len(raw)}\0".encode("utf-8")
    return hashlib.sha1(prefix + raw).hexdigest()


def list_local_files(root: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not root.exists():
        return out
    for path in root.rglob("*"):
        if path.is_file():
            rel = path.relative_to(root).as_posix()
            out[rel] = git_blob_sha1(path)
    return out


def compare_maps(
    local_map: Dict[str, str], remote_map: Dict[str, str]
) -> Tuple[List[str], List[str], List[str]]:
    local_keys = set(local_map)
    remote_keys = set(remote_map)
    missing_local = sorted(remote_keys - local_keys)
    extra_local = sorted(local_keys - remote_keys)
    changed = sorted(
        key for key in (local_keys & remote_keys) if local_map[key] != remote_map[key]
    )
    return missing_local, extra_local, changed


def main() -> int:
    parser = argparse.ArgumentParser(description="Check local QRData against upstream DSGym")
    parser.add_argument(
        "--silent-up-to-date",
        action="store_true",
        help="Do not print success message when already up to date",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    dsgym_root = repo_root / "DSGym"
    local_qr_json = dsgym_root / "data/task/QRData/qrdata.json"
    local_qr_data = dsgym_root / "data/data/qrdata/data"

    if not local_qr_json.exists() or not local_qr_data.exists():
        print("[QRDATA CHECK] Local QRData files are missing.")
        print(f"[QRDATA CHECK] Expected: {local_qr_json}")
        print(f"[QRDATA CHECK] Expected: {local_qr_data}")
        return 0

    try:
        remote_qr_json = github_json(UPSTREAM_QRDATA_JSON_PATH)
        remote_qr_sha = (
            str(remote_qr_json.get("sha", "")) if isinstance(remote_qr_json, dict) else ""
        )
        remote_files = list_remote_files_recursive(UPSTREAM_QRDATA_DATA_PATH)
    except urllib.error.URLError as exc:
        print(f"[QRDATA CHECK] Skipped: could not reach GitHub ({exc}).")
        return 0
    except Exception as exc:
        print(f"[QRDATA CHECK] Skipped: remote check failed ({exc}).")
        return 0

    local_qr_sha = git_blob_sha1(local_qr_json)
    local_files = list_local_files(local_qr_data)
    missing_local, extra_local, changed = compare_maps(local_files, remote_files)

    qr_json_changed = bool(remote_qr_sha and local_qr_sha != remote_qr_sha)
    needs_update = qr_json_changed or bool(missing_local or changed)

    if not needs_update:
        if not args.silent_up_to_date:
            print("[QRDATA CHECK] Up to date with upstream DSGym/main.")
        if extra_local:
            print(f"[QRDATA CHECK] Note: {len(extra_local)} extra local file(s) not in upstream.")
        return 0

    print("[QRDATA CHECK] Update needed.")
    if qr_json_changed:
        print("[QRDATA CHECK] - qrdata.json differs from upstream.")
    if missing_local:
        print(f"[QRDATA CHECK] - Missing local files: {len(missing_local)}")
        for path in missing_local[:10]:
            print(f"  - {path}")
    if changed:
        print(f"[QRDATA CHECK] - Changed files: {len(changed)}")
        for path in changed[:10]:
            print(f"  - {path}")
    if extra_local:
        print(f"[QRDATA CHECK] - Extra local files (not blocking): {len(extra_local)}")

    print(
        "[QRDATA CHECK] To refresh, run the existing sparse-sync command or re-run your QRData pull step."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())