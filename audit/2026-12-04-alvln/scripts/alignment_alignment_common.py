#!/usr/bin/env python3
"""Read-only helpers for the ALVLN data/temporal alignment audit (2026-12-04).

Every writer in this directory writes only under:
  /root/claude-code-backup-20261028/audit-2026-12-04-alvln/work/alignment/

The helpers never touch the data disk for writing.  JSON/JSONL readers are
read-only.  The audit deliberately does not read t5-full-1155/test samples.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

AUDIT_BASE = Path("/root/claude-code-backup-20261028/audit-2026-12-04-alvln/work/alignment")
REPO = Path("/root/claude-code-backup-20261028/code/uav_rgb")
FULL = Path("/root/rivermind-data/uav_rgb/t5-full-1155")
R640 = Path("/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205")
M3 = Path("/root/rivermind-data/uav_rgb/exp-m3-retrain-20261202/s1_subgoal")

ACTION_NAMES = ("SAFE_NEUTRAL", "FORWARD_SLOW", "YAW_LEFT", "YAW_RIGHT")


def read_json(path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path) -> list:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def read_jsonl_with_lines(path) -> list:
    """Return [(lineno_1_based, row), ...]."""
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            if line.strip():
                rows.append((lineno, json.loads(line)))
    return rows


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    tmp.replace(path)


def write_jsonl(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def wrap180(deg: float) -> float:
    """Wrap an angle in degrees to [-180, 180)."""
    return (float(deg) + 180.0) % 360.0 - 180.0


def quantile(values, probability: float):
    """Nearest-rank quantile (no numpy dependency); None for an empty list."""
    values = sorted(values)
    if not values:
        return None
    index = min(len(values) - 1, max(0, int(probability * len(values))))
    return values[index]


def median(values):
    values = sorted(values)
    if not values:
        return None
    mid = len(values) // 2
    if len(values) % 2:
        return values[mid]
    return 0.5 * (values[mid - 1] + values[mid])


def summary_stats(values) -> dict:
    values = list(values)
    if not values:
        return {"n": 0, "min": None, "median": None, "max": None}
    return {
        "n": len(values),
        "min": min(values),
        "p05": quantile(values, 0.05),
        "median": median(values),
        "p95": quantile(values, 0.95),
        "max": max(values),
        "mean": sum(values) / len(values),
    }


def round_floats(obj, ndigits=6):
    """Recursively round floats for stable JSON output."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return round(obj, ndigits)
    if isinstance(obj, list):
        return [round_floats(item, ndigits) for item in obj]
    if isinstance(obj, dict):
        return {key: round_floats(value, ndigits) for key, value in obj.items()}
    return obj


def anomaly(kind: str, severity: str, dataset: str, path: str, **fields) -> dict:
    """One anomaly-index entry.  severity is high/medium/low/info."""
    item = {
        "kind": kind,
        "severity": severity,
        "dataset": dataset,
        "path": str(path),
        "observation": fields.pop("observation", None),
        "inference": fields.pop("inference", None),
        "hypothesis": fields.pop("hypothesis", None),
    }
    item.update(fields)
    return item


def git_head() -> dict:
    import subprocess
    try:
        head = subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True,
            stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(REPO), "status", "--porcelain"], text=True,
            stderr=subprocess.DEVNULL).strip()
        return {"head": head, "dirty_worktree": bool(dirty)}
    except Exception as exc:  # noqa: BLE001
        return {"head": None, "dirty_worktree": None, "error": str(exc)}
