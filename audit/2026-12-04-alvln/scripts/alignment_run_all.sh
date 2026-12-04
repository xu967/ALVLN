#!/usr/bin/env bash
# Reproduce the ALVLN alignment audit. Read-only w.r.t. data and model; writes
# only under work/alignment/.  CPU only: no training, no CUDA solver.
set -euo pipefail

BASE="/root/claude-code-backup-20261028/audit-2026-12-04-alvln/work/alignment"
PY="/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python"

mkdir -p "$BASE/statistics" "$BASE/anomalies" "$BASE/evidence" "$BASE/logs"

"$PY" -I "$BASE/scripts/check_t5_full.py" 2>&1 | tee "$BASE/logs/check_t5_full.log"
"$PY" -I "$BASE/scripts/check_t5_640.py" 2>&1 | tee "$BASE/logs/check_t5_640.log"
"$PY" -I "$BASE/scripts/check_readers.py" 2>&1 | tee "$BASE/logs/check_readers.log"
"$PY" -I "$BASE/scripts/merge_outputs.py" 2>&1 | tee "$BASE/logs/merge_outputs.log"

echo "DONE $(date -Iseconds)" | tee "$BASE/logs/DONE"
