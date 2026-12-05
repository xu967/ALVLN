#!/bin/bash
# 渲染期间增量抽特征：每次重建 index（只收已有 NPZ），features 跳过已有 .npy。
# 可以反复跑；最后一次在渲染结束后跑，补齐全部轨迹。
set -eu
PY=/root/rivermind-data/uav_rgb/envs/airvln/bin/python
REPO=/root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation
DATA=/root/rivermind-data/uav_rgb
OUT=$DATA/alvln-s-full-internal
cd "$REPO"
export ALVLN_GEO_ROOT="/root/rivermind-data/geoecpt_vln/compact_rgbd:$DATA/alvln-render"
export ALVLN_MAX_FRAMES=520
export ALVLN_EXCLUDE_IDS="$DATA/alvln-data-audit/exclude_essay.json"
export ALVLN_OUT=$OUT ALVLN_PROTOCOL=internal ALVLN_DEV_FRAC=0.15

mkdir -p "$OUT"
echo "[$(date -Is)] index" >> "$OUT/incremental.log"
$PY -I tools/offline_baseline.py index >> "$OUT/incremental.log" 2>&1
echo "[$(date -Is)] features" >> "$OUT/incremental.log"
$PY -I tools/offline_baseline.py features >> "$OUT/incremental.log" 2>&1
echo "[$(date -Is)] tokens" >> "$OUT/incremental.log"
$PY -I tools/offline_baseline.py features_tokens >> "$OUT/incremental.log" 2>&1
echo "done $(date -Is)" > "$OUT/INCREMENTAL_DONE"
tail -5 "$OUT/incremental.log" > "$OUT/incremental_tail.txt"
