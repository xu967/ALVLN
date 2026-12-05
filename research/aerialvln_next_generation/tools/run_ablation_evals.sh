#!/bin/bash
# 等四臂训练完成后，分别评估并写报告。评估只读特征，几秒一臂。
set -eu
PY=/root/rivermind-data/uav_rgb/envs/airvln/bin/python
REPO=/root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation
BASE=/root/rivermind-data/uav_rgb
cd "$REPO"
while [ ! -f "$BASE/ABLATE_DONE" ]; do sleep 60; done
for arm in full text image last_frame; do
  OUT=$BASE/alvln-ablate-$arm
  ALVLN_OUT=$OUT ALVLN_INPUT_ABLATION=$arm $PY -I tools/offline_baseline.py eval \
    --ckpt "$OUT/ckpt/best.pt" --tag _$arm > "$OUT/eval.log" 2>&1
  echo "eval exit=$? $(date -Is)" >> "$OUT/eval.log"
done
echo "done $(date -Is)" > "$BASE/ABLATE_EVAL_DONE"
