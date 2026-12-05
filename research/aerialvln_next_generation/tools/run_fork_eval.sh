#!/bin/bash
# 对已渲染的 val 配对跑分叉帧反事实：V1 / V5 token / C3，两个 split。
# 六个任务并行，每个只占少量显存。
set -u
PY=/root/rivermind-data/uav_rgb/envs/airvln/bin/python
REPO=/root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation
D=/root/rivermind-data/uav_rgb/alvln-diagnostics
B=/root/rivermind-data/uav_rgb
cd "$REPO"
pids=()
for spec in "v1:$B/alvln-offline-baseline/ckpt/best.pt" \
            "v5:$B/alvln-offline-baseline-v5-token-aligned/ckpt/best.pt" \
            "c3:$B/alvln-nextgen-20261205-C3/ckpt/best.pt"; do
  name=${spec%%:*}; ckpt=${spec#*:}
  for split in val_seen val_unseen; do
    $PY -I tools/fork_counterfactual.py --split $split --samples 400 --ckpt "$ckpt" \
      --out "$D/fork_${name}_${split}.json" > "$D/fork_${name}_${split}.log" 2>&1 &
    pids+=($!)
  done
done
for p in "${pids[@]}"; do wait "$p"; done
echo "done $(date -Is)" > "$D/FORK_EVAL_DONE"
