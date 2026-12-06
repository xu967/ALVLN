#!/bin/bash
# 固定优化器步数（约 9,560 step，与 V1 相同预算）的规模对照。
# epoch 数按每规模样本数换算，四个臂并行。
set -eu
PY=/root/rivermind-data/uav_rgb/envs/airvln/bin/python
REPO=/root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation
B=/root/rivermind-data/uav_rgb
MASTER=$B/alvln-s-full-internal
cd "$REPO"
export ALVLN_MAX_FRAMES=520
export ALVLN_THREADS=2
export OMP_NUM_THREADS=2

while [ ! -f "$MASTER/PREPARE_DONE" ]; do sleep 120; done
while [ ! -f "$B/FULL_ABLATION_DONE" ]; do sleep 120; done

run_one() {
  local frac=$1 out=$2 src=$3 epochs=$4
  mkdir -p "$out"/{index,ckpt,eval}
  ln -sfn "$src/index/samples.jsonl" "$out/index/samples.jsonl"
  ln -sfn "$src/index/summary.json" "$out/index/summary.json"
  ln -sfn "$MASTER/feats" "$out/feats"
  ALVLN_OUT=$out ALVLN_EPOCHS=$epochs ALVLN_AUX=0 ALVLN_CF=0 ALVLN_SELECT=acc \
    ALVLN_SELECT_MAX=400 ALVLN_SEED=20261205 $PY -I tools/offline_baseline.py train \
    > "$out/train.log" 2>&1
  ALVLN_OUT=$out $PY -I tools/offline_baseline.py eval --ckpt "$out/ckpt/best.pt" \
    --tag _fstep$frac >> "$out/train.log" 2>&1
  echo "done $(date -Is)" > "$out/DONE"
}

pids=()
run_one 0.10 "$B/alvln-fstep-10" "$B/alvln-s-sub-0.10" 97 & pids+=($!)
run_one 0.25 "$B/alvln-fstep-25" "$B/alvln-s-sub-0.25" 39 & pids+=($!)
run_one 0.50 "$B/alvln-fstep-50" "$B/alvln-s-sub-0.50" 19 & pids+=($!)
run_one 1.00 "$B/alvln-fstep-100" "$MASTER" 10 & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done
echo "done $(date -Is)" > "$B/FSTEP_DONE"
