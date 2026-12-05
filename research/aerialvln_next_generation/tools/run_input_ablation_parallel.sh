#!/bin/bash
# 并行跑输入消融的剩余三臂。每个进程约 0.6 GiB 显存，4080 32GB 可同时跑。
# 用法：run_input_ablation_parallel.sh "text image last_frame"
set -eu

ARMS=${1:-"text image last_frame"}
PY=/root/rivermind-data/uav_rgb/envs/airvln/bin/python
REPO=/root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation
SRC=/root/rivermind-data/uav_rgb/alvln-offline-baseline
BASE=/root/rivermind-data/uav_rgb
cd "$REPO"

run_arm() {
  local arm=$1
  local out=$BASE/alvln-ablate-$arm
  mkdir -p "$out/index" "$out/ckpt" "$out/eval"
  cp "$SRC/index/samples.jsonl" "$out/index/samples.jsonl"
  cp "$SRC/index/summary.json" "$out/index/summary.json"
  ln -sfn "$SRC/feats" "$out/feats"
  echo "[$(date -Is)] start $arm" >> "$BASE/alvln-ablate.log"
  ALVLN_OUT=$out ALVLN_INPUT_ABLATION=$arm ALVLN_EPOCHS=40 ALVLN_SELECT=loss \
    ALVLN_AUX=0 ALVLN_CF=0 ALVLN_SEED=20261205 $PY -I tools/offline_baseline.py train \
    > "$out/train.log" 2>&1
  echo "exit=$? $(date -Is)" > "$out/train.DONE"
  echo "[$(date -Is)] done $arm" >> "$BASE/alvln-ablate.log"
}

pids=()
for arm in $ARMS; do
  run_arm "$arm" &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
echo "done $(date -Is)" > "$BASE/ABLATE_DONE"
