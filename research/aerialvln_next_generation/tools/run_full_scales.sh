#!/bin/bash
# 全量数据规模对照：10/25/50/100%，固定 40 epoch，四臂并行。
# 依赖 prepare_full_dataset.sh 建好的 index 与特征软链。
set -eu
PY=/root/rivermind-data/uav_rgb/envs/airvln/bin/python
REPO=/root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation
B=/root/rivermind-data/uav_rgb
MASTER=$B/alvln-s-full-internal
cd "$REPO"
export ALVLN_MAX_FRAMES=520
export ALVLN_THREADS=2
export OMP_NUM_THREADS=2
export ALVLN_SELECT_MAX=400

while [ ! -f "$MASTER/PREPARE_DONE" ]; do sleep 120; done

run_one() {
  local frac=$1 out=$2 src=$3
  mkdir -p "$out"/{index,ckpt,eval}
  ln -sfn "$src/index/samples.jsonl" "$out/index/samples.jsonl"
  ln -sfn "$src/index/summary.json" "$out/index/summary.json"
  ln -sfn "$MASTER/feats" "$out/feats"
  ALVLN_OUT=$out ALVLN_EPOCHS=40 ALVLN_AUX=0 ALVLN_CF=0 ALVLN_SELECT=acc \
    ALVLN_SEED=20261205 $PY -I tools/offline_baseline.py train > "$out/train.log" 2>&1
  ALVLN_OUT=$out $PY -I tools/offline_baseline.py eval --ckpt "$out/ckpt/best.pt" \
    --tag _scale$frac >> "$out/train.log" 2>&1
  echo "done $(date -Is)" > "$out/DONE"
}

pids=()
run_one 0.10 "$B/alvln-scale-10" "$B/alvln-s-sub-0.10" & pids+=($!)
run_one 0.25 "$B/alvln-scale-25" "$B/alvln-s-sub-0.25" & pids+=($!)
run_one 0.50 "$B/alvln-scale-50" "$B/alvln-s-sub-0.50" & pids+=($!)
run_one 1.00 "$B/alvln-scale-100" "$MASTER" & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done
echo "done $(date -Is)" > "$B/SCALE_DONE"
