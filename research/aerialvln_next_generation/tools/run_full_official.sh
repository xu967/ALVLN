#!/bin/bash
# 官方口径全量训练：train 全量（含与 val_seen 共享轨迹），3 个种子，40 epoch。
# 依赖 prepare_full_dataset.sh 的 official index 与 master 特征。
set -eu
PY=/root/rivermind-data/uav_rgb/envs/airvln/bin/python
REPO=/root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation
B=/root/rivermind-data/uav_rgb
MASTER=$B/alvln-s-full-internal
OFFICIAL=$B/alvln-s-full-official
cd "$REPO"
export ALVLN_MAX_FRAMES=520
export ALVLN_THREADS=2
export OMP_NUM_THREADS=2
export ALVLN_SELECT_MAX=400

while [ ! -f "$MASTER/PREPARE_DONE" ]; do sleep 120; done

run_seed() {
  local seed=$1 out=$2
  mkdir -p "$out"/{index,ckpt,eval}
  ln -sfn "$OFFICIAL/index/samples.jsonl" "$out/index/samples.jsonl"
  ln -sfn "$OFFICIAL/index/summary.json" "$out/index/summary.json"
  ln -sfn "$OFFICIAL/feats" "$out/feats"
  ALVLN_OUT=$out ALVLN_EPOCHS=40 ALVLN_AUX=0 ALVLN_CF=0 ALVLN_SELECT=none \
    ALVLN_PROTOCOL=official ALVLN_SEED=$seed $PY -I tools/offline_baseline.py train > "$out/train.log" 2>&1
  ALVLN_OUT=$out $PY -I tools/offline_baseline.py eval --ckpt "$out/ckpt/best.pt" \
    --tag _official_seed$seed >> "$out/train.log" 2>&1
  echo "done $(date -Is)" > "$out/DONE"
}

pids=()
for seed in 20261205 20261206 20261207; do
  run_seed $seed "$B/alvln-official-seed$seed" & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
echo "done $(date -Is)" > "$B/OFFICIAL_DONE"
