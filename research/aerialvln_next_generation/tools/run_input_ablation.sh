#!/bin/bash
# 输入消融：full / text-zero / image-zero / last-frame-zero。
# 复用 V1 的 index 与预提取特征，只改输入，训练超参与 V1 一致。
set -eu

PY=/root/rivermind-data/uav_rgb/envs/airvln/bin/python
REPO=/root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation
SRC=/root/rivermind-data/uav_rgb/alvln-offline-baseline
BASE=/root/rivermind-data/uav_rgb

cd "$REPO"
for arm in full text image last_frame; do
  OUT=$BASE/alvln-ablate-$arm
  mkdir -p "$OUT/index" "$OUT/ckpt" "$OUT/eval"
  cp "$SRC/index/samples.jsonl" "$OUT/index/samples.jsonl"
  cp "$SRC/index/summary.json" "$OUT/index/summary.json"
  ln -sfn "$SRC/feats" "$OUT/feats"
  echo "[$(date -Is)] start $arm" >> "$BASE/alvln-ablate.log"
  ALVLN_OUT=$OUT ALVLN_INPUT_ABLATION=$arm ALVLN_EPOCHS=40 ALVLN_SELECT=loss \
    ALVLN_AUX=0 ALVLN_CF=0 ALVLN_SEED=20261205 $PY -I tools/offline_baseline.py train \
    > "$OUT/train.log" 2>&1
  echo "exit=$? $(date -Is)" > "$OUT/train.DONE"
  echo "[$(date -Is)] done $arm" >> "$BASE/alvln-ablate.log"
done
echo "done $(date -Is)" > "$BASE/ABLATE_DONE"
