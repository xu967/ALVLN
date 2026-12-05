#!/bin/bash
# 等输入消融结束后，用分块文本特征训练一臂，与 V1 的 77 token 截断对照。
set -eu

PY=/root/rivermind-data/uav_rgb/envs/airvln/bin/python
REPO=/root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation
SRC=/root/rivermind-data/uav_rgb/alvln-offline-baseline
OUT=/root/rivermind-data/uav_rgb/alvln-chunk-text

cd "$REPO"
while [ ! -f /root/rivermind-data/uav_rgb/ABLATE_DONE ]; do sleep 60; done

mkdir -p "$OUT/index" "$OUT/ckpt" "$OUT/eval"
cp "$SRC/index/samples.jsonl" "$OUT/index/samples.jsonl"
cp "$SRC/index/summary.json" "$OUT/index/summary.json"
ln -sfn "$SRC/feats" "$OUT/feats"

ALVLN_OUT=$OUT ALVLN_TEXT_FILE=text_chunk.npy ALVLN_EPOCHS=40 ALVLN_SELECT=loss \
  ALVLN_AUX=0 ALVLN_CF=0 ALVLN_SEED=20261205 $PY -I tools/offline_baseline.py train \
  > "$OUT/train.log" 2>&1
echo "train exit=$? $(date -Is)" >> "$OUT/train.log"

ALVLN_OUT=$OUT ALVLN_TEXT_FILE=text_chunk.npy $PY -I tools/offline_baseline.py eval \
  --ckpt "$OUT/ckpt/best.pt" --tag _chunktext >> "$OUT/eval.log" 2>&1
echo "done $(date -Is)" > "$OUT/CHUNK_DONE"
