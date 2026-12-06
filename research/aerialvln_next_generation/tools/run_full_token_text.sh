#!/bin/bash
# B3 融合候选：全量内部数据上，把池化文本换成 77 个 CLIP 文本 token（帧可 attend 文本）。
set -eu
PY=/root/rivermind-data/uav_rgb/envs/airvln/bin/python
REPO=/root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation
B=/root/rivermind-data/uav_rgb
MASTER=$B/alvln-s-full-internal
OUT=$B/alvln-full-tokentext
cd "$REPO"
export ALVLN_MAX_FRAMES=520
export ALVLN_THREADS=2
export OMP_NUM_THREADS=2
while [ ! -f "$B/FSTEP_DONE" ]; do sleep 120; done

mkdir -p "$OUT"/{index,ckpt,eval}
ln -sfn "$MASTER/index/samples.jsonl" "$OUT/index/samples.jsonl"
ln -sfn "$MASTER/index/summary.json" "$OUT/index/summary.json"
ln -sfn "$MASTER/feats" "$OUT/feats"

ALVLN_OUT=$OUT ALVLN_TOKEN_TEXT=1 ALVLN_EPOCHS=40 ALVLN_AUX=0 ALVLN_CF=0 \
  ALVLN_SELECT=acc ALVLN_SELECT_MAX=400 ALVLN_SEED=20261205 \
  $PY -I tools/offline_baseline.py train > "$OUT/train.log" 2>&1
ALVLN_OUT=$OUT ALVLN_TOKEN_TEXT=1 $PY -I tools/offline_baseline.py eval \
  --ckpt "$OUT/ckpt/best.pt" --tag _tokentext >> "$OUT/train.log" 2>&1
echo "done $(date -Is)" > "$OUT/DONE"
