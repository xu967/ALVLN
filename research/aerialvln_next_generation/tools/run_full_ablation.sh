#!/bin/bash
# 全量内部划分上的 B 线输入消融：text / image / history，与 scale-100（full）对照。
# 另跑分块文本臂（需先运行 text_chunk_features.py 生成 text_chunk.npy）。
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

run_arm() {
  local arm=$1 out=$2
  mkdir -p "$out"/{index,ckpt,eval}
  ln -sfn "$MASTER/index/samples.jsonl" "$out/index/samples.jsonl"
  ln -sfn "$MASTER/index/summary.json" "$out/index/summary.json"
  ln -sfn "$MASTER/feats" "$out/feats"
  ALVLN_OUT=$out ALVLN_INPUT_ABLATION=$arm ALVLN_EPOCHS=40 ALVLN_AUX=0 ALVLN_CF=0 \
    ALVLN_SELECT=acc ALVLN_SEED=20261205 $PY -I tools/offline_baseline.py train \
    > "$out/train.log" 2>&1
  ALVLN_OUT=$out ALVLN_INPUT_ABLATION=$arm $PY -I tools/offline_baseline.py eval \
    --ckpt "$out/ckpt/best.pt" --tag _$arm >> "$out/train.log" 2>&1
  echo "done $(date -Is)" > "$out/DONE"
}

pids=()
run_arm text "$B/alvln-full-ablate-text" & pids+=($!)
run_arm image "$B/alvln-full-ablate-image" & pids+=($!)
run_arm history "$B/alvln-full-ablate-history" & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done

# 分块文本臂
OUT=$B/alvln-full-ablate-chunk
mkdir -p "$OUT"/{index,ckpt,eval}
ln -sfn "$MASTER/index/samples.jsonl" "$OUT/index/samples.jsonl"
ln -sfn "$MASTER/index/summary.json" "$OUT/index/summary.json"
ln -sfn "$MASTER/feats" "$OUT/feats"
if [ ! -f "$MASTER/feats/text_chunk.npy" ]; then
  ALVLN_OUT=$MASTER $PY -I tools/text_chunk_features.py > "$MASTER/chunk_feats.log" 2>&1
fi
ALVLN_OUT=$OUT ALVLN_TEXT_FILE=text_chunk.npy ALVLN_EPOCHS=40 ALVLN_AUX=0 ALVLN_CF=0 \
  ALVLN_SELECT=acc ALVLN_SEED=20261205 $PY -I tools/offline_baseline.py train \
  > "$OUT/train.log" 2>&1
ALVLN_OUT=$OUT ALVLN_TEXT_FILE=text_chunk.npy $PY -I tools/offline_baseline.py eval \
  --ckpt "$OUT/ckpt/best.pt" --tag _chunk >> "$OUT/train.log" 2>&1
echo "done $(date -Is)" > "$OUT/DONE"
echo "done $(date -Is)" > "$B/FULL_ABLATION_DONE"
