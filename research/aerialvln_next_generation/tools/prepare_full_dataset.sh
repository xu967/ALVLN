#!/bin/bash
# 渲染完成后：建全量 index、抽特征、准备数据规模子集。
# 特征只在 master（internal 全量）上抽一次，其它 index 目录用符号链接复用。
set -eu

PY=/root/rivermind-data/uav_rgb/envs/airvln/bin/python
REPO=/root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation
DATA=/root/rivermind-data/uav_rgb
AUDIT=$DATA/alvln-data-audit
RENDER=$DATA/alvln-render
GEO=/root/rivermind-data/geoecpt_vln/compact_rgbd
MASTER=$DATA/alvln-s-full-internal
OFFICIAL=$DATA/alvln-s-full-official
LOG=$MASTER/prepare.log
mkdir -p "$MASTER"
echo $$ > "$MASTER/prepare.pid"

export ALVLN_GEO_ROOT="$GEO:$RENDER"
export ALVLN_MAX_FRAMES=520
export ALVLN_EXCLUDE_IDS="$AUDIT/exclude_essay.json"

log() { echo "[$(date -Is)] $*" >> "$LOG"; }

cd "$REPO"

log "index internal full"
ALVLN_OUT=$MASTER ALVLN_PROTOCOL=internal ALVLN_DEV_FRAC=0.15 \
  $PY -I tools/offline_baseline.py index >> "$LOG" 2>&1

log "features internal full"
ALVLN_OUT=$MASTER $PY -I tools/offline_baseline.py features >> "$LOG" 2>&1
ALVLN_OUT=$MASTER $PY -I tools/offline_baseline.py features_tokens >> "$LOG" 2>&1

log "index official full"
mkdir -p "$OFFICIAL/index"
ALVLN_OUT=$OFFICIAL ALVLN_PROTOCOL=official ALVLN_DEV_FRAC=0 \
  $PY -I tools/offline_baseline.py index >> "$LOG" 2>&1
rm -rf "$OFFICIAL/feats"
ln -s "$MASTER/feats" "$OFFICIAL/feats"

for f in 0.10 0.25 0.50; do
  OUT=$DATA/alvln-s-sub-$f
  log "index subset $f"
  mkdir -p "$OUT/index"
  ALVLN_OUT=$OUT ALVLN_PROTOCOL=internal ALVLN_DEV_FRAC=0.15 ALVLN_TRAIN_FRAC=$f \
    $PY -I tools/offline_baseline.py index >> "$LOG" 2>&1
  rm -rf "$OUT/feats"
  ln -s "$MASTER/feats" "$OUT/feats"
done

echo "done $(date -Is)" > "$MASTER/PREPARE_DONE"
log "all done"
