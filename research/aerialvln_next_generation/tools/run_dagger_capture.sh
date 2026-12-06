#!/bin/bash
# DAgger 第一轮采集：V1 在 train 轨迹上自主飞行，官方动作教师打标签。
# 三个场景并行，各占一个端口；采集结束后合并 steps、清洗 val 轨迹、建训练行。
set -eu
PY=/root/rivermind-data/uav_rgb/envs/airvln/bin/python
REPO=/root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation
B=/root/rivermind-data/uav_rgb
D=${DAGGER_DIR:-$B/alvln-dagger-20261206}
GT=/root/rivermind-data/scratch_audit/nextgen/variants/AerialVLN-S_train.json
CKPT=${DAGGER_CKPT:-$B/alvln-offline-baseline/ckpt/best.pt}
BASE_RUN=${DAGGER_BASE_RUN:-$B/alvln-offline-baseline}
TAG=${DAGGER_TAG:-dagger1}
SCENES=${DAGGER_SCENES:-"3:41451 10:41452 12:41453"}
mkdir -p "$D/frames"
cd "$REPO"

start_scene() {
  local s=$1 port=$2
  local p; p=$(ss -ltnp 2>/dev/null | grep ":$port " | sed -n 's/.*pid=\([0-9]*\).*/\1/p' | head -1)
  [ -n "$p" ] && kill "$p" 2>/dev/null
  for _ in $(seq 1 30); do ss -ltn 2>/dev/null | grep -q ":$port " || break; sleep 2; done
  local script="/home/ubuntu/airvln-smoke/run_env_${s}_p${port}.sh"
  sed "s#env_2#env_${s}#g; s#settings/env_1.json#settings/env_${port}.json#" \
    /home/ubuntu/airvln-smoke/run_env2.sh > "$script"
  chmod +x "$script"
  runuser -u ubuntu -- setsid nohup "$script" > "/home/ubuntu/airvln-smoke/env_${s}_p${port}.log" 2>&1 < /dev/null &
  for _ in $(seq 1 90); do ss -ltn 2>/dev/null | grep -q ":$port " && return 0; sleep 5; done
  return 1
}

for spec in $SCENES; do
  s=${spec%%:*}; port=${spec#*:}
  ( start_scene "$s" "$port" || exit 1
    timeout 3600 $PY -I tools/airvln_adapter.py --backend airsim --split train --scene "$s" \
      --policy model --ckpt "$CKPT" --episodes 25 \
      --max-steps 300 --port "$port" --step-log "$D/steps_s${s}.jsonl" \
      --save-frames "$D/frames" --out "$D/pred_s${s}.jsonl" --score \
      > "$D/capture_s${s}.log" 2>&1
    echo "scene $s exit=$? $(date -Is)" >> "$D/capture.log" ) &
done
wait
cat "$D"/steps_s*.jsonl > "$D/steps_all.jsonl"
$PY -I tools/dagger_build.py --steps "$D/steps_all.jsonl" --frames "$D/frames" --gt "$GT" \
  --scene -1 --teacher official --exclude-val --tag "$TAG" \
  --base-run "$BASE_RUN" --out-run "$D/$TAG" > "$D/build.log" 2>&1
echo "done $(date -Is)" > "$D/CAPTURE_DONE"
