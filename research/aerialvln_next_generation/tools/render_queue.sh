#!/bin/bash
# 按 scene 串行渲染 AerialVLN-S 的 RGB 轨迹。
# 第一阶段只渲染 val_seen/val_unseen 的全部轨迹（评估要先用到），
# 第二阶段渲染 train 独有轨迹。每个 scene 单独启动 Unreal，端口 41451 独占。
#
# 用法：
#   setsid nohup tools/render_queue.sh > /root/rivermind-data/uav_rgb/alvln-render/queue.log 2>&1 < /dev/null &
#   setsid nohup tools/render_queue.sh validate > ...   # 只做 3 条轨迹校验
set -u

PY=/root/rivermind-data/uav_rgb/envs/airvln/bin/python
REPO=/root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation
OUT=/root/rivermind-data/uav_rgb/alvln-render
AUDIT=/root/rivermind-data/uav_rgb/alvln-data-audit
LOG=$OUT/queue.log
mkdir -p "$OUT"
echo $$ > "$OUT/queue.pid"

log() { echo "[$(date -Is)] $*" >> "$LOG"; }
port_pid() { ss -ltnp 2>/dev/null | grep ":41451 " | sed -n 's/.*pid=\([0-9]*\).*/\1/p' | head -1; }

kill_airsim() {
  local p
  p=$(port_pid)
  [ -n "$p" ] && kill "$p" 2>/dev/null
  for _ in $(seq 1 30); do
    ss -ltn 2>/dev/null | grep -q ':41451' || break
    sleep 2
  done
  sleep 2
}

start_scene() {
  local s=$1
  kill_airsim
  if [ ! -f "/home/ubuntu/airvln-smoke/run_env_$s.sh" ]; then
    sed "s#env_2#env_$s#g" /home/ubuntu/airvln-smoke/run_env2.sh > "/home/ubuntu/airvln-smoke/run_env_$s.sh"
    chmod +x "/home/ubuntu/airvln-smoke/run_env_$s.sh"
  fi
  runuser -u ubuntu -- setsid nohup "/home/ubuntu/airvln-smoke/run_env_$s.sh" \
    > "/home/ubuntu/airvln-smoke/env_${s}_render.log" 2>&1 < /dev/null &
  for _ in $(seq 1 90); do
    ss -ltn 2>/dev/null | grep -q ':41451' && { log "scene $s up"; return 0; }
    sleep 5
  done
  log "scene $s NO_PORT"
  return 1
}

if [ "${1:-}" = "validate" ]; then
  start_scene 3 || exit 1
  $PY -I "$REPO/tools/render_trajectories.py" --scene 3 --validate \
    --out "$OUT" > "$OUT/validate.log" 2>&1
  log "validate exit=$?"
  cat "$OUT/validate/validate_report.json" >> "$LOG" 2>/dev/null
  exit 0
fi

run_phase() {
  local plan=$1 tag=$2 scenes=$3
  for s in $scenes; do
    [ -f "$OUT/env_$s/render_summary_$tag.json" ] && { log "scene $s $tag already done"; continue; }
    start_scene "$s" || { log "scene $s $tag failed to start; stop"; return 1; }
    timeout 21600 $PY -I "$REPO/tools/render_trajectories.py" --scene "$s" \
      --plan "$AUDIT/$plan" --out "$OUT" >> "$OUT/render_${tag}_s${s}.log" 2>&1
    local code=$?
    log "scene $s $tag render exit=$code"
    [ $code -ne 0 ] && { log "stop on scene $s $tag failure"; return 1; }
    kill_airsim
  done
  return 0
}

# val 先行：按场景步数从大到小
run_phase render_plan_val.json render_plan_val "10 5 2 14 12 3 8 17 13 24 9 7 21" || exit 1
log "val phase done"
# train 独有轨迹：大步数场景优先
run_phase render_plan_train.json render_plan_train "11 10 5 4 20 2 12 14 3 8 17 22" || exit 1

kill_airsim
echo "done $(date -Is)" > "$OUT/RENDER_DONE"
log "all done"
