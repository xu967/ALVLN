#!/bin/bash
# 单端口渲染 worker：只杀自己端口上的 Unreal，可与另一个端口的 worker 并行。
# 用法：render_worker.sh <port> <plan.json> <tag> "<scene list>"
set -u

PORT=${1:?port}
PLAN=${2:?plan}
TAG=${3:?tag}
SCENES=${4:?scenes}

PY=/root/rivermind-data/uav_rgb/envs/airvln/bin/python
REPO=/root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation
OUT=/root/rivermind-data/uav_rgb/alvln-render
LOG=$OUT/worker_${TAG}_${PORT}.log
mkdir -p "$OUT"
echo $$ > "$OUT/worker_${TAG}_${PORT}.pid"
log() { echo "[$(date -Is)] $*" >> "$LOG"; }

port_pid() { ss -ltnp 2>/dev/null | grep ":$PORT " | sed -n 's/.*pid=\([0-9]*\).*/\1/p' | head -1; }

kill_port() {
  local p; p=$(port_pid)
  [ -n "$p" ] && kill "$p" 2>/dev/null
  for _ in $(seq 1 30); do
    ss -ltn 2>/dev/null | grep -q ":$PORT " || break
    sleep 2
  done
  sleep 2
}

start_scene() {
  local s=$1
  kill_port
  local script="/home/ubuntu/airvln-smoke/run_env_${s}_p${PORT}.sh"
  sed "s#env_2#env_${s}#g; s#settings/env_1.json#settings/env_${PORT}.json#" \
    /home/ubuntu/airvln-smoke/run_env2.sh > "$script"
  chmod +x "$script"
  runuser -u ubuntu -- setsid nohup "$script" \
    > "/home/ubuntu/airvln-smoke/env_${s}_p${PORT}.log" 2>&1 < /dev/null &
  for _ in $(seq 1 90); do
    ss -ltn 2>/dev/null | grep -q ":$PORT " && { sleep 12; log "scene $s up on $PORT"; return 0; }
    sleep 5
  done
  log "scene $s NO_PORT on $PORT"
  return 1
}

for s in $SCENES; do
  [ -f "$OUT/env_$s/render_summary_$(basename "$PLAN" .json).json" ] && { log "scene $s $TAG done"; continue; }
  ok=0
  for attempt in 1 2 3; do
    start_scene "$s" || { log "scene $s failed to start (attempt $attempt)"; continue; }
    timeout 21600 $PY -I "$REPO/tools/render_trajectories.py" --scene "$s" \
      --plan "$PLAN" --out "$OUT" --port "$PORT" --timeout 120 >> "$OUT/render_${TAG}_s${s}_p${PORT}.log" 2>&1
    code=$?
    log "scene $s $TAG attempt $attempt exit=$code"
    if [ $code -eq 0 ]; then ok=1; break; fi
    kill_port
  done
  [ $ok -eq 0 ] && { log "stop on repeated failure"; break; }
  kill_port
done
echo "done $(date -Is)" > "$OUT/WORKER_${TAG}_${PORT}_DONE"
log "worker done"
