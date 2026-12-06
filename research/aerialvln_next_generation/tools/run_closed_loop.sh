#!/bin/bash
# 通用闭环评测：在指定端口启动场景，跑 N 次并汇总。
# 用法：run_closed_loop.sh <name> <ckpt> <split> <scene> <port> <repeats> <outdir>
set -u
NAME=$1; CKPT=$2; SPLIT=$3; SCENE=$4; PORT=$5; REPS=${6:-3}; OUT=${7:?outdir}
PY=/root/rivermind-data/uav_rgb/envs/airvln/bin/python
REPO=/root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation
GT=/root/rivermind-data/scratch_audit/nextgen/variants/AerialVLN-S_${SPLIT}.json
mkdir -p "$OUT"
cd "$REPO"
export OMP_NUM_THREADS=2

p=$(ss -ltnp 2>/dev/null | grep ":$PORT " | sed -n 's/.*pid=\([0-9]*\).*/\1/p' | head -1)
[ -n "$p" ] && kill "$p" 2>/dev/null
for _ in $(seq 1 30); do ss -ltn 2>/dev/null | grep -q ":$PORT " || break; sleep 2; done
script="/home/ubuntu/airvln-smoke/run_env_${SCENE}_p${PORT}.sh"
sed "s#env_2#env_${SCENE}#g; s#settings/env_1.json#settings/env_${PORT}.json#" \
  /home/ubuntu/airvln-smoke/run_env2.sh > "$script"
chmod +x "$script"
runuser -u ubuntu -- setsid nohup "$script" > "/home/ubuntu/airvln-smoke/env_${SCENE}_p${PORT}_cl.log" 2>&1 < /dev/null &
for _ in $(seq 1 90); do ss -ltn 2>/dev/null | grep -q ":$PORT " && { sleep 12; break; }; sleep 5; done
for _ in $(seq 1 6); do
  if $PY - <<PYEOF
import airsim, sys
try:
    c=airsim.VehicleClient(ip="127.0.0.1", port=$PORT, timeout_value=20); c.confirmConnection()
    c.simSetVehiclePose(airsim.Pose(airsim.Vector3r(0,0,-20), airsim.to_quaternion(0,0,0)), ignore_collision=True, vehicle_name="Drone_1")
    r=c.simGetImages([airsim.ImageRequest("front_0", airsim.ImageType.Scene, False, False)], vehicle_name="Drone_1")[0]
    sys.exit(0 if r.height>0 else 1)
except Exception:
    sys.exit(1)
PYEOF
  then break; fi
  sleep 10
done

preds=""
for r in $(seq 1 "$REPS"); do
  timeout 5400 $PY -I tools/airvln_adapter.py --backend airsim --split "$SPLIT" --scene "$SCENE" \
    --policy model --ckpt "$CKPT" --episodes 300 --max-steps 500 --port "$PORT" \
    --out "$OUT/${NAME}_r${r}.jsonl" --score > "$OUT/${NAME}_r${r}.json" 2> "$OUT/${NAME}_r${r}.err"
  echo "$NAME r$r exit=$? $(date -Is)" >> "$OUT/run.log"
  preds="${preds}${preds:+,}r$r=$OUT/${NAME}_r${r}.jsonl"
done
$PY -I tools/closed_loop_analysis.py --gt "$GT" --scene "$SCENE" --preds "$preds" \
  --out "$OUT/analysis_${NAME}.json" > "$OUT/analysis_${NAME}.log" 2>&1
echo "done $(date -Is)" > "$OUT/${NAME}_DONE"
