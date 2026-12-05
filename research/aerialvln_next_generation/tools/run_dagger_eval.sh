#!/bin/bash
# DAgger 第一轮闭环评估：V1 / 官方教师 / 路径教师，scene 3 的 29 条 val_seen，3 次。
set -u
PY=/root/rivermind-data/uav_rgb/envs/airvln/bin/python
REPO=/root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation
B=/root/rivermind-data/uav_rgb
D=$B/alvln-dagger-20261206
GT=/root/rivermind-data/scratch_audit/nextgen/variants/AerialVLN-S_val_seen.json
PORT=41451
cd "$REPO"
export OMP_NUM_THREADS=2
export ALVLN_THREADS=2

p=$(ss -ltnp 2>/dev/null | grep ":$PORT " | sed -n 's/.*pid=\([0-9]*\).*/\1/p' | head -1)
[ -n "$p" ] && kill "$p" 2>/dev/null
for _ in $(seq 1 30); do ss -ltn 2>/dev/null | grep -q ":$PORT " || break; sleep 2; done
script="/home/ubuntu/airvln-smoke/run_env_3_p${PORT}.sh"
sed "s#env_2#env_3#g; s#settings/env_1.json#settings/env_${PORT}.json#" \
  /home/ubuntu/airvln-smoke/run_env2.sh > "$script"
chmod +x "$script"
runuser -u ubuntu -- setsid nohup "$script" > "/home/ubuntu/airvln-smoke/env_3_p${PORT}_dagger.log" 2>&1 < /dev/null &
for _ in $(seq 1 90); do ss -ltn 2>/dev/null | grep -q ":$PORT " && { sleep 12; break; }; sleep 5; done

for spec in "v1:$B/alvln-offline-baseline/ckpt/best.pt" \
            "official:$D/run1/ckpt/best.pt" \
            "path:$D/run1_path/ckpt/best.pt"; do
  name=${spec%%:*}; ckpt=${spec#*:}
  for r in 1 2 3; do
    timeout 3600 $PY -I tools/airvln_adapter.py --backend airsim --split val_seen --scene 3 \
      --policy model --ckpt "$ckpt" --episodes 200 --max-steps 500 --port $PORT \
      --out "$D/${name}_r${r}.jsonl" --score > "$D/${name}_r${r}.json" 2> "$D/${name}_r${r}.err"
    echo "$name r$r exit=$? $(date -Is)" >> "$D/eval.log"
  done
  $PY -I tools/closed_loop_analysis.py --gt "$GT" --scene 3 \
    --preds "r1=$D/${name}_r1.jsonl,r2=$D/${name}_r2.jsonl,r3=$D/${name}_r3.jsonl" \
    --out "$D/analysis_${name}.json" > "$D/analysis_${name}.log" 2>&1
done
echo "done $(date -Is)" > "$D/EVAL_DONE"
