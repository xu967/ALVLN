#!/bin/bash
# val 渲染结束后，把 41452/41453 切到 train 场景；F 线结束后 41451 也加入。
# 41454 已在跑 train 4/20，不动。
set -u
REPO=/root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation
OUT=/root/rivermind-data/uav_rgb/alvln-render
PLAN=/root/rivermind-data/uav_rgb/alvln-data-audit/render_plan_train.json
cd "$REPO"

( until [ -f "$OUT/WORKER_val2_41452_DONE" ]; do sleep 60; done
  setsid nohup tools/render_worker.sh 41452 "$PLAN" train_a "5 10 3" \
    > "$OUT/worker_train_a.out" 2>&1 < /dev/null ) &

( until [ -f "$OUT/WORKER_val12_41453_DONE" ]; do sleep 60; done
  setsid nohup tools/render_worker.sh 41453 "$PLAN" train_b "14 8 12 17 22" \
    > "$OUT/worker_train_b.out" 2>&1 < /dev/null ) &

( until [ -f /root/rivermind-data/uav_rgb/exp-alvln-nextgen-20261205-F/CROSS_DONE ]; do sleep 60; done
  setsid nohup tools/render_worker.sh 41451 "$PLAN" train_c "11 2" \
    > "$OUT/worker_train_c.out" 2>&1 < /dev/null ) &

wait
echo "done $(date -Is)" > "$OUT/ORCHESTRATE_DONE"
