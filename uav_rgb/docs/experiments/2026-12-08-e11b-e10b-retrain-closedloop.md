# E11b：E10b 单臂补训与三臂 7 基准 + 四重反事实闭环（2026-12-08）

## 1. 背景与目的

`exp-direct-vln-e11-20261208` 在 `2026-12-08 03:27:07` 以 `rc=1` 失败：E10b 在轨迹训练反传时 CUDA OOM。三臂各占 `10.1–10.6 GiB`，合计超过可用 `31.48 GiB`；2 步冒烟低估了全长轨迹峰值。`E10a`、`E10c` 训练完成，但闭环评测因流水线在首个失败臂处中止而未跑。

本轮目的：
1. 以 `UAVRGB_DIRECT_PG_JOBS=1` 单臂补训 `E10b`，不改任何锁定超参；
2. 修复 `tools/eval_direct_vln_suite.py` 的单子任务失败中止问题；
3. 对 `E10a / E10b / E10c` 跑 7 基准 + 四重反事实闭环，回答三个问题：
   - 干净 P0 对照（E10a）与两条结构路线（E10b 路线 B、E10c 路线 A）在闭环里谁更好？
   - `pairs_20` 的同起点异目标双成功、`unseen_3apts` 的零样本、四重反事实是否支持“语言驱动”？
   - STOP 0/13 在闭环里是“不停”还是“没到”？

## 2. 命令

### 2.1 E10b 单臂补训

```bash
cd /root/rivermind-data/claude-code-backup-20261028/code/uav_rgb
RUN=/root/rivermind-data/uav_rgb/exp-direct-vln-e11-20261208
env -u PYTHONHOME -u PYTHONPATH -u LD_LIBRARY_PATH \
  UAVRGB_DIRECT_PG_JOBS=1 \
  CUDA_VISIBLE_DEVICES=GPU-b6779aa8-7e1e-8ad3-f821-ee0ecc77f5c0 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  setsid nohup /root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python proto/train_direct_vln.py \
  --mode parallel_ablation \
  --arms E10b_clip448_dualstream_v2 \
  --feature-cache /root/rivermind-data/uav_rgb/cache/direct-vln-feats-v1 \
  --dagger-r2-root /root/rivermind-data/uav_rgb/t5-640-dagger-r2-e8c-20261207 \
  --out $RUN/ablation >> $RUN/e10b_retrain.log 2>&1 < /dev/null &
```

- 启动 `2026-12-08 05:17`，PID/PGID `11978`；PG 热身 `4000/4000 @ 605.4s`；单臂峰值显存约 `10.6 GiB`。
- `DONE: rc=0 finished_at=2026-12-08T05:39:20+08:00`；best epoch 9。

### 2.2 三臂闭环

```bash
bash /root/rivermind-data/uav_rgb/exp-direct-vln-e11-20261208/run_eval.sh
# 内部：
# python tools/eval_direct_vln_suite.py --suite-dir $RUN/ablation --out $RUN/closedloop \
#   --arms E10a...,E10b...,E10c... --benchmarks task73,val,fresh,sage,pairs,pairs_20,unseen_3apts \
#   --workers 6 --with-counterfactuals
# 默认 --collision-model v2 --level-horizon --arc-turn
```

## 3. 离线结果（`collect_val`：`sage3d_839992`，15 集 / 1019 帧）

| 实验臂 | best epoch | 动作 acc | macro-F1 | 子目标 acc | STOP AUC | STOP PR-AUC | episode 到达停机 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E10a_clip448_p0_clean_control` | 3 | 0.612 | 0.288 | — | 0.759 | 0.036 | 0/13（早停 3、漏停 11） |
| `E10b_clip448_dualstream_v2` | 9 | 0.444 | 0.281 | 0.835（邻桶 0.985） | 0.801 | 0.070 | 0/13（漏停 13） |
| `E10c_clip448_geosubgoal_onboard` | 8 | 0.397 | 0.273 | 0.669（邻桶 0.948） | 0.811 | 0.067 | 0/13（漏停 13） |

基线：恒前进 acc `0.687`、macro-F1 `0.204`；恒“正前”子目标 acc `0.875`。

读法：
- 三臂的动作 acc 都低于恒前进；macro-F1 都高于恒前进，说明确实学到了一些转向，但净收益为负。
- E10b/E10c 的转向召回明显偏高（E10b 左转 0.566、E10c 左 0.453/右 0.510），是“转向偏好”而不是“指令条件化”。
- E10b 子目标 0.835 仍低于恒“正前”0.875；E10c 被选中的 epoch 8 子目标塌到 0.669，选模被 STOP AUC（13 个正例）带偏。
- 三臂 episode 到达停机均为 0/13；E10b/E10c 是漏停 13，E10a 是早停 3 + 漏停 11。STOP 不是阈值问题，是表征/到达判定问题。

## 4. 闭环结果

`closedloop/DONE: rc=0 failed=0 finished_at=2026-12-08T06:03:12`，墙钟 `1408.15 s`，33/33 子任务完成。

| 实验臂 | `val_unseen_apt` (15) SR/OSR/SPL/CR | `fresh_unseen_routes` (15) | `sage_test_unseen` (13) | `same_start_pairs` (12) | `pairs_20` (40) | `unseen_3apts` (21) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `E10a` | 6.7 / 26.7 / 6.2 / 40.0 | 0 / 6.7 / 0 / 53.3 | 0 / 15.4 / 0 / 76.9 | 8.3 / 8.3 / 7.6 / 41.7 | 2.5 / 7.5 / 2.3 / 60.0 | 0 / 0 / 0 / 66.7 |
| `E10b` | 6.7 / 46.7 / 4.3 / 86.7 | 6.7 / 13.3 / 4.2 / 73.3 | 0 / 0 / 0 / 69.2 | 8.3 / 16.7 / 6.6 / 66.7 | 5.0 / 12.5 / 4.3 / 72.5 | 0 / 4.8 / 0 / 85.7 |
| `E10c` | 6.7 / 40.0 / 4.3 / 86.7 | 0 / 13.3 / 0 / 93.3 | 0 / 7.7 / 0 / 100.0 | 0 / 8.3 / 0 / 83.3 | 0 / 10.0 / 0 / 92.5 | 0 / 4.8 / 0 / 90.5 |

失败归因与反事实见 `docs/results.md` 的 E11b 节。核心：三臂最高 SR 6.7%，`unseen_3apts` 全 0，`pair-both` 全 0，McNemar 全 `p=1.0`；`E10b` `val` OSR 46.7% 但 CR 86.7%，`E10c` CR 86.7–100%，`E10a` CR 40.0% 但有 2 提前停 + 2 飞过未停。**碰撞是第一位瓶颈，停机是第二位；高层方位（E10b）值得保留，动作头/底层控制不可用。**

成功集与视频：E10a `val tr_14/15`（"Place the book in the display zone that features wall-mounted artwork."，NE 0.756 m、SPL 0.925、32 步、0.43 切换/m）已用同一 checkpoint/seed 重跑 15 集录像，产物 `/root/rivermind-data/uav_rgb/tmp/video-e10a-val-20261208/sage3d_839992/tr_14_15/views.mp4`。单条成功，不能代表总体 SR。

## 5. 复现与产物

- 训练产物：`/root/rivermind-data/uav_rgb/exp-direct-vln-e11-20261208/ablation/{E10a,E10b,E10c}_*/{best.pt,val_metrics.json,curves.jsonl,DONE}`
- 闭环产物：`.../closedloop/closed_loop_summary.json`、`.../closedloop/DONE`、各 `<arm>/<benchmark>/{vln_eval.json,episodes.jsonl,*.log}`
- 汇总脚本：`.../summarize.py`（只读 `closed_loop_summary.json`）
- 修复与单测：`tools/eval_direct_vln_suite.py`、`tools/test_eval_direct_vln_suite.py`
