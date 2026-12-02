# 探针失效排查、M3 重训收口与验收启动

- 时间：2026-12-02 13:35 起
- 范围：`tools/experiment_probe.py` 的定时调度、M3 重训结果、`train.py` 的验收臂选择、数据盘清理
- 结论：完成（M3 开发集验收在跑，结果另补）

## 做了什么

- **探针失效根因**：旧定时任务 `schedule-f7619052` 的 rrule 是 `UNTIL=20261202T022000Z`（北京 10:20），M3 实验 11:19 才写 DONE。任务在 10:20 最后一次投递后已 `status=ended`，之后没有新提醒。手动跑 `experiment_probe.py new --since $D/.auto_probe_since` 立即报出 `exp-m3-retrain-20261202`，脚本逻辑没坏。
- **重建定时任务** `schedule-494d99d2`：14:05 起每 30 分钟到 23:00，prompt 改为 M3 验收阶段（出表、写文档、不飞 final）。
- **M3 训练结果核验**：`DONE rc=0`、`summary.json`、`run_dagger/ckpt_best.bin` 齐全；教师 75+15 集、DAgger 45 集；r0 118,740 样本、dagger 321,000 样本；总墙钟 3,723.74 秒。
- **重编运行二进制**：`$D/tmp/build-cf-sitl/cf_sitl_proc` 原为 11 月 9 日构建，E3 的 `executor.c` 改动没进仿真。10:15 重建 13 个目标，`cf_sitl_selftest` 33/33；参数 hash 从 `1bc8fedf…` 变 `0f948460…`；841150 采集首步平均速度 0.126 m/s（0.7 m/s² 理论 0.129，阶跃 0.15）。
- **加 `UAVRGB_EVAL_ARMS`**：闭环对照可以只飞点名的臂，默认空等于全部；未知臂名报错。改 `train.py` 与 `tools/test_train_entry.py`（23 项通过），门禁 `tools/check.sh` PASS，提交 `2789cfe`，镜像 `b00595e`。
- **删数据盘 `trash-2026-11-29`**（63 GB，PLAN D4 已批准；MANIFEST 写明确认不要就删）。可用空间 5.6 GB → 69 GB。
- **起 M3 开发集验收**：`$D/exp-m3-dev-20261202/`，三臂 `teacher`/`gt_bearing`/`locator` × 三组 `fresh`/`seen_test`/`unseen` × 三种子，5 个闭环进程。

## 没做什么

- 没飞 `final`、没重飞 `holdout`；`final` 仍是未动用的正式报数组。
- 没扩动作表（4 动作不变）、没改 cond 布局；W6 扩维留给 MHGD 一起做。
- 没重标 `Locator.STEP_MOTION`；新契约下 0.5 s 窗的位移和转角变了，航位推算仍按 hold 比例缩放。
- 没修探针脚本本身：根因是调度窗口，不是 `find_new` 逻辑。已把窗口延长到 23:00。
- 没更新 `docs/results.md` 和 `docs/HANDOFF.md` §2 的 M3 数字，等验收表出来一次写全。

## 待确认

- 定时任务 23:00 到期够不够；若后面还有长实验，需要再延长或改成按完成标记触发。
- M3 验收若没有收益，是否直接进 E4（MHGD-lite）还是先查数据/训练配方。

## 验证到哪一步

| 项 | 结果 |
| --- | --- |
| `cf_sitl_selftest --params sim/dynamics/e1_mini.json` | 33/33 通过 |
| 参数 hash 对比（旧 HEAD~1 vs 当前） | `1bc8fedf…` → `0f948460…` |
| `tools/test_train_entry.py` | 23/23 通过 |
| `CF_DRONE_DIR=../CF-Drone bash tools/check.sh` | PASS（C++、CTest、Python、Studio） |
| `experiment_probe.py new` 手动 | 报出 `exp-m3-retrain-20261202`，rc=0 |
| M3 开发集验收 | 进行中，未出表 |

## 风险与遗留

- 0.7 m/s² 的加速度通过余量只有 0.000192 m/s；只验证过默认 seed，换 seed 或场景要复核。
- 内置留出闭环 n=10，蒙眼臂反而最高，这批数不能引用。
- 数据盘删了 63 GB 归档；MANIFEST 已说明「只移动不删除」的恢复方式，这次是真删，恢复不了。
