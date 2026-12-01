# 单卡环境、final 报数组、M4-0c 归档

- 时间：2026-12-02 02:10–02:40
- 范围：`code/uav_rgb`（train.py、proto/locator.py、sim/3dgs/run_vln.py、docs/、progress.md）
- 结论：完成

## 做了什么

- `train.py`：`UAVRGB_GPU`、`UAVRGB_GPU_TRAIN` 默认值改成现存单卡 `GPU-4910bb04-2d00-ca81-f64a-2031568758ad`；`--check` 失败时打印 `nvidia-smi -L` 原文；新增 `final` 任务组（每场地第 71 条之后，841012 实际 71–85），`GROUP_EPISODES["final"]=60`。
- `proto/locator.py`：`dead_reckon` 接受 `hold_s`，`Locator(hold_s=…)` 把航位推算按动作窗缩放；`sim/3dgs/run_vln.py` 把 `--hold` 传进去；`proto/test_locator.py` 加单测。
- 文档：`CLAUDE.md`、`docs/HANDOFF.md` §2/§5/§8、`docs/PLAN_2026-11-29` §7/§8、`docs/EVAL_STANDARD.md` §5.7、`docs/results.md` 顶部、M4-0c 记录、`progress.md` 顶部，全部同步成「单卡 + holdout 已用 + final 报数组 + D7/D8 决定」。
- 仓库：`m4-0c` 打 tag `archive/m4-0c-20261130`，删 worktree 与分支；`2ec4832`（建库进程数 16→8）cherry-pick 回 main；4 个提交 + cherry-pick 通过 `tools/git_mirror_alvln.sh` 推到 GitHub（`origin/main = 7dc92d5`）。
- 验证：`.venv-tools/bin/python train.py --check` 通过；`python -m unittest proto.test_locator` 14 项通过；`tools/check.sh` 全量跑一遍（见下表）。

## 没做什么

- **主表其余四组没跑**：`$D/exp-locator-dense-20261130/run.sh` 未启动。原因：本轮先收口环境与文档，起跑要 3–4 小时占卡；下一步单独起。
- **数据盘清理没做**：`trash-2026-11-29` 63 GB、`downloads/AerialVLN` 39 GB、`geoecpt_vln` 36 GB 都留着。原因：新基线复现前不删证据；`geoecpt_vln` 有别人的未提交改动。
- **15 个 p12 分支与 2 个旧 worktree 没删**：只给 m4-0c 打了 tag。原因：p12 是旧实验线，删之前要确认没有要留的模型/结果；本轮不做破坏性操作。
- **MHGD 原型、M3 动作契约、可视化、公开对比**没动：计划里的后续阶段。
- **没跑闭环**：`final` 组只能在方法定稿后飞一次，现在飞就烧掉证据。

## 待确认

- 主表其余四组是现在补跑，还是等 MHGD 原型一起跑（会影响 3–4 小时卡时）。
- `p12-*` 分支是否按「打 tag 后删」处理。
- `geoecpt_vln` 归档方式：git bundle + tar 代码，数据盘 36 GB 是否保留。

## 验证到哪一步

| 项 | 结果 |
| --- | --- |
| `.venv-tools/bin/python train.py --check` | 通过（预计 60 分钟） |
| `3dgs-venv/bin/python -m unittest proto.test_locator` | 14 项通过 |
| `CF_DRONE_DIR=../CF-Drone bash tools/check.sh` | 见 `$D/tmp/check-20261202-r2/check.log`（本轮收尾时在跑，结果补在 progress.md） |
| `bash tools/git_mirror_alvln.sh` | 推送成功，`origin/main = 7dc92d5` |
| `git status` | 干净 |

## 风险与遗留

- 单卡 + 12 核上并行度下降，同样六组任务的时间会从 47 分钟涨到 1.5–2 小时；跑之前用 `UAVRGB_EVAL_WORKERS=3`。
- `Locator` 的 hold 缩放是线性的，改动作窗后仍要在开发集重标 `STEP_MOTION`。
- `final` 组一旦飞过就不能再当没看过，飞之前要确认方法冻结。

## 更新 2026-12-02 02:15

- 门禁在修完 `tools/test_train_entry.py`（`final` 组进入口测试）之后重跑通过：`$D/tmp/check-20261202-r4/check.log`，rc=0，02:06:53。
- 已起主表其余四组：`UAVRGB_EVAL_GROUPS=fresh,seen_test,pairs`、`UAVRGB_EVAL_WORKERS=4`，PID = PGID `71128`，预计 05:30 前后完成，`DONE` 在 `$D/exp-locator-dense-20261130/DONE`。
- 又把 M4-0c 记录、定位罗盘记录、计划 M2-9c 里「闭环在飞 / 报数用 holdout」的旧说法改成实际结果与 `final` 口径。

## 更新 2026-12-02 02:40（等实验期间做的不冲突工作）

- **D8 落地**：`tools/closed_loop_report.py why` 新增同类物体归因（`object_class` / `same_class`），summary 与逐集行都标出来；
  `tools/test_closed_loop_report.py` 加 2 条单测（5 项通过）。holdout seed0 实测：选错 15 集里 7 集同类（47%），839992 占 4 集。
- **`geoecpt_vln` 归档**：`$D/archive/geoecpt-vln-20261202/`（`code-with-git.tar.gz` 2.5 MB、`head.txt`、`uncommitted.txt` 41 项、`MANIFEST.txt`）；
  原目录与 `/root/rivermind-data/geoecpt_vln` 36 GB 数据未删。
- 这两件都不在实验的导入路径上（`closed_loop_report` 只在出表时用，`geoecpt_vln` 是另一个工程），不影响正在跑的四个 `run_vln`。

## 更新 2026-12-02 07:00（主表三组读完、自动探针落地）

- 主表三组 03:57 跑完（总 `DONE` rc=0，种子 0/1/2 各 36–37 分钟，18 个 `vln_eval.json`/种子，无失败集）。
  数字：fresh 定位罗盘 0.500（旧库 0.444）、目标给真值 0.689（旧 0.594）、撞墙率 0.233（旧 0.322）；
  seen_test 0.436；pairs 0.492、两个都成功 0.283（旧 0.200）；McNemar p = 9.1e-13 / 2.3e-10 / 3.6e-12。
  教师/真值方位/无方位三条臂与旧库那遍逐位相同。已写进 `results.md`、`HANDOFF.md` §2、`progress.md`。
- 新增 `tools/experiment_probe.py`（`status`/`wait`/`new --since`，只读）+ 单测 3 项；`docs/AUTO_PROBE.md` 写清
  「起跑打基线 → 按 ETA 排一次性唤醒 → 醒来看 `new` → 完成出表写文档继续下一项」的流程、提示词模板、幂等标记 `AI_HANDLED` 与取消方法。
- 注意：`fresh` 的 0.500 是跟踪组，不能替代 holdout 的 0.439 当门槛结论；正式报数等 `final`。
- 自动探针第一次试跑时基线文件还没建，把历史 `DONE` 全报了一遍；已补 `touch $D/.auto_probe_since` 并验证 `new` 为空。先打基线再排定时消息。

## 更新 2026-12-02 07:10（实验完整性核验 + 堵住会烧 final 的默认值）

- 独立核验：54/54 标准报告与 episodes 齐全、`failures` 全空、n = 60/13/80；无 `final`/`unseen`、无重飞 `holdout`；
  45 条学生评测记录 checkpoint sha256 一致；图像库位姿数与 meta 一致、没有重建库；每种子 21 条 CMD（features 1 + 离线 1 + 闭环 18 + 任务对评分 1）。
  核验记录写在 `$D/exp-locator-dense-20261130/NOTES_20261202_0700.md`（含 `run.sh` 在 DONE 之后被改过、原入口行是什么）。
- **修复一个会烧证据的默认值**：`train.py:_eval_groups()` 原来「不点名 = 跑全部组」，加 `final` 之后默认会飞正式报数组。
  改为「不点名 = 除 `final` 之外全部组，`final` 只在显式点名时飞」；`tools/test_train_entry.py` 锁住默认组、耗时折算和 `UAVRGB_EVAL_GROUPS=final` 三种行为，21 项通过；
  数据盘 `exp-locator-dense-20261130/run.sh` 入口行也加了默认三组（事后改动，已记 NOTES）。
- 架构师/监督师两个 Agent 之前起不来：根因是 profile 的 `cordis.patch.yml` 里 `agentSwitches` 把 architect 的模型钉在
  `monkeyapi-stable/gpt-6.2-astra-pro`（上游 502/503），md 里的 model 被它覆盖。已备份并改成 `deepseek-account/deepseek-flash` + thinking high；
  architect 自检通过（deepseek 路由）。监督师按 md 的 `monkeyapi-stable/gpt-6.2-sol` 起来过一次，实际可用的模型就让它跑。

## 更新 2026-12-02 07:40（三路 bug 审计与本轮修复）

- 四个干活 Agent 并行审：主线评估链路、C++/CUDA 栈、可视化/录像链路、实验产物独立核验；另派架构师做 MHGD 评审、监督师核验 final 修复。
- 本轮修掉 10 条（全部带测试或 CLI 实测）：`final` 默认保护、数据盘 run.sh 默认组、成表工具 `final` 列、归因脚本缺失字段/按 step 对齐/缺 trace、
  探针父目录旧 DONE 漏报与 root 标记静音、单卡默认 4 进程 + 校验、`--check` ETA 按实测重新标定（0.0293 分钟/集 × 集数 × 臂数 × 4/workers；单种子 918 集约 27 分钟）、
  `--locator-goal true` 与 counterfactual 互斥、pairs「同种子」表述纠正。
- 待修 P1/P2 全部记在 `docs/BUGS_2026-12-02.md`：C++ 的深度分带米制硬编码（部署风险最高）、`--vision-only`/`--text-dim` 顺序依赖、
  λ 静默失效、STOP 评估静默、`run()` 的 model/state 快照不一致；可视化的跟拍净空、决策坐标投影、Studio 入口、writer 生命周期。
- 验证：32 项单测通过、探针自检通过、`run_vln` 守卫 CLI 实测、`train.py --check` 输出 180 分钟；门禁 `tools/check.sh` 正在跑。
