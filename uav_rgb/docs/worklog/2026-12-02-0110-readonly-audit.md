# 只读全仓审计与下一阶段计划

- 时间：2026-12-02 01:10–02:00
- 范围：`code/uav_rgb`、`code/ALVLN`（GitHub 镜像）、`code/CF-Drone`（冻结固件）、`code/geoecpt_vln`、数据盘 `/root/rivermind-data/uav_rgb`
- 结论：部分完成（只读审计与计划完成；未改代码、未跑训练/闭环）

## 做了什么

- 读完 `progress.md`、`docs/HANDOFF.md`、`docs/PLAN_2026-11-29_language_student.md`、`docs/ROADMAP.md`、`docs/EVAL_STANDARD.md` §5.7、`docs/results.md` 与 6 份实验记录；核对了 Git 分支、worktree、GitHub 镜像一致性与未合并提交。
- 读代码链路：`train.py` 配置区、`src/` 的 checkpoint/infer/model/FiLM、`sim/3dgs/{run_vln,geodesic,video,planner}`、`sim/tools/{student,nav_cond,instruction}`、`proto/locator.py`、`tools/{make_compass_data,train_student_with_video}`、`ui/studio.py`（grep）。
- 读落盘结果：`tools/closed_loop_report.py table/why` 读 holdout 三组；读 `exp-m4-0c-bearing-net-20261130` 的离线与闭环表；读 seed0 的 60 集逐集归因；抽两条录像关键帧看可视化（临时目录已删）。
- 跑门禁：`CF_DRONE_DIR=../CF-Drone bash tools/check.sh`（守护进程，日志 `$D/tmp/check-20261202/check.log`），01:19:54 rc=0：CTest 42/42、cf_sitl 9/9 + 自检 33 项 0 失败、Python 全套、Studio 55 项。
- 产出三份文档：`docs/REVIEW_2026-12-02_readonly_audit.md`（问题清单/语言链路/可视化/抖动/目的性/算法对比/清理清单）、`docs/PLAN_2026-12-02_next.md`（可执行计划 + MHGD 方案）、`docs/HANDOFF_2026-12-02.md`（交接）。

## 没做什么

- **没改代码、没删文件、没提交 Git**：本轮约束。
- **没跑训练、3DGS 闭环、VLM、真机**：`train.py --check` 被 GPU UUID 阻断（机器只剩一张卡，默认值指向已不存在的卡）；且重跑会烧掉 holdout 证据。原因：环境与证据管理都需要先拍板。
- **没做公开方法同协议对比**（NaVid/NaVILA）：需要下载权重/改动作映射，超出只读范围。
- **没量真机抖动**：没有真机日志。原因：依赖缺失。
- **没动的**：`code/geoecpt_vln` 的 41 项未提交改动（不是本轮产生的）；`$D/trash-2026-11-29` 63 GB；16 个旧分支与 2 个旧 worktree（等用户点头）。
- **架构师/监督子 Agent 三次失败**（未产出），相关设计由主 Agent 自行完成并标注证据。

## 待确认

- D7（语言怎么上机）、D8（同类歧义）、主表其余四组是否补跑、旧分支/worktree 与数据盘是否清理、`geoecpt_vln` 是否归档、下一轮是否允许跑训练与单卡归属。
- 「holdout 已烧掉」这件事需要写进 EVAL_STANDARD 并由用户确认新的报数组。

## 验证到哪一步

| 项 | 结果 |
| --- | --- |
| `nvidia-smi -L` | 单卡 RTX 2080 Ti（GPU-4910bb04-…） |
| `.venv-tools/bin/python train.py --check` | 失败：默认 GPU UUID 不在本机 |
| `bash tools/check.sh` | 通过，rc=0（2026-12-02 01:19:54） |
| `closed_loop_report.py table`（holdout 三组） | 定位罗盘 0.439、真值方位 0.622、教师 0.928（详见审计 §1.3） |
| `closed_loop_report.py why`（seed0 locator） | 60 集成功 29；选对 45 全成功、选错 15 全失败；定位误差中位 0.20 m |
| M4-0c `offline_table.py` / `closed_loop_table.py` | 离线 0.932；闭环 0.306/0.228（配对 p=5e-13/1.6e-9） |
| Git/GitHub | `main`=`38a8057`，`origin/main` 与之一致；`m4-0c` 3 个提交未合并 |

## 风险与遗留

- 文档里的两张卡、24 核、显存配额全部过期；照旧文档跑实验会直接失败或抢显存。
- holdout 已用于报数，下一轮若不先冻结新报数组，新数字没有干净分母。
- MHGD 方案是提案，没有代码与结果；收益未验证（先做计划 §5.4A 的地面站版本）。
- 抖动结论只覆盖「高层动作契约」；固件/机械层面需要真机高频日志才能下结论。
