# 只读审计：需求对照、日志复盘与新计划

- 时间：2026-11-29 11:55–12:20（北京时间）
- 范围：`code/uav_rgb` 主线、`code/ALVLN` 镜像与 GitHub 远端、`code/geoecpt_vln`、`code/CF-Drone`、数据盘 `/root/rivermind-data/uav_rgb`
- 结论：完成。只读，没有改代码。产出是 [新计划](../PLAN_2026-11-29_language_student.md)

## 做了什么

- 读了 `README.md`、`CLAUDE.md`、`progress.md`、`docs/HANDOFF.md`、`docs/ROADMAP.md`、`docs/PLAN_2026-11-13_vln.md`、`docs/experiments/2026-11-21-vln-paper-plan.md`、11 月 17 日至 27 日的工作日志、`../ALVLN` 的 V8 设计文档（`START_HERE.md`、`00_FINAL_DECISIONS.md`、`05_ECPT_SPEC.md`）。
- 读了语言到动作的整条链路：`train.py`、`sim/3dgs/run_vln.py`、`grounder.py`、`vlm_grounder_worker.py`、`collect_3dgs.py`、`vln.py`、`reactive.py`、`planner.py`、`dynamics.py`、`video.py`，`sim/tools/student.py`、`nav_cond.py`，`sim/cf_sitl/exec/executor.c`、`sim/dynamics/e1_mini.json`，`src/` 的模型、STOP 头和推理入口，`tools/train_student_with_video.py`、`tools/design_vln_shared_forks.py`。
- 核对了四个仓库的 Git 状态，用 `git ls-remote` 对了 GitHub 远端，把 `uav_rgb` 的 HEAD 导出后与镜像目录逐文件比对。
- 在工作区实跑 `tools/check.sh`，它在第一个失败处停下后，又把剩余 43 个测试文件逐个跑完并记录结果。
- 汇总了数据盘全部 115 个 `grounding_trace.jsonl` 里 VLM 的方位输出（2,971 次调用）。
- 用冻结的 UAV-PUR-4B 在 120 条带真值方位的开发帧上跑了四种条件的离线对比（480 次推理，GPU0，约 6 分钟）。
- 从现有 `actions.jsonl` 统计了教师和学生的换动作频率、前进占比和地速。
- 看了三段录像的关键帧。
- 统计了数据盘各目录体积、本地指令的词表和句式、可用的 Python 环境和本地模型权重。
- 联网核对了 SAGE-Bench 和 IndoorUAV 的公开指标与基线数字。
- 新增三处文档改动：本文件、新计划、`progress.md` 顶部一节。

## 没做什么

- 没有改任何 Python、C++、CUDA、固件、配置或脚本。
  - 原因：用户要求先读代码和整理想法。
- 没有删除任何文件、实验目录或日志，没有提交，没有推送。
  - 原因：同上；清理清单和提交方案写在计划 §5 与 P0，等用户确认。
- 没有修 `tools/design_vln_shared_forks.py:83` 的 `KeyError`，没有重跑 11 月 27 日失败的补采。
  - 原因：新计划里这批工具会被测地方位标签取代，是否还续这条线待用户确认。
- 没有修 `tools/check.sh`。
  - 原因：只读阶段不改脚本；修法写在 P0-1。
- 没有改 `docs/HANDOFF.md` 顶部「补采预计 19:19 完成」的过时描述。
  - 原因：这份文档计划整体重写（P0-5），本轮只在 `progress.md` 顶部写明实际状态。
- 没有读完 `ui/studio.py`（3,604 行）、`tools/preprocess.py`（1,966 行）、`src/trainer.cpp` 和 Gazebo 线的 `sim/tools/collect*.py`、`eval_closed_loop.py`。
  - 原因：这些不在语言到动作的主链路上。Studio 只确认了它的 3DGS 评测入口不带指令。
- 没有逐块审工作区那 39 个改动文件的差异，只看了 `reactive.py`、`collect_3dgs.py` 的完整差异和 `train.py` 的函数级差异。
  - 原因：逐块对账是 P0-2 的工作，要和提交一起做。
- 没有验证「提示词变长导致答右变多」的因果。
  - 原因：三个时间段的场景和路线不同，只有时间上的对应；离线重测只覆盖现行提示。
- 没有做任何新算法的可行性实验。计划里的测地方位监督目前没有实测证据。
  - 原因：要写新代码并占用数小时 GPU，属于 M1。
- 没有跑带真实 gsplat 渲染的测试（`RUN_3DGS_REAL=1`）、没有跑一条完整的语言闭环。
  - 原因：现有日志已经足够说明现状，重跑不增加信息。
- 没有看 `p12-*` 这 15 个未合并分支的内容，抽查的 6 个都停在 11 月 12 日。
- 没有检查 `geoecpt_vln` 的代码，只读了它的 `progress.md` 和 Git 状态。

## 待确认

见计划 §8 的 D1–D6：语言怎么进小模型、动作契约、Gazebo 线去留、数据盘清理、`geoecpt_vln` 去留、升降动作。

## 验证到哪一步

| 项 | 结果 |
| --- | --- |
| `CUDA_VISIBLE_DEVICES=1 CF_DRONE_DIR=../CF-Drone bash tools/check.sh` | 失败，`rc=1`。CTest 42/42、cf_sitl 9/9、自检全过；停在 `tools/test_design_vln_shared_forks.py`：`ModuleNotFoundError: No module named 'tools'` |
| 剩余 43 个测试文件逐个执行（与 `check.sh` 相同的调用方式） | 33 个通过，10 个失败。9 个是 `tools/` 下 11 月 27 日新增的测试（同上错误），1 个是 `sim/3dgs/test_grounder.py`（35 项里 2 项 `No module named 'sim'`） |
| `git ls-remote origin`（ALVLN） | `main` = `84baa4e`，与本地一致；两个实验分支一致 |
| `uav_rgb` HEAD 导出 vs `ALVLN/uav_rgb` | 915 个文件内容相同，镜像只多 `.mirror_src_commit` |
| `$D/exp-vln-shared-prefix-20261127/DONE` | `rc=1 finished_at=2026-11-27T18:48:43+08:00` |
| VLM 离线对比 `vlm_probe.py` | `rc=0`，四种条件平均召回 0.317 / 0.300 / 0.300 / 0.392 |
| 本轮结束时工作区状态 | 375 D / 39 M / 13 ??（比开始时多两个未跟踪文档，`progress.md` 原本就在 M 里） |

本轮全部产物在 `/root/rivermind-data/uav_rgb/tmp/audit-20261129/`（524 KB）：`check.log`、`rest_tests.tsv`、各测试日志、`vlm_probe.py`、`vlm_probe_rows.jsonl`、`vlm_probe_summary.json`、`du_uav_rgb.txt`。

## 风险与遗留

- `check.sh` 重新构建了 `build/check` 和 `build/check-cf-sitl` 里有变化的目标。源码没动，构建目录不在 Git 里。
- 计划里的算法主张（测地方位监督能让语言起作用）是假设。M1 的判据没过之前不能当结论引用。
- VLM 离线对比只有一个开发房间、120 条样本、一次运行，真值是 A* 局部路标方位。它能支持「现行提示偏右」和「去偏后仍在随机附近」，不能支持更细的排序。
- 抖动统计用的是决策层动作日志和 10 Hz 轨迹，没有真机数据。
