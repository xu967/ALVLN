# 进度检查：实验设计、分层耦合缺陷与方向审计，启动协议标定矩阵

- 时间：2026-12-08 12:50
- 范围：`uav_rgb` DirectVLN E8c–E11b 评测协议、`sim/3dgs/run_vln.py` 分层耦合、`sim/cf_sitl` 执行器、仓内强基线
- 结论：部分完成（审计完成；标定实验运行中）

## 做了什么

- 核查服务器重启后的现场：`exp-direct-vln-e10-20261207` 已不在盘上（12-07 21:33 OOM 崩溃）；另一会话于 12-08 03:00–06:05 完成 E11/E11b，结果已在 `docs/results.md` 2026-12-08 节；仓库有 17 个文件的未提交改动（基于 HEAD `88a1b3d`，非本次产生）。
- 并行派出 3 个子代理只读审计：实验设计与评测协议、分层耦合结构缺陷（含离线重算真值 A* 桶、同位姿渲染 A/B、执行器偏航实测）、技术路线与同口径强基线对标。汇总报告导出到 `/root/rivermind-data/exchange/progress_audit_20261208.md`。
- 主要发现：
  - E8c→E11b 模型、协议、代码同时变化，没有单变量对照；teacher / gt_bearing / locator / E8c 从未在 v2 协议下重跑；`val_unseen_apt` 15 集是 DirectVLN 与 46K 的选模集。
  - B1：`sim/cf_sitl/exec/executor.c:196-197` ARC 偏航杆量 0.069 < 固件死区 0.1（`sim/dynamics/e1_mini.json:73,101`），E10c 1193 个 ARC 步 dyaw 中位 ±0.05°。
  - B2：`run_vln.py:226-227` 安全否决被升级成 ARC，71 次否决全部失效；B3：自运动补偿按 9°/15°，实际 0°/17.1°；B4：`near_goal` 只在 STOP 步为 1；B5：`active_bearing_source` 记录错。
  - 疑似：E10c 高层方位真值命中 32%；46K 学生深度头碰撞前预测 2.5 m、真值 0.47 m。
  - 同批 89 集：46K+真值方位 65/89，locator+46K 44/89，E8c 6/89，E10b 3/89，E10c 0/89。
- 在 `/root/rivermind-data/uav_rgb/exp-calib-protocol-20261208/` 写了 `run_matrix.sh`、`run_matrix_arcfix.sh`、`summarize.py`（只调用已有入口 `sim.3dgs.run_vln`），用 `echo` 干跑核对 52 条命令行后以 `setsid nohup` 启动两组守护进程，共 8 路并行。

## 没做什么

- 没有修 B1–B5
  - 原因：先用标定实验量化每个缺陷的影响，再改执行器与 `run_vln.py`；B1 修法（ARC 偏航系数 ≥ 0.88 或默认关闭 `--arc-turn`）需要你确认是否改固件执行器。
- 没有提交仓库里 17 个文件的未提交改动
  - 原因：这些改动由另一会话产生，本次没有逐一复核，也没有重新跑 `tools/check.sh`；直接提交可能把未验证代码推到 ALVLN。
- 没有飞 `val_unseen_apt`
  - 原因：它是选模集，带泄漏；标定只用 fresh15 / seen13 / unseen21 / pairs40。
- 没有碰 `final`（skip=70）、`AerialVLN/test.json`、`t5-full-1155/test/`。
- 没有训练新模型
  - 原因：先确认协议与缺陷的贡献，避免第 12 次在不可归因的协议上训练。

## 待确认

- 主线是否改为"已知场地"设定（locator 预建图像库 + 46K），零地图端到端降为支线。
- 是否修改 `executor.c` 的 ARC 偏航系数，还是评测默认关闭 `--arc-turn`。
- 另一会话留下的未提交改动是否需要复核后提交。

## 验证到哪一步

| 项 | 结果 |
| --- | --- |
| E8c / E10a / E10b 权重用当前代码加载 | 通过（3 份均 `load_policy_from_checkpoint` 成功） |
| `run_matrix.sh` 干跑（`PY=echo`） | 通过，生成 52 条命令，参数与 `tools/eval_direct_vln_suite.py` 的 4 组定义一致 |
| 主矩阵守护进程存活（`ps` 单次） | 通过：`bash run_matrix.sh` PID/PGID 18572，12:45 已完成 `e8c_v1/seen13`、`e8c_v1/fresh15` |
| 弧线归因守护进程存活（`ps` 单次） | 通过：PID/PGID 20968 |
| 标定结果 | 未出（运行中） |

## 风险与遗留

- 8 路并行时 cgroup CPU 约 11/12 核，可能有少量节流，只影响墙钟，不影响结果。
- `run.pid` 最初记成了外层 shell 的 PID，已改写为 18572。
- 主矩阵复跑的 v1 臂若与旧数差距大，说明未提交代码改变了旧路径行为，需要先查代码漂移再解读其它臂。

## 更新 2026-12-08 16:55：标定结果、用户决议与主线基线启动

### 做了什么

- 读取标定结果（主矩阵 13:22、弧线归因 13:11 完成，64 个子任务全部写出报告），表与 McNemar 追加进 `docs/results.md` 2026-12-08 13:22 节。v1 复跑与旧数一致（gt_bearing 65、locator 43、e8c 6），代码无漂移；v2 协议对基线无显著影响；E10c / E12a 关掉 arc 后仍 1–2/89，B1 不是主因，高层方位才是。
- 用户确认：主线改为已知场地（locator + 46K）；不改执行器 ARC 偏航系数。据此把 `tools/eval_direct_vln_suite.py` 的 `--no-arc-turn` 改为显式 `--arc-turn` 才开启（默认关闭），`summary` 里 `arc_turn` 字段同步；`tools/test_eval_direct_vln_suite.py` 2 项通过。
- `docs/PLAN_2026-12-08_hierarchical_grounder.md` 顶部追加决议；E12b 取消。
- 启动主线新协议基线 `/root/rivermind-data/uav_rgb/exp-locator-v2-baseline-20261208`：gt_bearing / locator_true_goal / locator / no_bearing × fresh60 × 3 种子，48 子任务 8 路并行，`PGID=167516`，预计 17:10–17:20 完成。
- 派子代理做 locator 失败集逐集分解（选错目标 / 定位误差 / 46K 撞墙）与 X3 选目标改进方案设计。

### 没做什么

- 没有修 B2–B5
  - 原因：arc 默认关闭后 B2 不再触发；B3–B5 只影响 DirectVLN 支线，主线不走这条代码路径。
- 没有改 `train.py` 的 locator 闭环计划去加 `--collision-model v2 --level-horizon`
  - 原因：先用一次性脚本把新协议基线跑出来；X3 定稿后再把新协议登记进 `train.py`，避免改入口时连带改测试。
- 没有提交代码
  - 原因：另一会话的 17 个未提交文件尚未复核，本次改动与其混在同一工作树里，等复核后一起跑 `tools/check.sh` 再提交。

### 验证到哪一步

| 项 | 结果 |
| --- | --- |
| `tools/test_eval_direct_vln_suite.py` | 通过（Ran 2 tests, OK） |
| `eval_direct_vln_suite.py --help` | 显示 `--arc-turn` 选项，`--no-arc-turn` 已移除 |
| 主线基线守护进程存活（`ps` 单次） | 通过：PID/PGID 167516，16:53 显存 15.2 GiB、GPU 92% |
