# 项目进度（更新于 2026-12-08 17:17）

> **最新状态（17:17）**：整航线留出后 locator 复测完成：fresh60×3 种子 **0.200**（旧口径 0.550，给真目标 0.722），89 集 17/89（E8c 6/89）。2026-11-29 以来所有 locator 闭环数都带"同航线兄弟句"泄漏，不能再当方法成绩。X3-B 库图视觉打分离线无增益，否决。选目标是唯一大瓶颈。
> **运行中**：两个子代理并行做选目标离线方案（只出 patch，不改仓库）：X3-C 终点短语抽取 + 物体名匹配 + 同类实例按关系词与起点消歧；X3-D 本地 UAV-PUR-4B 零样本选目标（候选清单 / 终点短语抽取）。门禁：整航线留出 B 半 top1 ≥ 0.40（现 0.303）才进闭环。GPU 当前无闭环任务。
>
> 以下为 17:08 记录：

> **最新状态（17:08）**：主线新协议基线完成（fresh60×3 种子）：gt_bearing 0.778、locator_true_goal 0.722、locator 0.550、no_bearing 0。子代理发现 locator 选目标留出协议泄漏（只拿掉同一句，同航线兄弟句和 holdout/final 例句仍在分类器训练集），已改 `proto/locator.py`（`sealed_train_routes` + `Site.held_for` 整航线留出），`proto/test_locator.py` 20 项通过。
> **运行中（单次存活已确认，不轮询）**：`/root/rivermind-data/uav_rgb/exp-locator-clean-20261208/run_clean.sh`，新口径 locator × (fresh60×3 种子 + 89 集四组)，16 子任务 8 路并行，`PGID=179320`，停止 `kill -- -179320`，完成标记 `DONE`，启动 `17:06:19`，预计 `17:18–17:25` 完成。子代理在 `tmp/locator-x3-20261208/x3b/` 做 X3-B 库图视觉打分原型与离线验证（17:30 前不改仓库文件）。
>
> 以下为 16:55 记录：

> **最新状态（16:55）**：用户确认主线改为"已知场地"（locator + 46K），不改 ARC 系数、评测默认关 arc。标定矩阵 13:22 完成（[results.md](docs/results.md) 2026-12-08 13:22 节）：新协议 v2 对 teacher / gt_bearing / locator 无显著影响；E10c / E12a 关掉 arc 仍 1–2/89，失败在高层方位；locator v2 40/89，天花板 gt_bearing 62/89。
> **运行中（单次存活已确认，不轮询）**：`/root/rivermind-data/uav_rgb/exp-locator-v2-baseline-20261208/run_main.sh`，gt_bearing / locator_true_goal / locator / no_bearing × fresh60 × 3 种子 = 48 子任务、720 集，8 路并行，`PGID=167516`，停止 `kill -- -167516`，日志 `run.log`，完成标记 `DONE` 与 `summary.md`，启动 `16:52:27`，预计 `17:10–17:20` 完成。子代理在做 locator 失败集逐集分解与 X3 选目标改进设计。
>
> 以下为 12:50 记录：

> **最新状态（12:50）**：三路子代理只读审计完成（详见 [2026-12-08-1250-calib-protocol-and-coupling-audit.md](docs/worklog/2026-12-08-1250-calib-protocol-and-coupling-audit.md)）。要点：1) E8c→E11b 模型、协议（`collision_model v2 / level_horizon / arc_turn`）、代码同时变化，基线从未在新协议重跑，掉分无法归因；`val_unseen_apt` 是选模集，带泄漏。2) 确认缺陷 B1：`arc_turn` 的 ARC 偏航杆量 0.069 低于固件死区 0.1，ARC 步实际不转向（E10c 1193 步 dyaw 中位 ±0.05°），是 E11b 高碰撞率的首要嫌疑；另有否决被 ARC 抵消、自运动补偿失配、`near_goal` 恒 0。3) 同批 89 集：46K+真值方位 65/89、locator+46K 44/89、E8c 6/89。
> **运行中（单次存活已确认，不轮询）**：`/root/rivermind-data/uav_rgb/exp-calib-protocol-20261208`
> - 主矩阵：`run_matrix.sh`，13 臂 × 4 组 = 52 子任务，6 路并行，`PGID=18572`，停止 `kill -- -18572`，日志 `run.log`，完成标记 `DONE` 与 `summary.md`，启动 `12:42:05`，预计 `13:35–13:50` 完成。
> - 弧线归因：`run_matrix_arcfix.sh`，E10b / E10c / E12a × v2+level 关 arc，12 子任务，2 路并行，`PGID=20968`，停止 `kill -- -20968`，日志 `run_arcfix.log`，完成标记 `DONE_arcfix`，启动 `12:45:38`，预计 `13:20–13:35` 完成。

> **最新状态（06:05）**：**E11b 完成，E10 端到端动作脉冲主线判定失败。** `E10b` 单臂补训 `DONE rc=0 @ 05:39:20`（best epoch 9）；三臂 7 基准 + 四重反事实闭环 `DONE rc=0 failed=0 @ 06:03:12`（33 子任务，墙钟 `1408 s`）。**三臂最高 `val_unseen_apt` SR 仅 1/15 = 6.7%，`unseen_3apts` 全 0，`pairs_20` 最高 2/40 = 5.0%，`pair-both` 全 0；两两 McNemar 全部 `p=1.0`。** `E10b` 的 `val` OSR 46.7% 但 CR 86.7%（14/15 碰撞），`E10c` CR 86.7–100%，`E10a` CR 40.0% 但有 2 提前停 + 2 飞过未停——**高层能靠近目标，底层避障/停机是主瓶颈**。完整表见 [results.md](docs/results.md) 2026-12-08 E11b 节；方向决议见 [PLAN_2026-12-08_hierarchical_grounder.md](docs/PLAN_2026-12-08_hierarchical_grounder.md)（下一阶段 E12：E10b 高层 + 46K 控制器 + 到达头）。E10a 成功集 `tr_14/15`（NE 0.76 m、SPL 0.92）正在重跑录像（`tmp/video-e10a-val-20261208`）。

## 已完成的事项

1. **端到端 `CLIP-448 + 图文联合自注意力 + 因果 ALiBi Transformer` 基线体系与 `E0..E9c` 两轮闭环对照**：落地 [clip_encoder.py](proto/clip_encoder.py)、[direct_vln.py](proto/direct_vln.py)、[direct_vln_data.py](proto/direct_vln_data.py)、[pose_graph_data.py](proto/pose_graph_data.py)、[train_direct_vln.py](proto/train_direct_vln.py) 与 [eval_direct_vln_suite.py](tools/eval_direct_vln_suite.py)；`E0..E9c` 真实结果已归档入 [results.md](docs/results.md)。
2. **`exp-direct-vln-e10-20261207` 失败现场复盘与全栈无人机 VLN 深度审计**：查明 `e10` 于 `2026-12-07 21:33:00` 崩溃（`E10b rc=-9`）系未启用 `mmap` 导致双进程私拷特征突破 `68.0 GiB` 容器 `cgroup` 内存上限触发主机 OOM，同时定位出 BPE 单目标介词切分反转（把 `in/on/near/beside` 前的目标主语误减为起点）、位姿图 `40px` 反射填充倒置家具伪影、因果时序层 `prev_action` 嵌入污染视觉差分、路线 A（`E10c`）热身与选模未绑定 `subgoal_head`、位姿图 `STOP` 正例极度稀疏及协议失配导致 `0/13` 停机死锁、`StudentAdapter` 底层无语言控制器盲停覆写动作，以及未启用电子云台 `level_horizon` / 协调弧线 `CF_EXEC_ARC_LEFT,RIGHT` / `collision_model="v2"` 等十处缺陷；详见过程文档 [2026-12-08-0302-direct-vln-e11-audit-and-parallel-fix.md](docs/worklog/2026-12-08-0302-direct-vln-e11-audit-and-parallel-fix.md)。
3. **软链实体化与数据盘空间清理**：将 `ablation-v5` 与 `closedloop-v5` 中 16 处跨版本软链全部实体化校验后，安全清理过期的 `ablation-v2/v3/v4`、`closedloop-v2/v3/v4`、失败的 `exp-direct-vln-e10-20261207` 与旧反射填充位姿图缓存，重提无伪影 `pose_graph_448_v2` / `pose_graph_448_flip_v2` 与 `5,166` 条 v2 双子句 `clip_text_bank.pt` 后数据盘仍有约 `37 GiB` 可用空间。
4. **十处核心缺陷根治、无人机电子云台/协调弧线/四重反事实接入与全套门禁验收**：
   - 实现 `mmap=True` 零拷贝特征共享与 `_GpuSceneBank` 唯一指令去重（单进程常驻显存从 `9.2 GiB` 降至 `5.76 GiB`），解锁 **32 GiB RTX 4080 SUPER 三臂一次性同超参全并行训练**（实测 3 臂同时运行峰值显存 `9.14 + 9.81 + 9.81 = 28.76 GiB < 32 GiB`）；
   - 修复单目标介词 BPE 切分、因果视觉差分无污染更新、同位姿视场真假到达对比（`[229, 634, 534]` 组）、`E10c` 子目标选模与协议一致 STOP 阈值校准；
   - 在 `dynamics.py / collect_3dgs.py / run_vln.py / eval_direct_vln_suite.py` 中打通 IMU 双轴电子云台 `--level-horizon`、开阔扇区 `--arc-turn`（`CF_EXEC_ARC_LEFT=4, ARC_RIGHT=5`）、`--collision-model v2` 圆柱包络折线扫掠、`StudentAdapter` 底层盲停否决、`--blind-rgb`、`correct / zero / swap / blind_rgb` 四重反事实与精确双侧 McNemar 配对检验；
   - `proto/test_direct_vln.py`（24 项含 7 文件 AST `<=2` 门禁）、`proto/test_direct_dino_adapter.py`（9 项）、`sim/3dgs/test_direct_integration.py`（5 项）、`tools/test_train_entry.py`（25 项）、全仓零跳过 `bash tools/check.sh`（`42/42` C++/CUDA CTest + `cf_sitl_selftest` + 全部 Python/3DGS 单测）以及 3 路并行 GPU 训练 + `3DGS + CF-SITL` 实机闭环冒烟全部 `PASS`。
5. **`E10a / E10b / E10c` 三臂全并行训练 + 6 进程并行闭环守护流水线 `exp-direct-vln-e11-20261208` 已启动（单次存活已确认）**：
   - 启动时刻：`2026-12-08 03:00:28 +0800`
   - 输出目录：`/root/rivermind-data/uav_rgb/exp-direct-vln-e11-20261208`
   - 启动命令：`env -u PYTHONHOME -u PYTHONPATH -u LD_LIBRARY_PATH UAVRGB_NAME=exp-direct-vln-e11-20261208 UAVRGB_DIRECT_PG_JOBS=3 UAVRGB_EVAL_WORKERS=6 setsid nohup .venv-tools/bin/python train.py direct_vln >> /root/rivermind-data/uav_rgb/exp-direct-vln-e11-20261208/run.log 2>&1 < /dev/null &`
   - 进程标识：`PID = 184413`，`PGID = 184413`（`run.pid`：`/root/rivermind-data/uav_rgb/exp-direct-vln-e11-20261208/run.pid`）
   - 停止命令：`kill -- -184413`
   - 日志与完成标记：`/root/rivermind-data/uav_rgb/exp-direct-vln-e11-20261208/run.log`、`direct_train.log`、`direct_eval.log`、`/root/rivermind-data/uav_rgb/exp-direct-vln-e11-20261208/DONE`
   - 预计总耗时与完成时刻：特征缓存已全部预热命中（`<5s`）+ `E10a / E10b / E10c` **3 臂一次性全并行训练**约 `8–10` 分钟 + **6 进程并行** 7 基准及 `E10b / E10c` 四重反事实（`correct / zero / swap / blind_rgb`，共 `33` 个子任务）`3DGS + CF-SITL`（`collision_model=v2, level_horizon=True, arc_turn=True`）闭环评测约 `36–42` 分钟 + 视频画廊汇总 `0.5` 分钟，预计 **`03:46`–`03:53`（北京时间）** 完成。

## 关键决策

1. **`mmap=True` 页缓存共享 + GPU 唯一指令去重实现 32 GiB 单卡 3 臂满载并行**：在不改动任何锁定超参（`batch_size=8, lr=2e-4, epochs=16, seed=0`）前提下，消除主机内存私拷与 GPU 重复词张量，将训练从两波串行提速为一波 3 臂全并行，闭环评测开至 6 进程并行。
2. **修复语言语义反转与双层控制停机越权**：BPE 子句切分仅在显式转移谓词或 `from ... to` 结构下分离起点；路线 A 双层耦合（`E10c`）的停机权严格归属高层 `DirectVLN-v2`（`allow_student_stop=False`），选模指标绑定 `subgoal_macro_f1 + stop_auc`。
3. **贴合真实无人机平台机理**：闭环评测统一启用 `collision_model="v2"`（圆柱机体包络 + `cf_sitl` 10 Hz 折线逐段扫掠）、IMU 双轴电子云台 `level_horizon=True` 与开阔前向扇区 `CF_EXEC_ARC_LEFT/RIGHT` 协调弧线转弯，并执行 `correct / zero / swap / blind_rgb` 四重反事实与精确 McNemar 检验。

## 未完成的待办

1. **E11b 离线结果（验证集 839992，15 集 / 1019 帧；闭环运行中）**：`E10a` best epoch 3，动作 acc `0.612` / macro-F1 `0.288`；`E10b` best epoch 9，动作 acc `0.444` / macro-F1 `0.281` / 子目标 `0.835`；`E10c` best epoch 8，动作 acc `0.397` / macro-F1 `0.273` / 子目标 `0.669`（邻桶 `0.948`）。三臂 STOP AUC `0.759 / 0.801 / 0.811`，PR-AUC `0.036 / 0.070 / 0.067`，`episode_goal_stop_hits` 均 **`0/13`**。动作 acc 全部低于恒前进 `0.687`；E10c 子目标低于恒“正前”`0.875`，E10b 也低于该基线。
2. **E10b 补训与评测流水线修复已完成**：`UAVRGB_DIRECT_PG_JOBS=1` 单臂补训 `DONE rc=0 @ 05:39:20`；`tools/eval_direct_vln_suite.py` 已改为单 job 失败只记 `failures`、不中止其余 job；新增 `tools/test_eval_direct_vln_suite.py`（2 项通过）。
3. **E11b 闭环已汇总**（`closed_loop_summary.json`，`DONE rc=0 failed=0 @ 06:03:12`）：三臂 SR 最高 6.7%（`val` 1/15），`unseen_3apts` 全 0，`pairs_20` 最高 2/40，`pair-both` 全 0，两两 McNemar `p=1.0`；`E10b` `val` OSR 46.7%/CR 86.7%，`E10c` CR 86.7–100%，`E10a` CR 40.0% 但有 2 提前停 + 2 飞过未停。详见 [results.md](docs/results.md) 2026-12-08 E11b 节。
4. **下一步（E12）**：按 [PLAN_2026-12-08_hierarchical_grounder.md](docs/PLAN_2026-12-08_hierarchical_grounder.md)，优先把 **E10b 高层子目标（OSR 46.7% 最高）** 接到 46K 控制器，恢复 `clear_gate/yaw_hysteresis` 安全门控并补到达头；先跑 `val_unseen_apt`/`fresh` 15 集 pilot，门禁 SR ≥ 0.4、语言反事实显著、至少 1 条成功视频。
5. **视频**：E10a 成功集 `tr_14/15`（NE 0.76 m、SPL 0.92）正在重跑录像；E8b `ti_0_0` 作为历史备选（839992 曾进其位姿图，非当前干净口径）。
