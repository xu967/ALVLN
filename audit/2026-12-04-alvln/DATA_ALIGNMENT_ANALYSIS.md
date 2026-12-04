# ALVLN 数据生成与时序对齐审计（审计稿）

- 审计日期：2026-12-04（Asia/Shanghai）
- 主仓库：`/root/claude-code-backup-20261028/code/uav_rgb`
- 代码版本：`git HEAD=7073ea161aa9090db6eb5a5e4ca5e11674902772`，审计时工作区干净
- 审计范围：`t5-full-1155` 的 train/val（test 封存，不读样本）；`t5-640-batch-20261204-0205` 全部 90 集；SAGE-3D 源采集 `exp-m3-retrain-20261202/s1_subgoal/collect_{train,val}`；CPU 读取器构造样本
- 明确不做：不训练、不跑 GPU、不闭环评测、不修改或重生成数据、不融合、不写数据盘
- 产物目录：`/root/claude-code-backup-20261028/audit-2026-12-04-alvln/`
- 标签约定：`[观察]` 本审计直接读到的数据/代码事实；`[推断]` 由事实推出、可被后续实验推翻；`[假设]` 目前无直接证据的成因解释

---

## 0. 结论摘要

1. `[观察] t5-full-1155` 当前是**纯 metadata 数据集**：533 个 train+val episode 目录、21,320 步 actions/oracle，**0 个 `rgb_*.png`**；21320/21320 行 `frame` 指向不存在的文件。599 个目录中 test 66 个，本审计只统计其存在性，没有打开 test 样本。
2. `[观察]` t5-full 的 599 集 / 23,960 步、label_recompute=0 等 `audit.json` 结论，**在非 test 部分可独立复现**：本审计用历史教师 v3 复算 **0/21,320** 不一致；time_pairing 0/21,320 超过 50 ms；action_window、类别分布、几何隔离均与 audit 的 train/val 数字逐项一致。**test 的 2,640 步未读，不能声称独立验证了 23,960 全量**。
3. `[观察] t5-full` 的跨步动作窗口有记录时间重叠：20,618/20,787 对相邻窗口的 `action_start_ns < prev action_end_ns`，中位 −40 ms，范围 −60～+80 ms；相邻 `pose_before` 与上一 `pose_gt` 的位置差中位 **5.503 mm**、最大 **21.948 mm**。`[推断]` 这是旧 Gazebo 采集器“用缓冲观测/位姿时间戳记账、实际在上一窗口结束后才派发”的时间基偏移，不是帧索引错位。
4. `[观察] t5-640-batch` 是 `exp-m3-retrain-20261202/s1_subgoal` 的 **640 重渲染**，不是 t5-full 的重渲染。90 集 / 8,941 帧与源逐行 1:1：**action/stop/pose 字段 0 差异，8,941/8,941 行时间戳 0 差异，pose 最大偏差 0.0**。两集像素抽查 Pearson 0.9978/0.9970（逐帧最小 0.9862/0.9945），是原生重渲染而非放大。
5. `[观察]` t5-640 的 STOP 标签全部在**最后一帧**：72/8,941（train 59/7,922，val 13/1,019），72/72 `action_executed=SAFE_NEUTRAL`、`stop_expert=true`、`near_goal=1`。没有“stop 在倒数第二帧”或“stop 后继续动作”的样本。
6. `[观察]` t5-640 的 action 语义与位姿一致：稳定 FORWARD 5,095 步全部前向（最小 +0.0471 m），YAW_LEFT 1,224 步 dyaw 全为正（中位 +11.13°），YAW_RIGHT 1,307 步全为负（中位 −11.04°）。**YAW→FORWARD 过渡步有残余角速度**：1,121 步中 623 步机体系前向位移 < −5 mm（最小 −0.0719 m），这是动作动力学过渡，不是标签方向错。
7. `[观察]` Direct VLN 训练读取器把 **frame i 与 action i / stop i** 一一对应：8,941 帧全部被 clip 覆盖，标签/stop 复制 0 处不一致；clip 16/8 产生 train 947 clips / 15,146 个有效 target slots，重复采样系数 1.91（val 119 / 1,902 / 1.87）。padding 只重复最后一帧且被 valid mask 屏蔽。GRU 是单向；没有未来帧进入更早时刻的预测。
8. `[观察]` `proto/train_direct_vln.py` **不经过 `tools/preprocess.py`**：它直接 scan 原始 episode 目录、直接读 `row["frame"]` 和 `row["action_expert"]`。preprocess 是 C++/uavr 分支；对 t5-640 实际调用 preprocess 可得到 90/90 集、8,941 样本、72 stop，0 处 label/step/stop/frame 不一致，但它不影响 Direct VLN 训练。
9. `[观察]` 训练集里存在 **2 个 SAFE+collision** 行（`tr_5_16` 最后一步、`tr_5_17` 第 9 步）和共 **6 个 collision 行**；另有 **12 个 budget_exhausted**（train 10 / val 2），其中 **3 集“进圈未 STOP”**。这些是当前 Direct VLN 训练实际会读到的边界样本。
10. `[观察]` 语言与轨迹：t5-640 的 90 个 `vln.key`、90 条文本全部唯一；目录名、route.index/name、key、scene route 的 instruction text/start/end、waypoint、start_pose 全部一致，未改写。15/15 val episode 的 `vln.split="train"`，但 manifest.split="val"；val 场景 `sage3d_839992` 不在 train，属于 **scene-held-out**，不是 route/instruction-held-out。

---

## 1. 审计边界与不可检查项

| 字段/对象 | 能否检查 | 原因 |
| --- | --- | --- |
| t5-full 的 RGB 像素、图像时刻与动作的视觉对应 | 不能 | 0 个 `rgb_*.png`；只有 `rgb_ts` 元数据 |
| t5-full 的 STOP 标签、VLN 指令 | 不适用 | 0/533 集有 `vln.text`，0/21,320 行有 stop 字段 |
| t5-full 的 yaw_after / dyaw 独立复算 | 不能 | `oracle.pose_gt` 只有 x/y/z，无 yaw_deg；只能读 actions 的 `dyaw_deg` |
| t5-full test 的 2,640 步 | 封存 | 未打开 test 的 actions/oracle/RGB；只统计 66 个目录存在 |
| t5-640 实际重渲染墙钟时间 | 不能 | actions 的 `rgb_ts` 是源仿真观测时间，不是 2026-12-04 重渲染时间 |
| t5-640 深度 | 不能 | `SAVE_DEPTH=0`，输出 `depth_ref=null`；源有 8,941 个 depth npy |
| t5-640 `frame_quality` 的 640 语义 | 不能直接使用 | 它复制自 320 源帧，未在 640 帧上重算（有 11/160 个 low 标记在抽查集中不同） |
| t5-640 全部 8,941 帧的像素级正确性 | 只抽查 | 只对 2 集 279 帧做了 source→640 的 Pearson/清晰度检查；其余帧未逐帧目检 |
| t5-640 的 occupancy A* 标签复算 | 未做 | 需要 3DGS 占据代理/规划器；本审计只验证动作与位姿的运动学一致性，未重跑 `teacher_occ.v5` |
| 训练/闭环指标、记忆消融 | 未做 | 本审计不训练、不跑 GPU、不跑闭环 |
| t5-640 重渲染时的精确代码 SHA | 部分 | `batch_report.json` 记录工具路径与命令，未记录源码 SHA；本报告用当前 HEAD 的 `tools/rerender_640.py` SHA |

---

## 2. 数据角色与规模（原始规模 vs 训练采样规模）

| 数据集 | 大小/来源 | episodes | frames/steps | 图像 | 语言/stop | 用途 |
| --- | --- | ---: | ---: | --- | --- | --- |
| `t5-full-1155` | 旧 Gazebo 柱阵，`uavrgb.geom.v3` | 599 目录：train 463 / val 70 / test 66 | train+val **21,320** 步；test 未读；collection_manifest 记 600 集/24,000 步 | **0** 个 PNG；320×240 manifest | 0 指令、0 stop | 历史 T5；当前只可核 metadata |
| SAGE-3D 源采集 | `exp-m3-retrain-20261202/s1_subgoal/collect_{train,val}`，代码 commit `577795d` | 90：75 / 15 | **8,941**（7,922 / 1,019） | 8,941 张 320×240 + 8,941 depth npy | 72 stop；90 vln | 640 重渲染的输入 |
| `t5-640-batch` | 源采集的原生 640 重渲染 | 90：75 / 15 | **8,941**（7,922 / 1,019） | 8,941 张 640×640；无 depth | 72 stop；90 vln | Direct VLN 训练/验证 |
| Direct VLN 训练采样 | clip 16 / stride 8 | 75 / 15 | 7,922 / 1,019 唯一帧 | 每 epoch 覆盖全部帧 | 59 / 13 stop 正例 | v1/v2 训练配置实际引用 |

- `[观察]` train clip 采样：**947 clips / 15,146 个有效 target slots**，唯一帧 7,922，重复系数 **1.9119**，padding 6 slots；val：119 / 1,902 / 1,019，重复 1.8665，padding 2。
- `[观察]` 每帧至少被一个 clip 当作有效 target；STOP 正例在每个 epoch 只出现一次（59/59 train，13/13 val），因为它们都在最后一帧。
- `[观察]` 训练配置 `exp-direct-dino-v1-20261204-025625/train_config.json`、`exp-direct-dino-sqrtinv-v2-20261204-155000/train_config.json` 的 `train_root/val_root` 均指向 `t5-640-batch.../collect_{train,val}`，没有指向 t5-full。
- `[观察]` t5-full 在当前工具链的可用样本数为 **0**：无图像；当前 `train_direct_vln.scan_episodes` 还要求 `<root>/<scene>/<episode>` 目录、640×640、`vln.text`，t5-full 三者都不满足。

---

## 3. 调用链（详见 `DATA_ALIGNMENT_CALLCHAIN.md`）

三条链必须先分清：

1. **旧 Gazebo T5**：`sim/tools/collect_parallel.py` → `sim/tools/collect.py::collect_one` → actions/oracle/scene/manifest。每步 RGB `rgb_ts` 为锚点，pose 取晚于 RGB 的最近帧，动作窗口 [pose_ts, pose_ts+hold]；图像在发指令后、hold 窗口内写盘。历史 audit 只读 metadata，不查 PNG。
2. **3DGS 采集**：`sim/3dgs/run_vln.py --collect` 或 `sim/3dgs/collect_3dgs.py` → `collect_3dgs.run_episode`。每步先 `render_view` 得 RGB（`t_rgb=dyn.t`），写 `rgb_%05d.png`，策略出动作，`dyn.step(action, hold)`；actions 行 `rgb_ts=pose_ts=timestamp_ns=t_i`，oracle `[t_i,t_i+hold]`。STOP 时动作强制 SAFE、写完最后一帧后 break。
3. **640 重渲染与训练**：`tools/rerender_640.py` 按源 `action_executed` 重放，重渲染同索引帧；`build_actions` 保留源标签/stop/时间戳，只替换 pose/render_ms。`proto/train_direct_vln.py` 直接 scan 原目录并读 `row["frame"]`/`action_expert`/`stop_requested`；`tools/preprocess.py` 是另一条 `.uavr` 分支。

关键时间索引：

| 项 | t5-full（旧 Gazebo） | t5-640（3DGS 重渲染） |
| --- | --- | --- |
| 图像 | `rgb_ts`，10 Hz | `rgb_ts = pose_ts = action_start = i*0.5 s` |
| 动作前位姿 | `pose_ts = rgb_ts + 4..20 ms` | 与图像同刻 |
| 动作窗口 | `[pose_ts, pose_ts+1.0]` | `[t_i, t_i+0.5]`，首尾相接 |
| 动作后位姿 | oracle，无 yaw_deg | oracle，有 yaw_deg |
| 采集次序 | RGB→depth→pose→label→PNG→hold→pose_after | render→PNG→policy→step |

---

## 4. t5-full：metadata 级对齐复核

### 4.1 时间戳与窗口

| 指标 | 值（分母） | 解释 |
| --- | --- | --- |
| pose_ts − rgb_ts | min 4 ms / median 12 ms / max 20 ms（21,320） | 图像先于动作前位姿；状态差在 0.3 m/s、0.6 rad/s 下约 ≤6 mm/≤0.7° |
| depth_rgb_gap_ns | max 36 ms（21,320） | audit 的 max_gap=36 ms 来源是 depth-RGB，不是 pose-RGB |
| pose_rgb_gap_ns | max 20 ms（21,320） | 与上表一致 |
| 相邻 rgb_ts 间隔 | min 0.964 / median 0.968 / max 1.068 s（20,787） | 10 Hz 相机量化；无 >1.1 s 的停顿 |
| oracle 动作窗口 | 1.000–1.020 s，mean 1.000545，cv 0.3255% | 与 audit 一致 |
| 相邻窗口边界 | min −0.060 / median −0.040 / max +0.080 s（20,787） | 20,618 对为负（重叠），3 对为正 |
| pose_before − 上一 pose_gt | median 5.503 mm / p95 11.016 mm / max 21.948 mm（20,787） | 重叠窗口的状态连续性误差；3D max 22.18 mm |
| 非单调/重复 rgb_ts | 0/21,320 | 时间戳单调、无重复 |

`[观察]` 例：`t5-full-1155/val/200061` 第 0 行 `action_start_ns=13.38 s`、oracle `action_end_ns=14.38 s`；第 1 行 `action_start_ns=14.34 s`，比上一 end 早 40 ms。`train/200000` 同样为 −40 ms。

`[推断]` 这不是“下一步的 RGB 被当成上一步标签”那类索引错位。每行内部：图像在 rgb_ts，pose_before 在 rgb_ts+4..20 ms，标签用 pose_before 计算，动作从 pose_ts 开始；同一步的图像/位姿/标签仍在同一观测附近。跨步 −40 ms 是旧采集器用缓冲时间戳记账造成的时间基偏移，位置影响中位 5.5 mm。`[假设]` 若未来把 T5 用于高频动作监督，应按实际派发时刻重建窗口；当前 T5 没有图像，无法进一步验证视觉影响。

### 4.2 动作与位姿的运动学一致性

| 动作 | n | 水平位移 median [min,max] | 机体系前向 median | dyaw median [min,max] |
| --- | ---: | --- | --- | --- |
| SAFE_NEUTRAL | 4,360 | 0.0 [0, 6e-6] | 0.0 | 0.0（|dyaw| max 3e-6） |
| FORWARD_SLOW | 13,161 | 0.2715 [0.1121, 0.2812] | 0.2714 | +0.0004 [−15.65, +15.66]（过渡步） |
| YAW_LEFT | 1,840 | 0.1437 [0.000003, 0.1538] | 0.1436 | **+16.94 [1.44, 32.67]** |
| YAW_RIGHT | 1,959 | 0.1424 [0.000002, 0.1537] | 0.1423 | **−17.16 [−32.64, +0.26]** |

- `[观察]` SAFE 的水平位移严格为 0；`displacement_m` 的 3D 值可因高度漂移达到 0.1599 m。因此用 `displacement_m` 检验“前进动作是否真的前进”会被高度漂移干扰；本审计同时用水平位移复算，稳态 FORWARD 0/11,044 低于 0.12 m。
- `[观察]` YAW_RIGHT 有 2 个原始 dyaw 不满足 < −0.5°：`train/200181` 第 15 行 step14（+0.2567°，上一动作 YAW_LEFT）和第 21 行 step20（−0.0916°，上一动作 YAW_LEFT）。两者都是“反向偏航接续步”。audit 总量记跳过 16 个；本审计非 test 原始 3,799 步、跳过 15、检查 3,784、0 失败。`[推断]` 按 audit 总数与非 test 数的差，test 还有 1 个跳过步（test 未读，不能直接确认）。本审计与 audit 的非 test 口径一致。
- `[观察]` 偏航接前进的过渡步 1,693 个，水平位移中位数为标称的 43.84%；audit 全量 44.1%。这是过渡动力学，不是标签错误。

### 4.3 标签独立复算（核心）

`[观察]` 复算方法：
- 使用历史 `sim/tools/teacher.py` blob `e0cea490e6c3e89b20baeaf1c9872604ad794224`（commit `d8fe092`，`TEACHER_VERSION=uavrgb.teacher.v3`），vendored 到 `vendor/teacher_v3_d8fe092.py`，SHA-256 `d60b066a...`。
- 按 `manifest.planner` 分派：424 集 `astar` 用 `plan_action_global()`；109 集 `plan_action` 用局部 `plan_action()`。输入是 `pose_before{x,y}` + `yaw_before` + `scene.json pillars`，与采集时一致。
- 覆盖 **21,320/21,320** 个非 test 步。
- 结果：**0 个不一致，0 个跳过**；按 planner 分别 0/16,960（astar）和 0/4,360（plan_action）。

`[观察]` 版本敏感性：当前 HEAD 的教师是 `uavrgb.teacher.v7`。在 4 个 astar episode 的 160 步上，v7 与历史 v3 标签有 **26/160** 不同；例：`train/200001` 第 27 行 step26 记录 `YAW_LEFT(2)`，当前 v7 给 `FORWARD_SLOW(1)`。因此 `[推断]` 任何 label_recompute 必须钉住历史 blob；用当前 HEAD 会把数据误判为 17% 不一致。

`[观察]` 复算示例（`evidence/alignment/alignment/t5_full_label_recompute_examples.jsonl`）：
- `train/200000` 第 1 行 step0：planner=`plan_action`，recorded=0，recomputed=0，pose_before=(1.5, −1.557, 2.1032)，yaw≈0。
- astar 示例见同文件（脚本按 planner 各留 3 条）。

### 4.4 对已有 `audit.json` 的独立核对

| audit.json 声明 | 本审计非 test 复核 | 结论 |
| --- | --- | --- |
| 599 集 / 23,960 步 | 599 个目录；train+val 533 集 / **21,320** 步；test 66 目录未读 | 部分独立：非 test 完全一致；test 2,640 步未验证 |
| `label_recompute` 0/23,960 | **0/21,320**；skipped 0 | 非 test 一致；test 未验证 |
| `time_pairing` max_gap=36 ms，超 50 ms 0/23,960 | max 36 ms；**0/21,320** | 非 test 一致 |
| `action_window` mean=1.001 s，min=1.000，max=1.020，cv=0.3% | mean 1.000545，min 1.000，max 1.020，cv 0.3255% | 一致 |
| `forward_motion` 0/12,491 | 3D `displacement_m` **0/11,044**；水平位移 **0/11,044** | 非 test 一致；且水平复算也通过 |
| `transition_lag` 44.1%，n=1,905 | 43.84%，n=1,693 | 非 test 一致 |
| `yaw_direction` 0/4,269，跳过 16 | 非 test 原始 3,799；跳过 15；0/3,784 | 非 test 一致；test 未读，按总数差推断还有 1 个跳过 |
| 类别分布 train 3760/11446/1577/1737，val 600/1715/263/222 | 逐 split **完全一致**；train+val 4360/13161/1840/1959 | 一致 |
| `safe_collision` 0/4,800 | 非 test SAFE 4,360，collision 0 | 非 test 一致 |
| `geometry_version` v3 | 533/533 = `uavrgb.geom.v3` | 一致 |
| `split_geometry` train 326 / val 45 / test 49，交集 0 | train 326 / val 45，交集 0；test 未读 | 非 test 一致 |
| `excluded_collision_episodes` 0 | 非 test collision 行 0 | 非 test 一致 |
| 599 集 vs collection_manifest 600 集 | 磁盘 599；历史 worklog 说 test/200207 因 SAFE+碰撞隔离 | `[观察]` 差异有文档解释；quarantine 目录当前不在盘上 |

`[观察]` 重要审计方法缺口：历史 `audit_dataset.py` **从不检查 PNG 是否存在**。所以 11/11 PASS 只覆盖 metadata/标签/时间字段，不能证明 t5-full 有可用图像；本审计新增 `frame_files` 检查，结果为 **FAIL：21,320/21,320 行缺帧，533/533 集无 `rgb_00000.png`**。

### 4.5 t5-full 图像缺失与不可训练性

- `[观察]` 533/533 个 train+val episode 没有 `rgb_00000.png`；21,320/21,320 行 `frame=rgb_%05d.png` 但文件不存在；`rgb_ok` 仍全部为 true（历史采集时的值）。
- `[观察]` 当前 `train_direct_vln.scan_episodes('/.../t5-full-1155/train')` 直接报“没有 episode_manifest.json”（它要求 `<root>/<scene>/<episode>` 两层，t5-full 是 `<root>/<episode>` 一层）。
- `[观察]` 当前 `tools/preprocess.load_episode(t5-full/train/200001)` 首先因 `geometry_version='uavrgb.geom.v3'` 不在当前允许族（v5/campus/3dgs.*）而拒收；`allow_frozen=True` 绕过版本门后，因缺 `rgb_00000.png` 拒收。
- `[推断]` t5-full 当前不可用于任何图像-动作/图像-语言对齐实验；只能用于动作/oracle/标签/几何的 metadata 审计。
- `[假设]` 历史文档说 599 集曾打包成 1.38 GB 的 `dataset.uavr`（`t6-full-1640/ds`），原始 PNG 很可能在打包/清理时被删除；本审计未找到该 `dataset.uavr`，无法确认。

---

## 5. t5-640：源采集 → 640 重渲染 → 训练读取

### 5.1 源→重渲染 1:1 身份

`[观察]` 对全部 90 集、8,941 行逐字段比较：

| 比较项 | 差异 |
| --- | --- |
| `action_expert`、`action_executed`、`stop_requested`、`stop_expert` | 0/8,941 |
| `bearing_bin`、`near_goal`、`collision`、`src`、`frame` | 0/8,941 |
| `rgb_ts`、`pose_ts`、`timestamp_ns`、`sim_dt`、`displacement_m`、`dyaw_deg`、`speed_mps`、`clearance_m` | 0/8,941 |
| `pose_before` x/y/z 最大绝对偏差 | **0.0 m** |
| `pose_gt` x/y/z/yaw 最大绝对偏差 | **0.0**（m/deg） |
| oracle 三个时间戳最大偏差 | **0 ns** |
| manifest 语义字段（scene_id/seed/split/route/vln/waypoint/num_steps/hold/teacher/planner/stop_radius/terminal_reason…） | 0 |
| 仅预期变化 | camera 90/90、renderer 90/90、performance 90/90、rerender 90/90、depth_ref→null 90/90、`render_ms` 8,941、`depth_file` 8,941 |

`[观察]` 8,941/8,941 个输出 PNG 都是 640×640；8,941/8,941 个源 PNG 都是 320×240；每集 PNG 名字严格 `rgb_00000..rgb_{N-1}`，无缺帧/多帧。源有 8,941 个 depth npy；输出无 depth。

### 5.2 时间戳/窗口

`[观察]` 对全部 8,941 行，以下条件 **0 例外**：

- `rgb_ts == pose_ts == timestamp_ns == oracle.action_start_ns`；
- `oracle.action_end_ns − action_start_ns = 500,000,000 ns`，即 hold=0.5 s；
- `oracle.action_start_ns[i] == oracle.action_end_ns[i−1]`，窗口首尾相接；
- `rgb_ts` 严格递增；时间范围 0–122.5 s。

`[观察]` 输出 `rgb_ts` 是**源仿真观测时间**（0, 0.5, 1.0, … s），不是 2026-12-04 重渲染的墙钟；重渲染通过 replay 在这些仿真时刻对应的位姿上出图。`[推断]` 因此不能用输出 PNG 的文件 mtime 做时间对齐；索引/时间语义以 actions 的仿真时间为准。

### 5.3 STOP 标签

| 项 | 值（分母） |
| --- | --- |
| STOP 正例 | **72/8,941**（train 59/7,922；val 13/1,019） |
| 在最后一帧 | **72/72** |
| `action_executed=SAFE_NEUTRAL` | **72/72** |
| `stop_expert=true` | **72/72** |
| `near_goal=1` | **72/72** |
| 最终 pose 距 waypoint | min 0.7157 / median 0.8489 / max 1.0316 m（stop_radius=1.0） |
| 最终距离 > stop_radius | 3/72（1.0073、1.0316、1.0081 m） |
| 首步即 STOP | 0/8,941 |

`[观察]` 3 个最终距离略超半径的 STOP 样本：`sage3d_840139/tr_26_3` 第 163 行、`sage3d_841012/tr_5_16` 第 72 行、`sage3d_841150/tr_27_3` 第 66 行。`near_goal` 在动作前位姿上计算为 1；执行的 SAFE 窗口可漂移几厘米，最终位姿略超半径。STOP 标签仍在最后一帧，不构成“stop 不在最后动作帧”。

`[观察]` 终止原因分母（90 集）：`agent_stop` 72，`budget_exhausted` **12**（train 10 / val 2），`collision` **6**（train 6 / val 0）。本审计从 90 个 `manifest.terminal_reason` 独立计数为 72/12/6，与 `t5-640-batch.../batch_report.json` 的 `terminal_reasons` 同值。其中 **2 个 SAFE+collision**：`collect_train/sage3d_840139/tr_5_16` 第 246 行 step245，和 `collect_train/sage3d_841150/tr_5_17` 第 10 行 step9。6 个 collision 行全部是训练截断的最后一步，但 Direct VLN 训练不按 collision 过滤，会读到全部 6 行。

`[观察]` “进圈未 STOP”边界 **3 集**，全部 `budget_exhausted`、末动作仍为 FORWARD：

| episode | 最小距离 | 最小步/总步 | 末动作 |
| --- | ---: | ---: | --- |
| `collect_train/sage3d_841012/tr_19_8` | 0.8363 m | 第 79/79 行 | FORWARD |
| `collect_train/sage3d_841012/tr_27_2` | 0.9365 m | 第 68/68 行 | FORWARD |
| `collect_train/sage3d_841150/tr_4_5` | 0.9446 m | 第 112/112 行 | FORWARD |

`[推断]` 这 3 集进入了 1.0 m 目标圈但教师/采集器没有发 STOP，是 STOP 学习的重要边界样本：轨迹在圈内、标签仍是 FORWARD。它们不是“STOP 标签错位”，而是 STOP 生成策略的覆盖缺口。

### 5.4 动作标签与运动

| 动作 | n | 水平位移 median | 前向投影 median [min] | dyaw median [min,max] |
| --- | ---: | ---: | --- | --- |
| SAFE_NEUTRAL | 169 | 0.0140 | +0.0074 [−0.0704] | +0.053 [−0.982, +0.944] |
| FORWARD_SLOW（全部） | 6,241 | 0.1476 | +0.1475 [−0.0719] | +0.011 [−1.35, +1.68] |
| FORWARD after FORWARD（稳态） | 5,095 | — | **min +0.0471；无负值** | — |
| FORWARD after YAW（过渡） | 1,121 | — | **median −0.0084；623 步 < −5 mm；min −0.0719** | — |
| YAW_LEFT | 1,224 | — | — | **+11.13 [+4.72, +17.47]** |
| YAW_RIGHT | 1,307 | — | — | **−11.04 [−17.43, −4.73]** |

- `[观察]` 稳定 FORWARD 全部向前；YAW 方向全部正确（0 个反向/过小）。
- `[观察]` YAW→FORWARD 的第一窗有残余角速度，623/1,121 步机体系前向位移 < −5 mm。`[推断]` 如果不用“过渡步”分类就直接做“FORWARD 必须前向位移 > 0”的检查，会误报约 10% 的 FORWARD 标签；这不是标签/索引错位。
- `[观察]` 稳态 FORWARD 有 28/5,095 步水平位移略低于 0.4×标称（0.0539–0.0599 m vs 0.060 m），但没有零位移、没有反向；属于速度控制近阈值波动。

### 5.5 重渲染索引与像素内容

- `[观察]` 重渲染使用源 `action_executed` 逐步 replay；输出第 i 帧对应源第 i 行，`pose_before` 与源 `render_pose` 逐位相同（max dev 0.0）。
- `[观察]` 两集同视角像素抽查：
  - `sage3d_841012/tr_10_12`（train，160 帧）：Pearson mean **0.9978**，min 0.9862，MAE 0.70/255；native/upscale 清晰度比 mean 5.13、min 1.66。
  - `sage3d_839992/tr_10_12`（val，119 帧）：Pearson mean **0.9970**，min 0.9945，MAE 1.13/255；清晰度比 mean 6.81、min 3.49。
- `[推断]` 高 Pearson + 高清晰度比 + replay 位姿 0 偏差，支持“同视角原生 640 重渲染、索引保持”，不是插值放大或错帧。
- `[观察]` `frame_quality` 不是 640 帧的质量：它复制源 320 行。`sage3d_841012/tr_10_12` 的抽查中，step5 stored `lapvar=125.0`（320 源）而 640 复算 55.85；stored `low=false`、640 `low=true`。该集 **11/160** 帧的 `low` 标记会翻转，native/stored 中位比 0.429。`[推断]` 若未来用 `frame_quality.low` 过滤 640，会错删/漏删；当前 Direct VLN 不读该字段，所以不影响现有训练。
- `[观察]` 88/90 输出 `scene.json` 顶层 `spawn` 不等于 `manifest.scene.spawn`，88/90 顶层 `waypoint` 不等于 manifest waypoint；90/90 的 manifest `scene.scene_json_sha256` 不等于输出 `scene.json` 实际 SHA（camera 块被重写）。这是多路线场景的“原始 scene.json + manifest.route”表示，不是训练标签错位，但任何忽略 `manifest.route.index` 的消费者会从错误起点起飞。

### 5.6 语言与轨迹 ID

`[观察]` 90/90 集通过以下一致性检查（0 例外）：

- 目录名 = `{route_name}_{instruction_index}`；
- `vln.key = {scene.name}/{route_name}/{instruction_index}`；
- `vln.route_index/route_name` 与 `manifest.route.index/name`、`scene.routes[route_index]` 一致；
- `vln.text` 与 `scene.routes[route_index].sage.instructions[instruction_index].text` 一致；
- `vln.start_object/goal_object` 与该 instruction 的 `start/end` 一致；
- `vln.start_pose` = route spawn = `manifest.scene.spawn`；`vln.supplied_goal_waypoint` = manifest waypoint = route waypoint；
- `supplied_text == text`；`supplied_instruction_key == key`；`supplied_goal_object == goal_object`；`counterfactual=correct`；`blind_rgb=false`。

`[观察]` 90 个 key、90 条 text 全部唯一，无重复轨迹/指令。`[推断]` 训练用的 `vln.text` 与同一 episode 的帧/动作来自同一 manifest，没有把别条轨迹的指令拼进来。

`[观察]` 15/15 个 val episode 的 `vln.split="train"`，而 `manifest.split="val"`；所有 val 来自 `sage3d_839992`，该 scene 不在 train（train 是 840139/841012/841150）。`[推断]` 这是 **scene-held-out** 验证，不是 route/instruction-held-out；不能据此声称模型泛化到未见路线/句式。历史 worklog 也把 task-73 标为“来自 collect_val、用于 v1 模型选择”的选择偏差样本。

---

## 6. 训练读取器构造的样本

### 6.1 实际构造

`[观察]` 用 CPU（`vlm-venv`，不加载 DINO、不训练）调用 `proto/train_direct_vln.py`：

- `scan_episodes`：train 75 集 / 7,922 帧；val 15 集 / 1,019 帧；`label_stats` 与 actions 行一致。
- `build_clip_index(clip_len=16, stride=8)`：train 947 clips，val 119 clips。
- `collate_clips` 实际张量：
  - frames `[B,16,3,640,640]` uint8；
  - tokens `[B,32]` int64；
  - actions `[B,16]` int64；
  - stops `[B,16]` float32；
  - valid `[B,16]` bool。
- 短集例（train `tr_5_17`，10 步）：`source_indices=[0..9,9,9,9,9,9,9]`，valid 前 10 为 true、后 6 为 false；actions 的 padding 也重复最后一帧的 action，stops 同理；`loss_parts` 用 valid mask 屏蔽。
- 短 STOP 集例（val `tr_15_8`，14 步）：最后一帧 action=0、stop=1；padding 在 offset14/15 重复该 stop=1，但 valid=false，因此不进入 loss。
- 全量校验：每帧至少被一个 clip 作为有效 target（0 个 never-target）；valid 位置的 actions/stops 与原始数组 0 处不一致；STOP 每个 epoch 59/59、13/13 各出现一次。

### 6.2 未来帧与 GRU 历史

`[观察]` 静态检查 `proto/direct_vln.py`：
- `self.temporal = nn.GRU(cfg.model_dim, cfg.temporal_hidden, batch_first=True)`，未设置 `bidirectional=True`；
- `temporal, hidden_out = self.temporal(fused, hidden_in)`，`action_head/stop_head` 逐时刻作用在 `temporal[t]`；
- `collate_clips` 的 indices 为 `start+offset`（单调），valid 为 `start+offset<L`；
- 闭环 `DirectEpisodePolicy` 历史 `[-4:]`，`DirectPolicy.step` 取 `[max(0,t-3):t+1]`，只含当前与过去；`DirectDinoAdapter` 维护跨步 `hidden`，每集 reset。
- `[推断]` **没有未来帧进入更早时刻的预测**。训练 clip 的 GRU 在每个 clip 开头清零，所以早期帧缺少 clip 前历史，但这是上下文截断，不是未来泄漏。

`[观察]` 文档/实现不一致：模块顶部 docstring 说验证“GRU 状态在 episode 内延续、开头清零”，但 `evaluate()` 实际按 `range(0,L,16)` 切不重叠 chunk，并在每个 chunk 清零，`evaluation.hidden_reset_per_chunk=True`。`[推断]` 这会改变验证时的历史长度分布（0–15 帧），但不造成未来泄漏；应按 `hidden_reset_per_chunk` 描述复现，不能按顶部 docstring 声称 episode 长程状态。

### 6.3 preprocess 分支

`[观察]` 对 t5-640 全部 90 集实际调用 `tools/preprocess.load_episode`：90/90 成功，8,941 样本，72 stop target，0 处 `step/label/stop_target/frame` 不一致。它按 `step` 排序；t5-640 的 actions 行本来就是 0..N−1 顺序，所以没有改变顺序。

`[观察]` `train_direct_vln` 不 import preprocess、不读 `dataset.uavr`；两条分支互不影响。`[推断]` 因而不能用 preprocess 的 90/8,941/72 结果去证明 Direct VLN 训练样本对齐；本审计另用训练读取器直接构造了样本（见 6.1）。

### 6.4 潜在读取器分歧（当前数据未触发）

- `[观察]` `train_direct_vln` 用 `row["stop_requested"]`；`preprocess` 优先 `row["stop_expert"]`。t5-640 中两者 8,941/8,941 相等（True/True 72，False/False 8,869），当前无差异。
- `[观察]` `train_direct_vln` 用 `row["frame"]`；`preprocess` 用 `rgb_%05d.png % row["step"]`。t5-640 中 8,941/8,941 相等，当前无差异。
- `[推断]` 这两个是未来数据格式变化时的潜在分歧点，不是当前错位。

---

## 7. 异常样本索引

完整 JSON：`anomaly_index.json`（32 条，按 severity/dataset/kind 分组）。高/中优先级摘录：

| severity | kind | 路径/样本 | 数值/分母 | 影响 |
| --- | --- | --- | --- | --- |
| high | `missing_all_rgb_frames` | `t5-full-1155` train+val | 533/533 集、21,320/21,320 行无 PNG | 不能做图像对齐/训练 |
| high | `t5_full_rejected_by_current_readers` | `t5-full-1155/train/200001` 等 | scan 0 集；preprocess 先拒 v3、再缺帧 | 当前工具链不可读 |
| high | `safe_collision_in_training` | `collect_train/sage3d_840139/tr_5_16` 第 246 行；`collect_train/sage3d_841150/tr_5_17` 第 10 行 | 2/8,941 行 | SAFE+碰撞进入训练 |
| medium | `collision_frame_in_training` | 6 集各 1 行：tr_3_15:190、tr_4_10:199、tr_5_16:246、tr_12_8:85、tr_5_17:10、tr_6_1:68 | 6/7,922 train 行 | 训练不按 collision 过滤 |
| medium | `frame_quality_not_recomputed_after_rerender` | `collect_train/sage3d_841012/tr_10_12` | 11/160 low 标记翻转；step5 stored 125.0 vs 640 55.85 | 质量过滤不可信 |
| medium | `scene_json_top_level_spawn_is_default_route` | 88/90 集；例 `sage3d_840139/tr_10_13` | scene.json spawn (−4.475,−5.935,0°) vs manifest (−5.875,−3.685,−45°) | 忽略 route.index 会错起点 |
| low | `entered_radius_without_stop` | tr_19_8、tr_27_2、tr_4_5 | 3/90 集；最小距离 0.836/0.937/0.945 m | STOP 覆盖缺口 |
| low | `action_windows_recorded_overlap` | t5-full 全部相邻步 | 20,618/20,787 对重叠；−60..+80 ms | 旧采集时间基偏移 |
| low | `forward_label_after_yaw_has_residual_rotation` | t5-640 全部 YAW→FWD | 623/1,121 过渡步 < −5 mm | 不能用朴素前向符号检查 |
| low | `manifest_scene_json_sha_mismatch` | 90/90 t5-640 | recorded ≠ 实际 SHA | 溯源字段不代表重渲染后 scene |
| info | `current_head_teacher_version_mismatch` | t5-full 4 个 astar episode | 26/160 步 v7≠v3 | 标签复算必须钉版本 |
| info | `no_stop_or_language_labels` | t5-full | 0/533 指令、0/21,320 stop | STOP/VLN 对齐不适用 |
| info | `oracle_pose_gt_has_no_yaw` | t5-full | 21,320/21,320 行 | dyaw 不能由位姿独立复算 |
| info | `recorded_displacement_is_3d` | t5-full | SAFE dz 最大 0.1599 m | 3D displacement 会掩盖水平静止 |
| info | `output_depth_absent` | t5-640 | 源 8,941 npy，输出 0 | depth-aux 不可用 |
| info | `rgb_ts_is_source_observation_time` | t5-640 | 8,941/8,941 | 不是重渲染墙钟 |
| info | `val_routes_tagged_train` | t5-640 val | 15/15 | scene-held-out，非 route-held-out |
| info | `padded_frames_repeat_last_frame` | 训练读取器 | 8 padding slots（6/2） | 被 valid mask 屏蔽 |
| low | `evaluate_resets_hidden_per_16_frame_chunk` | 训练读取器 | 每 16 帧重置 | 与顶部 docstring 不一致 |
| low | `reader_stop_field_precedence_differs` | 训练读取器 | 当前 0 差异 | 未来潜在分歧 |
| low | `reader_frame_field_vs_step_png` | 训练读取器 | 当前 0 差异 | 未来潜在分歧 |

具体路径/行号/数值还可在以下文件直接核对：
- `STATISTICS/alignment_anomalies/anomalies_t5_full.json`
- `STATISTICS/alignment_anomalies/anomalies_t5_640.json`
- `STATISTICS/alignment_anomalies/anomalies_readers.json`
- `evidence/alignment/t5_full_missing_frame_episodes.json`（533 集全列表）
- `evidence/alignment/t5_full_cross_step_edges.json`（相邻窗口边界样本）
- `evidence/alignment/alignment/t5_full_label_recompute_examples.jsonl`
- `evidence/alignment/t5_640_image_check.json`

---

## 8. 对齐判断与反例排除

### 8.1 图像帧与动作标签是否同一时刻

- `[观察]` t5-640：**是**，且是严格同一仿真时刻。8,941/8,941 行 `rgb_ts=pose_ts=action_start`；图像在动作前渲染；动作窗口 [t,t+0.5]；oracle 在 t+0.5。
- `[观察]` t5-full：同一观测内，图像比 pose_before 早 4–20 ms（中位 12 ms），动作标签用 pose_before；在 0.3 m/s、0.6 rad/s 下约 ≤6 mm/≤0.7°。`[推断]` 可视为同一时刻的近似；不是“上一帧图像配下一帧标签”的偏移。
- `[观察]` 没有发现 `frame` 与 `step` 不一致（t5-640 0/8,941；t5-full 0/21,320）。

### 8.2 STOP 是否在最后动作帧

- `[观察]` t5-640：72/72 在最后一行；72/72 动作 SAFE；stop 后无后续行。
- `[观察]` t5-full：没有 stop 字段，不适用。

### 8.3 重渲染是否保持索引

- `[观察]` 是。源/输出逐行比较 0 差异；pose 0.0；时间戳 0 ns；PNG 名字/数量/尺寸全对；两集像素相关性 0.997。
- `[推断]` 重渲染是对源动作序列的确定性 replay，不是重新规划/重新排序。

### 8.4 preprocess 是否改变顺序

- `[观察]` 不改变：`load_episode` 按 `step` 排序，而 t5-640 本来就是 0..N−1；90 集逐行 `step/label/stop/frame` 0 差异。
- `[观察]` 即便改变，也不影响 Direct VLN 训练，因为后者不经过 preprocess。

### 8.5 GRU 历史窗口是否带入未来帧

- `[观察]` 没有：单向 GRU，逐时刻输出，clip indices 单调，闭环历史只取 `[t−3,t]`。
- `[推断]` 无未来泄漏；存在的是 clip 起点历史截断，以及验证阶段每 16 帧重置（与文档口径不一致）。

### 8.6 偏移匹配率的边界

`[观察]` t5-full 的跨窗口 −40 ms 重叠、t5-640 的 YAW→FWD 负前向位移，都足以让“只看偏移/只看位移符号”的检查产生高误报。本审计把“同一步图像-位姿-标签”与“跨步窗口边界”分开；只有后者有 40 ms 级偏移，前者 ≤20 ms。`[推断]` 没有证据表明 t5-full 或 t5-640 存在帧索引/标签错位。

---

## 9. 复现与产物

### 9.1 复现

```bash
cd /root/claude-code-backup-20261028/audit-2026-12-04-alvln
bash scripts/alignment_run_all.sh
```

或：

```bash
PY=/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python
$PY -I scripts/alignment_check_t5_full.py
$PY -I scripts/alignment_check_t5_640.py
$PY -I scripts/alignment_check_readers.py
$PY -I scripts/alignment_merge_outputs.py
```

- 全部 CPU、只读；`check_readers.py` 会解码 1 个 10 步短集和 1 个 14 步 STOP 集，不加载 DINO、不训练。
- `check_t5_full.py` 用 vendored 历史教师 blob 复算 21,320 步（约 2 min CPU）。

### 9.2 产物清单

| 文件 | 内容 |
| --- | --- |
| `DATA_ALIGNMENT_ANALYSIS.md` | 本报告 |
| `DATA_ALIGNMENT_CALLCHAIN.md` | 入口/函数/行号/时间索引/坐标系/采集次序 |
| `scripts/alignment_check_t5_full.py` | t5-full metadata + 历史教师 label_recompute + audit 复核 |
| `scripts/alignment_check_t5_640.py` | 源↔重渲染逐行/逐帧/语言/动作/STOP/像素抽查 |
| `scripts/alignment_check_readers.py` | `train_direct_vln`/`preprocess` 实际构造样本、掩码、padding、GRU 因果 |
| `scripts/alignment_merge_outputs.py` | 合并异常索引、生成规模对照 |
| `scripts/alignment_run_all.sh` | 一键复现 |
| `STATISTICS/t5_full_raw.json` | t5-full 非 test 原始统计 + 时间/运动/帧完整性 |
| `STATISTICS/t5_full_audit_recheck.json` | 对 audit.json 的独立复核表 + 当前 HEAD 教师漂移 |
| `STATISTICS/t5_640_raw.json` | 90 集源↔重渲染身份、时间、STOP、动作、语言、采样规模 |
| `STATISTICS/t5_640_terminal_reasons.json` | 90 集终止原因 72 agent_stop / 12 budget_exhausted / 6 collision |
| `STATISTICS/reader_construction.json` | 训练读取器 clip/tensor/掩码/preprocess 对照 |
| `STATISTICS/scale_comparison.json` | t5-full / SAGE 源 / 640 / 训练采样规模对照 |
| `anomaly_index.json` | 32 条异常/边界索引（按严重度/数据集/类型） |
| `evidence/alignment/*.json(l)` | 缺帧全集、跨步边界样本、label 复算示例、图像抽查 |
| `logs/*.log` | 各脚本运行输出 |

### 9.3 代码版本与 SHA

见 `DATA_ALIGNMENT_CALLCHAIN.md` §7。核心：
- 当前 HEAD `7073ea161aa9090db6eb5a5e4ca5e11674902772`；
- 历史教师 v3 blob `e0cea490e6c3e89b20baeaf1c9872604ad794224`（commit `d8fe092`），vendored SHA `d60b066a...`；
- t5-640 源采集 commit `577795dd1031dd942d3d7b9c23f59b33b6ad363f`；
- t5-640 重渲染工具/训练 reader 以当前 HEAD 文件 SHA 记录。

---

## 10. 结论边界

- 本审计**没有训练、没有 GPU、没有闭环**；所有“训练样本”结论仅指读取器 CPU 构造出的张量/索引/掩码，不是模型表现。
- t5-full 的 test 未读；`audit.json` 的 599/23,960 中，只有 train+val 的 533/21,320 被独立复核。
- t5-full 无图像、无指令、无 stop；不能据此评估视觉对齐、语言对齐或 STOP 行为。
- t5-640 的 occupancy A* 标签未重算；只验证了动作/位姿运动学、源↔重渲染 1:1、STOP 位置和读取器索引。
- t5-640 像素只抽查 2 集 279 帧；其余 8,662 帧未逐帧目检。
- 15 个 val episode 是 scene-held-out（`sage3d_839992`），但 `vln.split="train"`；不能把该 val 当作“未见路线/句式”泛化证据。
- t5-full 图像为何缺失、`t6-full-1640/dataset.uavr` 是否存在过，本审计没有直接证据；只能按历史文档与当前盘面标为观察/假设。

---

## 11. 观察 / 推断 / 假设清单

### 已核实（观察）
- t5-full：533 个非 test episode、21,320 步；0 PNG；0 vln.text；0 stop 字段；320×240；geometry v3；599 个目录（含 test 66）。
- t5-full：label_recompute 0/21,320（历史教师 v3，astar+plan_action 混合）；time_pairing 0/21,320 >50 ms；action_window 1.000545/1.0/1.02/cv0.3255%；class/gid/safe/YAW 复核与 audit 的 train/val 部分一致。
- t5-640：90 集 / 8,941 帧；源↔输出 action/stop/pose/时间戳 0 差异；pose 0.0；PNG 640 全对；两集像素 Pearson 0.9978/0.9970。
- t5-640：72/72 STOP 在最后一帧、动作 SAFE；6 collision（2 SAFE+collision）；12 budget_exhausted；3 集进圈未 STOP。
- 训练读取器：947/119 clips、15,146/1,902 valid slots、重复 1.91/1.87、padding 6/2；标签/stop 复制 0 差异；每帧至少一次 target；GRU 单向；无未来帧。
- preprocess：90/90、8,941、72、0 不一致；不被 Direct VLN 使用。
- 语言：90/90 key/text/route/start/goal/waypoint 一致；90 唯一 key/text；15/15 val `vln.split=train`。

### 推断（由观察推出）
- t5-full 跨步 −40 ms 重叠是旧 Gazebo 采集器的记录时间基偏移，不是帧索引错位；同一步图像-位姿-标签仍对齐在 ≤20 ms。
- t5-640 是原生 640 replay 重渲染，索引保持；不是 t5-full 的重渲染，也不是插值放大。
- YAW→FWD 的负前向位移是残余角速度过渡，不是 FORWARD 标签反向。
- 当前 Direct VLN 训练会读到 2 个 SAFE+collision 和 6 个 collision 行；现有训练没有 collision 过滤。
- t5-full 当前不可训练（无图像 + 当前 reader/preprocess 门禁）。

### 假设（无直接证据）
- t5-full 原始 PNG 可能在打包/清理时被删除；历史文档提到的 `t6-full-1640/ds/dataset.uavr` 当前未找到。
- t5-full `test/200207` 的隔离目录当前不在盘上；只能按历史 worklog 解释 600→599。
- 若未来有 t5-full 原始帧，跨步 40 ms 的视觉影响很小（速度×0.04 s ≈ 12 mm），但本审计无法用像素验证。
