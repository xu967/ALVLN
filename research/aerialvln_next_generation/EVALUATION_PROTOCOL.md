# 仿真与评估协议核查（AerialVLN / AirVLN / 项目 3DGS-CF-SITL）

日期：2026-12-05。核查范围：官方 AirVLN 评估代码与论文、项目 3DGS/CF-SITL 评估代码、本地公开场景与部署接口。只读静态核查，未启动 Unreal、Gazebo、训练或大规模闭环。

路径缩写：

- `$AIR` = `/root/rivermind-data/scratch_audit/nextgen/AirVLN`
- `$ALV` = `/root/rivermind-data/claude-code-backup-20261028/code/ALVLN`
- `$AVD` = `/root/rivermind-data/uav_rgb/downloads/AerialVLN`
- `$AEV` = `/root/rivermind-data/scratch_audit/nextgen/AerialVLN_ICCV2023.txt`

结论标记：`[Observed]` 为直接读代码、数据或日志得到；`[Inferred]` 为基于代码顺序或数据结构的推断。

## 0. 结论摘要

1. **官方 AerialVLN 的成功条件是“终止时水平距离不超过 20 m”**。`SUCCESS_DISTANCE=20` 固定写在 `$AIR/utils/env_utils.py:29`；成功要求 `is_end` 为真且 XY 距离不超过 20 m（`$AIR/src/vlnce_src/env.py:674-683`）。默认最大动作数 `maxAction=500`（`$AIR/src/common/param.py:21`），但它是 CLI 参数，论文没有写死 500。
2. **官方动作空间是 8 个离散动作**：0 STOP，1 前进，2 左转，3 右转，4 上升，5 下降，6 左移，7 右移（`$AIR/airsim_plugin/airsim_settings.py:17-25`）；步长 5/5/2 m、转角 15°（`:59-64`）。正常评估需要 AirSim 与 Unreal 场景（`$AIR/src/vlnce_src/env.py:22-25,392-394,476,619-620`）。
3. **官方仓库没有 `src/vlnce_src/eval.py`**。评估入口在 `$AIR/src/vlnce_src/train.py:1009-1340`，并在 `$AIR/src/vlnce_src/dagger_train.py:1081` 之后有一份重复实现。`scripts/eval.sh:10-18` 是示例脚本，其中 `EVAL_DATASET train` 不是官方 val/test 评测命令。
4. **论文说 test 由评估服务器打分，仓库没有上传客户端**。论文原文在 `$AEV:606-609`；仓库 README 没有 test server 章节，文件树里也没有提交脚本。本地 `test.json` 只有 `episode_id, trajectory_id, scene_id, start_position, start_rotation, instruction`，没有 `goals/actions/reference_path`，所以 `EVAL_DATASET=test` 在 `SimState` 构造时就会缺 `reference_path`（`$AIR/utils/env_utils.py:41`）。
5. **README 声称支持 AerialVLN-S，代码没有一等入口**。数据路径硬编码为 `DATA/data/aerialvln/{split}.json`（`$AIR/src/vlnce_src/env.py:41`），词表路径也硬编码（`$AIR/src/common/param.py:99-100`），`EVAL_DATASET` 只接受 `train/val_seen/val_unseen/test`（`$AIR/src/vlnce_src/train.py:1080-1089`）。要评 S 必须改路径或做目录替换。
6. **项目有四种动作加一个独立 STOP 意图，不是官方 8 动作**：`0=SAFE_NEUTRAL, 1=FORWARD_SLOW, 2=YAW_LEFT, 3=YAW_RIGHT`（`$ALV/uav_rgb/sim/tools/cf_blackbox.py:22-26`），STOP 是策略输出的 bool，执行一个 SAFE 窗口后结束（`$ALV/uav_rgb/sim/3dgs/collect_3dgs.py:531-537,633-637`）。
7. **项目内部有两套不同的 success 口径**。3DGS pilot 的 `eval_3dgs` 只看“无碰撞且轨迹曾进入目标半径”，不要求 STOP（`$ALV/uav_rgb/sim/3dgs/eval_3dgs.py:8-9,65-83`）；VLN 的 `run_vln` 要求“自己喊停、无碰撞、末位置在半径内”（`$ALV/uav_rgb/sim/3dgs/vln.py:425`）。两套数不能同表。
8. **官方代码与论文至少有三处口径冲突**：test 服务器、AerialVLN-S 支持、OSR 的连续轨迹定义。另有 NE 只算 XY、碰撞不作为失败条件、碰撞后 success 可能随 batch 组成变化等实现风险，见第 2 节。
9. **三套环境的能力边界很清楚**：官方 25 个 Unreal 场景在补齐 ENVs 与 S 数据路径后可以复现 AerialVLN/AerialVLN-S 的 val 协议，不能本地评 test；项目 3DGS+CF-SITL 只能做部署式闭环验证和内部对比，不能复现 AerialVLN 或 SAGE-Bench 官方榜；Drone-PUR 是离线视觉理解 benchmark，不是导航环境。
10. **公开 benchmark 与真机部署必须用两套协议**：公开用 8 动作、20 m、官方 split 与服务器；部署用四动作、物理安全、延迟/风扰/无真值。项目 3DGS+CF-SITL 是中间层，既不是官方榜，也不是真机。

## 1. 官方 AirVLN/AerialVLN 评估事实

### 1.1 代码入口与文件事实

- `[Observed]` 没有 `$AIR/src/vlnce_src/eval.py`。`find` 结果里 `src/vlnce_src/` 只有 `env.py, train.py, dagger_train.py, util.py`。
- `[Observed]` 评估函数 `eval_vlnce()` 与 `_eval_checkpoint()` 在 `$AIR/src/vlnce_src/train.py:1009-1340`；`dagger_train.py:1081` 之后有同类代码。修改评估逻辑时必须同时检查两份，否则两个入口会漂移。
- `[Observed]` 数据加载在 `$AIR/src/vlnce_src/env.py:29-55`，从 `DATA/data/aerialvln/{split}.json` 读 `episodes`；没有 `aerialvln-s` 分支。
- `[Observed]` `scripts/eval.sh:8-18` 先起仿真器服务器，再用 `train.py --run_type eval --EVAL_DATASET train`。这个示例评的是 train，不是 val_unseen。
- `[Observed]` `src/vlnce_src/util.py:670-725` 有一个基于 nav graph 的 `DTW` 类，但评估路径没有调用它；实际指标在 `env.py` 里用 `fastdtw` 计算（`$AIR/src/vlnce_src/env.py:685-716`）。不要拿 `util.DTW` 的 threshold=3.0 去解释官方 20 m 结果。

### 1.2 动作空间、步长与最大步数

| 项目 | 值 | 证据 |
|---|---|---|
| 动作数 | 8 | `$AIR/airsim_plugin/airsim_settings.py:17-25` |
| 0 | STOP | 同上 |
| 1 | MOVE_FORWARD，5 m | `:59-64` |
| 2/3 | TURN_LEFT/TURN_RIGHT，15° | 同上 |
| 4/5 | GO_UP/GO_DOWN，2 m | 同上 |
| 6/7 | MOVE_LEFT/MOVE_RIGHT，5 m | 同上 |
| 最高动作数 | 默认 500 | `$AIR/src/common/param.py:21` |
| 评估循环 | `range(int(args.maxAction))`，即 500 次 | `$AIR/src/vlnce_src/train.py:1172` |

- `[Observed]` 论文没有写 500，只说“a pre-defined maximum action number”（`$AEV:353-356`）。本地运行日志显示曾用 `--maxAction 220` 跑单场景采集（`/root/rivermind-data/uav_rgb/airvln-runtime-ubuntu/collect-r3.log:1` 的 Namespace 行）。任何对比必须记录实际 CLI 值，不能默认对方也用 500。
- `[Observed]` 原始 AerialVLN `train.json` 的动作值出现 8 和 9，共 84+120=204 次，分布在 6 个 episode；`val_seen/val_unseen` 没有越界动作。模型动作空间只有 8 个（`$AIR/src/vlnce_src/env.py:148`），这些样本在训练/评估中的处理必须显式说明。`[Inferred]` 直接送进模型会越界或触发异常。

### 1.3 episode 终止、STOP 与最大步数行为

- `[Observed]` `makeActions` 在动作前检查 `action == STOP or step >= maxAction`，满足就把 `is_end=True`（`$AIR/src/vlnce_src/env.py:600-601,630-631`）。
- `[Observed]` STOP 不自增 `step`，也不追加轨迹点；移动动作结束后 `step += 1` 并追加 pose（`:626-639`）。
- `[Observed]` 评估循环最多执行 500 次 `makeActions`（`train.py:1172`）。由于 `step` 从 0 开始，且 `is_end` 只在动作前检查，跑到最后一次时 `step` 才到 500，循环已经结束，`is_end` 通常不会被 `step >= maxAction` 置真。
- `[Inferred]` 因此在官方 eval 的正常路径中（未触发碰撞、未达到 maxAction），不喊 STOP 时 `is_end` 为假，**即使最后停在 20 m 内，Success=0**；这正是论文“agent stops within 20 meters”的字面行为。若碰撞或超步先把 `is_end` 置真（见 2.2），不喊 STOP 也可能计成功。它与“经过目标但没停”的区别一致：OSR 可能为 1，SR 为 0。
- `[Observed]` 碰撞也会把 `is_end` 置真（`$AIR/src/vlnce_src/env.py:494-506`），所以“终止”不一定来自 STOP。见 2.2 的风险。

### 1.4 指标实现

| 指标 | 官方实现 | 关键细节 | 证据 |
|---|---|---|---|
| SR | `is_end and XY_distance_to_goal <= 20` | 只看 XY；要求终止；不排除碰撞 | `$AIR/src/vlnce_src/env.py:674-683`，`$AIR/utils/env_utils.py:29` |
| OSR | `oracle_success = any sampled position with XY_distance <= 20` | 用离散动作端点，不做线段插值；一旦为真保持为真 | `$AIR/src/vlnce_src/env.py:741-746` |
| NE | 终止时 `DistanceToGoal`，只看 XY | 是最后位置，不是最近点；无 STOP 时也是最后位置 | `$AIR/src/vlnce_src/env.py:656-672` |
| nDTW | `exp(-fastdtw(pred, gt) / (len(gt) * 20))` | 用完整 3D 位置；`gt=reference_path[:,0:3]`；分母是 GT 点数乘 20 | `$AIR/src/vlnce_src/env.py:685-716`，`$AIR/utils/env_utils.py:38-42` |
| SDTW | `Success * nDTW` | 成功为 0 时 SDTW 为 0 | `$AIR/src/vlnce_src/env.py:718-722` |
| PathLength | 3D 折线长 | 与 SR/NE 的 XY 口径不同 | `$AIR/src/vlnce_src/env.py:724-739` |
| StepsTaken | 移动动作步数 | STOP 不计步 | `$AIR/src/vlnce_src/env.py:748-750` |

- `[Observed]` 论文对 OSR 的定义是“destination 与轨迹上任一点距离小于 20 m”（`$AEV:676-679`），对 NE 是“stop location 到 destination 的距离”（`:679-680`），对 SDTW 是“成功率和预测路径与 GT 路径相似度的加权”（`:680-684`）。代码把 OSR 离散化到动作端点，把 NE/SR 的“距离”实现成 XY；这两点是与论文文字的差异。
- `[Observed]` 官方聚合是逐 episode 的简单平均：`sum(v)/num_episodes`（`$AIR/src/vlnce_src/train.py:1313-1319`）。聚合 JSON 里有 `success, oracle_success, distance_to_goal, ndtw, sdtw, path_length, steps_taken`，以及被保留下来的 `is_collisioned` 和 `done` 布尔均值（`:1300-1311` 只删除 str/list/dict）。OSR 以 `oracle_success` 表示，没有显式 CR 字段名，也没有置信区间、失败集分母或逐场景拆分。
- `[Observed]` `EVAL_NUM` 非 -1 时会先随机 shuffle 再截断（`$AIR/src/vlnce_src/env.py:131-135`），评估会静默变成子集。任何官方数值必须记录 `EVAL_NUM`。
- `[Observed]` 官方 `getImageResponses` 对场景 1、7 使用 `DepthVis` 的 uint8 灰度图除以 255，对其他场景使用 `DepthPerspective` 的米制深度裁剪到 0–100 再除以 100（`$AIR/airsim_plugin/AirVLNSimulatorClientTool.py:186-198,225-239,284-295`）。碰撞判据是“深度小于 0.004 的像素占比大于 0.1”（`$AIR/src/vlnce_src/env.py:500-504`），对米制场景约等于 0.4 m，对场景 1/7 则不是同一个物理距离。

### 1.5 仿真器、场景与 test 协议

- `[Observed]` 正常评估需要 AirSim 客户端和 Unreal 场景：`AirVLNENV` 在 `_changeEnv` 构造 `AirVLNSimulatorClientTool` 并 `run_call()`（`$AIR/src/vlnce_src/env.py:392-394`），`_setEpisodes` 调 `setPoses`（`:433-437`），`_getStates` 调 `getImageResponses`（`:476`），`makeActions` 再 `setPoses`（`:619-623`）。服务器从 `<workspace>/ENVs/env_{scene_id}/LinuxNoEditor/AirVLN.sh` 启动（`$AIR/airsim_plugin/AirVLNSimulatorServerTool.py:332,525-526`）。
- `[Observed]` 只有同时 `--ablate_rgb --ablate_depth` 时，代码才跳过仿真器构造（`$AIR/src/vlnce_src/env.py:392,433,475-478`）。这条路径没有视觉观测，不能支撑任何感知或闭环 SR 结论。
- `[Observed]` 本地 25 个 Unreal 场景资产齐全：`$AVD/env_1 ... env_26`，排除 19，共 25 个目录，`SIMULATORS_DONE` 写 `complete=2026-11-15T01:22:48+08:00`。`/root/rivermind-data/uav_rgb/airvln-runtime-ubuntu/manual-ue.log` 显示场景 5 的 UE4.27 二进制能启动并正常退出（`Exiting abnormally (error code: 143)` 是手动结束）。
- `[Observed]` 但 `airvln-runtime-ubuntu/ENVs` 只有 17 个场景软链，缺的正好是 val_unseen/test 的 8 个场景 `[6,7,9,13,15,18,21,24]`。当前 runtime 立刻跑完整 val_unseen 会在开场景时失败，必须先把 `$AVD/env_*` 全部链到 `<workspace>/ENVs/`。
- `[Observed]` 本地 `DATA/models/ddppo-models/gibson-2plus-resnet50.pth` 只是 ResNet 预训练权重；现有的 AerialVLN checkpoint 只有单场景 3 条指令、1 epoch、3 个 batch 的冒烟训练产物（`airvln-runtime-ubuntu/DATA/output/airvln-single-route-20261115-r3/train/checkpoint/`），不是论文 baseline。要复现论文数字，需要自己训练或取得作者权重。

### 1.6 AerialVLN-S 与 test server

- `[Observed]` README 明确写“includes AerialVLN and AerialVLN-S for training and evaluation”（`$AIR/README.md:35`），并给出 `DATA/data/aerialvln-s` 目录和下载脚本（`:96-99,129-140`）。但代码路径是 `aerialvln`，`EVAL_DATASET` 没有 `aerialvln-s`。要评 S，必须把 `aerialvln-s` 做成 `aerialvln` 的目录替换，或修改 `env.py:41` 与 `param.py:99-100`。这是“README 声称支持，代码没有一等支持”的冲突。
- `[Observed]` 论文说 test 的 goal 不公开，提供 evaluation server，上传 UAV 轨迹打分（`$AEV:606-609`）。本地 `test.json` 的键只有 `episode_id, trajectory_id, scene_id, start_position, start_rotation, instruction`。`SimState` 构造时直接取 `episode_info['reference_path']`（`$AIR/utils/env_utils.py:38-42` 附近的 `gt_locations`），`update_measurements` 取 `goals`（`$AIR/src/vlnce_src/env.py:667-670`），两者在 test 上都会 KeyError。`[Inferred]` 因此 `--EVAL_DATASET test` 不是可用的本地评测路径。
- `[Observed]` 仓库没有上传格式、服务器 URL、轨迹序列化代码或打分脚本。任何“本地 test 分数”都不能称为官方 test 结果。

## 2. 官方代码的风险点与论文/README 冲突

### 2.1 冲突清单与采用原则

| 编号 | 冲突或风险 | 证据 | 采用原则 |
|---|---|---|---|
| C1 | 论文说 test 用服务器；仓库没有客户端，test 无标签 | `$AEV:606-609`；`$AVD/test.json` 键；`$AIR` 无提交脚本 | test 以论文的服务器协议为准；仓库只能评 val_seen/val_unseen |
| C2 | README 说支持 AerialVLN-S；代码没有 S 入口 | `$AIR/README.md:35,96-99`；`$AIR/src/vlnce_src/env.py:41` | 复现以代码为准；评 S 必须显式改路径/目录 |
| C3 | 论文 OSR 是“轨迹任一点”；代码只在动作端点采样 | `$AEV:676-679`；`$AIR/src/vlnce_src/env.py:741-746` | 口径写论文；复算代码数值时注明离散采样 |
| C4 | 论文 success 是“agent stops”；代码不排除碰撞，碰撞可置 `is_end` | `$AEV:353-356,674-676`；`$AIR/src/vlnce_src/env.py:494-506,674-683` | 口径写论文；碰撞 episode 单列或从成功中排除 |
| C5 | 论文 NE 是“distance”；代码只算 XY | `$AEV:679-680`；`$AIR/src/vlnce_src/env.py:667-670` | 复现写“水平 NE ≤20 m”；不要与 3D NE 混报 |
| C6 | 论文没有给最大步数；代码默认 500 | `$AEV:353-356`；`$AIR/src/common/param.py:21` | 复现记录实际 `--maxAction`；不要默认 500 |
| C7 | 仓库没有 `eval.py`；评估逻辑在 train.py 与 dagger_train.py 两处 | 文件树；`train.py:1009-1340`；`dagger_train.py:1081+` | 以 `train.py` 的 `scripts/eval.sh` 路径为主，改逻辑时同步两份 |

### 2.2 官方评估实现的具体风险

- `[Observed]` **碰撞后 success 可能随 batch 组成变化**。碰撞在 `get_obs` 的 `_getStates` 中把 `is_end=True`（`env.py:500-504`），但 `update_measurements` 只在 `reset` 和 `makeActions` 末尾调用（`:350,642-643`）。如果碰撞后同 batch 还有其他 episode 未结束，下一轮 `makeActions` 会再次调用 `update_measurements`，此时 `is_end=True`，若距离 ≤20 m，Success 可能被写成 1；如果碰撞时全 batch 都结束，循环直接 break，Success 保持 0。`[Inferred]` 同一轨迹在不同 batch 组成下可能得到不同 SR，违背可复现性。
- `[Observed]` **碰撞不进入 success 的否决条件**。`_updata_Success` 只看 `is_end` 和距离（`:674-683`），`is_collisioned` 不参与。论文没有把碰撞写成失败条件，但“撞墙成功”在部署协议中不可接受。
- `[Observed]` **碰撞检测不是物理接触**。官方用深度图阈值判断，且只在 teleport 后的端点取深度；移动是 `setPoses` 直接设置位姿（`:619-623`），不检查两点之间的扫掠。5 m 步长可以穿过薄障碍。`[Inferred]` 官方 CR 与真实碰撞不是同一概念。
- `[Observed]` **碰撞阈值在场景 1/7 与其他场景不同量纲**。见 1.4 最后一条。跨场景比较碰撞率时不能假设同一物理阈值。
- `[Observed]` **OSR 不做线段插值**。5 m 步长下，轨迹段可能从 20 m 圆内穿过而两个端点都在圆外；代码不会记 OSR。`[Inferred]` 会低估 OSR，但影响幅度随场景和目标几何变化。
- `[Observed]` **NE/SR/OSR 是 XY，nDTW/path length 是 3D**。同一 episode 的指标维度不一致，不能把 NE 与 nDTW 当成同一空间度量解释。
- `[Observed]` **`is_collisioned` 是聚合 JSON 里的布尔均值，不是显式 CR 字段**（`train.py:1300-1311` 只过滤 str/list/dict）。下游读取时必须知道它是碰撞率，且没有分母/失败说明。
- `[Observed]` **失败集没有单独记账**。评估循环遇到 batch 异常、`batch is None` 或生成视频异常时，可能少评 episode，但聚合仍按 `len(stats_episodes)` 平均（`:1313-1319`）。没有 `requested/done/failed/skipped` 四类分母。
- `[Observed]` `EVAL_NUM` 会在随机 shuffle 后截断评估集（`env.py:131-135`），`EVAL_DATASET` 支持 train，`scripts/eval.sh:17` 正是 train。把脚本输出当 val/test 结果是口径错误。
- `[Observed]` **训练数据动作越界**：原始 train 的 8/9 共 204 次，涉及 6 个 episode；模型动作空间是 8。数据清洗或过滤规则必须写进日志。

## 3. 项目 3DGS/CF-SITL 评估事实

### 3.1 两条评估入口

| 入口 | 用途 | 成功条件 | 最大步数 | 证据 |
|---|---|---|---|---|
| `sim/3dgs/eval_3dgs.py` | pilot 链路验证、无指令或“到达”评测 | 无碰撞且轨迹曾进入 `reach_radius_m`；**不要求 STOP** | `scene.max_steps`，缺省 60 | `$ALV/uav_rgb/sim/3dgs/eval_3dgs.py:8-9,65-83,223` |
| `sim/3dgs/run_vln.py` + `vln.py` | 语言导航闭环 | `stopped and not collided and ne <= radius`；多阶段还要按序到齐 | `ceil(scene.max_steps * 0.5 / hold)` | `$ALV/uav_rgb/sim/3dgs/vln.py:425`；`run_vln.py:47,479` |

- `[Observed]` `eval_3dgs` 的 `success` 复用 `eval_closed_loop.summarize_episode` 的 waypoint 分支：`not collision and wp_min <= radius`（`$ALV/uav_rgb/sim/tools/eval_closed_loop.py:692-700`）。`eval_3dgs.py:305-306` 固定传 `timed_out=False`，`terminal_reason=budget_exhausted` 不会自动变成超时标记。
- `[Observed]` `run_vln` 的 `success` 明确要求 `stopped`，且碰撞后轨迹点被排除出安全集（`vln.py:391-394,425`）。`oracle_success` 是安全轨迹上 `min(dist) <= radius`（`:437`），语义接近 OSR。
- `[Observed]` `run_vln` 的 `stopped` 来自 `manifest["stopped_by_agent"]`，只有 `stop_on_request=True` 且策略 `stop_requested` 为真时置真（`collect_3dgs.py:531-537,633-637`）。STOP 被执行为一个 `SAFE_NEUTRAL` 窗口，然后结束本集。
- `[Observed]` `run_vln` 默认 `--stop-mode explicit`（`run_vln.py:761-762`）；`legacy-safe` 只用于复现旧的连续 3 步 SAFE 口径。两者不能混报。

### 3.2 动作执行、动力学与碰撞

- `[Observed]` 闭环循环是“渲染 RGB/深度 -> 策略 -> `dyn.step(action, hold_s)` -> 碰撞扫掠 -> 写 actions/oracle”（`$ALV/uav_rgb/sim/3dgs/collect_3dgs.py:508-615`）。默认动力学是 `cf_sitl`，即 E1 MINI 固件在环子进程，1 ms 锁步（`$ALV/uav_rgb/sim/3dgs/dynamics.py:38,134-140,254-290`）。
- `[Observed]` `cf_sitl` 的 `reset` 会先地面 reset、起飞到场景 spawn 高度并等 READY，起飞段不计入 episode（`dynamics.py:239-252`）；`step` 用 `act(until_s)` 加 1 ms 步进，动作窗口由 `hold_s` 决定（`:254-290`）。
- `[Observed]` 碰撞是导航系 3D 体素占据代理，沿每步位移扫掠；代码明确写“仍是近似代理，不是 Gazebo contact 或真实碰撞真值”（`$ALV/uav_rgb/sim/3dgs/collision.py:2-13`）。`collision_model` 的默认值是 `v1`，`v2` 才是定稿的圆柱与体素精确相交加 SITL trace 逐段扫（`collision.py:57-66`）。`eval_3dgs --collision-model` 默认继承 `DEFAULT_COLLISION_MODEL`，所以新实验不显式写 `v2` 就会用旧口径。
- `[Observed]` 闭环评估时 `stop_on_collision=True`，碰撞即结束（`collect_3dgs.py:628-632`）；训练采集则用 `truncate_on_collision`，两者互斥（`:442-443`）。
- `[Observed]` `cf_sitl` 的参数文件 `calibrated=false`（`$ALV/uav_rgb/sim/dynamics/e1_mini.json:3`），没有风/阵风项；`camera_latency=0.10 s` 只是参数项（`:64`），在 3DGS 闭环代码里没有找到应用点。`[Inferred]` 当前 3DGS 闭环不含相机延迟与风扰建模，不能当作真机时序与抗风验证。
- `[Observed]` `cf_sitl/README.md` 写明固件、执行器、传感器与电池模型已经串起来，但也写明参数来源里大量 `assumed`，且“真机还缺的”包括陀螺零偏校准、电池处理与光流/ToF 真实延迟（`$ALV/uav_rgb/sim/cf_sitl/README.md:3-5,129-132`）。

### 3.3 四动作与 UART/飞控接口状态

- `[Observed]` 四动作常量是 `SAFE_NEUTRAL/FORWARD_SLOW/YAW_LEFT/YAW_RIGHT`，`VALID_ACTIONS` 只接受这四个（`$ALV/uav_rgb/sim/tools/cf_blackbox.py:22-26`）。STOP 不是第五个动作，是独立的 `stop_requested` bool。
- `[Observed]` `cf_blackbox` 的参数也是占位值，`calibrated=false`，等真机 ULog（`cf_blackbox.py:1-12`）。`cf_sitl` 是更可信的执行层，但仍是仿真。
- `[Observed]` UART 状态是占位协议，未联调、未上机（`$ALV/uav_rgb/docs/uart_action.md:3-6`）。当前开源 `CF-Drone` 固件没有四动作 UART 解析器，USB `Serial` 是 CLI，RC 串口是 CRSF/SBUS，直接接动作帧不会让飞机执行（`:9-25`）。
- `[Observed]` `tools/uart_action.py` 只做帧编码、CRC、心跳、超时和 dry-run：`SAFE_NEUTRAL=0` 在 `:21`，常驻流与 EOF 补 SAFE 在 `:369-424`；状态文档明确说 ESP32 解析、ACK、真实串口都未做。`[Inferred]` 现在没有“机载模型 -> UART -> 飞控”的可执行真机链路。
- `[Observed]` 安全文档要求 ESP32 保留唯一控制仲裁权，任务 STOP 不是急停或安全悬停，无 ACK 不能判执行成功（`$ALV/docs/08_CF_DRONE_SAFETY.md:19`）。部署协议必须把这条写进去。

### 3.4 项目评估代码的风险点

1. `[Observed]` **两套 success 不能同表**：`eval_3dgs` 的“到达即成功”与 `run_vln` 的“停且到达”不同。EVAL_STANDARD §5.7 明确后者是语言导航口径（`$ALV/uav_rgb/docs/EVAL_STANDARD.md:454-461`）。
2. `[Observed]` **半径不统一**：默认 `reach_radius_m=1.5`（`$ALV/uav_rgb/sim/3dgs/scene.py:277`），SAGE 场景多为 1.0，Wanderland 为 2.5，`eval_closed_loop.REACH_RADIUS=1.5`（`eval_closed_loop.py:48`）。不记录场景半径就无法比较。
3. `[Observed]` **碰撞口径版本不统一**：`v1` 是默认，`v2` 是定稿；`metric_version` 用 `+coll.v2` 后缀区分（`collision.py:64-73`）。v1/v2 数字不能混报。
4. `[Observed]` **pilot 不是统计基准**：`eval_3dgs` 默认 `--episodes 1`、默认同 spawn，notes 明确写“pilot 链路验证，不是 Gazebo/AvoidBench 口径的正式数字”（`eval_3dgs.py:399-404`）。
5. `[Observed]` **train scene 可被放行**：`--allow-train-scene` 会写 `split_policy=diag-train-scene`，这不是留出评测（`eval_3dgs.py:140-155,205-207`）。报告里不能把它写成 test。
6. `[Observed]` **SAGE 官方测试航线只有 20 条**：本地 6 个 SAGE-3D 场景共 578 条航线、10,371 句指令，官方测试航线 20 条；另有 839934（开发）和 840818（封存）（`$ALV/uav_rgb/docs/PLAN_2026-11-29_language_student.md:146`）。本地 `scene.json` 实测 7 个场景目录，官方 test 航线合计 20 条。不能把这 20 条的结果叫 SAGE-Bench 榜上成绩。
7. `[Observed]` **`final` 组只能飞一次**：`final` 只在显式点名时飞，`holdout` 已经飞过，不再是没看过的证据（`$ALV/uav_rgb/docs/EVAL_STANDARD.md:486-494`）。840818 封存，最后只测一次（`$ALV/uav_rgb/docs/HANDOFF.md:123`）。
8. `[Observed]` **STOP 不等于停稳**：E1 的 SAFE 是滑行，`stop_action_issued` 只说明下过 SAFE；没有速度证据时 `stable_termination` 只能报未知（`$ALV/uav_rgb/docs/EVAL_STANDARD.md:325-329`）。
9. `[Observed]` **run_vln 的 OSR 也是顶点采样**：`min(safe)` 在轨迹点上取最小值（`vln.py:437`），不做线段圆相交；不过 0.5 s 步长、0.3 m/s 下点距约 0.15 m，影响远小于官方 5 m 步长。
10. `[Observed]` **计时与分母**：`run_vln` 的 SR/OSR 分母是请求集，失败集记 0；SPL/NE/CR 只量有效集，各项分母写在 `denominators`（`vln.py:470-495`）。报告必须同时给 `n_requested/n_failed/error_rate`。
11. `[Observed]` **失败与异常**：`eval_3dgs` 只要 `err` 或 `physics_verified=false` 就进 `failures`，退出码非零（`eval_3dgs.py:295-301,415-420`）。这比官方代码更严格，不能把失败集悄悄算进 SR 分母。
12. `[Observed]` **采集/评测 split 策略**：3DGS 场景按几何哈希分 split，评测默认只接受 test，train/val 需显式放行（`eval_3dgs.py:140-155`）。这防止“在训练场景上报留出成绩”，但也意味着本地多数场景不能直接做留出评测。

## 4. 三套环境的能力矩阵

| 环境 | 本地资产与代码 | 动作/观测/动力学 | 能复现的公开评估 | 只能做的验证 | 不能做的事 |
|---|---|---|---|---|---|
| 官方 AirVLN 仿真器 | `$AIR` 代码；`$AVD` 25 个 Unreal 场景（约 35 GB）；AerialVLN 注解与 S 注解（S 在 variants 目录）；ResNet 预训练权重 | 8 动作，5/5/2 m，15°；RGB 224² + depth 256²，FOV 90°；AirSim 位姿 teleport，深度阈值碰撞 | AerialVLN 与 AerialVLN-S 的 val_seen/val_unseen 协议；前提是 25 个 ENVs 全部链好、Unreal/GPU 可用、有训练权重 | 单场景链路冒烟、数据采集、基线训练 | 本地 test 打分；无权重时复现论文 SR；把 teleport 仿真叫真机 |
| 项目 3DGS + CF-SITL | `$ALV/uav_rgb/sim/3dgs`；SAGE-3D 7 个场景；Wanderland 2 个场景；CF-SITL 固件在环 | 4 动作 + 独立 STOP；RGB 320×240，FOV 60°；E1 固件 1 kHz SITL；占据代理碰撞 | 无公开榜可复现；可做部署式闭环与内部消融 | 语言导航闭环、动作/STOP 策略、定位/选目标消融、延迟与失败分析 | 复现 AerialVLN 8 动作/20 m 数字；复现 SAGE-Bench 全量；声称接触物理碰撞 |
| 项目 Gazebo/CF-SITL（L1/campus 旧线） | `$ALV/uav_rgb/sim/tools/eval_closed_loop.py` 等；Gazebo 软渲染 | 4 动作；柱阵/campus 场景；AvoidBench 指标定义的部分实现 | 无公开榜；内部 SR/CR/SPL 对比 | 内部避障对照、历史结果复现 | 公开 benchmark；真机；与 3DGS 数字混表 |
| SAGE-3D / Wanderland | SAGE 7 个 3DGS 场景（839934 开发，840818 封存）；Wanderland 2 个场景 | 由项目 3DGS+CF-SITL 执行；SAGE 官方 test 航线 20 条，Wanderland test 航线 6 条 | 只能在本地子集上做闭环；不是 SAGE-Bench 官方 35 场景/944 条测试集 | 场景泛化、未见场景、语言选目标、同起点对照 | 把 20 条叫 SAGE-Bench 榜；把 Wanderland 数字与公开榜直接比 |
| Drone-PUR | `/root/rivermind-fs/data/Drone-PUR/benchmark`；22,248 张图、11 个任务、20,051 道测试题 | 离线 VQA/检测/grounding；无轨迹、无动作、无仿真器 | 可复现其离线视觉理解任务（若有对应模型） | 指令/地标识别、属性与关系理解 | 闭环 VLN、SR/OSR/NE、任何导航结论 |

补充事实：
- `[Observed]` AerialVLN-S 的四个 split 注解在 `/root/rivermind-data/scratch_audit/nextgen/variants/AerialVLN-S_{train,val_seen,val_unseen,test}.json`，本地共 11,747 个 episode；它们不是 `$AVD` 目录下的默认文件名，官方代码不会自动读取。
- `[Observed]` SAGE-3D 本地 `scene.json` 实测：`sage3d_839992` 155 条航线/2,740 句，`840139` 145/2,644，`840865` 84/1,516，`841012` 92/1,615，`841150` 97/1,831，`841980` 5/25，`839934` 93/1,665（开发）。官方 test 航线：839992 5 条，840139 3 条，840865 2 条，841012 5 条，841980 5 条，合计 20 条。
- `[Observed]` Wanderland 本地 `wanderland_10nvb` 13 条航线/13 句，`wanderland_1MlUucug` 15/15；test_Trajectory_Unseen 各 3 条，合计 6 条。语言来自场景导入的 `routes[].vln.instructions`。
- `[Observed]` Drone-PUR README 写“11 tasks, 20,051 test questions, 22,248 image files”（`/root/rivermind-fs/data/Drone-PUR/benchmark/README.md:68-70`）。它没有导航轨迹或目标坐标，不能用于 SR/OSR/NE。
- `[Observed]` 官方 25 个 Unreal 场景与 SAGE/Wanderland 的 3DGS 场景是不同资产、不同尺度、不同动作步长。`[Inferred]` 在 3DGS 上训练的策略不能直接拿官方 AerialVLN 权重解释，反之亦然。

## 5. 公开 benchmark 与真机部署的两套协议

### 5.1 协议 A：公开 AerialVLN/AerialVLN-S 评测

用途：与论文/公开基线同口径比较。

| 项目 | 规定 |
|---|---|
| 环境 | 官方 AirVLN Unreal/AirSim；AerialVLN 用 25 个场景，AerialVLN-S 用其中 17 个小场景 |
| 动作 | 8 动作，0 STOP；前进/左右 5 m，升降 2 m，转 15° |
| 观测 | 前视 RGB 224×224 + depth 256×256，FOV 90°（`$AIR/airsim_plugin/AirVLNSimulatorServerTool.py:25-47`） |
| 成功 | agent 终止（STOP）时水平距离 ≤20 m；同时报 OSR/NE/SDTW |
| 最大步数 | 默认 500，实际以 CLI 为准并记录 |
| 失败计入 | 每个 episode 都进平均；超步/未停/碰撞按官方代码规则，碰撞需单列 |
| 数据 | val_seen/val_unseen 本地可评；test 只走论文服务器 |
| 报告 | SR/OSR/NE/SDTW，附 split、episode 数、maxAction、commit、数据哈希、EVAL_NUM、碰撞率 |

### 5.2 协议 B：真机部署验证

用途：验证飞机能否安全执行任务，不与公开榜比较。

| 项目 | 规定 |
|---|---|
| 环境 | 真实场地，有风、光照、GNSS 拒止/多径、通信延迟；无仿真真值 |
| 动作 | 四动作 + STOP 意图；飞控保留否决权；STOP 是任务停止，不是急停或安全悬停 |
| 观测 | 机载单目 RGB，真实相机延迟、曝光、运动模糊 |
| 成功 | 任务完成且无接触/坠机/失控；由人工或独立安全监控判定 |
| 指标 | 任务成功率、物理碰撞/坠机率、人工接管率、安全中止率、端到端延迟 p50/p95/p99、航程/能量、越界次数 |
| 数据 | 无 NE/OSR 真值；如用 RTK/动捕，只能作为独立测量并注明 |
| 报告 | 机型、固件 commit、UART 协议版本、风况、场地、操作员、架次、失败原因、保险/空域许可 |

### 5.3 中间层：项目 3DGS+CF-SITL 闭环

- `[Observed]` 它用四动作、E1 固件在环、3DGS 渲染和占据代理碰撞，适合做“部署前闭环验证”，但仍有仿真真值、无风扰、无真实接触物理。报告应写“项目内部协议”，不写“AerialVLN SR”或“SAGE-Bench SR”。
- `[Inferred]` 如果要把 3DGS 结果映射到部署，至少还要补：真实相机延迟、风扰/阵风、真实接触判定、飞控 ACK/超时、无真值定位、人工接管。当前代码只覆盖了部分延迟与固件状态。

## 6. 反作弊与口径约束

1. **离线动作准确率不是闭环 SR**。EVAL_STANDARD 已写明“准确率不能作为结论指标，离线指标不能作为可飞性证据”（`$ALV/uav_rgb/docs/EVAL_STANDARD.md:34-47`）。
2. **专家轨迹回放不是闭环导航**。教师/规则 oracle 是上界，不能当方法成绩；`run_vln` 的 `teacher` 臂只能标为上界（`EVAL_STANDARD.md:468-476`）。
3. **只完成模型初始化、链路冒烟、单集 pilot 不是 benchmark**。`eval_3dgs` 的 notes 明确写 pilot 不是正式数字（`eval_3dgs.py:399-404`）。
4. **test 封存**。官方 test 只走服务器；项目 `final` 只飞一次，840818 最后只测一次（`EVAL_STANDARD.md:486-494`；`HANDOFF.md:123`）。不得用 test 调参或反复选择。
5. **不同数据版本不能直接排名**。AerialVLN、AerialVLN-S、AerialVLN-Verified、S-Verified 的 split、instruction、动作序列不同；S 的 val_unseen 还包含原始 test episode，存在跨版本泄漏（AGENT_CONTEXT 第 1.2 节）。
6. **不同成功判定不能混报**。20 m 官方 SR、1.0/1.5/2.5 m 项目任务成功、reach-ever、stop-success、task_success 是不同指标。
7. **不同动作空间/步长不能混报**。8 动作 5 m 步长与 4 动作 0.3 m/s、0.5 s 窗口不是同一任务。
8. **不同传感器条件不能混报**。RGB-D 与单目 RGB、仿真深度与真实深度、是否 ablate 传感器必须记录。
9. **碰撞口径不能混报**。官方深度阈值、项目 v1/v2 占据代理、Gazebo contact、真机接触是四种东西。
10. **“停但未到”与“经过但未停”要分开**。前者 SR=0、OSR 可能 0；后者 SR=0、OSR=1。只报 SR 会掩盖“会飞不会停”。
11. **SAGE 20 条测试航线不是 SAGE-Bench**。公开榜是 35 场景/944 条测试集的设置；本地是子集，不能同表（`$ALV/uav_rgb/docs/REVIEW_2026-12-02_readonly_audit.md:346`）。
12. **不要把 `--allow-train-scene`、`diag-train-scene`、`EVAL_DATASET train` 的结果写成留出/test**。
13. **不要把 `--ablate_rgb --ablate_depth` 的官方评估写成感知 SR**。那是无观测路径。
14. **不要用 replay、伪视频、伪深度冒充真实执行**。项目文档已明确禁止（`$ALV/docs/06_SIMULATION_ORCHESTRATION.md:134`）。

## 7. 可执行的最小评估清单

### 7.1 官方 AerialVLN/AerialVLN-S 复现

资产与前置：

- [ ] `$AIR` 固定 commit。本地 clone 为 `1c2fb6f17af3098d083edf31f13dec83dd65d1d3`（`git rev-parse HEAD`）。
- [ ] `DATA/data/aerialvln/{train,val_seen,val_unseen,test}.json` 与 `train_vocab.txt` 就位。本地 `$AVD` 有这四个文件和 `train_vocab.txt`。
- [ ] 25 个 `ENVs/env_{id}/LinuxNoEditor/AirVLN.sh` 全部存在并链接到 `<workspace>/ENVs/`。当前 runtime 只有 17 个，缺 `[6,7,9,13,15,18,21,24]`。
- [ ] Python 3.8 环境、`airsim==1.7.0`、CUDA、Unreal 运行库；能无头启动 UE4.27。本地 `manual-ue.log` 已证明场景 5 可启动。
- [ ] 有要评的 checkpoint；本地只有 ResNet 预训练权重，没有 AerialVLN baseline 权重。

命令模板：

```bash
cd $AIR/..
python -u ./AirVLN/airsim_plugin/AirVLNSimulatorServerTool.py --gpus 0
cd $AIR
python -u ./src/vlnce_src/train.py \
  --run_type eval --policy_type seq2seq --collect_type TF \
  --name <run> --batchSize 8 \
  --EVAL_CKPT_PATH_DIR <checkpoint> \
  --EVAL_DATASET val_unseen --EVAL_NUM -1
```

- 把 `--EVAL_DATASET val_unseen` 换成 `val_seen` 可评 seen。`--maxAction 500` 默认，但建议显式写并记录。
- AerialVLN-S 没有一等入口：需要把 `DATA/data/aerialvln` 替换为 S 数据，或改 `env.py:41` 与 `param.py:99-100`。改过以后结果要标“非官方默认代码路径”。
- test 不要本地跑；论文说服务器，仓库没有客户端。

产物与校验：

- [ ] `DATA/output/<run>/eval/results/stats_ckpt_<id>_<split>.json`。
- [ ] `DATA/output/<run>/eval/intermediate_results/` 与 `intermediate_results_every/`。
- [ ] TensorBoard 与服务器日志。
- [ ] 检查 `Episodes evaluated` 是否等于期望 episode 数；检查 `success/oracle_success/distance_to_goal/ndtw/sdtw/path_length/is_collisioned/done` 键。
- [ ] 检查 `EVAL_NUM`、`maxAction`、batchSize、场景列表、是否 ablate 传感器。
- [ ] 碰撞 episode 单列，不能混入成功解释。

### 7.2 项目内闭环 smoke

3DGS pilot：

```bash
export CF_SITL_PROC=<build>/cf_sitl_proc
python -m sim.3dgs.eval_3dgs \
  --scene <scene.json> --out <new-dir> \
  --ckpt <ckpt_best.bin> --episodes 1 --steps 20 \
  --data <collect-run-dir> --hold 0.5 \
  --dynamics cf_sitl --collision-model v2
```

- [ ] `eval.json` 存在，`episodes_done == episodes_requested`，`failed` 为空。
- [ ] 每集 `actions.jsonl` 与 `oracle.jsonl` 长度一致；`validity.physics_verified` 与 `camera_verified` 为真。
- [ ] 记录 `metric_version`（含 `+coll.v2` 后缀）、`reach_radius_m`、`hold_s`、`dynamics_profile`、`ckpt_sha256`、`ply_sha256`、`scene_json_sha256`。
- [ ] 明确这是 pilot，不是统计基准。

VLN 闭环：

```bash
python -m sim.3dgs.run_vln \
  --scene <scene.json> --out <new-dir> \
  --policy student --ckpt <ckpt_best.bin> \
  --grounder locator --locator-data <compass-data> \
  --hold 0.5 --stop-mode explicit --seed 0
```

- [ ] `vln_eval.json` 与 `episodes.jsonl` 存在；`overall.denominators` 的 SR/OSR 分母是请求集。
- [ ] 每集 `terminal_reason` 记录为 `agent_stop/collision/budget_exhausted/error` 之一。
- [ ] 检查 `stopped`、`collision`、`ne_m`、`oracle_success`、`spl`、`ndtw`、`sdtw`。
- [ ] `final` 组只在方法冻结后显式点名；`holdout` 不再作为未看过证据。
- [ ] 如果换 hold、动作空间、碰撞模型、半径、动力学 profile，旧结果不能与新结果直接比。

### 7.3 每个实验必须记录的元数据

| 类别 | 必填字段 |
|---|---|
| 代码 | 仓库 URL、commit、是否有未提交改动、评估入口文件与命令 |
| 数据 | 数据集名与版本（AerialVLN/S/Verified）、HF revision、每个 split 的 sha256/大小、词表哈希、episode 数、场景列表、test 是否封存 |
| split | 官方 split 或项目 split、几何 gid、是否 `diag-*`、是否 `--allow-train-scene` |
| 动作 | 8 动作或 4 动作 + STOP、步长/速度/转角、动作窗口 hold、STOP 规则（explicit/legacy-safe） |
| 阈值 | success 半径（20 m / 1.0 / 1.5 / 2.5）、NE 是 XY 还是 3D、OSR 是否线段插值、碰撞判定 |
| 步数 | maxAction 或 steps、是否因碰撞/STOP/超时结束、每集实际步数 |
| 传感器 | RGB/RGB-D、分辨率、FOV、深度编码（DepthVis/DepthPerspective）、是否 ablate、相机延迟 |
| 动力学 | teleport / cf_blackbox / cf_sitl、参数文件哈希、lib_version、dynamics_profile、种子 |
| 分母 | requested/done/failed/skipped、error_rate、每集失败原因 |
| 统计 | 均值、n、Wilson 或 bootstrap 区间、IQM、配对检验、metric_version |
| 部署 | 机型、固件 commit、UART 协议版本、风况、场地、操作员、架次、接管/中止原因 |

## 8. 未解决问题

1. **官方 test server 的接口未找到**。论文只说上传轨迹，仓库没有 URL、格式、鉴权或示例。需要作者补充，不能猜。
2. **AerialVLN-S 的官方代码路径不存在**。改动 `aerialvln-s` 目录替换后，词表是否完全复用、动作值是否一致、结果能否称为“官方 S 协议”都需要作者确认。`[Inferred]` 词表文件同为 `train_vocab.txt`，但未在代码中找到 S 专用分支。
3. **官方碰撞后 success 的 batch 依赖没有实跑验证**。本次只做静态顺序推断，未启动 Unreal 构造“碰撞且距离 ≤20 m”的用例。需要一次受控实验确认是否真的会翻转 SR。
4. **官方 NE/SR/OSR 的 XY 口径是否与论文作者的“distance”一致，未确认**。论文没有写水平/3D；代码是 XY。若作者实际用 3D，历史数值不可直接复算。
5. **AeroAct 公开评估代码存在入口不一致**。`eval.py:261` 把 `dataset=` 传给 `AirVLNENV`，但 `AirVLN/AirVLN/src/vlnce_src/env.py:59-61` 的构造函数没有这个参数；同时 `load_my_datasets` 硬编码 `aerialvln-s`（`env.py:41`）。本地也没有 AeroAct 权重。因此 README 的 AerialVLN-S 数字不能直接一键复现，需要作者修正或提供匹配版本。
6. **项目 3DGS 的相机延迟与风扰没有闭环证据**。`camera_latency=0.10 s` 是假设参数，3DGS 代码未找到应用点；`e1_mini.json` 没有风/阵风项。真机时序与抗风仍是空白。
7. **项目 UART 没有真实飞控接收端**。当前只有宿主机编码与 dry-run；ESP32 解析、ACK、物理串口、丢帧与误码率都未验证。
8. **SAGE-Bench 官方全量不可复现**。本地只有 7 个 SAGE-3D 场景、20 条官方测试航线；公开榜是 35 场景/944 条测试集。需要补齐场景与测试集，且保持官方动作/停止协议。
9. **项目两套 success 的统一尚未完成**。EVAL_STANDARD §5.7 定义了 `run_vln` 口径，但 `eval_3dgs` 仍是 reach-ever；如果论文要同时报“到达”和“停且到达”，必须明确两列，不能合并成一个 SR。
10. **官方 val_unseen 的完整复现尚未执行**。本地 runtime 缺 8 个场景软链，且没有训练好的 AerialVLN checkpoint。能力判断基于资产与代码，不是基于一次完整跑通。

## 9. 一页式对照

| 问题 | 官方 AerialVLN | 项目 3DGS+CF-SITL |
|---|---|---|
| 动作 | 8 动作，STOP=0 | 4 动作 + 独立 STOP bool |
| 步长 | 前进/左右 5 m，升降 2 m，转 15° | 0.3 m/s，0.6 rad/s，0.5 s 窗口 |
| 成功 | STOP 且 XY ≤20 m | 自己 STOP、无碰撞、末位置 ≤ 场景半径 |
| OSR | 任一点 XY ≤20 m | 安全轨迹 `min(dist) ≤ radius` |
| NE | 终止位置 XY 距离 | 终止位置 XY 距离 |
| SDTW | Success × nDTW，3D，20 m 归一 | Success × nDTW，2D，半径归一 |
| 碰撞 | 深度阈值，非物理接触 | 3D 体素占据代理，v1/v2 |
| 最大步数 | 默认 500 | 场景 max_steps，按 hold 换算 |
| 仿真器 | Unreal + AirSim | 3DGS 渲染 + E1 固件 SITL |
| 公开榜 | val 可复现；test 走服务器 | 无公开榜可复现 |
| 部署证据 | 无 | 四动作、固件在环，但 UART/真机未联调 |

## 10. 闭环条件对比的可复现性（2026-12-05 12:30 新增）

真实 AirSim 渲染在同一位姿下不逐像素可复现，单次闭环的动作序列因此不可复现。实测：同一条 episode、同一条指令跑两次，29 集里 24 集动作不同；同一起点首帧 PNG 平均绝对差 0.575/255、最大 33、5,119 个像素差大于 2。动作 argmax 在临界样本上会被这点差异翻转。

由此约束：

- 不能用两次单次闭环的 SR 差异比较两个策略、两种指令或两个 checkpoint。`0.0345` 与 `0.0` 只是两次抽样。
- 条件对比优先用固定观测的配对评测：同一段帧、同一动作序列，只换条件（指令、权重），逐帧比较预测。训练和离线评估天然满足这一点。
- 必须用闭环比时，每组至少重复 3 次，报告均值、方差与逐集配对差；或者固定动作序列（teacher forcing）并在同一批保存帧上评测。
- 保存帧时同时保存每步的 RGB 与位姿，便于事后重放；只存首帧不足以做配对分析。

补充（2026-12-05 14:00）：固定帧配对评测已有可执行工具 `tools/frame_counterfactual.py`。先用 `--policy replay --save-frames` 保存一批真实渲染帧，再在同一批帧上跑本集指令与配对指令，逐帧比较动作。scene 3 的 1,209 帧结果见 `tools/OFFLINE_BASELINE.md` 第 10 节。
