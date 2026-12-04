# ALVLN 采集 → 重渲染 → 训练读取 → 闭环输入：实际调用链（只读审计）

- 审计日期：2026-12-04
- 主仓库：`/root/claude-code-backup-20261028/code/uav_rgb`
- 代码版本：`git HEAD=7073ea161aa9090db6eb5a5e4ca5e11674902772`，审计时工作区干净
- 数据盘：`/root/rivermind-data/uav_rgb`
- 审计产物只写：`/root/claude-code-backup-20261028/audit-2026-12-04-alvln/work/alignment/`
- test：`t5-full-1155/test` 只统计目录存在性，未打开任何 action/oracle/RGB 样本。

先给结论：**盘上存在三条不同的链路，不能混成一条**。

| 链路 | 入口 | 当前产物 | 是否被 Direct VLN 训练使用 |
| --- | --- | --- | --- |
| A. 旧 Gazebo 柱阵 T5 | `sim/tools/collect_parallel.py` → `sim/tools/collect.py` | `t5-full-1155`：599 个 manifest/actions/oracle/scene，无 RGB | 否 |
| B. SAGE-3D 3DGS 采集 | `sim/3dgs/run_vln.py --collect` 或 `sim/3dgs/collect_3dgs.py` → `collect_3dgs.run_episode` | `exp-m3-retrain-20261202/s1_subgoal/collect_{train,val}`：90 集 / 8,941 帧 320×240 + depth | 否（作为重渲染输入） |
| B2. 640 重渲染 | `tools/rerender_640.py` | `t5-640-batch-20261204-0205/collect_{train,val}`：90 集 / 8,941 帧 640×640 | 是 |
| C. `preprocess` → `.uavr` | `tools/preprocess.py` | C++/uavr 训练分支 | **否**；`proto/train_direct_vln.py` 不读 `dataset.uavr`、不 import preprocess |
| D. 闭环 | `sim/3dgs/run_vln.py` → `collect_3dgs.run_episode` | 实时 3DGS 渲染 + 策略 | 运行时，不读训练集 |

`t5-640` **不是** `t5-full` 的重渲染。`t5-640` 的输入在 `batch_report.json` 和每个 manifest 的 `rerender.source_episode` 里明确写成 `exp-m3-retrain-20261202/s1_subgoal/collect_{train,val}`。`t5-full` 是 Gazebo 柱阵世界（scene_id 200000–200599，`uavrgb.geom.v3`），两者场景、坐标系、标签教师和分辨率都不同。

---

## 1. 链路 A：旧 Gazebo T5（`t5-full-1155`）

### 1.1 调用关系

1. `sim/tools/collect_parallel.py`
   - `main()` 解析 `--instances 4 --episodes-per-instance 150 --steps 40 --hold 1.0 --base-seed 200000 --policy teacher`。
   - `run_episode()`（`sim/tools/collect_parallel.py:521`）→ `_run_episode_once()`（:462）：启动 Gazebo world，再 `_popen_collect()`（:449）起一个 `sim/tools/collect.py` 子进程；子进程产物先写 `t5-full-1155/.staging/scene_<scene_id>`，结束后按 `out_dir` 搬到 `train|val|test/<scene_id>`。
   - `_run_episode_once()` 在 :491–508 读 staging 的 `episode_manifest.json`，用 `num_steps`、`validity`、`error` 判成功；失败重试一次。
2. `sim/tools/collect.py`
   - 主循环 :1669 调 `collect_one()`（:746）。
   - `collect_one()` 的采集顺序：
     1. `subs["rgb"].latest_after(prev_rgb_ts)` 取 RGB，`rgb_ts = stamp_ns(rgb_msg)`（:808–812）。
     2. 深度按 |depth_ts−rgb_ts| 最近配对（:820–827）；`depth_rgb_gap_ns` 落盘。
     3. 位姿取“晚于 rgb_ts 的最近一帧”：`_pick_pose_after()`（:833–838）；`pose_before_ts`、`pose_before`、`yaw_before`。
     4. 教师用 `pose_before + pillars` 出动作：`plan_action_global_tiebreak()`（`planner=astar` 的 424 集）或 `plan_action()`（`planner=plan_action` 的 109 集，safe 出生集）。
     5. `action_start_ns = pose_before_ts`（旧 observation 语义；:965）。
     6. 动作窗口按仿真时间：`hold_end_ns = action_start_ns + hold*1e9`（:1015），循环等 pose 仿真戳到 `hold_end_ns`。
     7. RGB PNG 在发指令后、hold 窗口内写：`write_rgb_png(..., rgb_%05d.png % step_idx)`（:1001–1003）。
     8. 窗口末发零速/刹停，然后取窗口后的位姿：`pose_after`、`pose_ts`（:1073–1083）。
     9. `sim_dt = (pose_ts-action_start_ns)`（:1095）；`displacement_m = _dist3(pose_exec, pose_after)`（:1097），是 **3D 距离**，含高度漂移。
     10. `action_row()` 白名单落盘（:1207–1232）：`timestamp_ns=rgb_ts`、`rgb_ts`、`action_expert`、`action_executed`、`collision`、`frame`、`depth_ts`、`depth_rgb_gap_ns`、`pose_ts=pose_before_ts`、`pose_rgb_gap_ns`、`action_start_ns`、`pose_before`、`yaw_before`、`dyaw_deg`、`displacement_m`。
     11. `oracle.jsonl` 每步写动作后的 `pose_gt`、`timestamp_ns=pose_ts`、`action_start_ns`、`action_end_ns`。
3. 历史审计 `sim/tools/audit_dataset.py`（本审计用 git blob `d8fe092:sim/tools/audit_dataset.py` 复现行为）
   - 只读 `episode_manifest.json`、`actions.jsonl`、`oracle.jsonl`、`scene.json`；
   - **不检查 RGB 文件是否存在**，因此 `audit.json` 的 PASS 不能证明图像可用；
   - `label_recompute` 按 `manifest.planner` 分派：`astar` → `plan_action_global()`，否则 `plan_action()`；
   - 教师版本由 `teacher_version=uavrgb.teacher.v3` 决定。

### 1.2 时间索引与坐标

- 坐标系：导航系 x/y/z（Gazebo ENU 风格）；`yaw_deg` 为度，逆时针为正（`YAW_LEFT` 使 yaw 增大，数据实测左转 dyaw 中位 +16.9°，右转 −17.2°）。
- 每步三个时间：
  - `timestamp_ns = rgb_ts`：图像观测的仿真时刻；
  - `pose_ts = pose_before_ts`：图像之后 4–20 ms 的位姿帧（`pose_ts-rgb_ts` 中位 12 ms，最大 20 ms）；
  - `action_start_ns = pose_ts`，`oracle.action_end_ns = action_start_ns + hold`（1.000–1.020 s）。
- 采集先后：RGB → depth → pose_before → 教师动作 → 写 PNG → 执行 hold → pose_after。
- 观测帧的 10 Hz 周期使 `rgb_ts` 相邻差 0.964–1.068 s（中位 0.968 s），而动作窗口按 1.0 s 记；因此相邻记录窗口有 −0.06～+0.08 s 的**记录时间重叠**（见分析报告 §5.2）。实际派发在上一窗口结束后，记录的是缓冲里更早的观测/位姿时间戳。
- `oracle.pose_gt` 只有 `x/y/z`，**没有 yaw_deg**；`dyaw_deg` 只能从 actions 行读取，无法由前后位姿独立复算。
- 无 `stop_requested/stop_expert`，无 `vln.text`；T5 不是 VLN STOP 数据集。

### 1.3 当前磁盘状态

- 599 个 episode 目录：train 463 / val 70 / test 66；train+val 21,320 步，test 未读。
- 每个 episode 只有 `actions.jsonl`、`oracle.jsonl`、`scene.json`、`episode_manifest.json`；**0 个 `rgb_*.png`**；总计约 40 MB。
- `collection_manifest.json` 记 600 集成功 / 24,000 步；历史 worklog 说 `test/200207` 因 SAFE+碰撞被隔离到 `t5-full-1155-quarantine/test/200207`，所以 599 是清理后的数据集。当前盘上未找到 quarantine 目录，也未找到历史文档提到的 `t6-full-1640/ds/dataset.uavr` 打包产物。
- 历史文档（只读副本）：
  - `/root/rivermind-data/uav_rgb/exp-vln-fork-region-20261127/source/docs/experiments/2026-10-30-t5-scaleup.md`
  - `/root/rivermind-data/uav_rgb/exp-vln-fork-region-20261127/source/docs/worklog/2026-10-30-1650-t5-audit-fixes.md`

---

## 2. 链路 B：SAGE-3D 3DGS 原始采集（`exp-m3-retrain.../collect_{train,val}`）

### 2.1 调用关系

1. 入口：
   - `sim/3dgs/run_vln.py --collect`：`run_scene()`（`sim/3dgs/run_vln.py:466`）在 :651 调 `collect_3dgs.run_episode(...)`；
   - 或直接 `sim/3dgs/collect_3dgs.py` 的 `main()`（:806）→ `run_episode()`（:415）。
2. `run_episode()` 的循环（`sim/3dgs/collect_3dgs.py:507–651`）：
   1. `renderer.render_view(dyn.camera_viewmat(...))` 在当前 `dyn.t` 渲染 RGB+depth（:508–516）；相机含 `e1_mini.json` 的 mount xyz/pitch 与机体 roll/pitch。
   2. `t_rgb = dyn.t`（:516）；写 `rgb_%05d.png`（:520–521）和可选 depth npy。
   3. `policy(rgb, depth, dyn)` 出动作（:530）；显式 STOP 时强制 `SAFE_NEUTRAL`（:531–537）。
   4. 记录动作前状态 `x0,y0,yaw0,z0`（:543–544）。
   5. `state = dyn.step(action, hold_s)`（:546）——`CfSitlDynamics.step()` 在 `sim/3dgs/dynamics.py:254–290` 以 1 kHz 锁步推进；`trace` 每 0.1 s 写一条。
   6. 碰撞沿整段位移扫掠（:551）；`dyaw` 用 `(yaw-yaw0+180)%360-180` 环绕（:558）。
   7. `ts0 = t_rgb`、`ts1 = state["t"]`（:569–570）。
   8. actions 行（:573–606）：`timestamp_ns=ts0`、`rgb_ts=ts0`、`pose_ts=ts0`、`pose_before={x0,y0,z0}`、`yaw_before`、`action_expert`、`action_executed`、`stop_requested`、`stop_expert`、`frame=rgb_%05d.png`、`collision`、`displacement_m`（2D）、`dyaw_deg`、`sim_dt=hold_s`、`pose_gt={after}`。
   9. `oracle` 行（:607–614）：`timestamp_ns=ts1`、`pose_gt=after`、`action_start_ns=ts0`、`action_end_ns=ts1`。
   10. `stop_on_request` 且 `stop_requested`：先写完该行，再 `break`（:633–637）。因此 STOP 正例在**最后一帧**，该帧动作是 `SAFE_NEUTRAL`；该行动作窗口执行完后整集结束。
   11. `finally` 写 actions/oracle/trace/manifest（:656–660）。
3. manifest（:656–800）写 `vln`、`route`、`camera`（fx/fy/cx/cy/640）、`teacher/planner`、`hold_s=0.5`、`window_from=render_observation`、`stop_on_request`、`num_steps` 等。
4. 源数据版本：`exp-m3-retrain-20261202/code_commit.txt = 577795dd1031dd942d3d7b9c23f59b33b6ad363f`；该提交的 `sim/3dgs/collect_3dgs.py` SHA-256 与当前 HEAD 文件相同（`d4b4818f...`）。

### 2.2 时间索引与坐标系

- 坐标：SAGE 场景 nav frame（`scene["nav_to_world"]` 转 world）；教师/动作在 nav 系 x/y/yaw；相机在机体系带 mount；动作表 0=SAFE,1=FORWARD,2=YAW_LEFT,3=YAW_RIGHT。
- 每集仿真时钟 `t=0` 为 READY（起飞段不计入 episode）；hold=0.5 s。
- 第 i 步：
  - 图像在 `t_i` 渲染，`pose_before` 也是 `t_i`；
  - 动作在 `[t_i, t_i+0.5]` 执行；
  - `oracle.pose_gt` 是 `t_i+0.5` 的位姿；
  - 第 i+1 步 `action_start = t_i+0.5`，窗口首尾相接，无重叠。
- STOP：最后一帧 `t_N` 的图像 + `stop_requested=true` + `action_executed=SAFE`；`[t_N, t_N+0.5]` 执行 SAFE 后结束。

---

## 3. 链路 B2：`tools/rerender_640.py` 640 重渲染

### 3.1 调用关系

1. `main()`（`tools/rerender_640.py:770`）→ `discover_episodes()`（:290）递归找 `episode_manifest.json`；每个 episode：
   - `load_episode()`（:184）：校验 manifest schema、`dynamics_backend=cf_sitl`、源相机 <640、`num_steps`=actions 行数、每行 `step=0..N-1`、`action_executed` 合法、`pose_before` x/y/z、源 PNG 数量/尺寸=320×240。
   - `rerender_episode()`（:473）：
     - `scene_mod.load_scene()` + `apply_route(man["route"]["index"])`；
     - `_check_spawn()` 要求 replay reset 后起点与 `actions[0].pose_before` 一致；
     - 循环 i：`dyn.camera_viewmat()` 渲染 640，写 `rgb_%05d.png % i`；然后 `dyn.step(action_executed, hold_s)`（:539–555）；
     - 每步把 replay 的 `render_pose`、`pose_after` 与源 `oracle.pose_gt` 比较，写 `replay_report.json` 的 `oracle_dev`。
   - `build_actions()`（:334）：`out = dict(row)` 保留源标签/stop/时间戳，只替换 `frame`、`rgb_ok`、`render_ms`、`pose_before`、`yaw_before`、`pose_gt`、`depth_file`。
   - `build_oracle()`（:352）：保留源时间戳，替换 `pose_gt`。
   - `build_manifest()`（:363）：复制源 manifest，替换 `camera`/`renderer`/`performance`，加 `rerender`；`save_depth=False` 时 `depth_ref/depth_format=null`。
2. 结果：90/90 成功，8,941 帧，`replay_faithful=true`，所有 `max_oracle_pos_dev_m=0.0`、`max_oracle_yaw_dev_deg=0.0`、`max_trace_pos_dev_m=0.0`。

### 3.2 关键性质（代码层）

- 索引 i：源 `actions[i]` → 输出 `actions[i]`，输出帧 `rgb_i` 是 replay 在 `pose_before_i` 渲染的；没有按时间重排。
- 时间戳：`rgb_ts/pose_ts/timestamp_ns/action_start_ns/action_end_ns` **原样复制源**，不是重渲染墙钟时间。
- 标签：`action_expert/action_executed/stop_requested/stop_expert/bearing_bin/near_goal/collision` 原样复制。
- 位姿：输出 `pose_before/pose_gt` 是 replay 值；本次 90 集与源码逐位相同（max dev = 0.0）。
- 深度：输出没有 depth（`SAVE_DEPTH=0`），manifest `depth_ref=null`；源有 8,941 个 `depth_*.npy`。
- `frame_quality`：`build_actions()` 没有重算，仍是 320 源帧的 `lapvar/hole_frac/low`；640 帧的清晰度分布不同（见异常索引）。

---

## 4. 链路 B3：Direct VLN 训练读取与切片

### 4.1 实际读取链

1. `proto/train_direct_vln.py:main()` → `run_train()`（:890）。
2. `scan_episodes(root, expected_split)`（:184）：
   - glob `<root>/*/*/episode_manifest.json`（**scene/route-instruction 两层**；:189–190）；
   - 要求 `manifest.split` 匹配、`camera.width==camera.height==640`、`vln.text` 非空（:196–205）；
   - 逐行读 `actions.jsonl`，`num_steps` 必须等于行数（:211–213）；
   - `frames.append(row["frame"])`，`actions.append(row["action_expert"])`，`stops.append(1.0 if row["stop_requested"] else 0.0)`（:214–225）。
3. `load_frames()`（:288）：用 PIL 解码所有 `frame`，要求 640×640，返回 `uint8 [n,3,640,640]` 常驻内存。
4. `build_clip_index()`（:314）：`clip_len=16, stride=8`；`length<=16` 用 `[0]`，否则 `range(0,L-15,8)` 并补最后一个 `L-16`。
5. `collate_clips()`（:329）：`indices=[min(start+offset,L-1)]`；`valid=[start+offset<L]`；`frames/actions/stops` 按 indices 取；`tokens` 为指令 id。
6. `DirectVLN.forward()`（`proto/direct_vln.py:275–310`）：
   - 冻结 DINO 编码每帧 → 语言融合 → `self.temporal = nn.GRU(...)`（:299）；
   - `action_logits=self.action_head(temporal)`、`stop_logit=self.stop_head(temporal)`（:301–302）；
   - GRU 未设置 `bidirectional=True`，`t` 时刻输出只依赖 `0..t`。
7. loss：`loss_parts()`（:350）用 `batch["valid"]` 展平后选有效位，padding 不参与动作/STOP loss。

### 4.2 它不是 `preprocess` 的下游

`proto/train_direct_vln.py` 全文没有 `preprocess`、`dataset.uavr`、`read_dataset` 的引用；它直接读原始 episode 目录。`tools/preprocess.py` 是另一条分支：
`load_episode()`（:513）→ `scan()`（:932）→ `write_dataset()`（:1274）写 `dataset.uavr`，供 C++/`train.py` 的 uavr 读端使用。两条分支的标签来源相同（actions.jsonl），但**顺序、过滤、分辨率、样本索引互不影响**。

### 4.3 `preprocess` 若被使用时的行为（本审计实际调用过）

- `load_episode()` 逐行校验 `step` 非负、唯一；按 `step` 排序；`png = rgb_%05d.png % step`；检查 PNG 存在；`label=action_expert`；`stop_target` 优先 `stop_expert`，否则 `stop_requested`；`prev_action` 取上一步 `action_executed`；`sample` 追加顺序即 step 顺序（:826–835）。
- t5-640：90/90 集加载成功，8,941 样本，72 个 stop target，label/step/stop/frame 与 actions 行逐行一致（0 处不一致）。
- t5-full：当前 `preprocess` 先因 `geometry_version=uavrgb.geom.v3` 不在当前族版本列表（`uavrgb.geom.v5` 等）而拒收；加 `allow_frozen=True` 绕过版本门后，因缺 `rgb_00000.png` 拒收。因此 t5-full 在当前工具链中不可打包。

---

## 5. 链路 D：闭环输入（`sim/3dgs/run_vln.py`）

1. `main()` → `run_scene()`（:466）→ 选择策略（teacher/reactive/student/direct_vlm/direct_dino）。
2. 每集：`collect_3dgs.run_episode(...)`（:651–664），与采集共用同一个循环：
   - 当前时刻渲染 RGB → 策略（如果 direct_dino：`DirectDinoEpisodePolicy.__call__`（:112–126）→ `adapter.step(rgb, instruction)`；adapter 维护 `hidden` 跨步因果状态，`reset()` 每集清零）；
   - direct_vlm：`DirectEpisodePolicy.__call__`（:87–109）把历史截到最近 4 帧 `[t-3..t]`，`DirectPolicy.step()` 取 `rgb_history[max(0,t-3):t+1]`，不含未来；
   - 动作 → `dyn.step` → 下一帧。
3. 闭环的 `pose_before/pose_gt/timestamps/stop_requested` 语义与采集一致；不读训练集的图像/标签。
4. `direct_dino` adapter 的运行时输入 allowlist 是 `rgb/instruction/causal_history`，不接收 depth/pose/goal/label。

---

## 6. 时间/坐标总表

| 项 | 链路 A（t5-full） | 链路 B/B2（t5-640） |
| --- | --- | --- |
| 图像时刻 | `rgb_ts`（仿真秒，10 Hz） | `rgb_ts = pose_ts = action_start = i*0.5 s` |
| 动作前位姿 | `pose_before` at `pose_ts`（rgb+4..20 ms） | `pose_before` at `t_i`，与图像同刻 |
| 动作窗口 | `[pose_ts, pose_ts+1.0]`（oracle end−start 1.000–1.020 s） | `[t_i, t_i+0.5]`，首尾相接 |
| 图像与标签 | 图像比标签早 4–20 ms；同一观测 | 图像与动作标签同刻 |
| 动作后位姿 | `oracle.pose_gt` at end，无 yaw | `oracle.pose_gt` at t+0.5，有 yaw_deg |
| 坐标系 | Gazebo nav ENU，yaw 度 CCW | SAGE nav frame，yaw 度 CCW；相机 mount 含 roll/pitch |
| STOP | 无字段，不适用 | 最后一帧 `stop_requested=true`，动作 SAFE |
| 语言 | 无 `vln.text` | manifest `vln.text/key/route_index`，同集 |
| 采集次序 | RGB→depth→pose→label→PNG→hold→pose_after | render→PNG→policy→step→row（图像在动作前） |

---

## 7. 代码版本与文件 SHA（本报告引用）

| 文件 | SHA-256 |
| --- | --- |
| `sim/3dgs/collect_3dgs.py` @HEAD | `d4b4818f060e1e44e12b35377f4b66484f853a0235ec1cfdc62252af17003a31` |
| `sim/tools/collect.py` @HEAD | `b99fc43a9cc63d2cd1c0f09af4ffec8d7dad2b624647e6014d33e2280be5f36c` |
| `sim/tools/collect_parallel.py` @HEAD | `a022e26e9ceac6ced7bbe458d487e10751af5c0bff1cb4daa7bf78c1f73e161a` |
| `tools/preprocess.py` @HEAD | `0f1820ccf890d2ed9f9c7910739c5dbbf4e6215d8dc3dbd049b037068fd03f6c` |
| `tools/rerender_640.py` @HEAD | `3a45b905c7558fae29bc631c06df871795bc86654b7f86e864f9255a3bf49914` |
| `proto/train_direct_vln.py` @HEAD | `f6bbf5926d5deb3b1337dac3b72ec162e40c259a68210df3a8e95d7a40afe186` |
| `proto/direct_vln.py` @HEAD | `688acc39dea52a2439eb772f49e99a54ee08b29770e514a11fa3c5dfec7496fd` |
| `sim/3dgs/run_vln.py` @HEAD | `2fec163136caf46bf18eccb751105adb4c6e500282c244572d64244241834b79` |
| 历史 `sim/tools/teacher.py`（blob `e0cea490`，commit `d8fe092`，v3） | `d60b066af99eaa9faf0d9b013dd96684ca1590b7c985ad245cfafba1e0f40549` |
| `t5-640` 源采集代码 commit | `577795dd1031dd942d3d7b9c23f59b33b6ad363f` |

注：`tools/rerender_640.py`/`proto/train_direct_vln.py` 在 git 历史中并未出现在 `577795d`；重渲染批次的 `NOTES.md` 记录“原样调用，未改源码”，本报告以当前 HEAD 文件为审计对象，并记录 `batch_report.json` 的运行配置。

---

## 8. 复现

```bash
cd /root/claude-code-backup-20261028/audit-2026-12-04-alvln/work/alignment
bash scripts/run_all.sh
```

或分别运行：

```bash
PY=/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python
$PY -I scripts/check_t5_full.py
$PY -I scripts/check_t5_640.py
$PY -I scripts/check_readers.py
$PY -I scripts/merge_outputs.py
```

全部为只用 CPU 的读取/统计；不训练、不加载 DINO 权重、不写数据盘。`run_all.sh` 把日志写到 `logs/`。
