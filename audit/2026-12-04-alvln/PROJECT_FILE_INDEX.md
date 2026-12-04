# PROJECT_FILE_INDEX（证据化审计稿）

- 生成时间：2026-12-04
- 用法：先看 §0 的“5 分钟路径”，再按分类查表。所有路径为绝对路径；版本列写 HEAD/提交/哈希/日期。状态列区分 **活跃**、**历史/只读**、**封存**、**冻结**、**未使用/阻断**。
- 证据标签同 `PROJECT_CONTEXT.md`：**[已核实]**、**[文档声称]**、**[推断]**。

## 0. 5 分钟路径（按问题找文件）

| 想知道 | 先看 |
| --- | --- |
| 主线怎么跑、默认数据/权重 | `/root/claude-code-backup-20261028/code/uav_rgb/train.py` 顶部 `:27-103`；`docs/HANDOFF.md` §6 |
| 闭环任务组/六臂 | `train.py:391-438`；`docs/EVAL_STANDARD.md` §5.7 |
| 动作表/STOP 语义 | `src/include/uavrgb/action.hpp:7-15`；`sim/3dgs/collect_3dgs.py:531-540,628-636`；`sim/3dgs/vln.py:8-10` |
| 学生权重/训练配方 | `$D/exp-s1-dagger-r2-cleanaug-20261123/train_r2_subgoal/model/{ckpt_best.bin,config.json}`；`docs/HANDOFF.md:121` |
| Direct DINO 怎么训 | `proto/train_direct_vln.py:50-71`；v1/v2 `train_config.json` |
| Direct DINO 怎么闭环 | `sim/3dgs/run_vln.py:112-127,624-626,871-900`；`proto/direct_dino_adapter.py` |
| v1/v2/memory/task73 结果 | `$D/exp-direct-dino-v1-20261204-025625/`、`$D/exp-direct-dino-sqrtinv-v2-20261204-155000/`、`$D/exp-memory-ablation-v1-best-20261204-182700/`、`$D/task73-v1-cfsitl-Yqw7XH/` |
| 文档冲突 | `PROJECT_CONTEXT.md` §8；`docs/HANDOFF.md`、`docs/results.md`、`progress.md` 顶部 |
| GitHub 镜像关系 | `tools/git_mirror_alvln.sh`；`../ALVLN/uav_rgb/.mirror_src_commit`；`../ALVLN` git status |
| OpenFly 证据 | `../ALVLN/references/snapshots/OpenFly-Platform.zip`；`$D/exp-full_1019-1117-0828/openfly_v2/`；git 历史 `1da7c96^:tools/train_openfly_subset.py` |
| 封存集 | `$D/t5-full-1155/test/`（只记录元数据）；`$D/3dgs-scenes`/`datasets` 中未找到 840818 |

---

## 1. 入口 / 运行

| 绝对路径 | 版本/哈希 | 用途 | 是否实际使用 | 状态 |
| --- | --- | --- | --- | --- |
| `/root/claude-code-backup-20261028/code/uav_rgb/train.py` | `main@7073ea1`；文件 47,676 B | 主线唯一实验入口：locator / compass / s1_subgoal / s1_direct / g3_vlm；配置区 `:27-103` | 是：主线定位罗盘、学生、VLM 对照 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/proto/train_direct_vln.py` | 当前 sha256 `f6bbf592…`；v1 训练快照 `1d961b13…` | Direct DINO 单阶段训练/overfit/langcheck 入口；`--mode` `:1143` | 是：v1/v2 训练 | 活跃（独立于 `train.py`） |
| `/root/claude-code-backup-20261028/code/uav_rgb/sim/3dgs/run_vln.py` | `main@7073ea1`；sha256 `2fec1631…` | 3DGS VLN 闭环入口；`--policy direct_dino` 在 `:624-626`，门槛 `:871-900` | 是：主线闭环 + task73 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/sim/3dgs/direct_policy.py` | `main@7073ea1`；sha256 `5ef288b9…` | `direct_vlm` 的 JSON 请求/响应、STOP receipt 客户端；`DirectPolicy` | 否：`direct_vlm` 被 `run_vln.py:861-864` fail-closed | 存在但阻断 |
| `/root/claude-code-backup-20261028/code/uav_rgb/sim/3dgs/direct_action_worker.py` | `main@7073ea1`；sha256 `77e84c98…` | 4B VLM（Qwen3VL/UAV-PUR-4B）worker，4 动作 + task_stop | 否：无报告使用；不是 DINO 路径 | 存在但阻断 |
| `/root/claude-code-backup-20261028/code/uav_rgb/tools/check.sh` | `main@7073ea1`；12,893 B | 提交前门禁：C++ 构建、CTest、CF-SITL、Python 测试 | 历史记录 12-02 绿；本轮未跑 | 活跃（未验证当前机） |
| `/root/claude-code-backup-20261028/code/uav_rgb/tools/git_mirror_alvln.sh` | `main@7073ea1`；3,043 B | 把 uav_rgb 提交逐个重放到 `../ALVLN/uav_rgb/` 并 push | 是：12-04 GitHub 已有 `2541d36`/`49393fb` | 活跃；本地 ALVLN 脏时拒绝 |
| `/root/claude-code-backup-20261028/code/uav_rgb/tools/experiment_probe.py` | `main@7073ea1`；9,924 B | `status`/`wait`/`new` 实验探针 | 是：12-02 自动探针 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/tools/closed_loop_report.py` | `main@7073ea1`；11,352 B | 闭环结果出表 + `why` 逐集归因（含同类物体） | 是：所有主表/归因 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/tools/probe_arrival_pr.py` | `main@7073ea1` | E1-a 到达头 PR/阈值探针 | 是：E1-a | 历史/只读 |
| `/root/claude-code-backup-20261028/code/uav_rgb/tools/probe_goal_likelihood.py` | `main@7073ea1` | E1-b 候选似然 AUC 探针 | 是：E1-b | 历史/只读 |
| `/root/claude-code-backup-20261028/code/uav_rgb/tools/probe_topk_coverage.py` | `main@7073ea1` | E1-c top-k 覆盖探针 | 是：E1-c | 历史/只读 |

---

## 2. 配置 / 环境

| 绝对路径 | 版本/哈希 | 用途 | 是否实际使用 | 状态 |
| --- | --- | --- | --- | --- |
| `/root/claude-code-backup-20261028/code/uav_rgb/train.py:27-103` | `7073ea1` | 主线全部默认值：数据根、compass-v4、学生权重、并行度、组/臂 | 是 | 活跃；GPU 默认值 `GPU-4910…` 已失效 |
| `/root/claude-code-backup-20261028/code/uav_rgb/env.sh` | `7073ea1` | `CUDA_HOME=/usr/local/cuda-12.8`、PATH/LD_LIBRARY_PATH；注释仍写 Turing/sm_75 | 是：所有会话 source | 活跃；架构注释过期 |
| `/root/claude-code-backup-20261028/code/uav_rgb/sim/dynamics/e1_mini.json` | schema `e1_mini.v2`；`calibrated=false`；firmware CF-Drone `e7f507f` | 四动作动力学/执行器参数：0.3 m/s、0.6 rad/s、accel 0.7/4.8、tilt 10°、1 ms | 是：CF-SITL 闭环 | 活跃；E3 参数不采纳 |
| `/root/claude-code-backup-20261028/code/uav_rgb/config/uart_protocol.example.json` | `7073ea1`；1,041 B | UART 占位帧协议；`placeholder=true` | 否：未在固件验证，不能真机 | 占位/只读 |
| `/root/claude-code-backup-20261028/code/uav_rgb/proto/train_direct_vln.py:50-71` | 当前 `f6bbf5…` | Direct 训练超参：640、clip 16/8、batch 8、epochs 8、LR 2e-4、max 25 min | 是：v1/v2 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/proto/direct_vln.py:77-115` | `7073ea1`；sha256 `688acc39…` | `DirectVLNConfig` 默认 256 维主干、4 动作、640、32 token | 是：v1/v2/task73 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/sim/3dgs/run_vln.py:776-850` | `7073ea1` | `run_vln` CLI：scene/route-key/policy/grounder/stop-mode/split/skip/limit/hold | 是 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/.venv-tools/bin/python` | 本地环境，不入 Git | numpy/Pillow/cv2；`train.py`/`tools` 解释器 | 是 | 活跃；根盘 979M，勿写 |
| `/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python` | 数据盘环境 | torch/transformers/gsplat/CLIP；闭环与 locator | 是 | 活跃 |
| `/root/rivermind-data/uav_rgb/3dgs-venv/bin/python` | 数据盘环境 | torch 2.7.1/gsplat 1.5.3；渲染/建库/重渲染 | 是 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/build/check/` | 构建产物，不入 Git | C++ `uavrgb_train`/`uavrgb_infer` 与测试 | 是 | 构建产物；根盘紧张 |

---

## 3. 数据 / 建库 / 预处理

| 绝对路径 | 版本/哈希 | 用途 | 是否实际使用 | 状态 |
| --- | --- | --- | --- | --- |
| `/root/claude-code-backup-20261028/code/uav_rgb/tools/make_compass_data.py` | `7073ea1`；13,077 B | 生成场地图像库 + 测地方位标签（compass-v4） | 是：定位罗盘/隐式罗盘 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/tools/rerender_640.py` | `7073ea1`；43,357 B | 把 M3 采集重渲染成 640×640（T05 Direct 数据） | 是：t5-640 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/tools/preprocess.py` | `7073ea1`；111,239 B | 学生训练数据打包（C++ 侧车、条件、STOP、深度） | 是：主线学生 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/tools/make_same_start_pairs.py` | `7073ea1`；12,321 B | 同起点换目标任务对（v2） | 是：`pairs` 组 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/sim/3dgs/collect_3dgs.py` | `7073ea1` | 3DGS 采集/DAgger/rollout；STOP 执行 `:531-540,628-636` | 是：教师/DAgger/闭环 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/sim/tools/collect_parallel.py` | `7073ea1` | 并行采集（t5-full-1155 的 manifest 工具） | 历史：t5-full 599 集 | 历史/只读 |
| `/root/claude-code-backup-20261028/code/uav_rgb/tools/audit_openfly_annotations.py` | **不在工作树**；`git show 1da7c96^:...` | OpenFly 标注审计 | 历史：103,226 条 | 已删，Git 历史可恢复 |
| `/root/claude-code-backup-20261028/code/uav_rgb/tools/train_openfly_subset.py` | **不在工作树**；`1da7c96^` | OpenFly 子集训练（Seq2Seq/CMA） | 历史：内部 OpenFly v2 | 已删，Git 历史可恢复 |
| `/root/claude-code-backup-20261028/code/uav_rgb/tools/eval_openfly_subset.py` | **不在工作树**；`1da7c96^` | OpenFly 子集闭环评测 | 历史 | 已删，Git 历史可恢复 |
| `/root/claude-code-backup-20261028/code/uav_rgb/tools/download_openfly_datagen.py` | **不在工作树**；`1da7c96^` | OpenFly DataGen 下载守护 | 历史 | 已删，Git 历史可恢复 |
| `/root/claude-code-backup-20261028/code/uav_rgb/tools/prepare_openfly_expansion.py` | **不在工作树**；`1da7c96^` | OpenFly 扩量/契约 | 历史 | 已删，Git 历史可恢复 |

---

## 4. 模型 / 训练 / 推理

| 绝对路径 | 版本/哈希 | 用途 | 是否实际使用 | 状态 |
| --- | --- | --- | --- | --- |
| `/root/claude-code-backup-20261028/code/uav_rgb/proto/direct_vln.py` | `7073ea1`；sha256 `688acc39…` | `DirectVLN`：冻结 DINO + 文本 + GRU + 4 动作 + 独立 STOP；`:162-210`；`act` `:313-330` | 是：v1/v2/task73 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/proto/dino_encoder.py` | `7073ea1`；sha256 `50e899b6…` | DINOv3 ViT-B/16 冻结编码器；默认权重 `DEFAULT_WEIGHTS` | 是：Direct | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/proto/direct_dino_adapter.py` | `7073ea1`；sha256 `a4539c3b…` | 单帧因果适配器；只吃 RGB/instruction/hidden；STOP→task_stop | 是：task73 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/proto/direct_dino_route.py` | `7073ea1`；sha256 `4cb4e763…` | 单路线隔离 fixture 校验（源 scene/hash/manifest） | 是：task73 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/proto/locator.py` | `7073ea1`；约 39 行处 `HOLD_S` | 定位罗盘：CLIP 检索、航位推算、目标分类、查测地场 | 是：主线 `locator` 臂 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/proto/compass.py` | `7073ea1` | 隐式罗盘（对照）：CLIP + 小 Transformer 头 | 是：`compass` 模式/对照臂 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/proto/pose_net.py` | `7073ea1` | 32 万参数位姿回归网络（M4-0） | 是：M4-0 离线/闭环实验 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/proto/bearing_net.py` | **main 不存在**；tag `archive/m4-0c-20261130`（`2ec4832`） | M4-0c 方位网络 | 是：M4-0c 实验；已归档 | 归档/只读 |
| `/root/claude-code-backup-20261028/code/uav_rgb/src/` | `7073ea1` | 自研 C++/CUDA 训练器与推理进程 | 是：主线学生 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/src/include/uavrgb/action.hpp` | `7073ea1` | 四动作协议 `SAFE_NEUTRAL/FORWARD_SLOW/YAW_LEFT/YAW_RIGHT`；`kNumActions=4` | 是 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/src/include/uavrgb/vln_head.hpp` | `7073ea1` | 15 维导航条件编码（方位桶 + near + prev action） | 是：学生 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/sim/tools/student.py` | `7073ea1` | C++ 学生适配器；拒绝文本模型（`text_dim>0`） | 是：3DGS 学生 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/sim/3dgs/grounder.py` | `7073ea1` | VLM/lexical/phrase grounder（主线对照） | 是：VLM 线 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/sim/3dgs/geodesic.py` | `7073ea1` | 测地方位场 / 最短路查表 | 是：locator/compass | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/sim/3dgs/planner.py` | `7073ea1` | A* 教师/occ planner | 是：teacher/DAgger | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/sim/3dgs/vln.py` | `7073ea1` | 任务选择、指标、STOP 约定（`:8-10,26`） | 是 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/sim/3dgs/eval_3dgs.py` | `7073ea1` | 3DGS 评测（不带语言，Studio 录像用） | 部分：诊断 | 活跃但已知缺陷 |
| `/root/claude-code-backup-20261028/code/uav_rgb/sim/3dgs/video.py` | `7073ea1` | 四格视频/跟拍/录像 | 是：主表视频 | 活跃；P1 bug 未修 |
| `/root/claude-code-backup-20261028/code/uav_rgb/ui/studio.py` | `7073ea1` | 桌面工作台；训练后录像走 `eval_3dgs`（无指令） | 是：Studio | 活跃；语言飞行页未做 |

---

## 5. 仿真 / 闭环 / 动力学

| 绝对路径 | 版本/哈希 | 用途 | 是否实际使用 | 状态 |
| --- | --- | --- | --- | --- |
| `/root/claude-code-backup-20261028/code/uav_rgb/sim/3dgs/run_vln.py` | `7073ea1`；sha256 `2fec1631…` | VLN 闭环主入口；direct_dino/direct_vlm/student/teacher | 是 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/sim/3dgs/dynamics.py` | `7073ea1` | 两个后端 `cf_blackbox`/`cf_sitl`；1 ms 锁步 | 是 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/sim/cf_sitl/` | `7073ea1` | E1 MINI 固件在环（CF-Drone 原样编入） | 是：所有闭环 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/sim/cf_sitl/exec/executor.c` | `7073ea1` | 执行器斜率限幅 `:199,207`；`forward_accel_mps2`/`yaw_accel_rps2` | 是：E3 | 活跃；E3 不采纳 |
| `/root/claude-code-backup-20261028/code/uav_rgb/sim/cf_sitl/proc/cf_sitl_proc.cpp` | `7073ea1` | 独立进程协议（stdin/stdout JSON 行） | 是 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/sim/3dgs/renderer.py` | `7073ea1` | 3DGS 渲染（gsplat） | 是 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/sim/3dgs/collision.py` | `7073ea1` | 占据代理碰撞 | 是 | 活跃；非接触物理 |
| `/root/claude-code-backup-20261028/code/uav_rgb/sim/3dgs/scene.py` | `7073ea1` | scene.json 加载/相机 | 是 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/sim/3dgs/direct_action_worker.py` | `7073ea1` | VLM worker（Qwen3VL/UAV-PUR-4B）；非 DINO | 否/阻断 | 存在但阻断 |

---

## 6. 实验记录 / 文档

| 绝对路径 | 版本/日期 | 用途 | 是否实际使用 | 状态 |
| --- | --- | --- | --- | --- |
| `/root/claude-code-backup-20261028/code/uav_rgb/README.md` | `7073ea1`；正文“现状 2026-11-30” | 项目入口、目录、快速开始 | 是 | 活跃但过期（未写 12-04 Direct） |
| `/root/claude-code-backup-20261028/code/uav_rgb/CLAUDE.md` | `7073ea1` | AI 助手边界/机器/流程 | 是 | 活跃；GPU/CUDA 段过期 |
| `/root/claude-code-backup-20261028/code/uav_rgb/progress.md` | `7073ea1`；413 行 | 进度流水；12-04 在底部 `:377-413` | 是 | 活跃；最新不在顶部 |
| `/root/claude-code-backup-20261028/code/uav_rgb/GITHUB_RELEASE_NOTES.md` | `7073ea1` | GitHub 发布说明；12-04 两条 | 是 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/docs/HANDOFF.md` | 最后更新 2026-11-30；218 行 | 现状/目录/环境/命令/已知问题 | 是（旧） | 过期；无 12-02/12-04 |
| `/root/claude-code-backup-20261028/code/uav_rgb/docs/HANDOFF_2026-12-02.md` | 2026-12-02；98 行 | 最新交接：holdout/M4-0c/D7/D8/final | 是 | 较新；841012 71–87 有误 |
| `/root/claude-code-backup-20261028/code/uav_rgb/docs/PLAN_2026-11-29_language_student.md` | 2026-11-29；506 行 | 现行计划：语言进机载、M1–M5 | 是 | 活跃（计划） |
| `/root/claude-code-backup-20261028/code/uav_rgb/docs/PLAN_2026-12-02_next.md` | 2026-12-02；287 行 | 执行计划：E0–E6、MHGD、P4 | 是 | 活跃（计划） |
| `/root/claude-code-backup-20261028/code/uav_rgb/docs/EVAL_STANDARD.md` | 548 行；§5.7 | 评测口径：成功、指标、任务组、pairs、final | 是：报数必读 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/docs/results.md` | 814 行；顶部 M3 2026-12-02 | 真实实验数字追加 | 是 | 活跃；**缺 12-04 Direct** |
| `/root/claude-code-backup-20261028/code/uav_rgb/docs/BUGS_2026-12-02.md` | 2026-12-02；62 行 | 三路审计 bug 台账（✅/⬜） | 是 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/docs/REVIEW_2026-12-02_readonly_audit.md` | 2026-12-02 | 只读审计全文 | 是 | 历史/参考 |
| `/root/claude-code-backup-20261028/code/uav_rgb/docs/ROADMAP.md` | `7073ea1` | 阶段目标（SR ≥ 0.50，p < 0.01） | 是 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/docs/AUTO_PROBE.md` | `7073ea1` | 自动探针流程/提示词 | 是 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/docs/ENGINEERING_RULES.md` | `7073ea1` | 工程规则 | 是 | 活跃 |
| `/root/claude-code-backup-20261028/code/uav_rgb/docs/experiments/2026-12-02-e1a-arrival-pr.md` | 2026-12-02；263 行 | E1-a 到达头 PR/阈值 | 是 | 实验记录 |
| `/root/claude-code-backup-20261028/code/uav_rgb/docs/experiments/2026-12-02-e1b-goal-likelihood.md` | 2026-12-02；60 行 | E1-b 候选似然 AUC=0.405 | 是 | 实验记录 |
| `/root/claude-code-backup-20261028/code/uav_rgb/docs/experiments/2026-12-02-e1c-topk-coverage.md` | 2026-12-02；229 行 | E1-c top-k 覆盖，建议 k=3 | 是 | 实验记录 |
| `/root/claude-code-backup-20261028/code/uav_rgb/docs/experiments/2026-12-02-e1-decision.md` | 2026-12-02；51 行 | E1 三探针决策 | 是 | 实验记录 |
| `/root/claude-code-backup-20261028/code/uav_rgb/docs/experiments/2026-12-02-e2-stop-abstain.md` | 2026-12-02；20 行 | E2 三臂全不采纳 | 是 | 实验记录 |
| `/root/claude-code-backup-20261028/code/uav_rgb/docs/experiments/2026-12-02-m3-retrain.md` | 2026-12-02 | M3 重训/验收退步 | 是 | 实验记录 |
| `/root/claude-code-backup-20261028/code/uav_rgb/docs/experiments/2026-11-29-locator.md` | 2026-11-29 | 定位罗盘主记录 | 是 | 历史/参考 |
| `/root/claude-code-backup-20261028/code/uav_rgb/docs/experiments/2026-11-30-bearing-net-m4-0c.md` | 2026-11-30 | M4-0c 方位网络 | 是 | 实验记录 |
| `/root/claude-code-backup-20261028/code/uav_rgb/docs/worklog/2026-12-04-1221-direct-v1.md` | 2026-12-04；10 行 | v1 发布记录/门禁超时 | 是 | 历史 |
| `/root/claude-code-backup-20261028/code/uav_rgb/docs/worklog/2026-12-04-1912-direct-v1-v2-memory-closure.md` | 2026-12-04；101 行 | v1/v2/memory/task73 证据边界（最详细） | 是 | 历史/关键 |
| `/root/claude-code-backup-20261028/code/uav_rgb/docs/worklog/2026-12-02-*.md` | 2026-12-02 | 12-02 审计/实验/收口过程 | 是 | 历史 |

---

## 7. 数据根 / 权重 / 场景（`$D=/root/rivermind-data/uav_rgb`）

| 绝对路径 | 版本/哈希/规模 | 用途 | 是否实际使用 | 状态 |
| --- | --- | --- | --- | --- |
| `/root/rivermind-data/uav_rgb/exp-s1-dagger-r2-cleanaug-20261123/train_r2_subgoal/model/ckpt_best.bin` | 549,953 B；sha256 `513e95a7…`；config `text_dim=0`、`stop_head=true`、`max_updates=8375` | 主线学生权重（checkpoint v9 文档声称） | 是：闭环 `student`/`locator` | 活跃/只读 |
| `/root/rivermind-data/uav_rgb/exp-direct-dino-v1-20261204-025625/best.pt` | 4,393,059 B；sha256 `0cea7cf6…`；DONE rc=0 | Direct v1 / task73 权重 | 是 | 只读证据 |
| `/root/rivermind-data/uav_rgb/exp-direct-dino-v1-20261204-025625/last.pt` | sha256 `d18a0d93…`（train_config） | v1 末轮 | 否：best 为主 | 只读 |
| `/root/rivermind-data/uav_rgb/exp-direct-dino-v1-20261204-025625/overfit/checkpoint.pt` | sha256 `7c25e4d6…`；passed=false | v1 小样本过拟合门槛 | 是：门槛检查 | 只读 |
| `/root/rivermind-data/uav_rgb/exp-direct-dino-v1-20261204-025625/{train_config,run_summary,val_metrics,language_check}.json` | 03:26 完成 | v1 配置/指标/语言干预 | 是 | 只读 |
| `/root/rivermind-data/uav_rgb/exp-direct-dino-sqrtinv-v2-20261204-155000/best.pt` | 4,393,123 B；sha256 `0a6629a9…`；DONE rc=0 | Direct v2 权重（sqrt_inverse） | 是：离线 | 只读；仿真入口不授权 |
| `/root/rivermind-data/uav_rgb/exp-direct-dino-sqrtinv-v2-20261204-155000/{train_config,run_summary,val_metrics,language_check}.json` | 16:12 完成 | v2 配置/指标 | 是 | 只读 |
| `/root/rivermind-data/uav_rgb/exp-memory-ablation-v1-best-20261204-182700/` | config/results/DONE；14 行 episodes；1,019 帧 | 冻结 v1 的 reset16 vs carry_episode | 是 | 只读 |
| `/root/rivermind-data/uav_rgb/task73-v1-cfsitl-Yqw7XH/` | vln_eval `be096850…`、actions `eb534b75…`、trace `461879e2…`、WORKLOG `940eba61…` | 1 集 task73 闭环失败 | 是 | 只读证据；视频本地 |
| `/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/` | 3.1G；75+15 集；8,941 帧；`batch_report.json`/`NOTES.md` | Direct v1/v2 数据 | 是 | 只读 |
| `/root/rivermind-data/uav_rgb/exp-m3-retrain-20261202/` | 12-02 采集/重训 | M3 教师/DAgger/学生 | 是 | 只读 |
| `/root/rivermind-data/uav_rgb/exp-locator-holdout-seed{0,1,2}-20261130/` | 3 种子 ×6 臂×60 集 | 主线 holdout 0.439 | 是 | 只读 |
| `/root/rivermind-data/uav_rgb/exp-locator-dense-seed{0,1,2}-20261130/` | 3 种子 ×6 臂×153 集 | 主线 fresh/seen_test/pairs | 是 | 只读 |
| `/root/rivermind-data/uav_rgb/exp-m4-0c-bearing-net-20261130/` | 离线表/闭环表/nets | M4-0c 方位网络 | 是 | 只读 |
| `/root/rivermind-data/uav_rgb/exp-m4-0-pose-net-20261129/` | 位姿网络权重 | M4-0 位姿回归 | 是 | 只读 |
| `/root/rivermind-data/uav_rgb/datasets/compass-v4/` | 7 场景；840139 78,000、839992 34,000、841150 33,000、841012 24,000；其余 24,000/软链 v3 | 定位罗盘图像库 | 是 | 活跃/只读 |
| `/root/rivermind-data/uav_rgb/datasets/same-start-pairs-v2/` | 4 场景 ×10 对 | `pairs` 组 | 是 | 活跃/只读 |
| `/root/rivermind-data/uav_rgb/3dgs-scenes/sage3d_{839934,839992,840139,840865,841012,841150,841980}/` | 8.4G | 3DGS 场景/PLY/scene.json | 是 | 活跃/只读 |
| `/root/rivermind-data/uav_rgb/t5-full-1155/` | 599 集 = train 463 / val 70 / test 66；23,960 步；audit 全 PASS | 旧并行采集数据（manifest 显示 `sim/worlds/uav_rgb.sdf`；用途未在活文档说明） | 历史 | **test 封存；只读元数据** |
| `/root/rivermind-data/uav_rgb/downloads/AerialVLN/` | 39G；test.json 3.5 MB；val_seen 37.6 MB；val_unseen 49.0 MB | AerialVLN 外部数据（geoecpt 用） | 部分 | 外部/只读；test 未打开 |
| `/root/rivermind-data/uav_rgb/pubdata/sage3d/` | 348M | SAGE-3D 原始 vln/usdz/collision/labels | 是：场景导入 | 只读 |
| `/root/rivermind-data/uav_rgb/baselines/clip-vit-base-patch32/` | CLIP 权重；`baselines/` 根共 2.8G | CLIP 权重（定位罗盘） | 是 | 只读 |
| `/root/rivermind-data/DINOv3_weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` | sha256 `73cec8be…`；85,660,416 参数 | Direct DINO 冻结主干 | 是 | 只读 |
| `/root/rivermind-fs/data/Drone-PUR/models/UAV-PUR-4B` | 只读挂载 | 4B VLM 基线/grounder | 是：VLM 对照 | **只读；禁止写** |
| `/root/rivermind-data/uav_rgb/exp-full_1019-1117-0828/openfly_v2/` | 10 个 closedloop run + `official_seen_tasks_bound.json` | 内部 OpenFly v2 CMA 实验输出 | 历史 | 只读证据 |
| `/root/rivermind-data/uav_rgb/archive/geoecpt-vln-20261202/` | `code-with-git.tar.gz` 2.5 MB + 清单 | geoecpt 归档 | 历史 | 只读归档 |

---

## 8. 外部参考 / 归档 / 只读

| 绝对路径 | 版本/哈希 | 用途 | 是否实际使用 | 状态 |
| --- | --- | --- | --- | --- |
| `/root/claude-code-backup-20261028/code/ALVLN/` | `main@59205e5`（本地）；远端 `49393fb` | GitHub 镜像外层 + 冻结 TinyAerialVLN V8 | 镜像 | 本地克隆过期/脏 |
| `/root/claude-code-backup-20261028/code/ALVLN/uav_rgb/` | 对应 `uav_rgb@1d3b4a6`；384 文件 | 主线子树镜像 | 是（发布） | 镜像；比本地 HEAD 落后 3 个 uav_rgb 提交 |
| `/root/claude-code-backup-20261028/code/ALVLN/uav_rgb/.mirror_src_commit` | `1d3b4a6651351f8862255e8d9562595abf44a494` | 上次镜像的 uav_rgb 提交 | 是 | 关键状态文件 |
| `/root/claude-code-backup-20261028/code/ALVLN/references/snapshots/OpenFly-Platform.zip` | 24,499,402 B；sha256 `9b7de3c5…`；upstream `SHAILAB-IPEC/OpenFly-Platform@c075075…` | OpenFly 平台快照 | 未安装/未执行 | 只读参考 |
| `/root/claude-code-backup-20261028/code/ALVLN/references/snapshots/README.md` | `59205e5` | 说明快照“untouched, not executed” | 是 | 只读 |
| `/root/claude-code-backup-20261028/code/ALVLN/references/reviews/` | 多份 md/zip | 独立评审/补丁/复现脚本 | 历史 | 只读 |
| `/root/claude-code-backup-20261028/code/ALVLN/docs/13_PROVENANCE_LICENSE.md` | `59205e5` | OpenFly ICLR 2026 链接、第三方许可 | 是 | 只读 |
| `/root/claude-code-backup-20261028/code/CF-Drone/` | `main@e7f507f`；36 CRLF-only 修改 | ESP32 飞控固件；CF-SITL 原样编入 | 是 | **冻结**；不改 `.ino`/PID |
| `/root/claude-code-backup-20261028/code/geoecpt_vln/` | `main@c9c521c`；41 项未提交 | 独立 AeroBelief 工程；AerialVLN | 否（主线无关） | 待归档/只读 |
| `/root/claude-code-backup-20261028/code/geoecpt_vln/paper/GeoECPT_paper_{en,zh}.tex` | 未跟踪 | GeoECPT 论文草稿 | 历史 | 只读参考 |
| `/root/claude-code-backup-20261028/code/TinyAerialVLN.md` | 2026-11-04；63 KB | 源码审计整合版 | 历史 | 只读 |
| `/root/claude-code-backup-20261028/code/README.md` | 2026-11-29 | 四目录角色说明 | 是 | 只读总览 |

---

## 9. 关键实验目录速查（绝对路径）

| 实验 | 目录 | 关键文件 | 结论/分母 |
| --- | --- | --- | --- |
| Direct v1 | `/root/rivermind-data/uav_rgb/exp-direct-dino-v1-20261204-025625/` | `best.pt`、`train_config.json`、`val_metrics.json`、`overfit/metrics.json`、`DONE` | 544/1,019；STOP 0/13；overfit failed |
| Direct v2 | `/root/rivermind-data/uav_rgb/exp-direct-dino-sqrtinv-v2-20261204-155000/` | `best.pt`、`train_config.json`、`val_metrics.json`、`DONE` | 684/1,019；STOP 0/13；macro-F1 0.3301 |
| memory | `/root/rivermind-data/uav_rgb/exp-memory-ablation-v1-best-20261204-182700/` | `config.json`、`results.json`、`per_step.csv`、`DONE` | reset 543/1,019；carry 571/1,019 |
| task73 | `/root/rivermind-data/uav_rgb/task73-v1-cfsitl-Yqw7XH/` | `episode/vln_eval.json`、`actions.jsonl`、`direct_dino_trace.jsonl`、`WORKLOG.md` | 1 集；75 步；SR 0/1 |
| 主线 holdout | `/root/rivermind-data/uav_rgb/exp-locator-holdout-seed{0,1,2}-20261130/` | `summary.json`、`vln_eval.json`、`episodes.jsonl` | 3 种子 ×60 集；locator 0.439 |
| 主线 dense | `/root/rivermind-data/uav_rgb/exp-locator-dense-seed{0,1,2}-20261130/` | `summary.json`、各臂 `vln_eval.json` | fresh 0.500；pairs 0.492 |
| E2 | `/root/rivermind-data/uav_rgb/exp-e2-seed{0,1,2}-20261202/` | `vln_eval.json`、`table.txt` | 三臂全不采纳 |
| M3 | `/root/rivermind-data/uav_rgb/exp-m3-dev-seed{0,1,2}-20261202/` | `vln_eval.json` | locator 0.444/0.436/0.254 |
| M4-0c | `/root/rivermind-data/uav_rgb/exp-m4-0c-bearing-net-20261130/` | `offline_table.py`、`closed_loop_table.py`、`nets/` | 离线 0.932；闭环 0.306/0.228 |
| T05 640 数据 | `/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/` | `batch_report.json`、`NOTES.md`、`collect_{train,val}/` | 75+15 集；8,941 帧 |
| OpenFly v2 | `/root/rivermind-data/uav_rgb/exp-full_1019-1117-0828/openfly_v2/` | `closedloop/*/summary.json`、`official_seen_tasks_bound.json` | 10 个短 run；非主线口径 |

---

## 10. 封存 / 只读 / 禁止写清单

- `/root/rivermind-data/uav_rgb/t5-full-1155/test/`：**封存测试集**；本轮只列 66 个顶层目录与 `audit.json`/`collection_manifest.json` 元数据，未打开样本。
- `/root/rivermind-data/uav_rgb/downloads/AerialVLN/test.json`：外部测试标注；只记录 3,548,819 B，未打开内容。
- `/root/rivermind-fs/`：inode 满、只读；`UAV-PUR-4B` 权重只读。
- `/root/claude-code-backup-20261028/code/CF-Drone/`：固件冻结；工作区 36 项只是 CRLF，不改内容。
- `/root/claude-code-backup-20261028/code/ALVLN/`：外层 V8 设计包冻结；`uav_rgb/` 镜像不要直接改，走 `tools/git_mirror_alvln.sh`。
- `/root/claude-code-backup-20261028/code/uav_rgb/docs/archive/`：历史文档在 `e868f94`；工作树已删，不要再生成。
- 所有 `$D/exp-*`、`$D/task73-*`、`$D/t5-*`：实验证据，只读；不要覆盖已有目录。
