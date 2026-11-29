# progress.md（新开会话先读这个）

现行计划见 [2026-11-29 计划](docs/PLAN_2026-11-29_language_student.md)，等用户确认后执行。此前的实验顺序见 [论文实验计划](docs/experiments/2026-11-21-vln-paper-plan.md)，早期实现和数据记录见 [交接文档](docs/HANDOFF.md)。

## 2026-11-29 12:20 · 只读审计与新计划（没有改代码）

### 已完成的事项

- 读完语言到动作的主链路、V8 设计文档和 11 月 17 日以来的日志，在工作区实跑了全部测试，复盘了数据盘上的闭环日志。[过程记录](docs/worklog/2026-11-29-1215-readonly-audit-and-plan.md)
- **下面那条 11 月 27 日的补采没有跑完。** 启动 58 秒后 `rc=1`：`tools/design_vln_shared_forks.py:83` 取 `ins_id` 时 `KeyError`（840139 有 13 行墙体终点没有这个键）。没有 `REPORT.md`，不要按「预计 19:19 完成」去找结果。
- `tools/check.sh` 现在是红的：11 月 27 日新增的 9 个 `tools/` 测试和 `test_grounder.py` 的 2 项用了包式导入，按脚本方式跑会 `ModuleNotFoundError`。C++ 42/42 和其余 33 个测试文件通过。
- 离机 VLM 的方位输出在 11 月 23 日之后 95.9% 是「右」（1,395/1,454），11 月 27 日 193/193。离线重测：去掉偏置后三类平均召回 0.39，随机是 0.33。11 月 24 日至 27 日带语言的闭环结论都建立在这个输入上。
- GitHub 等于 HEAD `d4a1c10`。工作区相对 HEAD 有 375 个删除、39 个改动没提交（11 月 17 日的精简清理）。

### 关键决策

- 语言要回到机载小模型里（原始需求）。离机 VLM 每步给方位这条路线降为对照基线。
- 新的监督信号：在 3DGS 场景里对每个终点算最短路代价场，给随机位姿的图像批量打「同图换指令」的方位、到达和进度标签。先用冻结 CLIP 加小头验证学得会（M1），再接闭环（M2），再蒸馏进小模型并做 ECPT 的 B0–B3 对照（M4）。
- 抖动按动作契约处理（加弧线动作和加速度限幅），排在语言闭环之后，待用户拍板。

### 未完成的待办

- 等用户回复计划 §8 的六个问题（语言输入方式、动作契约、Gazebo 线、数据盘清理、`geoecpt_vln`、升降动作）。
- 确认后从 P0 开始：修 `check.sh`、工作区对账并分主题提交、`train.py` 瘦身、删 OpenFly 代码、文档收口、推 GitHub。
- 当前没有后台进程在跑，两张卡空闲。

## 2026-11-27 18:47 · 五房间同图双指令补采已启动

两条旧原句已各重飞 28 步，56 张 RGB、280 条固件遥测与各自历史记录一致。第 26 步去柜旁壁画要前进，去展示架上的饰物要右转。该帧两个局部路标仅一个入画，四个冻结读出都未整对答对，此历史样例单列。正式目标是在 839992、840865 两个开发房间找到至少 10 个不同物理起点，满足两臂实际飞过同一前缀、路标异向且双入画。三个训练房的分母另列。[方法与验收](docs/experiments/2026-11-21-vln-paper-plan.md#11-月-27-日五房间实飞共同分岔)

守护进程于北京时间 18:47:45 启动，父 PID/PGID 均为 `452548`，已确认进入三进程 CPU 筛选，后续渲染与评分绑定物理 GPU0。五房筛选预估 4–12 分钟，最多 54 次单臂仿真预估 8–12 分钟，证据核验、审图和冻结推理约 2–3 分钟。含余量约 16–31 分钟，**预计 19:04–19:19 完成**。实验从干净提交 `88b3e1c` 运行，43 项相关回归通过。主动停止整组用 `kill -- -452548`。

数据根为 `D=/root/rivermind-data/uav_rgb`，本次 `E=$D/exp-vln-shared-prefix-20261127`。在 `$E` 的启动命令为 `setsid nohup bash -c "$(jq -r .shell job.json)" shared-forks "$E" "$D" >> run.log 2>&1 < /dev/null &`。完整参数和环境在 `job.json`，逐臂状态在 `collection.jsonl`。结束时读取 `$E/DONE` 的退出码与 `$E/REPORT.md`，按实际证据填写覆盖和命中数。[运行登记](</root/rivermind-data/uav_rgb/exp-vln-shared-prefix-20261127/job.json>) · [运行日志](</root/rivermind-data/uav_rgb/exp-vln-shared-prefix-20261127/run.log>) · [交接](docs/HANDOFF.md)

## 2026-11-27 傍晚 · 局部方向对照已完成

四房间 1,118 个状态、2,236 个路标与教师动作已逐条重放。三训练房间学习、839992 开发实测：需异向且前／左前／右前可表达的 32 对中，区域＋原句 2 对、整图＋原句 2 对、空句和恒前均 0 对。区域方法两次命中只来自一个起点，未通过闭环条件。当前无运行中实验。下一项是在多个独立起点补实际共享分岔，同时标记目标、参照物与两条局部路标的可见情况。[实验表和接手步骤](docs/experiments/2026-11-21-vln-paper-plan.md#11-月-27-日同图双指令的局部方向) · [同图两种飞行目的](</root/rivermind-data/uav_rgb/exp-vln-fork-bearings-20261127/paired_waypoints.png>)

## 2026-11-27 午间 · 局部路标与分岔标签

两处开发起点各四臂共八集已结束。橱柜、窗户的单帧图文 R2 各右转 125 步，地图教师、真值局部路标和真值终点方位各 2/2 停靠。新问法的严格整对正确为 0/10，首词元事后读数为 1/10。下一项是扩充同图双指令的真实 A* 方位，已有 10 对的原动作都不同，其中只有 2 对确实要求两种不同且可表达的方位。未启动训练。[当前交接](docs/HANDOFF.md) · [逐例和曲线](docs/experiments/2026-11-21-vln-paper-plan.md#11-月-27-日跨房间局部路标复验)

## 2026-11-27 壁灯指令与局部方向

839934 同一起点的 R2，拿真值局部路标时 24 步停靠，只拿终点直线方位时第 3 步碰撞，拿单帧视觉语言方位时 125 步全向右转。单帧和四帧的前八个动作相同，空指令改变了转向。已保存逐步证据与可回放录像。下一轮先检验指令条件下的局部可通行方向，再单独核验正确实例停机。[实验表与复现命令](docs/experiments/2026-11-21-vln-paper-plan.md#11-月-27-日单帧与四帧开发对照)

## 2026-11-24 错停与碰撞复核

整图深度搜索在同组原句和交换指令下碰撞 2/4、正确停靠 0/4。通过首动作遥测核验还原 12 个学生首帧，三种策略共 385 帧均未取得指令目标的可见证据。图库分岔、CLIP 停机及新采集首帧姿态记录见[实验与逐例数据](docs/experiments/2026-11-21-vln-paper-plan.md#同一起点的目标搜索停机与方位)。

新房间 839934 的壁灯/橱柜任务，地图教师成功 2/2，真值路标 R2 为 1/2，语言基线和目标框核验各 0/4。消除转后推定居中后，四次均转圈超时。第一轮冻结特征训练的正确/交换指令动作 F1 为 0.377/0.374，换指令只改变 5/321 个开发预测。[逐项实验与后续训练](docs/experiments/2026-11-21-vln-paper-plan.md)

同种子分岔示教 8 对、16 集已完成，8 对均验证相同画面需要不同专家动作。普通模仿和额外配对损失均在 6 个训练分岔完整答对，开发均为 1/2 对，空指令 0/2 对。[首次分歧记录](/root/rivermind-data/uav_rgb/exp-vln-language-forks-20261124/fork_mask.json) · [训练对照](/root/rivermind-data/uav_rgb/exp-vln-fork-loss-20261124/results.json)

新增 32 对、64 集示教已于 02:21 完成。三种权重按同物理起点、同种子、同预算实飞，新房间的基线、首次分岔监督、沿轨迹监督均为 0/4 正确停靠，碰撞分别为 4、4、3 次，最后一种另有一次超时。沿轨迹监督在新开发的首次分歧完整答对 1/7 对，纯文本最近邻也答对 1/7。两项训练候选均保留在有哈希的实验分支。完整 3DGS CPU 套件共 358 项，356 通过、2 项跳过。正式留出房间 840818 仍封存。[实验结果和图](docs/experiments/2026-11-21-vln-paper-plan.md#同画面换指令训练与真实飞行结果) · [训练源码](https://github.com/xu967/ALVLN/tree/experiment/20261124-language-forks)

停机专项使用 3 个训练房间的 5 个物体拟合、另一开发房间 5 个物体验证。远处误停 3/5→0/5，正确停机 3/5，同图错指令仍误停 1/5。加入裁图自由命名后，三种条件均为 0/5 停机。实验结束时间 03:08 CST，GPU0 上本轮作业已全部退出。[停机实验](docs/experiments/2026-11-21-vln-paper-plan.md#指令条件下的停机对照)

录像修复后，839934 空指令两集均显示未停机、目标不计分。旧字幕分别写成距原目标 4.6 m 和 8.6 m。原句和交换指令的四集均显示碰撞。[逐集复核](/root/rivermind-data/uav_rgb/exp-vln-box-control-839934-20261124/video_score_audit.json)

841980 固定权重的低纹理 STOP 对照已于 01:01:52 CST 以 rc=0 结束，只用物理 GPU0。错误停靠由 1/4 降到 0/4，碰撞由 2/4 升到 3/4，成功仍为 0/4。已按登记淘汰该候选。官方实例标签与代理网格显示原错停的真实出风口受到遮挡。已完成公开目标检测器冻结帧对照，并在新开发房间 839934 冻结同起点目标配对，840818 用于后续留出验证。[论文计划](docs/experiments/2026-11-21-vln-paper-plan.md)

两组制动候选在同两条开发路线上成功均为 0/2，碰撞分别为 1/2、2/2。默认门控 28 集的 1,510 个执行动作与改写记录重放一致，16 次首次碰撞前的最后四窗（含碰撞窗）均无动作改写。[制动与稳定转向诊断](docs/experiments/2026-11-23-brake-stability-diagnostic.md)

## 2026-11-23 最新状态

### SAFE 立即制动配对回放，21:35 CST 启动

- 已登记并在同一批 54 个被深度门控拦下的前进状态上启动 CPU-only 诊断：在每个完全重放的相同固件前缀后立即发 SAFE_NEUTRAL，观察 3.5 秒，并与已登记的“先前进 0.5 秒再 SAFE”逐状态比较。动力学参数、seed、动作窗、场景碰撞网格和停稳定义保持相同。
- 本次不启动训练、不使用 GPU，也不改变当前避障逻辑。只在结果达到预登记的无碰撞、无越界且至少 35/54 于 3.5 秒内停稳条件时，才安排新的闭环开发对照；该局部回放不能替代导航成功验证。
- PID/PGID `795864/795864`，预计约 21:43 CST 完成。日志、PID、完成标记与输出目录为 `/root/rivermind-data/uav_rgb/exp-vln-door-control-20261123/one_window_forward/immediate_safe.{log,pid,DONE}` 与 `immediate_safe_results.json`。主动停止命令 `kill -- -795864`。过程只做一次启动存活检查，等用户询问进度时再读取完成状态。
- 预登记与输入哈希见 [立即制动登记](</root/rivermind-data/uav_rgb/exp-vln-door-control-20261123/one_window_forward/immediate_safe_registration.json>)。

### R2 语言闭环，20:10 CST 启动

在 GPU0 串行启动正确和交换指令两臂。每臂两条 841980 路线，共 4 集，最多 428 个动作，复用 15 份原始运行源码及相同 VLM。推理端只替换兼容的学生权重。上次两臂耗时 234.4、116.9 秒，本次预留 15%，预计约 405 秒、20:17 CST 完成。守护进程 PID/PGID `725767`。运行目录 `/root/rivermind-data/uav_rgb/exp-vln-cf-r2-ts2-ts3-20261123` 包含 `run.log`、`run.pid`、`DONE` 与汇总 `comparison.json`。每臂使用已有 `python -m sim.3dgs.run_vln`，完整 argv 见登记中的 `arms` 字段。需要主动终止时使用 `kill -- -725767`。本段记录启动时状态。[实验登记](</root/rivermind-data/uav_rgb/exp-vln-cf-r2-ts2-ts3-20261123/registration.json>)

### 语言与局控配对结果，11 月 23 日晚

- 840139 已完成四组各两集局控对照。RGB 加 A* 路标为 0/2 成功，黑图和地图教师均为 2/2。保留 RGB 单独旁路深度改写后 2/2 成功、0/2 碰撞。重复偏航候选为 0/2 成功、2/2 碰撞，已淘汰。原句只指定目标物体，示范路径分支仅作诊断。[轨迹与局控结果](docs/experiments/2026-11-21-vln-paper-plan.md)
- 841980 旧权重正确和交换指令四集均超时，428 个动作连续右转。R2 checkpoint 在两条路线 correct/swap 都改变动作，但四次均未到达供给的目标，发生 2 次碰撞和 1 次距离目标 6.638 m 的错误停止。两模型的训练数据、标签和增强不同，结果只能比较策略包。[逐集数据](</root/rivermind-data/uav_rgb/exp-vln-cf-r2-ts2-ts3-20261123/comparison.json>)
- 冻结图像方向提示的水平位置正确 8/10，九宫格适配正确 5/10；缺席误报为 0/5、2/5。指令末端词面修复的冻结正例命中 8/12，26 个起点/参照负例误收 0。它未解释该组四次闭环动作，216 次更新中没有出现居中 final。[帧评分](</root/rivermind-data/uav_rgb/exp-vln-region-probe-20261123/nine_regions/scores.json>) · [词面审计](</root/rivermind-data/uav_rgb/exp-vln-stage0-pairs-20261123/language_gate_audit.json>)
- 默认局控旁路的完整制动诊断发现 4/54 个拦截状态延迟碰撞，15 个状态未确认停稳。保持默认避障和真机 PID。[制动结果](</root/rivermind-data/uav_rgb/exp-vln-door-control-20261123/one_window_forward/braking_results.json>)
- 同画面人工植物实例探针中，上层植物描述未能区分实例 0/2；下层描述能够区分 2/2，方向却为 0/2；画面外的自行车拒答 2/2。两帧来自一条开发轨迹。[逐项评分](</root/rivermind-data/uav_rgb/exp-vln-instance-disambiguation-20261123/scores.json>)

### 阶段 1 门洞对照启动快照，19:34 CST

- 阶段 0 已固定 5 场景、6 对开发任务，完成 96 个双目标计分用例及 CAD 门线核验。带真值局部路标的 R2 学生在 840139 的两条闭环中穿过共同门 2/2，穿过对应示范分支门 0/2，碰撞 1/2、超时 1/2。酒瓶路线执行动作反转 59 次，最后 103 步没有执行前进。[配对与逐集结果](docs/experiments/2026-11-21-vln-paper-plan.md)
- 19:34:44 以原生 `python -m sim.3dgs.run_vln` 在物理 GPU0 串行启动直线方位、局部路标加黑图、地图教师三臂。每臂 2 集，最多 436 个动作；基准臂 333 个动作耗时 81.3 秒，预计整组 255–370 秒，约 19:39–19:41 完成。准确 argv 写入 [comparisons.json](</root/rivermind-data/uav_rgb/exp-vln-door-control-20261123/comparisons.json>)。PID/PGID 为 681564；运行期间可用 `kill -- -681564` 停止本组。运行目录为 `/root/rivermind-data/uav_rgb/exp-vln-door-control-20261123/comparisons/`，其中 run.log、run.pid、DONE、results.json 分别记录日志、进程、退出码和逐臂结果。此条记录的是启动检查。

### 更新 18:33 CST

- `run_vln.py` 反事实配对和评分修复已提交为 `0be72eff`，并推送到 ALVLN 镜像提交 `c35777b`。项目 `3dgs-venv` 中 `test_vln` 与 `test_grounder` 共 98 项通过。
- GPU0-only correct/swap 开发闭环于 18:32:45 CST 启动，PID/PGID `632501`，预计 18:39 CST 完成。两条任务来自 `sage3d_841980/ts_2`、`ts_3`，同起点、同 `test_Scene_Unseen` split、同句式，各 107 步。启动检查只确认一次，结果尚未读取。实验目录为 `/root/rivermind-data/uav_rgb/exp-vln-cf-pair-ts2-ts3-20261123/`。
- 该 checkpoint 的 `text_dim=0`，实验测量冻结 VLM Grounder 是否按指令改变学生闭环路线，不测学生网络直接理解原始语言。单场景单 seed 仅为开发诊断，阶段 1、语言/STOP 门禁及正式论文评测仍未通过。没有新训练。
- 详细输入哈希、运行参数和进程信息见[实验清单](</root/rivermind-data/uav_rgb/exp-vln-cf-pair-ts2-ts3-20261123/experiment.json>)。代码修改见提交 `0be72eff`，本轮工作日志见[代码审查与计划工作日志](docs/worklog/2026-11-23-vln-code-audit-and-next-plan.md)。
- 后续 CPU 审查发现 swap 请求没有匹配伙伴时会从 supplied-goal 分母漏计。已修复并补回归测试，`run_vln.py` 的动作和输入逻辑未变。此汇总改动发生在配对任务启动后，两个独立串行臂可能读取不同的报告汇总代码；旧/新源码 SHA 和影响范围已记入实验清单。
- 分母修复提交 `a6892a5` 已推送到 ALVLN 镜像 `127b4f1`。只提交了 `run_vln.py` 汇总 hunk 与新增测试，其他现存测试文件差异仍留在工作区。

### 较早的同日状态快照

- subgoal-bearing 诊断训练已于 15:00 CST 以 `rc=0` 完成，固定 8,375 updates。新旧 R2 配置只在数据包路径与 SHA 不同；best validation macro-F1 为 `0.787543`，checkpoint SHA256 为 `513e95a7a26709ab38a0157453138ea28ef0dac663e8f267919c2c64e397e667`。
- 同一 checkpoint 的 `direct/subgoal` 训练标签 × `direct/subgoal` 在线 bearing 2x2 为 `0/10, 3碰撞`、`0/10, 5碰撞`、`0/10, 10碰撞`、`7/10, 1碰撞+2超时`。7/10 是复用开发路线上的特权局控信号，不是语言导航结果。学生 `text_dim=0`，闭环 `grounder=none`，没有读取英文指令。
- 修复了 VLM 解析器接受截断 STOP JSON、tracker 将任意重复 `reason` 视为同一目标的问题。解析器要求完整 JSON，STOP 还要求标签与当前英文或中文指令的目标短语匹配；目标区域和同类实例区分仍未解决。
- 新版冻结帧探针中 8 个非空输出均为可解析 JSON。near-door 帧的 correct 输出为 `final / near=1 / entrance door`，swap 输出 `subgoal / near=0 / none`。同一帧 bearing 是 `R`，还没有触发 STOP。
- branch 帧经路线参考路径核对仍在共享前缀，correct/swap 都输出 `R` 不能作为语言失败证据。没有启动 G3 闭环或新训练，阶段门禁保持关闭。
- `test_grounder.py` 在系统 Python 和 VLM 环境均为 27/27 通过，`test_vln.py` 在 VLM 环境为 70/70 通过，`py_compile` 和 `git diff --check` 通过。探针只用物理 GPU0，GPU1 未使用。
- 最新实测及后续步骤见 [冻结帧探针](docs/experiments/2026-11-23-vln-grounding-frame-probe.md)、[论文实验计划](docs/experiments/2026-11-21-vln-paper-plan.md) 和 [代码审查过程记录](docs/worklog/2026-11-23-vln-code-audit-and-next-plan.md)。阶段 1 尚未正式通过。

## 2026-11-22 GPU 回归验证

- RTX 2080 Ti 当前可用。`ctest --test-dir build/check --output-on-failure` 全部 `42/42` 通过，耗时 `41.94` 秒；使用现有构建产物，未重编译。
- 没有启动新训练或重复闭环。阶段 1 仍被学生上一动作自回馈导致的持续右转阻塞；修复并通过 CPU 回放前不放行训练和论文正式对照。
- 完整过程见 [GPU 验证记录](docs/worklog/2026-11-22-2147-gpu-validation.md)。

## 2026-11-21 局控闭环与 VLM 冻结帧验证

- 21:09 启动，21:17 完成，PID/PGID 为 `195199`，`DONE rc=0`。同两条开发路线的刹停教师 2/2 成功，三组同权重学生均 0/2，合计 420 步无前进。真值 A* 局部子目标组的实图和黑屏逐步同为右转。
- 固定教师帧改方位的 70 步中只有 1 步改变最高分动作。首帧将上一动作设为右转后，两个首帧的 9 个方位桶均继续右转。局控先解决自回馈转向循环。
- VLM 原始响应里的 `0.0` 触发了旧解析回退。已修复并复放实测响应，恢复沙发方位，近距仍判 0。真实输出、配置和八段对照视频见 [实验记录](docs/results.md#2026-11-21-单目局控配对闭环与-vlm-冻结帧验证)。

## 2026-11-21 论文实验与复现审查

- 11 月 17 日已有两次完整 G3 运行。两次共约 108 分钟，种子和最终参数相同。室内 G0-direct 为 0/10，教师 9/10。G3 在 840865 的 correct/swap 均 0/4，在 841980 为 0/5。后续先用现有权重定位门洞局控与视觉目标确认。
- 当前 G3 由连续两次同名居中的近景观测触发 STOP。预测深度用于避障。下方 11 月 17 日的“几何语义联合判停”是历史方案描述。
- 调整 `train.py` 续跑契约和阶段完成判定，修复多阶段错配指令泄漏。默认批量套件供历史诊断。OpenFly 本地资产已迁出或清理，当前预检会报告缺项。

## 2026-11-17 11:15 三带列池化、深度扇区避障和 G3 阶段路标（历史记录）

### 已完成的事项

- 按用户选定的主推路线完成全部三项核心架构升级，并清理已证伪的 `G2-StopCalib` 死代码（删除 `sim/3dgs/calibrate_vlm_stop.py` 及 `--vlm-stop-probe` 相关分支）：
  1. **C++/CUDA 机载网络解耦与三带列池化瓶颈（`src/include/uavrgb/model*.hpp`、`src/model*.cpp/cu`、`src/infer.cpp`）**：
     - 将分类头前 `64×15×20 = 19,200` 全展平替换为垂直三带（顶梁/平视走廊/低矮家具）× 20 水平方位列均值池化（`3,840 -> 5`），总参数量从 `122,589` 压减至 **`45,789`**（实测 `ds_r0` 首轮验证集 `CE` 从 `0.827` 降至 `0.691`，`Acc` 升至 `73.8%`）。
     - 将 8 带物理深度辅助头 `m.aux` 解耦至 **FiLM 调制前的 `p3`**（实测首两轮验证集深度命中率即从旧版 30 轮的 `31.1%` 升至 `35.3%`），并在 `uavrgb_infer` 在线推理输出 `depth_sectors=[d_left, d_center, d_right]` 与 `near_obs_prob`。
  2. **纯机载预测深度扇区避障门控与短时偏航保持（`sim/tools/student.py`、`sim/3dgs/collect_3dgs.py`）**：
     - `StudentAdapter` 严格只读 RGB 推理返回的预测深度扇区（不读真值深度；`--blind-rgb` 全黑画面自动旁路不伪造转向），当前视预测净空 `< 1.05m` 或 `near_obs_prob >= 0.58` 且未到终点时，覆盖直冲指令转向更开阔侧并保持 2 步偏航滞回。
  3. **G3 层次化阶段路标分解 VLM + 几何语义联合判停（`sim/3dgs/vlm_grounder_worker.py`、`grounder.py`、`run_vln.py`）**：
     - Prompt 升级为 `["C|L|R|N","F|S|N",0|1,"word"]` 并附带零特权历史摘要，跨房间看不见终点时自动寻找门洞/走廊出口（`S=subgoal`，强制禁止停机）；当 `VlmBeliefTracker` 锁定最终目标（`F=final`）且机载预测前视深度 `<= 1.15m` 时联合触发 `STOP`；同时移除 `output_hidden_states=True` 节省约 `1.2 GiB` 显存。
- 更新唯一训练入口 `train.py` 默认预设为 `vln_3dgs`（默认开启 `--augment all --weight-decay 0.0001 --aux-lambda 1.5 --class-weights 1.0,0.75,1.35,1.35`，默认复用已校验的 90 集教师示范加速重训，并新增未见公寓 `841980` 5 集 G3 VLM 闭环录像）。
- 全量门禁真跑通过：CTest `42/42`、`tools/check.sh --python-only` 全绿、真实 `ds_r0` GPU 2 轮冒烟训练 + `uavrgb_infer` 在线 `depth_sectors` 验证全部通过。

### 关键决策

- 训练启动交由用户自行执行（当前另一终端 `YOLOVO` 仍在跑 `train.py p50k`，代码已内置共享显卡自动分层防 OOM，独享或共享均可一键运行）。

### 未完成的待办

- 等用户自跑 `train.py`（默认输出 `/root/rivermind-data/uav_rgb/exp-vln-3dgs-g3-20261117`）完成后，检查新版 `S1-PureDirect` 与 `G3` 在未见公寓 `840865` / `841980` 及户外长航线上的闭环指标与 `52` 段四格视频。

## 2026-11-17 10:25 自跑守护实验 `exp-full_1019-1117-0828` 全套验收、视觉逐帧诊断与下一阶段方向规划（历史记录）

### 已完成的事项

- 核验用户自跑守护实验 `/root/rivermind-data/uav_rgb/exp-full_1019-1117-0828` 已于 `10:12:47 +0800` 正常跑完（`DONE`: `rc=0 elapsed_s=6271.54`；在与 `YOLOVO` 共享单张 RTX 2080 Ti 下全程 `0` OOM、`0` 协议错误、`0` 视频错误，完整产出 `108` 段闭环 MP4 与 `index.html`）。
- 修正 `train.py` 中 OpenFly 碰撞统计对 `"collision_reported"` 的匹配并同步刷新 `summary.json`；抽帧生成三组并排视觉诊断图（`exp-full_1019-1117-0828/diagnostic_snapshots/`）及交互式分析面板 `/root/.cursor/projects/root/canvases/vln-1019-eval-and-roadmap.canvas.tsx`。
- 三大模块实测结论完全闭环：
  1. **`S1-PureDirect`**：去 A* 子目标后 `student_blind_rgb_direct` 从 `0.80` 归零（`80%` 碰撞），真双帧 `student_g0_direct` 室内留出集仅 `SR=0.10`（未见公寓 `841980` `0/5` 全撞）、户外长航线 `0/3` 全撞；`metrics.jsonl` 证实 `Linear(19200->5)` 在第 3 轮后验证损失从 `0.689` 恶化至 `1.703+`，避障左/右转帧有 `44%~51%` 被预测为直飞撞墙。
  2. **`G2-StopCalib`**：冻结 `UAV-PUR-4B` 2566 维线性判停探针验证集 `AUROC=0.4973`（`TP=0, FN=22`），未见公寓 `840865` 同房间可见目标（`tr_86`）能飞至 `1.58m`（`OSR=0.25`）但不停，跨房间目标（`tr_23`、`tr_81`）因缺门洞阶段子目标而失败。
  3. **`OpenFly v2`**：`env18 seen20` 语言模型达 `7/20 (35%), OSR=11/20`（优于 v1 `3/20` 与纯视觉 `5/20`），但全集 `158` 步中有 `110` 步直飞 `9m`、左转仅 `1` 步，且 `env23` 上 `correct` 与 `swap` 均为 `4/4 (100%)`（`ep001` 停在同一坐标 `9.7045m`；另抓出 `env23 ep000` 首帧 `mean=0.0` 未曝光就绪问题）。

### 关键决策

- 不再在冻结航拍 VLM 隐藏层线性探针或无记忆浅层 Flatten CNN 上做无效调参；整理出「3DGS 层次化阶段路标 + 机载深度门控绕障与几何判停」「OpenFly 轻量化语言头 + 扩充转向分叉数据」等明确技术方向，交由用户拍板下一步主攻路线。

### 未完成的待办

- 等用户选定下一阶段主攻方向（3DGS 架构升级 / OpenFly 数据与语言头改造 / 清理遗留 Gazebo 与 UE5 压缩包）后立即编码落地。

## 2026-11-17 08:15 全套实验守护完成（108 段 MP4 落盘）、OpenFly 统计字段修正与自跑指令交付（历史记录）

### 已完成的事项

- 守护进程 `PGID 2645007` 已于 `2026-11-17 08:05:58 +0800` 正常结束（`DONE`: `rc=0 elapsed_s=811.86`，后台已无残留 UE4/训练进程，端口 `41458` 已释放）。
- 全部 **`108` 段闭环 MP4 视频**（`47` 段 3DGS 四格视频 + `61` 段 OpenFly UE4 AirSim `decisions.mp4`）已汇总至 `/root/rivermind-data/uav_rgb/exp-1019-direct-g2calib-openfly-20261117/videos/` 与可点播总览页 `.../index.html`。
- 修正 `train.py` 汇总 OpenFly `eval_openfly_subset.py` 输出 JSON 的字段对齐（`final_goal_distance_m`、`stopped_within_20m_diagnostic`、`within_20m_diagnostic`、`executed_actions`），补充单测 `test_video_gallery_parses_openfly_episode_fields` 并刷新已完成目录的 `summary.json` 与 `index.html`：
  - `env_airsim_18` `seen20`：`v2_cma_rgb_language` 达 `stop<20m = 7/20 (0.35), OSR = 10/20 (0.50), NE = 24.10m`（较 v1 `3/20` 提升）；`v2_cma_rgb_only` 达 `5/20 (0.25), OSR = 9/20 (0.45), NE = 23.54m`。
  - `env_airsim_23` 验证集：`v2_cma_rgb_language` 的 `correct` 与 `swap` 均为 `stop<20m = 4/4 (1.00), NE = 10.36m`（印证 STOP 损失加权改善了停靠率，但错配指令与正确指令得分一致，语言分支仍未产生因果区分）；`v2_cma_rgb_only` 为 `2/4 (0.50)`。
  - `env_airsim_16` 验证集：三臂 `stop<20m = 0/3`，`NE = 34.23~39.77m`。
- 二次深度死代码清理与马尾辫 Skill 升级保持全绿：累计删除 `389` 个死文件（净减 `91,225` 行），唯一入口 `train.py` 支持一键前台或守护运行全部预设模式。

### 关键决策

- 默认实验目录 `exp-1019-direct-g2calib-openfly-20261117` 已写入 `DONE(rc=0)` 防覆盖锁；用户手动重跑时通过传入新的 `UAVRGB_NAME` 隔离每次运行产物，不覆盖既有基线与视频。
- 维持对 VLN 语言模块的实证判断：下一步算法改造聚焦 3DGS 多帧阶段子目标分解 + 机载列池化深度门控避障，以及 OpenFly 扩大分叉路口样本规模并去除随机投影层。

### 未完成的待办

- 用户已于 `08:28` 自跑启动守护实验 `/root/rivermind-data/uav_rgb/exp-full_1019-1117-0828`（真实守护 `PID / PGID = 17087`，停止命令 `kill -- -17087`；已修正 `run.pid` 并在 `train.py` 内置启动自写 `os.getpid()`，同时将 `vlm_grounder_worker.py` 共享显卡分层阈值从 `10200 MiB` 上调至 `12000 MiB` 避免与并发 `YOLOVO` 争抢显存 OOM）；考虑共享 GPU 吞吐折损，预计约 `09:25–09:35` 完成。
- 待用户决定：是否删除未使用的 UE5 CitySample 压缩包释放 `69.45 GiB` 空间，以及是否启动下一代 VLN 模型结构改造。

## 2026-11-17 07:53 二次死代码清零（净减 9.1 万行）、马尾辫 Skill 升级、VLN 语言因果审计与 OpenFly 录像续跑（历史记录）

### 已完成的事项

- 二次深度死代码清理：在早间 `ARCH-LEAN` 基础上继续清除 `tools/`、`sim/3dgs/`、`sim/tools/`、`experiments/`、`config/`、`src/build/` 下全部零调用历史脚本与测试，累计删除 **`389` 个已跟踪死文件、净减少 `91,225` 行代码**（全仓核心 Python/C++ 从 `~15.2 万行` 压至 `6.06 万行`），释放根分区 `31.6 MiB`。
- 升级马尾辫（`ponytail`）Skill 并同步至 `.codex` / `.claude` / `.cc-switch` / `.cursor`（含 `ponytail-audit`、`ponytail-review`）：确立「卫语句早返回、缩进 <=2 层、>=3 分支字典/规则表驱动、替换旧逻辑当场删净死代码」四条铁律，并同步重构 `src/train_main.cpp`（消除 34 连 `else if`）、`io_util.hpp::json_quote`、`sim/3dgs/grounder.py`、`tools/eval_openfly_subset.py` 与 `ui/studio.py`；全量 CTest `42/42`、`cf_sitl` `9/9 + 33/33`、Python/3DGS/OpenFly/UI 单测全绿。
- 完成 `S1-PureDirect` 与 `G2-StopCalib` 实测并产出 **`47` 段 3DGS 四格 MP4 视频**（已生成 `/root/rivermind-data/uav_rgb/exp-1019-direct-g2calib-openfly-20261117/index.html`）：
  - `S1-PureDirect`：剥离 A* 子目标改喂纯直线终点方位后，`student_blind_rgb_direct` 从 `0.80` 归零至 **`SR=0.00`（撞墙率 `80%`）**，真图像 `student_g0_direct` 室内留出集仅 `SR=0.10`（撞墙率 `90%`）、户外长线 `SR=0.00`，确证现有 3 层无记忆小 CNN 不能独立完成复杂跨房间绕障。
  - `G2-StopCalib`：冻结航拍模型 `UAV-PUR-4B` 在室内近/远景上的隐藏层线性探针验证集 `AUROC=0.4851`（无室内尺度线性可分性），出生扫描增强已消除 `zero` 悬停死锁。
- 修复 `train.py` 中 UE4 `--settings` 分词问题并以守护进程续跑最后阶段 OpenFly UE4 三场景闭环录像：
  - `PID / PGID`：`2645007`（停止命令：`kill -- -2645007`）
  - 状态：单次核实已拉起 `env_airsim_16` 并进入 `eval_openfly_subset.py` 录制 `decisions.mp4`，预计 **`08:06` 左右**完成并自动并入 `index.html`。

### 关键决策

- 诚实面对 VLN 语言模块诊断结论：机载 C++ CNN 无语言参数（`text_dim=0`），OpenFly `CMA v2` 在 80 条短路线（788 帧）上 619 万可训参数过拟合（置零语言 `Val Acc 0.605 >` 真语言 `0.570`），`G2` 零样本航拍 VLM 仅在同房间可见目标有效且缺子目标分解与室内距离感知；下一步算法重构须对准这三处真病灶。

### 未完成的待办

- 约 `08:06` 后等用户通知核查 `PGID 2645007` 完成标记 `DONE`，查看合并后的 `105` 段 3DGS + OpenFly 闭环视频并决定下一代 VLN 模型改造方案。

## 2026-11-17 06:38 PLAN §10.19 落地（S1-PureDirect / G2-StopCalib）、全仓死代码清理、唯一 train.py 与全录像守护启动（历史记录）

### 已完成的事项

- 注册专属 Skill `experiment-daemon-eta`（同步写入 `/root/.cursor/skills/`、`/root/.claude/skills/`、`/root/.codex/skills/` 及 `personal-skill` §6.9）：守护进程启动后仅核实一次 `ps` 存活，直接算准预计完成时刻告知用户，严禁反复调用工具轮询检查。
- 任务卡 `ARCH-LEAN` 与全仓死代码大清理：移除 `src/device/*`、`batch_reader*`、`episode.hpp`、`ui/monitor.py`、`ui/trainer_demo.py`、`sim/tools/cf_sil.py`、`rl_teacher/*`、`teacher/*`、`proto/*`、`config/vln/*`、退役教师及 `experiments/` 下全部 22 个历史 `run*` 包装目录，共删除 `292` 个文件、净减少约 `62,228` 行代码；收敛 `src/include/uavrgb/io_util.hpp`、`ui/tail_io.py`、`tools/uavr_io.py`。
- 收敛唯一实验/训练/闭环录像入口 `train.py`（配单测 `tools/test_train_entry.py`）：顶部 `ENV_REGISTRY` 集中管理超参、防拼写错误与防覆盖守卫，统一调度 3DGS 训练/DAgger/闭环、VLM 近距探针校准、多场景 UE4 AirSim 闭环与 `videos/` + `index.html` 全视频展厅。
- 实现 `S1-PureDirect`（`--vln-bearing-source direct` / `--g0-mode direct` + 出生首步扫描增强）与 `G2-StopCalib`（`sim/3dgs/calibrate_vlm_stop.py` 2566 维零特权多模态逻辑回归近距判停探针，硬件级隔离 `840865` / `841980` 及 `test*` split；`VlmBeliefTracker` 增加单次漏检防翻转滞回）。
- 解压验证 UE5 城市场景包：已完整解压 `env_ue_smallcity_default_low_quality.zip` 至 `/root/rivermind-data/uav_rgb/openfly-runtime-ubuntu/envs/ue/smallcity_default_low_quality`（`19 GiB`），核实其余 3 个 UE5 UnrealCV 包受磁盘余量（`82 GiB`）与容器 cgroup 内存上限（`58 GiB`）制约。
- 全量门禁：`bash tools/check.sh` 退出码 `0`（CTest `42/42`、`cf_sitl` `9/9 + 33/33`、`sim/tools`、`tools`、`sim/3dgs`、`ui` 全绿）+ OpenFly `76/76` 全绿。过程记录：`docs/worklog/2026-11-17-0638-s1direct-g2calib-lean-trainpy.md`。
- 已启动全套实验与全量 MP4 录像守护进程：
  - 启动时刻：`2026-11-17 06:36 +0800`
  - 命令：`cd /root/claude-code-backup-20261028/code/uav_rgb && source env.sh && setsid nohup .venv-tools/bin/python train.py >> /root/rivermind-data/uav_rgb/exp-1019-direct-g2calib-openfly-20261117/run.log 2>&1 < /dev/null &`
  - `PID / PGID`：`2562163`（停止命令：`kill -- -2562163`）
  - 日志 / 状态：`/root/rivermind-data/uav_rgb/exp-1019-direct-g2calib-openfly-20261117/run.log`、完成标记 `.../DONE`、视频总览 `.../index.html` 与 `.../videos/`
  - 预计总耗时与完成时刻：约 **50–55 分钟**，预计 **`07:28–07:33`** 完成。

### 关键决策

- 所有训练与闭环实验统一收口至仓库根 `train.py`，禁止再在 `experiments/` 下新建 `run_*.py` 或 `.sh` 包装脚本。
- 默认 `UAVRGB_VIDEOS_PER_SCENE=999`、OpenFly `--record-video` 常开，评测集每集均保存 MP4 视频并汇总到 `<out>/videos/` 与 `<out>/index.html`。
- 守护进程启动后不再轮询日志或阻塞等待，按实测吞吐算好预计完成时间交由用户到点触发进度检查。

### 未完成的待办

- 等用户于 `07:30` 左右通知检查守护进程 `2562163` 进度：读取 `<out>/DONE` 与 `summary.json`，核验全部 MP4 视频，汇总 `S1-PureDirect`、`G2-StopCalib` 与 `OpenFly v2` 多场景闭环结果。
- 待用户决定：OpenFly 6 场景闭环仅使用已解压的 UE4 AirSim 场景（端口 `41458`），是否删除用不到的 UE5 CitySample 压缩包释放 `69.45 GiB` 空间，或扩容容器 cgroup 内存上限（`58 GiB -> 96~128 GiB`）以运行 UE5 大城市场景。

## 2026-11-16 晚间 PLAN §10.18 四卡落地（S1/G2/OF-E1&E2/SCENE-LONG）与数据盘二次清理（历史记录）

### 已完成的事项

- 数据盘 `/root/rivermind-data` 二次深度治理：排除跨项目依赖（`scratch_audit`、`exp-openfly-scene-20261115`、`tmp/agent6-distill` 等）后，安全清理 1,088 个废旧目录/重复物理拷贝/中间轮次权重与 75,819 张未编码历史散帧 PNG；在装入今日全部新增数据与环境后，`/root/rivermind-data` 可用容量提升至 **`101 GiB`**（`/` 可用 `6.6 GiB`；无任何遗留后台进程）。
- 卡 S1（自研 C++/CUDA 15 维动态导航条件 + 第 5 维独立 STOP 头）：扩展 `UAVRAUX1`（`stop_target` + `nav_cond`）、`UAVRCK01 v7`（`aux_sidecar_sha256` + `stop_threshold`）、`model`/`trainer`/`infer` 与 Python 闭环；经 3 个训练公寓示范 + 1 轮 DAgger 训练后，留出测试集（`839992` 未见指令 + `841980` 完全未见公寓）自主 STOP **`SR = 0.70`**（达教师 `v5` `0.90` 的 `77.8%`）、`SPL = 0.587`、`nDTW = 0.444`；零样本迁移至户外 `wanderland_1MlUucug` 街道长航线（含 `52.86m`）达 **`3/3`（`SR = 1.00, SPL = 0.974`）**。
- 卡 G2（零特权视觉语言 Grounder 在线闭环）：搭建 `vlm-venv` 只读加载本地 `UAV-PUR-4B`（支持共享显卡自适应显存分层），实现零特权 `VisualLanguageGrounder` 与防过冲 `VlmBeliefTracker`（消除 1Hz VLM + 10Hz 控制的 `L-L-R-R` 极限环）；未见公寓 `840865` 同起点双目标 12 集 `correct/swap/zero` 全程 `0` 碰撞，`correct` 在 `sofa_1` 纯靠画面与语言飞入目标圈（`OSR = 0.25, NE = 1.19m`），定位出未微调航拍模型在室内近景不输出 `near_goal=1` 的唯一停止瓶颈。
- 卡 SCENE-LONG：拉取转换 6 个 SAGE-3D 二进制 USDC 碰撞网格（开启门洞），可行单段路线从 `249/676 (36.8%)` 解锁至 **`578/676 (85.5%)`**（最长 `35.68m`），生成跨房间 `30–55m` 多阶段航线 `123` 条；`scene_import_wanderland.py` 参数化导入 `1MlUucug`（`15/18`）与 `10nvb`（`13/18`）原生街道语言长航线；`scene_probe_quality.py` 补齐下半幅 `alpha>=0.50`、转向扫视与 `<3` 相机视锥掩码。
- 卡 OF-E1/E2：拉取校验 6 个 AirSim 场景 100 条因果路线（`960` 张组首 PNG，`575 MiB`），补齐 `4/5` 升降 `±3.0m` 原语，按 `<30m` 3D 空间簇隔离划分 `80/20`（跨划分最近距离 `42.79m`）；升级 `uavrgb.openfly_external_bc.v2`（ImageNet 归一化 + 冻结 BERT + 拐点/STOP 权重 + 局部 `PROGRESS_MONITOR` + 因果 `prev_action` 20% dropout），1,200 步训练后验证集 `STOP F1` 从 `0.333` 升至 **`0.650`**（`sequence_parity` 20/20 全同）。
- 全量门禁验证：`bash tools/check.sh` 退出码 `0`（CTest `45/45`、`cf_sitl` `9/9 + 33/33`、`sim/3dgs` 16 套件、OpenFly `76/76`、`ui` 全绿，0 SKIP）。实验与过程记录见 `docs/experiments/2026-11-16-s1-g2-openfly-v2-scenelong.md` 与 `docs/worklog/2026-11-16-2355-s1-g2-openfly-scenelong-and-cleanup.md`。

### 关键决策

- 禁止对刹停教师 `v5` 数据开 `--class-weights auto`：因 `SAFE` 稀少会把 `FORWARD` 权重压至 `0.36`、`YAW` 抬至 `1.72`，导致 `bearing_bin == 0` 内最优分类偏向原地转向；采用无偏置动作 CE + 深度分带辅助头 `--depth-aux` + 1 轮 DAgger 解决。
- 1 Hz VLM 与 10 Hz 机载控制耦合必须在奇数步对前侧扇区 `1/7` 做单步转角回正推算并拦截 `1 <-> 7` 跨中线翻转，否则单步 `17°` 转向保持两步必引发 `34°` 过冲极限环。

### 未完成的待办

- 下一阶段算法迭代（PLAN §10.19）：① 用 SAGE 训练集近景帧微调/线性校准 `UAV-PUR-4B` 的室内 `near_goal` 判停头；② 训练并评测不依赖 A* 子目标的纯直线方位 / VLM 方位反应式避障学生（迫使 `student_blind_rgb` 跌零，证明纯机载视觉绕障）；③ 待用户另一项目的 GPU 训练结束后，在 2–3 个已解压 AirSim 场景上跑 OpenFly `v2` 在线 UE4 闭环评测。
- 待用户确认：是否删除未解压的 4 个 Linux UE 城市场景 zip（`69.45 GiB`）；是否批准执行任务卡 `ARCH-LEAN` 精简约 6,500 行历史零调用代码。

## 2026-11-16 下午 VLN 全仓审计、空间治理、核心能力升级与实测（历史记录）

### 已完成的事项

- 五路并行子代理完成全仓代码、教学文档、Git/GitHub diff、3DGS渲染与长航线、OpenFly评测与开源基线、CF-Drone固件与抖动、磁盘占用的深度审计。
- 磁盘救急与仓库清理：清理Windows专用UE包（36.5GB）、已解压AirSim zip（7.1GB）、`extract-airsim10k`、pip/conda缓存、演练垃圾及旧版非活跃IDE二进制，`/` 可用从674MB恢复至6.6GB，`/root/rivermind-data` 可用从1.5GB恢复至75GB；清理12个干净worktree、65个已合并本地分支与78份零引用旧文档；`main` 快进对齐最新提交，`git_mirror_alvln.sh` 增加防回退祖先校验。
- 代码修复与能力升级：
  - 可视化与防伪门禁：`run_vln` 落地错地标不再覆写 `scene["waypoint"]`，顶视图同时标红圈GT与橙圈预测目标并输出红色 `WRONG GOAL`；面板显示目标距离/方位角/`STOP REQUESTED`；长指令横幅保留首尾目标词；`eval_3dgs --record-video` 在 `cf_sitl` 下输出10FPS四格视频。
  - 公开指标与语言短语落地：`vln.py` 补齐精确 `nDTW / SDTW`、`resample_polyline`、`sage_ref_paths`、`bearing_bin`；`grounder.py` 新增 `RelationPhraseGrounder`（4429句覆盖率 `15.7% -> 24.3%`）。
  - 3DGS渲染与防撞刹停教师 `v5`：`renderer.py`/`scene.py` 支持原生3DGUT（`ut_eval3d`）、`near_plane_m`、`eps2d` 及针状拉丝/半透明大雾团剔除（实测室内外锐度 `+11.6% ~ +23.9%`）；`planner.py` 新增 `uavrgb.teacher_occ.v5`（`--teacher-clearance braking`），16集室内配对碰撞 `6.25% -> 0%`、SR `93.75% -> 100%`、SPL `0.776 -> 0.829`。
  - C++/CUDA修复：`nn_cuda.cu` `sumsq_kernel` 改为确定性顺序归约；`trainer.cpp` 修复 `ckpt_epNN.bin` 分叉续训偷渡未来最佳权重与跨目录契约失步。
- 真机/GPU验证：CTest `44/44 PASS`；`cf_sitl` `9/9 CTest + 33/33 selftest PASS`；`sim/3dgs` 15套件 + 真GPU渲染测试全绿；OpenFly `74/74` 全绿；守护进程 `exp-vln-upgrade-20261116`（PGID 1515438，已正常结束 `DONE rc=0`）完成公开指标补算、渲染对比图、室内防撞配对、同起点双目标语言反事实闭环（`correct` 2/2 vs `swapped` 0/2）及 Wanderland `52.88m` 户外满电长航线闭环（`NE=0.267m, SPL=0.942`）。

### 关键决策

- 保持飞控高层四动作硬边界，不盲改未标定真机固件PID；后续机载端到端通过「地面站1–2Hz零特权VLM Grounder输出方位桶+到达标志 → 机载10Hz双帧CNN-FiLM动态条件输入 + 第5维独立STOP输出头」实现紧耦合闭环（PLAN §10.18 卡S1 + 卡G2）。
- `/root/rivermind-fs` Inode 已 100% 耗尽（`IFree=0`），禁止向其写入新文件。

### 未完成的待办

- 按 PLAN §10.18 依次执行：卡S1（C++动态方位条件与独立STOP头）→ 卡G2（零特权VLM视觉语言Grounder）→ 卡OF-E1/E2（OpenFly 6场景100候选下载校验 + 预训练词嵌入 + 拐点/STOP加权 + 因果 `prev_action`）→ 卡SCENE-LONG（SAGE网格碰撞释放跨房间长航线 + Wanderland全量长航线导入）。
- 待用户拍板：`InteriorGS` HF读取权限、块存储扩容（`+500GB~1TB`）或清理71GB Linux UE大场景zip、`executor.c` 延迟 `position_hold`（`lib32`）、死代码精简清单（约-6,500行）。

## 2026-11-16 OpenFly因果监督与公开架构对照（同日早些时候记录）

- 已按PLAN §10.14–10.17完成causal.v2组首监督、99原图补齐、Seq2Seq/CMA×两模态×三seed共12训练；每组50轮/600更新，来源/公平性/重载均验证。
- v2实跑200回合发现长序列残余下落；v3每步原子重置位姿/速度/加速度，百步门禁及统一seen100回合通过。v3不是物理飞行或官方协议；旧10协议失败保留，12次新碰撞仍计分母。
- seen20任务最终STOP<20：盲1/20，Seq2Seq纯视觉5/20、语言4/20，CMA纯视觉5/20、语言3/20。不能宣称语言算法胜出或榜单排名。
- 74相关工具单测通过，12真权重408帧时序对拍通过；300视频/6690帧全量独立审核。视频入口：/root/rivermind-data/uav_rgb/exp-openfly-optimization-20261116/index.html。
- 下一步先扩大train的因果/动作/STOP覆盖，再做同架构损失单因素对照；100六场景候选只有元数据，未下载/空间分簇/raw校验，不可直接开训。20seen不再调参。计划、结果与过程分别追加在既有PLAN、experiments和worklog。
- 实验已全部结束，本任务UE已关闭、41458释放；现有llama-server和桌面保持运行。
- 本轮不改3DGS/主线四动作/真机PID；以下历史状态不能覆盖本节与现行PLAN。


## 2026-11-14 VLN/3DGS 可靠性增量（本次会话）

- 修复 `tools/scene_import_sage3d.py` 栅格膨胀的边界环绕 bug：不再用 `np.roll` 把边界障碍复制到对侧；新增回归测试。
- 明确 Wanderland USD 碰撞网格与 LiDAR 已在同一坐标系，转换产物记录 `collider_xform_applied=false`，避免重复套用 Collider 旋转。
- `run_vln` 增加受审计的最小语言闭环：`--grounder lexical --catalog` 只读取独立地标目录，拒绝把 `scene.json` 当目录；控制、录像和 target-goal 指标使用目录目标，route waypoint 只作代理诊断，错误落地保留在请求分母。来源哈希不证明标注独立。
- `vln.episode_metrics` 增加动作切换、转向反转和 SAFE 动作窗诊断；SAFE 只表示协议动作，不等价物理停稳。视频 TOP 视图标注 `DIAGNOSTIC/ORACLE`。
- 本轮仍未接语言学生、未把 grounder 接真机、未将 SAGE 指令全部转成可执行操作任务；结果不能称开放自然语言 VLN。
- 实验/数据盘状态、结论边界和下一轮验收见 `docs/experiments/2026-11-14-vln-g1-goal-dataset-followup.md`；当前无活跃任务，正式 G1 因缺独立 catalog 尚未运行。

## VLN §10 继续执行

- B 深度有效率独立门禁、D unsupported 指令拒绝已落实；20 项测试通过。B/C/D 尚未整卡验收，E/F 不提前标完成。
- GitHub 使用 `tools/git_mirror_alvln.sh`，已恢复并推送上一轮提交。


## 2026-11-14 VLN 计划执行增量（最新）

- 新增 YAML profile：`nano_proto_v6` 继续 C++ 对拍线；`base_torch_v1` 是可运行但不导出 C++ 的 Torch-only 较大基线，入口为 `proto/train_base.py`，配置示例在 `config/vln/`。
- 新增 G1 语言落地点 `sim/3dgs/grounder.py` 和端点词汇诊断工具；`run_vln --grounder lexical --catalog` 已接入独立地标目录，仍不接真机/学生。旧端点诊断报告受标注候选泄漏影响，不能当正式 VLN 结果。
- 六个 SAGE 场景路线审计已固定 249 条正式路线、79 条 SAGE 路径不少于 10 m 的候选；OpenFly 已有本地标注 schema 审计，但没有下载约 2.97 TB 全量数据或运行官方远程评测。
- 本次最终验证：CTest 34/34；`proto` 29 项通过、跳过 4；3DGS 77 项通过、跳过 2；审计工具 6 项通过；真实 UAVR 的 nano 配置与 Torch 基线单步 smoke 均退出码 0。过程记录见 `docs/worklog/2026-11-14-1413-vln-plan-implementation.md`，实验数字见 `docs/experiments/2026-11-14-vln-profile-grounder.md`。

## 2026-11-14 VLN 卡 A 与可靠性修复（最新）

- 按计划完成卡 A：显式 `stop_requested` 与安全 SAFE 分开；`run_vln` 默认用 `3dgs.vln.v3`，旧 STOP 规则可用 `--stop-mode legacy-safe` 复现 v2。
- 修正学生入口输入错配（缺语言 token / 纯视觉模型收到无效指令）、3DGS 渲染与碰撞尺度筛选不一致、非法相机刚体变换、cf_sitl 子毫秒窗口被舍零、碰撞录像假成功及末预算步碰撞误标 `completed`。
- 相关 86 项 unittest 通过；真实 renderer/collision GPU 回归 43/43；cf_sitl CTest 9/9、自检 33/33；两集 SAGE 特权 A* 教师冒烟通过。全量 `tools/check.sh` 仍有一个 CUDA CPU 占用阈值失败（43/44），没有放宽门槛。
- 没有训练语言学生或更长场景；词法 grounder 冒烟不等于开放 VLN 完成。按 `docs/PLAN_2026-11-13_vln.md §10` 继续 B/C/D。
- 过程、证据和未做事项追加在 `docs/worklog/2026-11-13-2247-vln-review.md` 与 `docs/experiments/2026-11-13-vln-review.md`。

## 2026-11-13 VLN 第二次复核（历史背景）

- 用户要求重新从无人机视觉语言导航检查需求，三路 agents 并行阅读语言/评测、3DGS/控制、数据/基线，主会话核架构与 Git。
- 已执行本轮可靠性修复：VLN失败分母与诊断数据隔离、航线身份、SPL起点、录像STOP语义与真实时间轴；词法 grounder 仅作为独立目录的 G1 起点，语言学生尚未实现。
- 后续详细任务卡在 `docs/PLAN_2026-11-13_vln.md §10`；先分离STOP，再并行数据覆盖/教师/语言落地，之后才重训条件学生。
- 发现主线的“基线已派出”状态过时：BL2/BL4已有结果，BL3有部分闭环，BL5有离线。见 `docs/reviews/2026-11-13-vln-data-baselines.md`；未合并工作树保护，不能批删。
- 本轮测试、真实GPU运行、指标修正与未通过项见 `docs/experiments/2026-11-13-vln-review.md`；过程见 `docs/worklog/2026-11-13-2247-vln-review.md`。

## 2026-11-13 晚 VLN 纠偏：语言指令 → 飞到目的地并停下（Cursor 会话；本节最新）

先读：计划 `docs/PLAN_2026-11-13_vln.md`（§0 结论、§4 任务卡、§8 待拍板）；实验 `docs/experiments/2026-11-13-vln-m1.md`；
过程 `docs/worklog/2026-11-13-2225-vln-m1.md`。下面第十二阶段的结论仍然成立，主线从「飞不撞」换成「听一句话、飞到那、自己停」。

### 已完成的事项

- 用户指出项目理解偏了：要做的是视觉语言导航。审查结论：各条线都没有语言输入；3DGS 的成功判据不要求停下，
  等于 OSR；SAGE-3D 导入的 4429 句指令没有代码读。
- 代码提交（分支 `cursor/vln-language-goal-5fa5`，快进合入 main 后用 `tools/git_mirror_alvln.sh` 推送）：
  `be5237b` 视频（指令横幅、跟随镜头偏航低通、删重复的 `_read_jsonl`）；
  `b3dfc90` VLN 任务层（`sim/3dgs/vln.py`、`sim/3dgs/run_vln.py`、`run_episode(stop_after_safe=)`、`sim/3dgs/test_vln.py`）。
- M1 实测（6 个 SAGE-3D 室内场景、249 集、cf_sitl）：教师 SR 0.843、SPL 0.677、碰撞 0.149；盲飞 SR 0、OSR 0.241、碰撞 0.964。
  教师 37 次碰撞里 25 次撞在前进后紧接原地转向的那一步（净空检查没算惯性）。产物 `$D/exp-vln-m1-20261113/`。
- 整理：移除 6 个干净且已合并的 worktree（分支保留）；工作区根目录和 `code/` 下的冗余、过时文件移到
  `$D/trash-2026-11-13-vln-cleanup/`（`MANIFEST.txt` 有每项的理由和回滚命令）；`code/README.md` 的上传流程改成现行脚本。

### 下一步

- M2-0 修教师净空（算上刹车距离），然后 M2-1 到 M2-5（计划 §4）。
- 等用户：InteriorGS 权限、加盘、显卡、动作契约（计划 §8）；数据盘旧实验目录和有未提交改动的 worktree 要不要清。

## 2026-11-10 19:03 起 第十二阶段：长程任务、场景复杂化、开源对比（Cursor 会话；主线已由上一节更新）

先读：计划 `docs/PLAN_2026-11-10_phase12.md`（§0 结论、§8 待拍板）；任务卡 `docs/briefs/2026-11-10-phase12-task-cards.md`（给 deepseek 或 Sonnet 5.5 Max）；
公共规则 `docs/briefs/2026-11-10-phase12-common.md`；过程 `docs/worklog/2026-11-10-1903-phase12-long-horizon.md`；报告 `docs/reviews/2026-11-10-phase12/`。
分工（用户要求）：主会话用 Fable 做思考、设计、审 diff、合并；改代码只用 Sonnet 5.5 Max 的 subagent，或者按任务卡交给 deepseek。
放置（用户要求）：代码、测试、实验入口在仓库；数据、权重、实验输出、第三方基线在 `/root/rivermind-data/uav_rgb`（下文 `$D`）。

### 已完成的事项

- 下午三个守护进程全部 `DONE rc=0`。柱阵 60 集终表（走廊口径）：`ckpt_best` 27；只平均 20；只校准 36；平均加校准（calswa）39；
  `ckpt_best` 加护栏 47；calswa 加护栏 50。DAgger 聚合臂 1/20。交付权重定为 calswa，工具 `tools/average_ckpt.py` 已入库。
- 任务难度量化：柱阵教师 32 步、6.83 m、3 次单步转向、绕行比 1.05；失败 60% 在第一排柱。「任务太简单」成立。
- 当晚合入 main 的代码（8 个分支，全部由 Sonnet 5.5 Max 的 subagent 写，主会话审后合并）：`--heading-guard`；长课程 `--task course_base --blocks K`；
  规则层 `sim/tools/rule_policy.py`（v0、v1）与 `--policy rule-oracle`；3DGS 方位护栏 `sim/3dgs/guard.py`；`tools/average_ckpt.py`；
  SAGE-3D / InteriorGS 导入器 `tools/scene_import_sage3d.py`；公开小模型包装器 `sim/tools/baselines/`；A* 栅格缓存。
- 当晚的零训练闭环实验（数字与目录见计划 §1.3）：
  - 3DGS 室外 4 场景：盲飞 0.31，加真值路线护栏 0.89，学生加护栏 0.88，教师 0.83。室外路线考的是「往哪走」。
  - SAGE-3D 室内 5 场景（新接入）：盲飞加路线护栏 0.60（10 m 以上 0.30），教师 0.63（航向容差改 18° 后 0.84）。室内同时考路线与避障。
  - 规则层上限（真值列距离加固定规则）：v0 38/60 判负；v1 57/60、撞柱 0；v1 在 3 块课程上 11/20。
  - 3 块长课程：教师 19/20；学生 calswa 加护栏逐块存活 0.65 / 0.45 / 0.32；无护栏 0.45 / 0.23 / 0.17。
    同一份代码重跑单块柱阵仍是 17/20，下降来自课程本身。
  - 公开小模型零样本（PULP-Dronet v3 两个尺寸、DroNet，各 20 集）：0、1、0、1、0、0，同 seed 的学生加护栏 17/20。只说明域差异，结构对比要看重训臂（W2-4）。
  - 3DGS 教师航向容差按转角步推导（W1-11）：验收室外 119/120、室内 101/120（旧教师 100/120、76/120）。室内剩下的 19 个失败全是撞在前，
    15 个撞在前进与转向互相切换的那一步：教师的前向净空检查是一条零宽射线，看不到切换步的侧向位移与前滑。
  - 动作派发固定时延（W1-0）：代码与测试完成；第一轮标定门没过（L=0.16 与 0.20 都有迟到步）。11-11 离线归因：迟到步慢在每集头几步的 A*；
    K=3 对 K=1 的位移差主要来自连续前进步数的构成，只比巡航步时是 +0.0%。
  - 3DGS 上的规则层上限（K1，11-11 20:05 跑完）：规则 v1 加真值路线方位，室外 117/120 = 0.97，室内 80/120 = 0.67（预注册 0.80 没达到，证伪线 0.70 成立）。
    室内 40 个失败集里 23 个以原地两步循环收尾；列距离换成渲染深度是 0.70，hold 0.5 是 0.54。
- 11-11 21:35 三个分支 `p12-w1-11`、`p12-k1`、`p12-w1-0` 合入 main（`d3fb68d`）。合并后 `check.sh --python-only` 通过（有 SKIP），
  `sim/3dgs` 的 160 项测试、实验目录的 152 项测试全过。三份报告归档在 `docs/reviews/2026-11-10-phase12/{k1,w1-0,w1-11}.md`。
- GitHub：11-10 22:40 推到 ALVLN 镜像（main 64e5be8）；之后的提交见过程文档末尾的最新「更新」一节。
- 11-12 01:44–01:56 第一波 13 张卡加 T1 的第一批合入 main（14 个合并提交，`499bec9` 到 `f39ba81`）：W1-6、W1-1、W1-5、W1-2、W1-4、W1-3、T1、W1-9、W1-7、W1-8、W1-10（代码部分）、K3、W1-12、E2E-0。
  主会话逐个审 diff，冲突四次（解决办法在合并提交的说明里）。合并后 `check.sh --python-only` 在 `f39ba81` 上 rc=0（02:04）。已推 GitHub。
  怎么看 diff：基线标签 `base-20261112`（镜像里 `uav_rgb-base-20261112`），各卡的合并提交与规模在 `docs/reviews/2026-11-12-cross-review/FIXLIST.md` 的「怎么看 diff」一节。
- 11-12 01:40 发现并解除 Gazebo 池的空转：入口照抄了第二轮「容器低于 1.5 核才起跑」的条款，分池并行之后不会满足，池里 00:56 到 01:40 没有 gz 在跑。
  主会话按 PGID 停掉卡住的冒烟，公共规则 §4 加「2026-11-12 01:40 起」（低于 8 核起跑，最多等 10 分钟）。E2E-1 的冒烟 01:50 通过，W1-10 的验收 01:55 起跑。
- E2E-0 可判定性审计的结论：学生驱动的帧上只看画面的列距离，转向帧左右对的比例 0.51；补上已执行的净转向计数 n 是 0.86；补上一步动作没有作用（0.53）；
  再补 180° 宽视场是 0.90（macro-F1 0.78），再补特权量 0.93。三值航向码是 0.80。结果在 `experiments/2026-11-12-decidability-audit/RESULT.md`。
- 11-12 02:15–02:52 第二波六张修复卡（S1a、S1b、W1-13、W1-14、W1-15a、W1-15b）开工，各自已有 2 到 11 个提交。02:52 整机停掉，全部被打断；06:34 与 06:44 容器各启动一次。
  02:52 时各工作树没提交的内容备份在 `$D/tmp/phase12-20261110/main/recover-1112-0700/`。
- 11-12 06:55 卡 T1 第二批（审核 F4、F5 的两个 C++ 测试）合入 main（`b706b2f`）。全量 `check.sh` 在 `b706b2f` 上 rc=0（07:05，CTest 37/37，Python 测试全过）；
  这一次 cf_sitl 段被 SKIP：检查是在游离工作树 `wt/check-main` 里跑的，固件目录的缺省相对路径对不上。`sim/cf_sitl` 自上一次带 cf_sitl 的全量检查（`af5292f`，9/9）以来只改过 README；
  脚本 `$D/tmp/phase12-20261110/main/full_check_1112.sh` 已写死 `CF_DRONE_DIR`，下一次会带上。
- E2E-R1 第一部分（离线，02:22 跑完）：只加余弦学习率（R1）不过线（末 10 轮相邻轮翻转率 0.097，三种子一致率 0.793）；余弦学习率加显式类权重（SAFE 权重 1e-6，R2e / R3e）
  翻转率 0.008 / 0.012、一致率 0.942 / 0.926，过线，而且不靠事后校准。卡里写的 SAFE 权重 0 被训练器拒绝，所以这两个是替代臂。闭环上是否也更好看第二部分。
- E2E-P0（PyTorch 原型线）：前向对拍通过（概率最大差 5.8e-6）；离线重放 2356 步动作序列 0 步不同；训练配方第 1 步 loss 逐位一致，原型导出的权重被 C++ `--eval-only` 读回后混淆矩阵逐格相同。
  验收 (a) 的字面判据没过（val 类 3 召回两个种子各差 1 个样本），但同一条判据套在 C++ 自己的 5 个新种子上也只过 1 个；原型的 24 格指标全部落在 8 个 C++ 种子的最小到最大之间。
  另一个发现：同一个 C++ 二进制、同一份冻结代码、同一个 seed 在 Gazebo 里重跑，动作序列第 3 步就分开。逐步一致在 Gazebo 上做不到，配对比较只能在「集的成败」这一层做。

### 关键决策

- 不换数据集，加层：柱阵留作 T0 回归；自己的长课程（T1）；InteriorGS 加 SAGE-3D 的室内路线与指令（T2–T4）；Wanderland 的 30–75 m 路线。
  城市级航拍基准只引用不跑。任务阶梯 T0–T4 与过关门槛在计划 §2.6。
- 方案在可判定性分解上加一层：指令编译成子目标程序，机载执行器维护航向计数、里程、障碍点记忆，小网络只出图像决定得了的量（计划 §4）。
- 长任务对现在的学生不是「单块成功率连乘」：只在单块柱阵上训练的学生，到 3 块课程里每块通过率从 0.83 掉到 0.65–0.70。
  训练分布要覆盖多块课程与偏离教师航线的状态（任务卡 W2-6）；几何标签只取决于位姿，不需要影子教师。
- Gazebo 评测的每步动作生效时长随策略耗时变（单块 0.871 s，3 块课程第一轮 0.77 s）。当晚用 A* 栅格缓存止血，根治是任务卡 W1-0（派发固定到仿真时延）。
  每个 Gazebo 实验要报时序健康，偏离参照 3% 以上的臂不进主表。
- 半电量起飞一集约 100 步。长课程一律要在满电档上评（任务卡 W1-10）。
- 预注册被证伪照实记，后续版本另起一轮并写明是看过失败之后设计的（规则 v1、长课程第二轮、室内试点的放行都这样做了）。
- 11-11：规则层在室内的缺口在决策逻辑，不在列距离的来源，也不在动作粒度。下一步是规则 v2（任务卡 K3）：候选航向扩到导引方位两侧，
  通道分级，同一位置看过是堵的航向记入禁忌表；v1 的代码不动。先在 3DGS 室内做（一轮约 25 分钟），选定的变体再接回 Gazebo 的长课程。
  主终点放在一批没有被任何规则跑过的留出路线上；K1 的 40 条路线设计时已经看过失败形态，只当次终点。
- 11-11：W1-0 第二轮的位移门用巡航步口径（连续前进第 4 步起，步 3–30）。门检验的是同样运动状态下 K=1 与 K=3 的一步是否相同；
  连续前进步数的构成差是任务的性质，不是协议的混杂。这个口径是看过第一轮数据之后定的，证伪条件起跑前写进了 `run_r2.sh`。
- 11-11：3DGS 数据的几何标签先用占据栅格射线（与碰撞判定一致）。渲染深度在 garden 读到占据栅格里没有的近处障碍，起因没查清之前不当主标签。

- 11-12（用户 11-11 23:46 指示）：交付路线是端到端。部署时只有一个网络，输入是图像、指令 token、由自己已执行动作算出的历史码，输出 4 个动作；
  主表不带航向护栏、路线护栏、规则层。规则层、执行器、子目标程序不再是部署模块，改当上限诊断、训练期教师候选、对照基线。评价、创新点分析与路线 E0–E6 在计划 §10。
- 11-12（用户 01:30 指示：需要优化的代码就优化，用 git 方便 diff）：交叉审核的发现按卡修，一条发现一个提交，说明第一行带发现编号；一张卡一个合并提交；
  基线标签 `base-20261112`。规矩在公共规则 §5 的 11-12 四条。合并由主会话做，冲突的解决写进合并提交的说明。
- 11-12：Gazebo 池的起跑条件是「容器低于 8 核，最多等 10 分钟，到点照起」，时序健康靠每臂的 cgroup 记录与迟到步来报，不靠起跑时的空闲。
  需要独占的只有标定（卡 W1-13）：四把锁同时拿到才起跑，不占着一把等另一把。入口的公共部分收进 `tools/exp_lib.sh`（卡 W1-15a），新入口不再抄 `run_r2.sh`。
- 11-12：教师升到 v7（卡 W1-7 已合并）。新采的数据是 v7 标签，与 v5 的旧数据并集打包会被 `provenance_uniform` 判不一致；E2E-1 用的是现成的 v5 数据，不受影响。
  v7 数据里 SAFE 类为 0，学生保留 4 类输出头不变（真机要用它悬停）；类权重怎么设留给 E3 的卡。
- 11-12：W1-5 的测试 11-11 23:42–23:45 误起过 4 组真实评测，当时第二轮的两个验收臂在跑。不重评：验收数只用于协议内的配对比较，而且协议要按 W1-13 重标定；
  W1-13 用新加的步间停顿统计对这两个臂做一次离线核对，核对结果再定。
- 11-12（同一条指示）：实验分池并行。Gazebo 池（`machine.lock`）、3DGS 池（`gs3d.lock`）、训练池（`train.lock`）各自串行，池间并行；
  `check.sh --python-only` 排 `check.lock`，随时可跑。规矩在公共规则 §4「2026-11-11 23:55 起」。
- 11-12（用户 06:47 指示）：subagent 一律用 Gemini 4 Carbon High（模型名 `gemini-4-carbon-high`）。主会话仍用 Fable 做设计、审 diff、合并。
  新执行者只能靠盘上的东西接手：规矩是公共规则 §8（一卡一个执行者的接手口令、接手核对表、上一任未提交改动的处理、按随时会断来做）；
  给执行者的开场说明在 `$D/tmp/phase12-cards/HANDOFF-<日期>-<时刻>.md`，机器现状与在跑的守护进程变了就另写一份新的。
- 11-12（用户 15:48 指示）：改代码与 subagent 一律用 Sonnet 5.5 Max（模型名 `claude-sonnet-5-5-max`），执行者再派子 agent 也只能用它；上一条 06:47 的 Gemini 作废。
  主会话（Fable）只做设计、审 diff、合并与文档。Gemini 的执行者不能续（续出来仍是原模型），被打断的卡一律新起执行者照公共规则 §8 接手，开场说明是 `$D/tmp/phase12-cards/HANDOFF-1112-1600.md`。
- 11-12（用户 16:22 指示）：加派 agent 调研已经开源的同类工作，在我们的场景里跑对比。立了四张卡（任务卡 4d 一节）：BL1 调研更新、BL2 估计深度加规则、BL3 公开小模型同结构重训、BL4 公开权重在 3DGS 实景上零样本。
  对比实验优先放在 3DGS 实景上（GPU 渲染，一集几秒）；Gazebo 柱阵上的臂排 Gazebo 池的队。评测协议统一成 E2E-1 的那一套，对照臂用 E2E-1 已有的数，不重跑。
- 11-12 15:59（任务卡里那一段的标题写的是 16:05）：E2E-1 的样本外补评（另外 40 个 test 几何，A0、A1、A2 各 3 个训练种子，360 集）的判据 O1、O2、O3 在起跑前写进任务卡并推到镜像（`3ed0b37`）。O1、O2 都成立，M2、M3 才当成已经立住的结论引用。
- 11-12（用户 16:56 指示）：再加派 agent 审核删除多余的结果文件、测试脚本、日志，没有用的都可以删。分工写在清理任务书第 5 节：数据盘上删了找不回，执行者只出清单与脚本，主会话核对后执行；
  git 工作树符合五个条件的由执行者直接移除（分支保留，能恢复）；仓库里的在分支 `p12-cleanup2` 上删，主会话审过再合并。旧 teacher 线的数据与第十二阶段的实验输出这一轮不动。
- 11-12 16:22：数据盘清理第一批由主会话批准并执行：清单里「删」类 230 项中的 225 项，21.7 GiB，数据盘可用从 19 GB 到 40 GB。批准记录与没批准的 5 项在 `$D/tmp/cleanup-20261112/approval_notes_1112.md`。
  「可瘦身」26 项与「问」59 项（`downloads`、`pubdata/extract-airsim10k`、22 个旧工作树等）没动。仓库的清理分支合并时恢复了 8 份（5 份 3DGS 场景说明被数据盘上的场景文件引用；3 份文献调研不属于要删的四类）。
- 11-12 07:00：E2E-P0 的验收 (a) 按分布读法放行 (b)（闭环守护进程带 `ALLOW_OFFLINE_FAIL=1`）。理由见上面「已完成」里 E2E-P0 那一条；这个决定在看到任何原型闭环数据之前做出。
  字面判据（3 个参照种子的范围放宽 0.03）对 33 个样本的类只容得下 1 个样本的差，判据本身立不住，卡的这一条要改写。
- 11-12 07:00：Gazebo 池的先后由排队器定（`$D/tmp/phase12-20261110/main/gz_queue_1112.sh`）：E2E-R1 第二部分 → E2E-1 闭环 → E2E-P0 验收 (b) → W1-10 满电档验收。
  前两个决定端到端线的下一步（训练配方、航向码），后两个是确认性质的。执行者的 Gazebo 冒烟排同一把锁，落在这些实验的间隙里。
- 11-12 07:00：修复卡分两轮交。第一轮只收代码（S1b 不起重定基线，W1-13 不做 `--action-until`）；主会话审完合并后，再用同一个执行者续做第二轮。
  这样每一轮的 diff 小，合并早，再重启时丢的东西少。

### 未完成的待办

- 用户拍板 9 条（计划 §8）。计划 §10.6 的三条用户 11-12 00:30 已定：端到端的输入允许动作历史码；结构探索可以用 PyTorch 做原型（只放 `proto/`，定型后移植到 C++）；交叉审核用 Claude Opus 5.5。排在最前：协议一次性升级（派发固定时延、满电、巡航高度、视场、hold）；InteriorGS / SAGE-3D 的非商业许可；仓库是否搬到 `/root/uav_rgb`。
- 机器状态（11-12 07:00 核实）：容器 11-11 23:13:58 第三次重启；11-12 02:52 整机停掉，06:34:33 与 06:44:31 各启动一次（共五次）。现在 12 核、内存上限 62 GB、有显示服务（`:20`），
  只有一张卡 `GPU-b544b42e-15d3-c9c8-1bdb-4c339775a740`，由 uav_rgb 独占。用 CUDA 的进程带 `CUDA_VISIBLE_DEVICES=GPU-b544b42e-15d3-c9c8-1bdb-4c339775a740`。
  容器重启时主会话没有任何提示，守护进程与 subagent 都会被打断：接手时先 `ps -o lstart= -p 1` 看重启时刻，再对照各输出目录的 `run.pid`。
  当晚的排队规矩在公共规则 §4「2026-11-11 23:15 起」与「23:55 起」两条：Gazebo 实验排 `machine.lock`，3DGS 批量实验排 `gs3d.lock`，训练排 `train.lock`，`check.sh --python-only` 排 `check.lock`。
- **11-12 16:30 的现状（新会话先看这一条；容器再重启时照这里续。下面 07:10 那一条是上午的记录，执行者 id 与守护进程都已过时）**
  - 经过：上一次会话 10:05 前后断开，上午的九个执行者在 10:05 到 10:37 之间先后停下；守护进程各自跑完；容器停过一次，15:44:46 第六次启动。重启后没有任何 uav_rgb 的进程在跑。
    机器：12 核、内存上限 62 GB、根分区可用 2.6 GB、数据盘可用 40 GB（清理之后）。显存 22.5 GB 里 16.2 GB 从 16:20 起被用户另一个项目的本地大模型服务（`llama-server`，进程 106284）占着，利用率 98%，留给我们约 4.6 GB：不要动它。
  - 上午排队的实验全部 `DONE rc=0`（输出目录是冻结的记录，只读）：
    - **E2E-1 闭环（12:17，240 集，迟到与中止都是 0）**：A0 图像加示范 36/60，A1 航向码加示范 56/60，A2 航向码加聚合 56/60，A3 图像加聚合 26/60。预注册的三个主比较都判「预测成立」：
      M1（A2 对 A3）差 +30，p = 1.5e-8；M2（A1 对 A0）越界 0 对 17，成功 56 对 36；M3（A2 对 A0）差 +20。两个航向码臂不带任何护栏都是 56/60，越界 0，高于带护栏的参照 53/60。
      三个训练种子：A1 是 18、19、19，A2 是 18、19、19，A0 是 13、11、12，A3 是 8、8、10。`$D/exp-e2e-heading-code-20261112/summary.md`。按几何聚类的补报、时序健康、样本外补评由收尾的执行者做。
    - E2E-P0 验收 (b)（12:55）：原型 52/60（17、16、19）对第二轮 53/60，差 −1，预注册（相差不超过 6 集）通过。`$D/exp-proto-parity-20261112/step3-closedloop/closedloop.md`。
    - W1-10 满电档验收（13:44）：判决 FAIL。P1 到 P5 过（每步位移 +0.2%、转角 +0.8%、K=1 成功配对 p = 0.727、掉高 0/60、第 1 块通过 36 对 38），P6 没过（K=3 三块全过 50% 档 20/60、满电档 15/60，没到证伪线）。`$D/exp-soc100-parity-20261111/summary.md`。
    - E2E-P1 离线筛选（11:16）：闸门 P1 过；基础结构上学生驱动帧的左右正确率 C0 0.604、三值码 0.871、9 档码 0.919。带 BN 的臂（B1、B2、B3 与胜出结构上的 C 组）是用更正之前的代码跑的，作废，要重训。`$D/exp-proto-p1-20261112/summary.md`。
  - 16:00 之后合进 main 的：卡 W1-13 第二轮 `abad4cf`（上午已交回，主会话在试合并上重跑 15 个受影响的测试文件）；清理分支 `40fd9a3`（合并前的标签 `pre-cleanup-20261112`），随后恢复 8 份 `d33a114`。
  - 在做的执行者（都是 Sonnet 5.5 Max；17:06 起共 14 个；一卡一个；报告在 `$D/tmp/phase12-cards/reports/<卡号小写>.md`；容器再重启就各起一个新的照公共规则 §8 接手，口令换新的）：

    | 卡 | 执行者 id | 分支（工作树目录） | 这一轮做什么 |
    | --- | --- | --- | --- |
    | S1b 第二轮收尾，接着做 RB1 | `b5838a98-4f6d-4ee4-b9e9-055f786811ae` | `p12-s1b2`（已合并）；`p12-rb1`（`wt/p12-s1b`） | **S1b 第二轮 19:05 交回，19:18 合入 main（`f6df670`，镜像 `c1c25c2`）**：碰撞口径 v2 定稿（圆柱与原始体素方块精确相交、无高度余量；规划与出生检查按整集高度包络取层；出生检查加起飞漂移余量 0.105 m）。上一任七个提交的实现没查出错，收尾补了快路径的测试、过时的注释、重判脚本漏的 7 个来源。已录轨迹离线重判 23 个来源与审核 J 的数逐行一致（扫掠教师室内 112/120 在定稿 v2 下 98/120；这是 v1 规划器飞出的轨迹，不是 v2 下的成功率）。主会话另写暴力公式对拍 158,916 次查询，不一致 0。**RB1（19:20 用原 id 交办）**：重定基线的起跑准备：`run.pid` 改成 `stop_daemon.sh` 认的格式、汇总加「起飞漂移超余量」与「第 0 步即碰撞」两列、起跑前等空闲显存、最终代码上的显卡冒烟。交回并合并后由主会话起正式实验（3DGS 池，排在 BL2、BL4 之后） |
    | W1-15c 收尾，接着做 E2E-1b 的前半 | `cd53382c-e5dc-4eb4-8744-bedf8cd26cf4` | `p12-w1-15c`（已合并）；`p12-e2e-1b`（`wt/p12-w1-15b`） | **W1-15c 20:29 交回，20:36 合入 main（`7e143db`，镜像 `11411bc`）**：七条全部提交（流水线在 preflight 拦校准不了的配置、汇总分母按请求集、侧车记条件类型并原子写、校准与选模按权重头的 `drop_collision`、`check_student_cond` 核对权重头里的数据集哈希、训练缺省带 `UAVRGB_CUDA_BLOCKING_SYNC=1`、3DGS 评测命令补参数）；上一任的四处问题用追加提交更正。主会话另写探针：27 个真实权重上三处权重头解析与训练器的 `config.json` 逐个相同，9 个真实交付权重上 `check_student_cond` 判定都对。合并后经 `exp_lib` 起的实验健康摘要写「占配额 x%」（公共规则已补说明）。**E2E-1b 前半（20:42 用原 id 交办，不起 Gazebo）**：`average_ckpt` 加按码校准的选项（δ 只在码 0 上求、只加在码 0 上，码 2、3 的输出逐位不变）；A1、A2 的离线分码表与 `p12-e2e-1` 的表对账；A1c、A2c 闭环的入口与桩演练。实验目录新建 `experiments/2026-11-12-e2e-1b-percode-cal/` |
    | DEP1 收尾，接着做 DEP2 | `2e7070c0-80f1-4a8f-a2d7-d1f061cd094b` | `p12-dep1`（已合并）；`p12-dep2`（`wt/p12-dep1`） | **DEP1 19:03 交回，19:07 合入 main（`3392244`，镜像 `391e479`）**：上一任五个提交保留，收尾补了接收端 uint32 时钟回绕、duration 的三处缺口、三处测试缺口，重写了被删改的协议文档；审核者四个探针全绿，`check.sh --python-only` rc=0。协议全是占位，没碰真实串口。**DEP2（19:08 用原 id 交办）**：第 0 段是 DEP1 留下的三条（上游超时默认值改 1100 ms 与采集端停顿门限对齐、出错退出时尽力补 SAFE、接收端的本地上限）；之后是纯 numpy 的参考前向与 `uavrgb_infer` 逐帧对拍、按 p3 切图的 ONNX 导出加侧车加 20 帧金标、int8 门禁（总一致率 ≥ 99%、转向帧翻转 ≤ 2%）、`check_input_parity.py` 扩到双帧与带条件 |
    | T2a，接着做 T2c | `25cc9fec-d767-4d7f-bbea-dc2adda18326` | `p12-t2a`（已合并）；`p12-t2c`（`wt/p12-pk1`） | **T2a 18:59 交回，19:01 合入 main（`adf4eab`，镜像 `4ba514c`）**：7 个打包测试文件 CPU 508.8 s → 49.4 s，只动测试；82 个旧用例里 81 个断言数相同，22 个变异改前改后都抓到。根因：每个导入 numpy 的进程在 88 核主机上要烧约 1.8 s 的 CPU（BLAS 线程池）。**T2c（19:02 用原 id 交办）**：`tools/check.sh` 设线程上限并同场对比；只测量不改代码地算出 Gazebo 与 3DGS 的每集进程启动能省多少 CPU、数值会不会变、环境变量该设在哪；`test_w113_summaries` 的临时目录清理 |
    | E2E-1 收尾加样本外补评 | `21371144-8418-4d9f-9235-dd54e5918494` | `p12-e2e-1`（没合并） | **19:58 交回第一段（4 个提交）**：样本内 240 集独立对账 90/90 一致；M1、M2、M3 按几何聚类也显著（p = 0.0001、0.0002、0.0010）；9,850 步迟到 0、停顿 0；离线分码表复现了 M-1 的数。样本外的入口、汇总器、硬门在第一个样本外臂起跑之前提交（`bc95c0b`，16:50:27）。**主会话 20:00 试合并：实验目录 12 个测试文件里 2 个红，分支没合**：① `test_oos_preflight` 的 `PAIR_KEYS` 与 main 对不上（W1-10 把 `seeds` 换成了 `requested_seeds`：`seeds` 只含评完的集，重跑过迟到集的臂会被误判）；② `test_prepare_rehearsal::test_sigterm_then_resume` 在机器挤的时候偶发失败（17:49 清理的执行者也遇到一次）。**20:08 用原 id 续派**：合 main、核实 `PAIR_KEYS` 对硬门与汇总器的影响并改、偶发失败找根因并改、五个核对脚本进 `verify/`、`RESULT.md` 里把「δ 取码 0 加到全部帧」与卡 E2E-1b 的「只加在码 0 上」分清；然后等样本外 `DONE`（约 22:15），出 O1、O2、O3 的判定与收尾。主会话定的：E2E-1b 按原设计保留（执行者算的那一种按码校准与全局校准分不开，卡里写的是另一种）；O3 打平时两臂都要达到；O1、O2 落在中间时写「暂不当成已立住的结论引用」 |
    | E2E-P0 收尾 | `f18f9c07-dde6-4a33-b501-ebac1b13b73e` | `p12-e2e-p0` | **18:21 交回，18:27 合入 main（`90d0022`）**。验收 (b) 独立对账 250 项一致：52/60 对 53/60，过门。这个门只能说明没有大于约 0.15 的成功率差。只加了 6 个文档提交，`proto/` 的代码没动 |
    | W1-10 收尾 | `98666047-a421-4ac3-8b72-3b88cf11b93c` | `p12-w1-10` | **17:48 交回，17:50 合入 main（`bfe6e01`）**。独立重算 138 格与汇总一致；判决照写 FAIL。P6 的 15 对 20 统计上检不出（逐集 McNemar p = 0.332，同配置重评 24 集翻 8 集），既不说明满电更差也不说明两档等价。三个处理选项在 `docs/experiments/2026-11-11-soc100-parity.md` 第 10 节，等用户定 |
    | 原型线：E2E-P1 接手与 P1c | `b5e44eaf-7c1c-49c5-8455-58b2652070f7`（16:46 重派；16:10 派的 `7b09c5c1` 启动时就被平台的 HTTP 502 打断，什么都没写） | `p12-e2e-p1b` | P1c 五条（选胜规则、只看码的基线、聚类区间、带步数修正的 EMA、量化门）；带 BN 的臂、A2、C1b 用改好的代码重训（训练池，输出 `$D/exp-proto-p1r-20261112/`） |
    | BL1 开源调研更新 | `35571f83-db34-446a-9812-4454702610ec`（16:46 重派；16:30 派的 `e6f105a3` 被 502 打断） | 无（只读） | **20:34 交回**（报告 `reports/bl1.md`）：核实 73 项工作（54 项是 11-10 清单之外的），能放进我们闭环的 13 项；只核到仓库、许可、权重体积、接口与论文文本，没有实际跑过任何一个。排出接着跑的五项：R1 导航基础模型（GNM、ViNT、NoMaD、MBRA、S2E）零样本；R2 OmniVLA-edge（带指令）；R3 估计深度加 TSDF 地图加动作基元（MonoNav 的做法）；R4 GeoMonoPlan；R5 YOPO 配深度。7B 到 8B 的大模型（NaVILA、Uni-NaVid 等）要 15 GB 以上显存，这一批不下载。主会话的定案与卡 BL5、BL6 写进任务卡 §4d「开源对比第二批」 |
    | BL5 导航基础模型零样本，第一段（20:48 派） | `c8a0059d-6ef8-423b-b193-14827a6028ec` | `p12-bl5`（`wt/p12-bl5`） | 建环境（`$D/baselines/venv-navzoo`，尽量只用 onnxruntime）、下载五个模型并核对哈希与许可、独立的包装器 `sim/tools/baselines/navzoo_infer.py`、在已录的帧上做离线核对（能加载、动作分布、单步时延）。不起 Gazebo、不占 3DGS 池。第二段（闭环）等 BL4 与 BL3 的入口合并。预注册已写在卡里：柱阵上不带护栏时无目标的三个低于 A0 的 0.60 减 0.15，点目标的两个低于 A1 的 0.93 减 0.20 |
    | BL2 估计深度加规则 | `c91a42ff-bc98-442a-a591-86f8d070c7de` | `p12-bl2` | Depth-Anything-V2 Small 接规则 v1：3DGS 实景臂先跑（3DGS 池，输出 `$D/exp-da2-rule-3dgs-20261112/`），Gazebo 柱阵的入口先写好排队 |
    | BL3 PULP-Dronet 同结构重训 | `8b6f76e0-161a-4f7e-a3d6-598edac56f28` | `p12-bl3` | 在 A0 的同一份示范数据上按官方结构与损失重训两个尺寸（训练池），闭环与 A0 配对（Gazebo 池排队，输出 `$D/exp-pulp-retrain-20261112/`） |
    | BL4 公开权重在 3DGS 实景零样本 | `26b7903a-05eb-46e9-955b-8eb455e56d9d` | `p12-bl4` | DroNet、PULP 两个尺寸、TrailNet 在室外 4 个与室内 5 个场景上，带与不带路线护栏（3DGS 池，输出 `$D/exp-baselines-3dgs-20261112/`） |
    | W1-13 第三轮（17:54 派，第一段：代码、测试、标定入口，不起 Gazebo） | `7be90f3e-ae86-44b8-9535-187f11cb9fee` | `p12-w1-13c` | 修量具 `ack_sim_t()`；`--action-until next-dispatch`（截止 = 派发戳 + P + 0.05 s）；记账 `dispatch_period_err_s` 与 `plugin_safe_gap_s`；观测帧按时间戳选取；标定入口（四把锁同时拿到才起）与下游常量清单。第一段交回后主会话审代码，再交办标定 |
    | TCH1 教师 v8（18:25 派，这一轮不起 Gazebo） | `166bb100-e7a6-40c9-86c6-cce7361c244d` | `p12-tch1` | I1-1（降余量重试命中后前向检查跟着放宽，重试档位要大于机身半宽加 5 cm）、I1-8（左右假想动作与主动作共用目标）、I1-10（反事实工具按源集的载具与教师版本重算）；升 `uavrgb.teacher.v8`，显式指定 v7 的路径逐位不变；离线重演与标签差异；闭环验收的入口先写好 |
    | CLN2-A 数据盘清理第二批（17:06 派） | `a37b60a6-f86d-483a-be6f-31be9a5e001a` | 无 | **18:48 交回**：候选 31 段 139,654 行路径。第二批由主会话 18:50 批准其中 128,367 行（除 S08 之外的全部候选段，加拿不准里的五段），18:54:52–18:58:04 执行：删 225,348 个对象，回收 21.2 GiB，SKIP 0。数据盘可用 36 GB → 56 GB。没批准的与原因在 `$D/tmp/cleanup-20261112/approval_notes_1112.md`；`pubdata/extract-airsim10k`（3.57 GB）等用户点头 |
    | CLN2-B 工作树与仓库清理第二批（17:06 派），接着做 CLN2-C | `660753ef-333c-46f9-b2f4-e2190c3bcf17` | `p12-cleanup2`（已合并） | **19:39 交回，19:42 合入 main（`426198d`，镜像 `b3a3eb2`；合并前的标签 `pre-cleanup2-20261112`）**：登记的 72 个工作树移除 37 个（根分区回收 330 MiB，分支都保留）；仓库删 10 个文件 1988 行（decidability-audit 与 recipe-stability 两个已跑完实验的测试脚本与桩 8 份、10-29 的过程文档 2 份）。拿不准的六组都留，定案在清理任务书 5.4。它查出 `p12-longcourse` 有两个 11-10 漏合的提交（只动说明文字与过程文档），已合（`7b5b2ca`）。**CLN2-C（19:43 用原 id 交办，20:51 交回）**：数据盘上 15 个有未提交文件的老工作树先存档到 `$D/archive/wt-salvage-20261112/`（2.0 MB），移除前后各做一遍还原核对（189 个脏文件全部对上），再移除；`wt/p12-longcourse` 与 `wt/p12-cleanup2` 也已移除。登记的工作树 72 → 23。`cf_sitl_sweep.py`（469 行）、`test_teacher_occ.py`（528 行）等只有存档这一份，`$D/archive/` 进了保护名单（清理任务书 5.5）。`tmp/cursor-1110/` 的两个没动，等用户定 |
    | DOC1 入口文档与现行代码对齐（19:46 派） | `7d204dcf-ecad-44bc-964c-ecc86c1ea82f` | `p12-doc1`（`wt/p12-doc1`） | 审核 O-1 的文档部分、O-3、O-5、O-6、O-7、O-8：`README.md` 的「从零跑通」每条命令实际跑一遍；四份入口文档顶上置现行指引、旧章节标历史；3DGS 入口文档的第 4、5、6 步；`EVAL_STANDARD.md` 与 `DATASET_FORMAT.md` 的补充；两轮清理留下的 139 处死链。只改文档 |
    | S2 3DGS 线给 E4 用的教师与学生接线（20:55 派） | `59d2cd00-e6ce-4503-974d-67a5a8514161` | `p12-s2`（`wt/p12-s2`） | J-5：3DGS 线三个入口构造学生之后调 `check_student_cond`，航向码模型不再被当成上一步动作模型喂（共用驱动那一处放最后做，先合 main）；J-6 第 1 点与 J-7 第 1 点：教师的集内状态按实际执行的动作更新（`note_executed`）；J-7 其余：规则 v2 的入口计数按分级数生成、`DaggerPolicy` 容忍没有 `stop_radius` 的教师、`collect_3dgs` 加规则策略的选项、到点即结束、打包端登记教师名。不起正式实验；缺省行为逐位不变 |

  - 平台今天下午不稳：16:13 到 16:36 有四个执行者被 HTTP 502 打断（两个没开工的重派了，S1b 第二轮与 W1-15c 两个做到一半的 16:48 用原 id 续上，对话保留）。
    执行者断了主会话当场收不到通知：隔一阵看一眼各执行者的记录文件最后写入的时刻与末行状态，断了的续上（Sonnet 的执行者可以用原 id 续）。
  - 主会话自己的工具调用也会被平台重放：17:50 合并 W1-10 时，同一步被执行了两次（第一次的结果没有回到对话里），第二次看到的是「已经合并」。之后凡是有副作用的操作（合并、提交、派执行者、删除），先看现状再做，命令写成重复执行也无害的。
  - E2E-1 样本外补评 17:18:38 起跑（PGID 297428，输出 `$D/exp-e2e-heading-code-oos-20261112/`，三道起跑前核对都过）。容器 CPU 被三个项目一起打满（12.0 核），一集约 2 分钟，按这个速度 9 个臂要 6 小时上下。
    17:49 看前 29 集 957 步：派发延迟中位 0.200 s、最大 0.210 s，迟到步 0，相邻观测间隔全部 0.900 s。停：`bash tools/stop_daemon.sh <输出目录>`；同一条命令续跑。
    19:44 看 `run.log`：9 个臂里跑完 4 个，每个臂 40 集全部有效。A0（图像加示范）种子 0、1 是 27/40、24/40；A1（航向码加示范）种子 0 是 35/40；A2（航向码加聚合）种子 0 是 39/40。其余 5 个臂在跑，不下结论。
  - E2E-P0 收尾提的五件事，主会话 18:27 定：① 第二关「同 seed 在 Gazebo 里逐步一致」记不适用（C++ 对照臂自己同 seed 重跑第 3 步就分开，见上面「已完成」），原型线与主线只在集的成败这一层比；
    ② 按作废读法写的三处闸门脚本与 L-6 余下三条、L-8、L-9、O-4 归原型线的执行者，在 P1c 之后接着做（分支 `p12-e2e-p1b`）；③ `proto/README.md` 守护进程表里那一行等 p1b 合并后改；
    ④ `proto/` 的测试暂不进 `check.sh`（默认档约 95 s，其中包装器测试 68 s；与卡 T2 的提速一起考虑），合并原型线的分支时主会话用 `teacher-venv` 手工跑；⑤ 在 main 上重跑原型闭环之前先核协议键。
    显存 18:22 起宽裕（另一个项目的大模型服务退出，空闲约 19 GB），CPU 仍是满的。
  - 上午已交回、等主会话审的：E2E-R1 收尾（分支 `p12-e2e-r1`，只加一个实验目录，试合并的测试在跑）；P1b（分支 `p12-e2e-p1b` 的前 8 个提交，原型线整体合并时一起审）。
  - 排队的卡与各自等什么：TCH1 18:25 已派，W1-13 第三轮 17:54 已派；PERF1（同上，与第三轮都动 `collect.py`）；DOC1（清理已合并，可以派）；S2、T2b、3DGS 重定基线（等 S1b 第二轮合并）；
    DEP2（等 DEP1 合并）；E2E-1b 按码校准（等 W1-15c 合并）；E2E-C1 条件通路进契约（E2E-1 的结果已出，等 E2E-1 与 E2E-P0 的分支合并）；PERF2（等 W1-13 第三轮）；数据盘清理第二批（「可瘦身」与「问」）。
  - Gazebo 池的先后：E2E-1 样本外补评（约 3 小时）→ BL3 的闭环 → BL2 的柱阵臂 → W1-13 第三轮的标定（要四把锁都拿到）。3DGS 池：BL4 与 BL2 谁先写好谁先跑，之后是 S1b 的重定基线。训练池：原型线重训与 BL3 的训练按批轮流。
  - main 上的全量 `check.sh`：这一批（T2a、DEP1、S1b 第二轮、清理第二批、W1-15c）20:36 合完。全量检查要编 C++、跑 GPU 测试，不与样本外补评抢 CPU 配额：20:38 起了一个等待的守护进程（`$D/tmp/phase12-20261110/main/full_check_after_oos.sh f`，PGID 1794153），样本外的 `DONE` 一出现就对当时的 main 跑 `full_check_1112.sh f main`（专用工作树 `wt/check-main`，排 `check.lock`）。结果在 `full_check_1112_f.done`；rc=0 就给那个提交打标签 `checked-20261112-<时分>` 并推镜像。红在三个已知的计时类用例上就先记下，等 T2d。
  - 20:40 记，等卡 W1-13 第三轮第一段交回时一并交办：`--student-cond` 的缺省值改 `None` 并把 `explicit` 传给 `check_student_cond`（`eval_closed_loop.py` 四处、`collect.py:1526`、`collect_parallel.py:662`；改法与试过的 diff 在 `reports/w1-15c.md` §8）。
  - 19:20 记：S1b 第二轮合并之后，`p12-bl2` 与 `p12-bl4` 都与 main 在共用驱动 `experiments/2026-11-10-bearing-guard-3dgs/driver.py` 上冲突（两边都加了键）；三条 BL 分支彼此在 `sim/tools/baselines/baseline_infer.py` 上也会撞；`p12-bl2` 还动了 `sim/tools/collect.py` 与 `eval_closed_loop.py`（W1-13 第三轮也在改）。
    处理：BL 的实验用各自冻结的代码跑，不受影响；各自交回后由原执行者在自己的分支上 `git merge main` 解冲突、重跑受影响的测试，主会话再审。合并的先后：BL3 → BL4 → BL2（改动面从小到大）。BL2、BL4 的实验是在 S1b 第二轮合并之前的碰撞口径（v1）下起的，臂之间的比较有效，与重定基线的 v2 数不能直接并排。
    S1b 第二轮合并后可以开工的卡：S2（3DGS 线的条件类型核对、DAgger 等待计数、规则 v2 当教师）、T2b（`sim/3dgs/test_collect_eval.py` 107 s）、P-9 的小卡（PLY 只读一遍）。在跑的执行者 13 个，等有人交回再派。
  - 20:09 记，待派的小项（等 T2c 交回后交给同一个执行者，暂名 T2d）：两个计时类用例在机器挤的时候会让 `check.sh --python-only` 红，E2E-1 的执行者两次都栽在上面：`tools/test_exp_lib.py::GazeboStartCondition::test_busy_machine_starts_at_the_deadline_and_records_the_cores`（负载 127 时 `idle_timed_out` 期望 1 得 0）、`sim/tools/test_teacher_kino.py` 的「热缓存单步 < 0.5 s」（实测 0.885 s）。另有 `tools/exp_lib.sh` 的 `exp_arm` 续跑时覆盖半成品臂的 `.cg` 记录（读代码得出，没触发过；W1-15c 在改这个文件，等它合并）。main 上的全量 `check.sh` 在这两个用例改好之前，红了先看是不是它们。
- **11-12 07:10 的现状（上午的记录，已过时）**
  - 容器 06:44:31 启动。重启后要做的三件事：① 起 Gazebo 池排队器 `cd $D/tmp/phase12-20261110/main && setsid nohup bash gz_queue_1112.sh > /dev/null 2>&1 < /dev/null &`
    （它依次续跑四个实验，评完的臂跳过）；② E2E-1 的 `PREP_DONE` 不是 rc=0 时，`cd $D/exp-e2e-heading-code-20261112/code/experiments/2026-11-12-e2e-heading-code && setsid nohup bash prepare.sh > /dev/null 2>&1 < /dev/null &`；
    ③ 下表里没交回的卡各起一个新执行者（照公共规则 §8，口令换新的）。
  - 守护进程（07:00 前后由主会话照各入口的原命令续上）：

    | 实验 | 进程组 | 输出 | 完成标记 | 预计 |
    | --- | --- | --- | --- | --- |
    | E2E-R1 第二部分：闭环工作点扫描（−0.5 / 0 / +0.5 nat 三档加配方臂 R2e，各 60 集，20 个 val 几何） | 18148 | `$D/exp-recipe-stability-20261112/closed-loop/` | `DONE`、`summary.md` | 到 08:50 上下 |
    | E2E-1 `prepare.sh`：A1、A2、A3 各 3 个种子的训练，平均加校准，离线报告 | 18150 | `$D/exp-e2e-heading-code-20261112/` | `PREP_DONE` | 到 07:50 上下 |
    | Gazebo 池排队器（等上面第一个退出，再依次起 E2E-1 闭环 240 集、E2E-P0 验收 (b) 60 集、W1-10 剩下的 3 个臂） | 23019 | 日志 `$D/tmp/phase12-20261110/main/gz_queue_1112.log` | 日志末行「排队器结束」 | 到 13:00 上下 |

    W1-10 满电档验收 02:52 被打断时：`k1-s1` 15/20（1 集迟到重跑后成功）、`k3-s1` 3/20、`k1-s0` 18/20 已评完；`k1-s2`、`k3-s0` 评到一半；`k3-s2` 没开始。
  - 修复卡的执行者（07:05 起，都是 Gemini 4 Carbon High；一卡一个；报告在 `$D/tmp/phase12-cards/reports/<卡号小写>.md`）：

    | 卡 | 执行者 id | 分支 | 02:52 时的进度 | 这一轮做到哪 |
    | --- | --- | --- | --- | --- |
    | S1a 3DGS 条件通路与划分 | `83db4a80-3cc1-4ff1-a223-dfe60db86dde` | `p12-s1a` | C2、D1 两个提交 | **07:33 交回，07:38 合入 main（`5387747`）**。遗留给 W1-15b 下一轮：三个直接调 `eval_3dgs` 的工具要显式传 `--allow-train-scene` |
    | S1b 3DGS 碰撞口径 | `6be71dda-6efd-4a67-82c3-0daaf56d56d7` | `p12-s1b` | B1、B2/B4/B7、B3、B6、E-12、`collision_model` 键共 6 个提交 | **08:21 交回第一轮，08:29 合入 main（`2b3eee7`）**。v2 的口径没定稿（第二轮审核 J-1、J-2）：08:34 起第二轮（同一个执行者，分支 `p12-s1b2`），改成圆柱与体素方块精确相交、规划与出生检查按高度包络；重定基线等第二轮审完再起 |
    | W1-13 协议记账 | `76bfc529-aa84-415f-9b2e-0b97718c61b1` | `p12-w1-13` | A1、A3、A5 的记账共 4 个提交 | **08:01 交回第一、二部分，08:05 合入 main（`e40c693`）**。插件侧生效时刻的测量守护进程（进程组 78842，输出 `$D/exp-w1-13-ack-20261112/`）在排 Gazebo 池的锁，会在两个实验的间隙里跑，满载那一半要起 8 个占核进程约 10 分钟。第三部分等审核 K（固件在环）的报告与这个测量的结果，再用同一个执行者续做 |
    | W1-14 统计口径 | `2769ed6b-1b5b-4d7f-acac-ca603fa2a6b4` | `p12-w1-14` | 7 条各一个提交 | **07:40 交回，07:42 合入 main（`0d7f3b5`）**。之后有护栏与无护栏的臂放进同一张 `stats_report` 表要加 `--allow-mixed-protocol` |
    | W1-15a 实验入口公共脚本 | `5e293ed9-30a6-4421-bf35-34c43abdd225` | `p12-w1-15a` | 11 个提交 | **08:01 交回，08:03 合入 main（`f2c1107`）**。新实验的入口从 `experiments/_template/run.sh` 起步，停进程用 `tools/stop_daemon.sh <输出目录>` |
    | W1-15b 三条流水线 | `6f09e427-4962-4182-8170-4c6770f1f0df` | `p12-w1-15b` | E-3、E-4 两个提交 | **08:10 交回，08:11 合入 main（`035b398`）**。第二轮（分支 `p12-w1-15b2`）**08:56 交回，08:58 合入 main（`f3b7a14`）**：直接调 `eval_3dgs` 的三个工具显式传 `--allow-train-scene` 并标注实际划分；起跑食谱的 `>` 改 `>>` |
    | C1a 训练器小修与数值测试（C++） | `b410202f-6dcf-40c4-8842-d95417902813` | `p12-c1a`（新建） | 没开工 | **08:36 交回，09:03 合入 main（`a9fa8b4`）**：7 条 8 个提交（D3、H8、H9、D6、C6 的 C++ 一侧、D9、`--cuda-blocking-sync`、一次只移动的拆分）。全量 `check.sh` 在试合并提交上 rc=0（CTest 44/44、固件在环 9/9）。开增强且 seed 不为 0 的训练不再与此前逐位一致（H8 要的）。之后训练进程缺省带 `UAVRGB_CUDA_BLOCKING_SYNC=1`（省 0.83 核，归卡 W1-15c 接进流水线与 `exp_lib.sh`） |
    | E2E-P1 第一轮：原型线离线筛选（07:17 起） | `d1761da9-da57-4e21-b1b5-9a1860e1a013` | `p12-e2e-p1`（从 `p12-e2e-p0` 起） | 没开工 | 配方、结构、条件输入三组臂各 3 个种子，只看 val；输出 `$D/exp-proto-p1-20261112/`；交回时给进第二轮闭环的臂 |

  - 用户 11-12 07:46 的两条新要求（清理、再审一轮），07:57 各派了执行者，都是 Gemini 4 Carbon High：
    - 清理 `77416714-2d10-4c17-977e-5a2ddfd4c02c`：任务书 `docs/briefs/2026-11-12-cleanup-brief.md`。仓库在分支 `p12-cleanup` 上 `git rm`（一类一个提交，合并前主会话打标签 `pre-cleanup-20261112`）；
      数据盘这一轮只出清单与删除脚本（`$D/tmp/cleanup-20261112/`），**主会话逐项批准之后才删**。数据盘 295 GB 里 uav_rgb 占 106 GB（`tmp/` 28.6 GB），另一个项目 `YOLOVOmodal_3871538535` 占 131 GB，不归我们清。
    - 第二轮交叉审核九个角度（只读）：任务书 `docs/briefs/2026-11-12-review-round2-brief.md`，报告 `$D/tmp/phase12-cards/reports/review2-<代号>.md`。
      I1 Gazebo 线的合并改动 `2330342b-a63b-4800-acfc-c339aca92687`；I2 工具链的合并改动 `1bf9515e-989a-41c9-9b8d-a3a439e1db7c`；J 3DGS 线 `718dfc3f-5cf8-44cc-82e7-44d30ee79551`；
      K 固件在环与执行器 `0ffaddbc-1038-4023-9bff-d6f9223fe87f`；L 原型线 `deb4bb1d-ba99-4055-8895-6e5d775d5ea7`；M 端到端实验的方法学 `fb9f60f0-099c-411a-890e-25ad2f3ed9c6`；
      N 部署链 `3602c8ca-55e2-4e85-ad06-a9185b8a94ed`；O 文档与代码的一致性 `ff4f50a0-a168-4a03-9cf3-1f0865e78f66`；P Gazebo 闭环的耗时 `cc50768a-aa55-4376-8a2a-b8d6a14f309d`。
      交回后的处理同第一轮：到一份归档一份（`docs/reviews/2026-11-12-review-round2/`），汇总进一张修复清单，按卡修，一条发现一个提交。
  - 第二轮审核的修复（清单 `docs/reviews/2026-11-12-review-round2/FIXLIST2.md`，卡在任务卡文档 4c 一节，基线标签 `base2-20261112`）：I2 的 9 条 08:16 到，08:21 派了两张卡：
    W1-14b 统计补丁（I2-1、I2-3；W1-14 的执行者 `2769ed6b-1b5b-4d7f-acac-ca603fa2a6b4` 续做，分支 `p12-w1-14b`；**09:20 交回，09:22 合入 main（`5423041`）**）；PK1 打包的健壮性（I2-4、I2-6 等；`b1de51ce-8707-4df9-baec-4208c4ac2d19`，分支 `p12-pk1`；**09:40 交回，09:52 合入 main（`5839ae8`）**：主会话用含本卡的打包器重打 E2E-1 的两份航向码数据集，抹掉生成时刻之后与原包逐字节相同）。
    J（3DGS 线，9 条）与 L（原型线，10 条）08:21 到：S1b 第二轮（见上表）；P1b 原型线的更正（L-2 带 BN 的模型先折叠再平均是错的，等 7 条；审核 L 的执行者 `deb4bb1d-ba99-4055-8895-6e5d775d5ea7` 转做修复，分支 `p12-e2e-p1b` 从 `p12-e2e-p1` 的 `48766e8` 起）；
    卡 S2（E4 的教师与学生接线，J-5、J-6、J-7）等 S1b 第二轮合并后开工。E2E-P1 的筛选守护进程（进程组 367862）会先跑不带 BN 的 A 组，再跑带 BN 的 B 组：B 组与 C 组里带 BN 的臂要等 P1b 的 L-2 合过去之后重跑。
    I1（Gazebo 线的合并改动，10 条）08:36 到：立了卡 W1-13 第二轮（采集与评测端的六条口径，含「带 `--action-latency` 时教师栅格只预热了一档余量」，这条是重标定的前提）与卡 TCH1（教师 v8：降余量重试之后前向检查没跟着放宽，近柱处左右来回）。两张卡都还没派，等并发的执行者少一些。
    K、清理（08:36）、P（08:44）、M（08:45）、N（08:46）五个执行者先后报 `resource_exhausted` 中断，都停在「一次工具调用写出整份报告或清单」那一步，调查结果都在草稿目录与各自的上下文里：都用原来的执行者续做，要求分段写（通用约定第 7 节 08:45 加了这一条）。K 续做后 08:51 交回。
    K（固件在环与执行器，8 条）08:51 到：第三轮「动作持续到下一次派发」的规格按它更正（截止要加保持余量，否则每步仍回 SAFE 而 Python 一侧的账面恒为 0；转向分首步与连续两种），见任务卡「卡 W1-13 第三轮」；
    满电档的参数副本没有改悬停前馈（独立积分模式下起飞冲过 2.50 m 的量程上限；W1-10 已完成的 119 集起飞重试都是 0，验收不改，E3 之前换副本）；超过 120 s 的集不在固件姿态估计的包络内（K=3 约 90 s，在内）。
    W1-13 第二轮 08:56 派给 W1-13 的执行者 `76bfc529-aa84-415f-9b2e-0b97718c61b1`（分支 `p12-w1-13b`，不起 Gazebo）。
    `p12-e2e-1` 的代码部分（`average_ckpt` 支持带条件输入的模型、航向码试点的入口）09:03 合入 main（`13ad44f`），实验结果等闭环跑完另起一次合并。W1-15c（流水线与交付配方的条件通路，六条）09:05 派给 W1-15b 的执行者 `6f09e427-4962-4182-8170-4c6770f1f0df`（分支 `p12-w1-15c`）。
    M（端到端实验的方法学，10 条）与 N（部署链，9 条）09:08 到。M 里有一条要在 E2E-1 闭环出数之前定：聚类检验怎么读、M2 怎么配对、分母、校准混杂时不下的结论，09:09 写进任务卡 E2E-1 并推到镜像（`1e55e05`，当时闭环一集都没跑）。
    M 的其余条目：原型线的选胜规则与对照臂立卡 P1c（等 P1b 交回，同一个执行者）；E2E-R1 的加臂 R2e 标成事后探索臂（收尾时照三条限定写）；E0 的读法在计划 §10.9 收窄（只看净转向计数不看画面就有 0.791）。
    N 的分派：卡 DEP1（串口工具的四个毛病与接收端参考实现）09:15 派给审核 N 的执行者 `3602c8ca-55e2-4e85-ad06-a9185b8a94ed`（分支 `p12-dep1`）；卡 DEP2（参考前向、按 p3 切图的导出、int8 门禁）等 DEP1 交回；条件类型进权重并入卡 E2E-C1；三件要硬件事实的事记在计划 §10.9 第 10 条，等用户给。
    P（Gazebo 闭环一集的时间花在哪，10 条）09:16 到：一集 54 s（满载 60–85 s）里 56% 在等仿真走完动作窗口，仿真跑不到实时是因为所有评测都带着两路没人看的辅助相机；16% 是每集重起仿真器加写死的 3 s 静置。
    立卡 PERF1（不带辅助相机、去掉静置、最短路剪枝、纯学生评测不算影子教师；每集省 9–10 s、每条车道省 0.3 核；等 W1-13 第二轮合并，由审核 P 的执行者 `cc50768a-aa55-4376-8a2a-b8d6a14f309d` 做，A/B 要占 Gazebo 池）、
    PERF2（订阅改进程内、关深度相机、加到 3–4 条车道；等 W1-13 第三轮）、T2（`check.sh --python-only` 从 544 s 降到 200 s 上下；T2a 打包测试的夹具复用 09:52 派给 PK1 的执行者 `b1de51ce-8707-4df9-baec-4208c4ac2d19`，分支 `p12-t2a`；T2b 等 S1b 第二轮合并）。在跑与已冻结的实验不用这些改动。
    main 的 `13ad44f`（含 C1a、W1-15b 第二轮、E2E-1 的代码部分）09:26 全量 `check.sh` rc=0（992 s，CTest 44/44，固件在环 9/9），打标签 `checked-20261112-0926`（镜像 `uav_rgb-checked-20261112-0926`）。
    九份审核 09:33 到齐（O 被平台中断过一次，续做后交回 10 条）。O 的要点：照任何一份入口文档敲闭环评测都不能一次跑通；最容易照做出错的四处（显卡 UUID、原型线的例外、停进程、推镜像）主会话 09:36 已改，
    整体对齐立卡 DOC1（等清理分支、W1-13 第二轮、PK1 合并）；`train_student_with_video.py` 给 3DGS 评测拼命令缺 `--data` 的毛病追加给 W1-15c。对计划的更正汇总在计划 §10.9（十二条）。
    E2E-1 的聚类补报脚本（把 09:09 的判读细则落成代码，只用桩数据开发，不读真实的闭环结果）09:25 派给 W1-14 的执行者 `2769ed6b-1b5b-4d7f-acac-ca603fa2a6b4`（分支 `p12-e2e-1-cluster`）；
    09:54 提交，**09:58 合入 main（`f188302`）并推到镜像（`fdabc6f`）**，当时闭环刚开始 6 分钟，12 个臂里没有一个跑完。闭环结束后由收尾的执行者运行：`cluster_report.py <输出目录>`。
    排队的：W1-13 第三轮（等第二轮合并与插件侧生效时刻的测量）；TCH1（等 W1-13 第二轮合并，两张卡都动 `teacher.py`）；S2（等 S1b 第二轮）；P1c；DEP2；E2E-1b（按码校准，等 W1-15c 合并，两张卡都动 `average_ckpt.py`）；PERF1；PERF2；T2。
  - E2E-R1 第二部分 09:29 跑完（rc=0，12 个臂，迟到与中止都是 0）。成功数（每档 60 集）：−0.5 nat 36（13/9/14），0 档 40（17/14/9），+0.5 nat 39（15/10/14），配方臂 R2e 41（14/14/13）。
    判定一：三档相差 4 集，落在预注册的「不判」区间（按几何聚类的 p 是 0.55、1.00、0.71）。判定二：R2e 按公式过线（极差 1，总数不低于 37），但它是看了第一部分之后加的臂，标成事后探索臂。
    撞柱与越界：−0.5 nat 是 5 与 19，0 档 9 与 11，+0.5 nat 12 与 9，R2e 3 与 16（偏置小则越界多、撞柱少；成功数不动而失败的构成在变）。同一配方三个训练种子的极差：0 档 8，R2e 1。
    收尾的执行者 `959f4ea4-7eb7-4b0f-9432-31beb8f0df44`（09:32 派，Gemini 4 Carbon High）：独立核对汇总、12 个臂的时序健康表、失败构成的事后检验、照四条限定写结论。
    W1-13 的插件侧生效时刻测量 09:29:33 拿到机器锁（等了 7,819 s），09:47 跑完（rc=0）：空闲 159 步、满载 203 步、冒烟 68 步，确认时刻减派发戳全部是 5.0 ms（状态帧的一格）；迟到判据不改，第三轮的保持余量定 0.05 s。
    E2E-1 的闭环（240 集，12 个臂）09:52 开始跑（先四个臂的种子 0，两条车道），估计 12:00–12:30 跑完；之后队列接 E2E-P0 的验收 (b)，再接 W1-10 满电档验收。
  - 等实验出结果再起的执行者（只写报告与过程文档，不改设计）：E2E-1 收尾（闭环汇总、离线探针、预注册判定）、
    E2E-P0 收尾（验收 (b)）、W1-10 收尾。四个分支 `p12-e2e-r1`、`p12-e2e-1`、`p12-e2e-p0`、`p12-w1-10` 都还没合并。
  - 合并顺序的约束：S1a 与 S1b 都改 `collect_3dgs.py`；W1-15b 的 A2 透传依赖 W1-13 给 `collect_parallel.py` 加的两个参数（先合 W1-13）；
    W1-13、W1-14 第一轮交回后先合，W1-13 的第二轮从合并后的 main 起。每合一张卡跑受影响的测试，一批合完跑全量 `check.sh`，打标签，推镜像。
- 交叉审核：任务书 `docs/briefs/2026-11-11-cross-review-brief.md`（八个角度 A–H，只读），11-12 00:35 起了 8 个 Claude Opus 5.5 的审核 agent。
  报告在 `$D/tmp/phase12-cards/reports/review-<a…h>.md`；到一份归档一份，修复清单在 `docs/reviews/2026-11-12-cross-review/FIXLIST.md`（11-12 01:02 八份到齐，共 70 条，清单开头有按严重程度的总览）。对计划的更正汇总在计划 §10.7。agent id：
  A `a2c5693d-da44-4f1b-a54e-1a96cdd6a9f3`、B `c193fd46-59a1-491b-9f01-28adff66e14e`、C `4d22f6f7-ee1c-444e-a35a-5cf27cd42159`、D `4fb5bd8b-7fb7-4476-a8e2-f13cafd10d06`、
  E `2885acfb-7f58-4573-8c9d-92a272c1f86c`、F `9813d6ea-061d-44df-a78a-9a61fcebce28`、G `b2823c34-c9ed-47d1-b062-ef359e3e66cf`、H `089a16e9-5224-4cb7-8c4e-a6b9e9d0a914`。
- 还在排队的卡：E2E-1b（按码校准，等 E2E-1 的权重）；E2E-P1（原型线上的结构与配方探索：列结构头、FiLM 前移、logit adjustment、权重 EMA、列特征缓存；规格要细化，
  E2E-0 与 E2E-R1 第一部分的结果已出，可以先做离线部分）；E2E-C1（C++ 条件通路进契约，等 E2E-1 与 E2E-P0 合并）。
- 要主会话改的文档：任务卡 W1-14 验收值里 calswa 对 calbest 的 0.664 是逐集 McNemar 的数，按几何的符号翻转是 0.672；任务卡 E2E-R1 与 W2-1 里 `--class-weights 0,…`
  训练器不接受，要写成 `1e-6,…`；任务卡 E2E-P0 的验收 (a) 判据改成分布读法；FIXLIST 的 F7 改成三层防线（T1 报告第 6 节）。
- 还没开工的：端到端线的 E4（3DGS 室内的条件模仿，教师定为规则 v2，前置是卡 S1；这一步的采集、训练、闭环都在 GPU 上）；E2E-1 之后在另外 40 个几何上补样本外的数；第二波（W2-1 起）等第一波交回。
- 训练类工作（W2-1 至 W2-6）等协议拍板与第一波的前置卡（W1-1、W1-4、W1-5、W1-7）合并之后开始。
- 清理等确认：`/root/claude-code-backup-20261028/code/wt/p12-*` 的工作树与分支（11-12 02:20 共 34 个，其中 24 个的分支已全部进 main）；`$D/tmp/cursor-1110`（2.6 GB）；计划 §8 第 7 条的 23 GB 清单；
  `~/.cache/torch_extensions/py312_cu128/gsplat_cuda/` 里 W1-12 误起编译留下的 29 个文件 11.8 MiB（含一个 `lock` 文件：不设 `TORCH_EXTENSIONS_DIR` 就加载 gsplat 的进程可能卡在它上面；我们的 3DGS 运行都设了，不受影响）；
  各卡草稿目录里的变异检查副本（K3 一张卡约 148 MB）。根分区可用 2.8 GB，数据盘 14 GB（11-12 07:00；数据盘比 02:20 少了 4 GB，主要是各实验逐轮存的权重与冻结代码副本）。

## 2026-11-10 14:41–18:15 全仓审查与第十一阶段计划（另一个 Cursor 会话；下面「未提交」「没有合进 main」两处已过时，以上一节为准）

计划：`docs/PLAN_2026-11-10_phase11.md`。过程：`docs/worklog/2026-11-10-1441-cursor-review-and-plan.md`。
六份审查报告：`docs/reviews/2026-11-10/`。这三处都是新增文件，未提交。

### 已完成的事项

- 全量 `tools/check.sh` PASS、`sim/3dgs/test_*.py` 86 项 OK、4 集 Gazebo 固件在环冒烟（快照 c85a1ff + 走廊补丁）。
- 6 个只读审查 subagent 的报告全部交付并归档（仿真与真机、可视化、数据链路、训练栈、架构、文献）。
- 按走廊口径复算当天 DAgger 流水线的 eval20：more_demos 14/20，DAgger 3 轮聚合 1/20，截断重评 11/20。
- 两个不训练的闭环实验（3 个训练种子 × 20 个冻结 seed，走廊口径），主对照已出齐：
  现行 `ckpt_best` 27/60；末 10 轮权重平均 + 类先验校准 39/60；`ckpt_best` + 航向护栏 47/60；两者叠加 50/60。
  加护栏后越界失败从 23/60 降到 0；剩下的失败全部是撞柱（10/60）。
- 航向护栏补丁（+55 −5，默认关闭时行为逐位不变）存在 `$DATA_ROOT/uav_rgb/exp-heading-guard-20261110/r1-heading-guard.patch`，没有合进 main。

### 关键决策

- 学生失败的主因定为「观测里没有航向、策略没有记忆」，由 R1 实验在闭环里证实；DAgger 聚合臂的塌陷由同一原因解释。
- 算法路线改为可判定性分解：航向（以后是目标方位）走条件输入，列可通行距离走几何头，决策层是规则或小动作头（计划 §4）。
- 交付权重改成「末 10 轮权重平均 + 类先验校准」；单次 n=20 的比较不再下结论（同一权重重评 12/20 对 6/20）。
- 现在不抽统一仿真后端；先做判据单源、episode 键校验、库外驱动并回、3DGS 测试进门禁。

### 未完成的待办

- 用户拍板 8 条（计划 §14）：真机软件栈、巡航高度、评测口径排在最前。
- 守护进程还在跑次要臂，结束落 `DONE` 与 `summary.md`：
  `$DATA_ROOT/uav_rgb/exp-swa-calib-20261110/`（PGID 1051327）、`$DATA_ROOT/uav_rgb/exp-heading-guard-20261110/`（PGID 1060331）。
  停：`kill -- -<PGID>`；同目录用 `run.sh` 文件头的命令重起即续跑。
- 按计划 §2 的批次派工：A（口径与门禁）、G（可视化）、H1–H4、F3、D1 可以同时开始；B、C 由同一个 agent 顺序做。
- 实验结束后清理：`git worktree remove` 掉 `$DATA_ROOT/uav_rgb/tmp/cursor-1110/{wt,wt-r1}`；`tmp/cursor-1110` 占 2.6 GB。

## 2026-11-10 第十阶段（Cursor 新会话 05:35 接手；本节最新，下面 11-09 的头部信息里「现在在跑」已过时）

用户本轮要求（与第三阶段原话相同）：仿真无人机不像真机、怎么重新仿真；可视化查 bug 与优化点；要真实仿真环境；读代码 / 注释 / git；马尾辫 skill；跑测试和 demo；按计划执行；调研浙大高飞组 / 中科大；能改的直接改；并行 agent 不超上限 6。

### 已完成的事项

- 05:36 盘点：main c85a1ff 干净；容器 00:11 重启后没有 uav_rgb 进程在跑；cgroup 现在 **24 核**（`cpu.max` 2400000/100000，文档里的 12 核是旧数）；根分区剩 4.1 GB、数据盘剩 26 GB（92%）；GPU `GPU-dbc6435f…` 空闲。
- **DAgger 正式 3 轮 00:54 停在 round_3.audit**（`DONE rc=1`）：`action_window` FAIL，cv 12.5%。主会话定位：round 3 的 100 集里 8 集（seed 7137–7141、7143、7144、7199）25 个动作窗口被拉长到 1.1–6.2 s，四个实例同一墙钟时刻一起卡（00:38–00:41、00:52），`infer_ms` 正常，round 1 / 2 为 0，标签复算 0/3993。机器级停顿，不是策略或标签问题。交给 DAGGER-OPS 处理并续跑。
- **实证一条「不像真机」**：琛光官方保护罩 STL 俯视投影（`$DATA_ROOT/uav_rgb/tmp/main-session/s1110/guard_stl_top.png`）是四叶草外形（四段外弧各绕一个电机，圆心 (±42, ±42) mm，外沿半径约 42 mm，边中点内凹，顶点离中心 ≤ 101.4 mm）；仿真里 `e1_body.py` 与 SDF 模板画的是 168 mm 方框，四角离中心 0.119–0.122 m，真件那里没有实体。D4「需要真机尺寸才能定」可以用 STL 关掉。交给 E1-BODY。
- 05:53 主会话 demo 守护进程（改前基线兼重启后环境冒烟）：`$DATA_ROOT/uav_rgb/demo-e1-20261110/run_demo_baseline.sh`，PGID 273321（`run.pid`），日志 `run.log`，结束落 `DONE`；Gazebo 教师与学生（截断配置训练种子 1）各 1 集 seed 113 带三视角录像 + 3DGS garden 6 路线 × 2 集。停：`kill -- -273321`。05:55 Gazebo 教师集 rc=0（30 步到线，SPL 0.955）。
- 05:55 派出第十阶段 6 个后台 agent（任务书 `$DATA_ROOT/uav_rgb/tmp/phase10-20261110/BRIEF.md`，报告落 `…/phase10-20261110/reports/`，断点 `tmp/agent12-<名>/PROGRESS.md`）：

| agent | worktree（分支同名，基于 c85a1ff） | 做什么 | Cursor agent id |
| --- | --- | --- | --- |
| TEACHER-3DGS | `tmp/wt-teacher-3dgs`（3a6dce5，断点沿用 `tmp/agent11-teacher-3dgs`） | 续跑被重启杀掉的教师闭环；加 hold 感知航向容差变体（预注册）；数据集 B 的 hold 建议 | f1063b68-ff8f-482e-8810-d84c291e113e |
| DAGGER-OPS | `tmp/wt-collect-stall` | 处理 round 3 的 8 个停顿集、续跑 DAgger 正式流程（gz ≤ 4）、采集器加「窗口超时即本集失败」的闸 | 47fb90af-7a4d-41e9-adff-35c1e4294a69 |
| E1-BODY | `tmp/wt-e1-body` | 保护罩按官方 STL 改成真实外形（部件表 + SDF），查 Gazebo 碰撞体，证明机载画面不变，模板 sha 存档 | bf4e6113-ce94-4cb2-8858-89bb08b29763 |
| SIM-DYN | `tmp/wt-sim-dyn`（构建 `tmp/build-sim-dyn`） | 仿真与真机的差距表 + 未标定参数灵敏度 + `docs/REAL_DRONE_CALIBRATION.md` | 7f075058-b226-48b6-96c2-951e28e45a5c |
| VIZ3 | `tmp/wt-viz3` | 短片 v2 代表帧的 7 个可疑点逐条核实并修（Gazebo 面板 speed 0.00、FOLLOW 视角画质等）+ 通读找 bug | 9db84797-c9a2-4b2c-9c71-e4f43f7015ab |
| REVIEW3 | `tmp/wt-review3`（构建 `tmp/build-review3`） | ponytail-review 独立审核 `2899428..c85a1ff`（第八、九阶段合并的 101 个代码文件） | f0e16955-f91d-4faa-95ea-f58931613025 |


### 10:10 审查收口（Claude 会话，只读）

- 四份并行审查已收齐（仿真/真机、可视化、计划与 git、流水线 bug），合并结论见
  `docs/worklog/2026-11-10-1010-phase10-audit.md` 与 `$DATA_ROOT/uav_rgb/tmp/main-session/s1110/{sim_review_s1110.md,fix_plan.md,y_exploit_note.md}`。
- **P0 发现：SR 判据没有横向边界**（`eval_closed_loop.py:522` 只判 `max_x>=6`，世界没有墙）。eval4 截断 seed1 的 20/20 里 8 集是绕开柱阵，
  加 `|y|<=3 m` 后修正 SR：教师 20/20、BC 6/20、截断 10/19、seed2 9/20、sgvis 7/20、seed1 12/20；seed1 vs seed2 配对 6:3 p=0.508（原 10:0 p=0.002）。
- 可视化两条硬 bug：TOP 图标把度的 `yaw_before` 当弧度（误差 7–139°）；面板 speed 在 28–30% 帧恒 0.00。
- 仿真主因：SITL 外面多了一层真机没有的定高/定速/位置保持（`exec/executor.c`）；固件本身原样编译。
- DAgger round 3 仍停在 audit；8 集 25 步窗口被机器停顿拉长。我尝试移出时被权限拦截，已原样恢复，**未改数据集**。
- 测试：`check.sh --python-only` PASS；`teacher.py` 全过；`wt-teacher-3dgs` 的 `test_teacher_occ.py` 4 FAIL + 5 ERROR（`astar_occ_tol` 未实现）。
- 待拍板：SR 是否加横向边界（建议 opt-in + 升 metric_version）、DAgger 8 集是否排除、可视化三条是否现在修、保护罩是否换模板版本。


### 15:35 用户拍板的四项修复（已完成）

- `--corridor-half-width`（eval_closed_loop，默认关；开了 metric_version 带 `.corridor<N>m`）：
  eval4 截断 seed1 的 20/20 里 8 集是绕开柱阵，加 3 m 边界后修正 12/20。
- DAgger round 3 的 8 集（7137–7141、7143、7144、7199）移到 `round_3/collect.stalled-20261110/`，
  `EVIDENCE.json` 记录证据；重审计 action_window cv 23.78% → 0.6%；已续跑 full-1109
  （round_3 训练完成，进入 more_demos；pid `run.pid`，日志 `run.log`，结束落 `DONE`）。
- 可视化：TOP 图标 yaw 单位（度→弧度）修正，误差 7–139° → 0°；面板速度改 oracle 优先，
  零速帧 28–30% → <0.5%；图标与 pos 改为轨迹插值，不再落后一步。
- 保护罩按官方 STL 换成四叶草（4 外弧 r=42 + 4 凹口 r=16，高度 24–28 mm），模板 sha
  `21c8bc9a` → `2e554bcd`，新归档 `templates/uav_rgb_e1.2e554bcd.sdf`；旧数据仍按旧 sha。
- 验证：`tools/check.sh --python-only` PASS；eval/record/e1_body/e1_template 四组测试全过。
- 文档：`docs/worklog/2026-11-10-1535-corridor-viz-guard.md`。

### 关键决策

- gz 配额：DAGGER-OPS ≤ 4；E1-BODY 与 VIZ3 共用令牌 `tmp/phase10-20261110/gz.lock`（mkdir 互斥）；其余不起 gz。3DGS 渲染进程全局 ≤ 2。
- DAgger round 3 的 8 个停顿集按既有审计规则做数据质量排除（首选整集移出留证据，不改 `audit_ignore`），决定时间早于 round 3 的任何评测结果。
- TEACHER-3DGS 追加一个推导出来的变体：航向容差 = max(12°, 该 hold 实测单步转角的一半)，hold 1.0 → 16°；依据是 `planner.py` 注释里自己声明的不变量被 hold 1.0 违反。门槛沿用原预注册。
- 保护罩外形改动只动视觉；Gazebo 碰撞体若带方角，单独成补丁，由主会话决定是否换模板版本并重评基线。
- 第二批（空槽再派）：浙大高飞组 / 中科大增量调研、数据集 B 划分与放量、demo v3。

### 未完成的待办

- 收 6 份报告 → 逐个审 diff、复跑测试 → 按主题合并 → `tools/check.sh` → `bash tools/git_mirror_alvln.sh` 推 GitHub。
- DAgger 续跑出数后填 `docs/experiments/2026-11-09-dagger-gz.md` 与 scoreboard；M3 的 n=60 表。
- demo v3（修正后的机体 + 可视化修复 + eval4 新录像）；M2（11-12）用户验收与 tag。
- 主会话 worklog：`docs/worklog/2026-11-10-0535-phase10-main-session.md`（收尾时写）。

---

- 更新：2026-11-09 22:50（eval4 出数；DAgger 正式 3 轮 22:36 起跑；第九阶段 3 个 agent 在做）
- **GPU 分配（2026-11-10 00:25，用户要求只用一张卡）**：本机 00:11 加卡后两张 RTX 2080 Ti。uav_rgb 只用 `GPU-dbc6435f-4db3-f704-bd1d-3b40bff73a70`（PCI 82:00.0，`nvidia-smi` 1 号，加卡前的 0 号），所有 CUDA 进程带 `CUDA_VISIBLE_DEVICES=<这个 UUID>`；0 号卡 `GPU-b544b42e…`（02:00.0）留给 YOLOVOmodal（`run_exp.sh` 写死 0 号、一次占约 21 GB，放不下别人）。1 号卡同时有 MutilModel 的 `train_depth.py`（它的会话也选了 `CUDA_VISIBLE_DEVICES=1`，00:27 两个冒烟跑约 1.9 GB），两边共用、算力会互相拖慢；uav_rgb 在这张卡上控制在约 8 GB 以内（DAgger 训练约 1 GB + 每个 gz 的 infer 约 0.35 GB × ≤6 + TEACHER-3DGS ≤2 个 3DGS 进程）。**容器 00:11 重启过**：那之前的守护进程全没了（YOLOVO 训练、DAgger 守护进程 716565 都不在了）。
- **现在在跑**：① **DAgger 正式 3 轮** `$DATA_ROOT/uav_rgb/exp-dagger-gz-20261109/full-1109/`：第 1 轮完成、第 2 轮采集完成；第 2 轮训练两次没成（23:36 显存被 YOLOVO 占满 OOM；00:10:48 续跑后 00:11 容器重启被杀），两个半成品目录挪到 `round_2/run.failed-oom-2336`、`round_2/run.killed-restart-0011`。00:25 重起守护进程 `resume_when_gpu_free.sh`（PGID 10061，`run.pid`；只看 1 号卡的空闲显存，连续 3 次 ≥ 4096 MiB 就 `exec run_after_eval4.sh`，该脚本已加 `CUDA_VISIBLE_DEVICES=<UUID>`；日志追加进 `run.log`；停 `kill -- -10061`）。续跑后约 4–5 h。截断基线因 eval4 的 seed 122 不完整不复用，流水线会自己重评；任一评测有失败集会抛错停下（同 `--out` 重起即续跑）。② **第九阶段 agent**（任务书 `$DATA_ROOT/uav_rgb/tmp/phase9-20261109/BRIEF.md`，报告落 `…/phase9-20261109/reports/`）：TEACHER-3DGS（worktree `tmp/wt-teacher-3dgs`，断点 `tmp/agent11-teacher-3dgs/PROGRESS.md`，会起 3DGS 守护进程，输出 `exp-teacher-3dgs-20261109/`）、REFACTOR-TOOLS（`tmp/wt-refactor-tools`）、NICE-FIXES（`tmp/wt-nice-fixes`）。
- **已结束未合并的产物**：eval4 `$DATA_ROOT/uav_rgb/e1-pipeline-20261107-0417-eval4/`（DONE rc=1：截断臂 seed 122 起飞等待超时，其余 7 组完整）；补臂 `…-eval4-extra/`（costmap 重标学生 11/20；截断 seed 122 同条件补跑成功）；3DGS 数据集 B pilot `$DATA_ROOT/uav_rgb/datasets/e1-3dgs-pilot-20261109/`（DONE rc=0，99/100）。
- **SITL 库**：全部是 lib31（profile `cf_sitl_v1:1bc8fedf:lib31`）。`tmp/build-cf-sitl` 21:23 已原地重建为 lib31，`tmp/build-cf-sitl-lib31` 内容相同，DAgger 按路径用它，**不要动这两个目录**；旧 v3.1 备份 `tmp/build-cf-sitl-v3.1-20261109`、旧 v3 `tmp/build-cf-sitl-v3-20261107`，只给冻结 worktree 复现旧结果用（新 Python 会拒绝它们）。
- 本机 GPU：**RTX 2080 Ti**（驱动 580.119.02）；每次会话先 `nvidia-smi -L`。eval3 / sgvis / 森林基准是 4080 + lib v3 的历史数字，新臂只和 eval4（scoreboard §0）或同条件对照臂比。
- 方案效果盘点：`docs/experiments/2026-11-07-approach-scoreboard.md`；方向计划最新一节：`docs/PLAN_2026-11-07_demo_and_paper.md` 「更新 2026-11-09」；修复清单：`tmp/phase3-20261107/FIXLIST_R2.md`（A/B/C/D 批次状态见下）；本轮 6 份只读分析报告：`$DATA_ROOT/uav_rgb/tmp/analysis-20261109/{PLAN_STATUS,WORKTREES,EXPERIMENTS,AUDIT_SRC,AUDIT_SIMTOOLS,AUDIT_SIM}.md`；主会话 worklog：`docs/worklog/2026-11-09-1640-resume-analysis-and-merge.md`。

## 2026-11-09（Cursor 会话接手）

### 已完成的事项

- 16:40 盘点现场：main @ 1552899、207 提交、GitHub 同步；两个守护进程 DONE 未记录；四个 worktree 未提交；第七阶段 agent 未开工。派 6 个只读 agent（PLAN-STATUS / WORKTREE-AUDIT / EXPERIMENTS / AUDIT-SRC / AUDIT-SIMTOOLS / AUDIT-SIM），报告在 `tmp/analysis-20261109/`。
- 17:05 合并 `wt-r2-uidocs` 的 5 个无冲突文档 + worklog（045f759）；README / CLAUDE / HANDOFF / sim/README 取 main（worktree 侧更旧且把 GPU 写成 4080）。
- 17:10 合并 VIZ-LAYOUT 二轮（271e657：`e1_body.py` 两域 E1 机体、chase_cam 录像补丁、VIDEO_QUALITY 三档、ffmpeg libx264 VideoSink、reel v2 配置）；删 eval_closed_loop 重复键、requirements 两行都留、不带 demo_3dgs_callinstrasse 改动；四组测试 + 3DGS video 自检 + reel self-check 全 PASS。
- 17:11 短片 v2 守护进程起跑（见头部）。
- 17:15 修 REVIEW2_UIDOCS M1：`train_student_with_video` 对 cf_sitl 加 `--vehicle e1_mini`（85eb7ef，修前红 ValueError）。
- 17:30 文档落地：sgvis（不通过判据）与森林 lib v3 进 demo-plan §3.4/§3.5、scoreboard §1/§4/§5；demo-plan §3.1 的 dev F1 0.38→0.396（抄了 epoch 20）、外径 0.18→0.20；PLAN「更新 2026-11-09」（决策：层 1 关闭、DAgger 起点 = 截断臂、基准换代 eval4 = 2080 Ti + lib v3.1 + 新口径、第七阶段重派）；CLAUDE/README/sim-README 的 GPU 改回 2080 Ti。

- 17:40 合并 FIX-SITL（a156800，lib v3.1）：`tmp/build-cf-sitl` 重建 v3.1（ctest 10/10、selftest 33/33、40 种子 0 红），旧 v3 移 `build-cf-sitl-v3-20261107`；`sweep_seeds.sh` 构建目录改必填；worklog `docs/worklog/2026-11-07-1610-fix-sitl.md`。
- 17:50 合并 FIX-3DGS D1/D5/D6（2899428；21 + 6 测试 OK）；worklog `2026-11-07-1610-fix-3dgs.md`。全量 `check.sh` PASS（CTest 30/30、cf_sitl 9/9、selftest 33/33）；`git_mirror_alvln.sh` 推 GitHub d875daf → 1e1a2ce。
- 17:13 短片 v2 DONE rc=0（239 s 2560×1440 h264 61.7 MB；短版 57 s；`stills_v2/` 11 张）。
- 17:22 起 GPU 对拍守护进程 `eval3-gpucheck-20261109`（见头部）。
- 17:55 第八阶段 6 个开发 agent 派出（`tmp/phase8-20261109/BRIEF.md`）；worktree `tmp/wt-{fix-a,teacher-cost,dagger-gz,student-select,fix-b,fix-sim}` 基于 2899428；空的 `wt-fix-b` 已删并重建。FIXLIST 状态：A → FIX-A 做中；B → FIX-B 做中；C 完成；D 的 D1/D5/D6 完成、其余 → FIX-SIM 做中；E 完成。

- 18:40 用户追问：短片路径、worktree 暂不删、代码未改完、3DGS 场景要一起跑。盘点已下载 3DGS：已配路线 4 个（Callinstrasse / Wanderland 1MlUucug / garden / bicycle）、已下载未建场景 1 个（stump，缺尺度参照）；luigi / synthetic 是玩具场景。
- 18:47 下载 treehill / flowers / truck / train（Inria models.zip 按 Range）守护进程；19:18 停：代理 127.0.0.1:7897 无进程监听，HuggingFace / GitHub 直连超时，Inria 直连 29 KB/s（一个场景约 8 h），按用户「下载不出来就放弃」处理，只留 treehill 的 cameras.json / cfg_args / input.ply。第二个 Wanderland 场景同因放弃。
- 18:57–19:10 3DGS 跨域评测：先按路线调 `eval_3dgs`，每次调用加载约 200 s（每集只要 4–12 s），停掉改成每场景加载一次的驱动 `xeval_3dgs_driver.py`（逐集仍调 `collect_3dgs.run_episode`，参数照 eval_3dgs / collect_3dgs 主函数）；第一次重起时脚本变量叫 `GROUPS`（bash 内置只读数组）导致组名变 '0'，改名 `EVAL_GROUPS` 后 19:10 正式起跑。gsplat 用 `torch-cache/extensions-sm75-20261109`（sm_75 缓存，热身确认不重编）。
- 19:16 GPU 对拍 DONE（rc=1，6 集墙钟超时）：BC 7/17（碰撞 7）、截断 15/17（碰撞 1），逐集成功一致 13/17 → 写进 demo-plan §3.3 补记与 scoreboard §1；结论：eval4 同机重跑全部臂、用 sim09.v2、放宽超时。
- 19:15 早期观察：3DGS 教师在 hold 1.0 下目标附近左右来回转（bicycle r1 / r5、garden r4 多集耗尽步数），是已知 L/R 死锁（FIXLIST D9）在大步长下更易触发；截断学生在 garden 前 4 条路线 20 集撞 19 集。

- 19:25 STUDENT-SELECT 交付并合并（11fefde）：`--save-every-epoch`、`tools/select_ckpt.py`、`tools/probe_two_frame_cf.py`；三 seed best val macro-F1 0.426/0.407/0.394；双帧不进流水线。eval4 加三个额外臂（闭环看训练噪声）：`$DATA_ROOT/uav_rgb/exp-student-select-20261109/e1-noise/seed{0,1,2}/run/ckpt_best.bin`（seed0 权重 = `ckpt_trunc_distill.bin`，可与截断臂合并）；可选 select_epoch 版 `seed0/ckpt_ep20.bin`、`seed1/ckpt_ep11.bin`、`seed2/ckpt_ep29.bin`。
- 19:27 派 SCENE-3DGS（只接 stump；worktree `tmp/wt-scene-3dgs`，断点 `tmp/agent10-scene-3dgs/PROGRESS.md`；用户若给尺寸参照写进 `tmp/agent10-scene-3dgs/USER_SCALE.txt`）。

- 19:35 DAGGER-GZ 交付并合并（e5e2206）：`tools/dagger_gz_pipeline.py` + 18 项测试、`preprocess --allow-mixed-dynamics` + 红测；smoke 全链 rc=0。正式 3 轮约 6 h，等 FIX-A / FIX-SIM 合并与 eval4 后由主会话起（报告 §0 有一行命令，起之前改成从 main 跑）。
- 19:38 「60 个独立 test 几何」核实：base 任务总共约 794 种几何（seed 扫到 12000 也没有新的），v5 test 分区 71 个；0417 / sgvis 碰到的 24 个全在它们的 test 分区（按几何组划分，E1 学生从没训练过）；旧 X3 学生（v3 salt）在 train/val 用过其中 31 个。现行排除规则（三个采集集碰过的全排）剩 24；只排 X3 学生训练过的剩 40；E1 学生之间比较可用全部 71。**待用户定 M3 的 n=60 口径**（建议：E1 臂用 71 个里的 60 个，旧 X3 学生只在它没见过的 40 个上评或不进 n=60 表）。

- 19:33 / 19:42 3DGS 跨域评测与教师 hold 0.5 对照轮 DONE；20:26 stump 两轮 DONE。结论写进 `docs/experiments/2026-11-09-xeval-3dgs.md`、scoreboard §4b、PLAN「19:30 之后」：柱阵学生在 4 个真实场景 SR(stop) 0.24–0.32 ≈ 盲前进 0.31（p 0.13–1.0），教师 0.83；教师 hold 0.5 = 0.98 / hold 1.0 = 0.83（D9 左右来回转）。
- 20:20–20:40 合并（agent 未发最终回复的三个按 worktree 现状由主会话验证后合并）：FIX-B 392b3db（与 STUDENT-SELECT 的 CMakeLists 冲突两边都留；合并后 src 构建 0 warning、ctest 34/34）、FIX-A b3737c4（10 组测试含 DAGGER-GZ 18 项通过）、FIX-SIM a6b5eb6（3DGS 86 OK、cf_sitl_exec 5 OK、lib31 ctest 10/10 selftest 33/33）、SCENE-3DGS 5cace61（stump，8 OK）、e1_pipeline 插件目录环境变量覆盖 dabac32。
- 待合并后清理：三处「按 GPU 算力拼 gsplat 缓存目录」的函数（demo_3dgs_routes / dagger_pipeline / scene_import_mipnerf）合一；dagger_gz_pipeline 的 helper 改为 import pipeline_common；stump 补 ToF 地形打标（route_check）。→ 前两项 22:42 派给 REFACTOR-TOOLS；stump 21:33 主会话做完（见下）。
- 21:05 TEACHER-COST 交付并合并（fda2923）：costmap 教师 20/20、碰撞 0（legacy 同条件 20/20）；重标学生 14/20 vs 截断 12/20（p=0.754，lib v3.1 + sim09.v1）；软标签 α=0.5 无类权重 5/20，软标签线按预注册停。`check.sh --python-only` rc=0。
- 21:20 `e1_pipeline` 加 CFG `teacher_planner`（`E1_TEACHER_PLANNER`，默认 astar 时命令行逐字不变）透传到采集与评测 teacher 组 + 测试（修前红 `'--teacher-planner' is not in list`），3a6dce5。
- 21:23 `tmp/build-cf-sitl` 原地重建为 lib31：先 `cp -a` 备份为 `build-cf-sitl-v3.1-20261109`，`cmake --build`（28 s），ctest 10/10、`cf_sitl_selftest --params sim/dynamics/e1_mini.json --seed 1` 33/33；gz 插件与 lib31 目录逐字节相同，proc 只差嵌入的构建路径；`probe_lib_version` 新目录 31、备份被拒。扫 `/proc` 确认没有进程在用旧目录。
- 21:24 3DGS 数据集 B pilot DONE rc=0：5 场景 × 20 集到达 99/100，唯一碰撞是 Wanderland r5 seed 1501 出生在栅栏边、第 4 步撞（截断会丢）；四个动作都出现，低质帧 ≤ 1.1%。放量等用户定 hold。
- 21:29 eval4 补臂（`e1-pipeline-20261107-0417-eval4-extra/`，PGID 505946）：costmap 重标学生按 eval4 条件重评 → 22:01 DONE，11/20。
- 21:33 stump ToF 地形打标：6 条路线全部 `agl_model_unverified`（路径下地物 0.4–1.2 m），写进 `docs/experiments/3dgs-site-stump.md` §7。
- 21:40 第九阶段任务书 `tmp/phase9-20261109/BRIEF.md`；三个 worktree 基于 3a6dce5（`wt-teacher-3dgs` / `wt-refactor-tools` / `wt-nice-fixes`）。22:42 三个 agent 派出（21:35 第一次派 TEACHER-3DGS 时报「账户余额不足」立即退出，没有任何改动；会话随后 21:45–22:39 中断，22:39 用户要求恢复后重派）。23:05 核对 TEACHER-COST / FIX-A 的最终回复：两个 worktree 的改动全部已在 main（TEACHER-COST 收尾修的锁测试浮点容差也在 fda2923 里）。
- 22:36 eval4 DONE rc=1（截断臂 seed 122 `arm_takeoff→READY超时 90s`，0 步；其余 7 组完整）→ 同条件补跑 seed 122（PGID 581057）22:44 成功 39 步。结论进 scoreboard §0：训练种子 0 / 1 / 2 = 12 / 20 / 10（seed 1 vs 2 p=0.002），单种子方案臂两两 p ≥ 0.73；PLAN「22:50 之后」。
- 22:36 DAgger 正式 3 轮由等待脚本自动起（等待脚本只看 DONE 存在，不看 rc；截断基线不复用、流水线自己重评）。
- 22:55 文档提交 23c6212，`check.sh --python-only` rc=0，推 GitHub（ALVLN b76c37e）。
- 23:10 REFACTOR-TOOLS 交付并合并（002b7bc）：gsplat 缓存目录三份实现收进 `pipeline_common.torch_extensions_dir`，`dagger_gz_pipeline` 的 log/read_json/write_json 改用 pc（run/sh/mark/need 同名不同义保留）；主会话复跑 6 组测试通过。
- 23:15 合并后续（主会话，各带红测）：`dagger_gz_pipeline.eval_done` 改为 `pc.eval_finished`（半成品 partial eval.json 不再当评完，修前红 `True is not false`）；`seeds60` 直接取 `EVAL_SEEDS_BASE_60`，删 `pick_up_to` 与 CFG `eval60_exclude`（修前红：返回严格规则的 24 个）；`scene_import_wanderland` 的第四份缓存目录函数收进 pc（修前红 `has no attribute 'pc'`）。main 上 DAgger `--dry-run` rc=0。
- 23:35 NICE-FIXES 交付并合并：AUDIT_SIMTOOLS Nice #8 已不复现（e1_pipeline 续跑会把只剩 `videos/` 的录像组目录挪开重跑，补锁测）；#9 audit 把 predictive 教师集单列「不可复算」；#10 `pick_test_seeds` 坏参数由 argparse 报错；AUDIT_SIM Nice #6 首帧超时后读 gz `/stats` 报世界步长不符（只改 Python）；起飞等待改按仿真 20 s 计（775 集实测 reset→READY 最长 9.49 s），墙钟 300 s 兜底，等落地改仿真 3 s。主会话审了 `/stats` 读取（10 s 超时、与 TopicSub 同一进程环境、本机 gz-transport13 支持 `--json-output`）与 `--task` 可选值（与 split_manifest 支持的五个任务一致）。
- 22:55 用户定三件事（见关键决策）→ `tools/eval_seeds.py` 加 `EVAL_SEEDS_BASE_60` / `EVAL_SEEDS_BASE_X3_40` + `test_base_60_and_x3_40`（修前红 `AttributeError: … no attribute 'EVAL_SEEDS_BASE_60'`）；71 个 test 几何、X3 train/val 碰过 31 个、剩 40 个，与 19:38 的核实一致。给正在跑的 DAgger 预写 `full-1109/eval_seeds60.json`（60 个、几何两两不同）。

### 关键决策

- 见 PLAN「更新 2026-11-09」决策 1–5。
- 用户 22:55：① M3 过线判据维持原样（相对 eval4 BC，n≥60 区间不重叠），不补训练种子；② n=60 用 E1 口径（E1 臂用 71 个 test 几何里的 60 个 = `EVAL_SEEDS_BASE_60`，旧 X3 只评 `EVAL_SEEDS_BASE_X3_40`）；③ 3DGS 数据集 B 整场景留出，bicycle 只作 test。
- 合并顺序：先文档与可视化（不碰 `sim/cf_sitl`、`sim/3dgs`），等 AUDIT-SIM 收尾再合并 fix-sitl / fix-3dgs，避免审计读到半合并状态。

### 未完成的待办

- GitHub：23:40 已推到本地 d060ac0（ALVLN `915788a..e82c865`；推之前 `check.sh --python-only` rc=0，日志 `tmp/analysis-20261109/check-py-d060ac0.log`）。TEACHER-3DGS 合并后再推（`bash tools/git_mirror_alvln.sh`）。
- 第九阶段 3 个 agent 交付 → 审 diff → 合并 → `check.sh` → 推 GitHub。TEACHER-3DGS 过线后：`demo_3dgs_routes` 加 CFG 透传 `--teacher-planner`，数据集 B 的 hold 按结果给用户建议。
- DAgger 正式 3 轮（见头部）：盯 `status.json`；若因评测失败集停下，同 `--out` 重起。eval60 读预写的 `eval_seeds60.json`（E1 口径 60 个），只评 DAgger 臂；M3 表里的基线（BC / 截断 / sgvis）在 `EVAL_SEEDS_BASE_60` 上另起评测，旧 X3 在 `EVAL_SEEDS_BASE_X3_40` 上评。
- 正在跑的 DAgger 用的是 `wt-eval4` 里的旧 `eval_done`（不看 partial）：**若手动停 DAgger 再续跑，先把各 `eval20-*` / `eval60-*` 目录里 `eval.json` 带 `partial: true` 的挪开**，否则半成品会被当成评完跳过。自然跑完或因失败集停下不受影响。
- eval4 的教师与截断新录像（`eval-teacher/videos/`、`eval-student-e1-trunc/videos/`）给短片 v3；短片 v3 等用户验收 v2 后再做。
- **3DGS 数据集 B**：pilot 过审（99/100）；划分已定（bicycle 只作 test，val 按路线留出）；TEACHER-3DGS 合并后实现 split_policy（`collect_3dgs` + `preprocess`），再按定下的 hold 放量 ≥300 集 → 打包 → 训 S_B → 两域评测。
- D4（E1 护罩方框四角离中心约 0.122 m，3DGS 碰撞圆柱半径 0.102 m）需要真机尺寸（118 mm 轴距 + 桨）才能定，未动。
- NICE-FIXES 留下的小项（都不挡当前实验）：`sim/tools/smoke_gz.py` 自己的 90 s 墙钟起飞等待没改；`/stats` 读法没在真 gz 上跑过（失败路径的诊断信息）；predictive 教师集要复算得先补记 cf_stab 速度与在途动作，`campus_identity` 仍拒收 predictive 采的 campus.v1 数据（predictive 现在没有流水线在用）。
- 用户待拍板：① 3DGS 数据集 B 的 hold（等 TEACHER-3DGS：hold 1.0 教师过线就建议 1.0 以便和 Gazebo 混训，否则 0.5）；② 短片 v2 验收与 tag `demo-2026-11-12`；③ worktree 删除（暂不做）；④ PLAN §8 四项。

## 第三阶段（2026-11-07 05:10 起）

用户原话：仿真里的无人机不像真机、可视化可能有 bug、要真实仿真环境、读代码/注释/git、用马尾辫 skill、跑测试和 demo、读三处硬件网址、调研浙大高飞/中科大、能改的直接改、并行 agent 不超上限。

- 05:15 接手时：E1 流水线 PID 424699 在 collect 步（156/300 集在 `.staging`）；forest agent 两个守护进程 DONE；3DGS 多路线守护进程 DONE rc=1（6 路线 × 2 集完成、11/12 到达；pilot 阶段 route_2 因 agent 边跑边改 `collect_3dgs.py` 报 `NameError: ANOMALY_BACK_M`，现文件已完整）。
- 05:18 forest / 3dgs-routes 两位 agent 的未提交改动跑单测全绿后按归属提交：`1825c8b feat(sim/tools) forest_e1 接管线`、`4a3f4f6 feat(3dgs) 多路线 + A* 教师 + demo_3dgs_routes`。两份 worklog（untracked）占位符待填。
- CF-Drone 本地 36 文件改动只是 CRLF（`git diff --ignore-all-space` 为空），固件与 e7f507f 一致。
- 05:25 建 5 个 worktree（`$DATA_ROOT/uav_rgb/tmp/wt-{sitl,viz,data,3dgs,src}-20261107`，分支同名），公共简报 `tmp/phase3-20261107/BRIEF.md`，报告目录 `tmp/phase3-20261107/reports/`。理由：流水线逐集起新进程读主工作树的 `sim/tools/*.py`、`e1_mini.json`，并 mmap `tmp/build-cf-sitl/*.so`、用 `build/check/` 二进制；agent 直接改主目录会让数据集前后集不一致。
- 05:28 派出 5 个并行 agent（上限 6）：SITL（固件在环保真度、倒飞/悬停漂移根因、`build-cf-sitl-s3`）、VIZ（看真实视频帧找可视化 bug）、DATA（教师/采集/评测/审计/preprocess，森林膨胀按 (vehicle,task)、preprocess 跨族打包、compare_datasets 骨架）、3DGS（pilot 重跑守护进程 + 真实场景评估 + 相机一致性）、SRC（C++/CUDA 读审 + B4 输入一致性对拍，`build-src-s3`）。都不 commit，不起 Gazebo，`--parallel 2`。
- 05:50 用户拍板：相机参数按老实验（60°/320×240，Gazebo 与 3DGS 统一；Callinstrasse scene.json 的 64.9° 待 3DGS pilot 结束后改回并重跑 pilot）；排期同意；论文机器人/视觉并齐；用户团队将实地自采 3DGS（规范 `docs/DATASET_3DGS_SELF_CAPTURE.md`）；视频优先。
- 05:55 v0 demo 短片：`$DATA_ROOT/uav_rgb/demo-e1-20261107/reel/demo_reel_v0.mp4`（296 s，`tools/make_demo_reel.py`，3DGS 6 路线 + 森林）。SRC 分支已审并合并（752fd9f）；GitHub 到 45336a4。
- 06:00 ALGO / 3DGS / DATA 三份报告收齐（`tmp/phase3-20261107/reports/`）。SRC(752fd9f)、DATA(9edf915)、3DGS(6842cab) 已合并进 main 并推送；VIZ 已在分支 fabecb3 落提交，等流水线 DONE 再合并（它改 E1 模板，会影响正在跑的评测）。
- 3DGS P0：Callinstrasse 之前把相机平面当地面，nav z=2 实际离地 3.7 m，已修（nav_to_world t_z −1.6）。按用户决定 FOV 改回 60°（备份 scene.json.bak-20261107-0605-fov649），v3 路线+pilot 守护进程 PID/PGID 607752（`demo-e1-20261107/3dgs-callinstrasse-routes-v3-fov60/run.log`，pilot 输出 `datasets/e1-3dgs-callinstrasse-pilot-v3-fov60`，停：`kill -- -607752`）。
- 06:10 规划 v2 算法定稿：P1 信念边际化 kino cost-to-go 软标签 + DAgger（主）、P2 双帧 + 深度分带辅助头、P3 探索；RL 教师改为 P1 后的 RL 微调；场景清单与评测协议进 `docs/PLAN_2026-11-07_demo_and_paper.md`。
- 06:20 第四阶段派出 5 个开发 agent（+SITL 共 6）：TEACHER-P1（`plan_costs` + `teacher_belief.py` + 3DGS `--policy student` + `dagger_pipeline.py`，Callinstrasse 小规模硬/软标签对照）、STUDENT-P2（UAVR 升版双帧/prev-action/深度分带、`in_c=6`、辅助头、逐格 CE 算子、checkpoint v6、infer 协议）、SCENE-A（Wanderland 调研下载接入 + 碰撞代理 v3 网格真值对照）、SCENE-B（Mip-NeRF 360 garden/bicycle 接入 + `tools/scene_probe_quality.py`）、EVAL（SPL/CR/task_success 列、`tools/stats_report.py`、compare_datasets 补全、论文表模板、四组对照表）。worktree `tmp/wt-{teacher-p1,student-p2,scene-wanderland,scene-mipnerf,eval-matrix}`，简报 `tmp/phase3-20261107/BRIEF4.md`。
- 06:40 流水线 DONE rc=0：四组对照 n=11（20 seed 只有 11 个独立几何）：教师 10/11、新 E1 学生 6/11、旧 X3 学生 2/11、盲前进 0/11（`docs/experiments/2026-11-07-e1-demo-plan.md` §3.1）。
- 07:00 SITL(50cd5ee)、VIZ(b918ee1)、SCENE-A(88357bc) 合并进 main；SITL 库 v2 重建到 `tmp/build-cf-sitl`（旧库 `build-cf-sitl-v1-20261106`），ctest/自检/smoke 全过；`check.sh` 全过（Studio GUI 测试按 DPI 缩放窗口 e325add）；真 Gazebo 1 集教师录像验证新链路（`tmp/gz-validate-20261107/teacher-seed58/videos/seed_58.mp4`）。
- 07:11 第二轮四组重评守护进程：`e1-pipeline-20261107-0417-eval2`，PGID 694826，20 独立几何 × 4 组，lib v2，`--from eval`（run/ ds/ 软链到 0417）；停：`kill -- -694826`。
- 07:20–07:30 STUDENT-P2 落提交 `ed25f52`（分支 student-p2，未合并，等 eval2 结束再合并并重建 build/check）；EVAL 合并 e33e816。
- 07:38 用户新授权：可加派 agent 并行审核；数据盘已扩（余 78 GB），需要的内容直接下载；可并行跑验证。
- 07:50 第五阶段派出 4 个独立审核 agent（+TEACHER-P1、SCENE-B 共 6，满上限）：REVIEW-P2（student-p2 分支 42 文件，worktree `tmp/wt-review-p2` 基于 ed25f52）、REVIEW-SITL（2b479cc 执行器修复，`tmp/wt-review-sitl`）、REVIEW-EVAL（8375325 SPL/stats_report/compare_datasets + pick_test_seeds，`tmp/wt-review-eval`）、REVIEW-3DGS（c4be9fb 碰撞代理 v3/Wanderland + e4184c3 规划/采集/demo，`tmp/wt-review-3dgs`）。简报 `tmp/phase3-20261107/BRIEF_REVIEW.md`；报告 `tmp/phase3-20261107/reports/REVIEW_{P2,SITL,EVAL,3DGS}_20261107.md`；各自构建目录 `tmp/build-review-<name>`。规则：ponytail-review 格式；Must fix ≤30 行直接在自己 worktree 修（先写会红的测试），不 commit；每人最多 1 个 gz 实例。
- TEACHER-P1 中间结果（07:28，Callinstrasse pilot 20 集、6 路线 × 3 集评测）：hard SR 12/18、soft(K=8, α=1 步) SR 4/18、hard_plain 13/18 —— 软标签第 0 轮明显更差，agent 在试 α=0.25 与软硬混合，并跑 DAgger 第 1 轮（PGID 713232）。合并 P1 前要看清原因，不能只看 argmax 一致率 91%。
- 07:55 独立核对 P1 统计（`tmp/main-session/P1_soft_label_diagnosis_0805.md`）与 TEACHER-P1 报告 §3–§4 一致：决定性消融「只把 8.7% 标签换成 kino argmax 硬标签」SR 13/18→5/18，问题在 `teacher_kino` 代价模型（走廊小角度修正判为不值得 + 剪枝键无速度让 SAFE 代价被低估），不是软标签本身。P1 下一步方向：示范与标注统一到同一代价模型（给 `astar_occ` 实现逐动作 cost-to-go），再做软 vs 硬。
- 机器约束：cgroup CPU 配额 12 核（不是 88），负载 32、20% 周期限流。排队的验证：森林跨场景评测（teacher / e1-new / forward × forest_e1 sparse 20 独立几何 `7,8,19,22,23,39,53,64,71,86,90,102,110,134,135,136,142,145,155,161`），等 eval2 结束释放 gz 再起。
- **08:03 会话中断**（IDE 会话重启，到 12:55 才恢复）：6 个子 agent 与它们起的 gz/渲染/构建进程全部被杀；只有 setsid 守护进程活下来。eval2 08:46 DONE rc=0：教师 19/20、新 E1 学生 7/20、旧 X3 学生 2/20、盲前进 2/20（碰撞 0.05/0.40/0.45/0.90；已填 `docs/experiments/2026-11-07-e1-demo-plan.md` §3.2；SPL 列空，因 eval2 启动早于 e33e816）。用户 YOLO 训练进程（82761）在此期间自行结束（不是我们动的；`YOLOVOmodal_3871538535/logs/full_e4_resume.log` 最后写于 12:05），GPU 空闲。
- 12:58 按用户要求恢复中断的 agent：TEACHER-P1、SCENE-B 的报告/worklog/PROGRESS 在中断前已定稿（待办全勾），不再恢复，直接收报告；4 个审核员用 `resume` 续做（各自 PROGRESS.md 断点：P2 在 F/G、SITL 等 Gazebo 1 集 + 报告、EVAL 在 D、3DGS 等 Wanderland 渲染 + 报告）。
- 13:00 新派 2 个 agent（共 6）：DISTILL（`tmp/phase3-20261107/BRIEF_DISTILL.md`：蒸馏环节 7 个问题，交判断不交改动，报告 `reports/DISTILL_20261107.md`）、VIZ-LAYOUT（`BRIEF_VIZ_LAYOUT.md`：3DGS 三视角从 960×276 统一到 Gazebo 的 1280×720 版式、一份版式实现、重合成已有 3DGS 集、demo 短片 v1；worktree `tmp/wt-viz-layout`）。用户 07:55 的「布局优化」问题（可视化版式 vs 规划排布）没等到回答：按可视化版式理解派了 VIZ-LAYOUT，规划文档更新由主会话自己做。
- 13:11 森林跨场景评测守护进程：`$DATA_ROOT/uav_rgb/xeval-forest-sparse-20261107-1310/run_xeval.sh`，PGID 941204，teacher → student-e1-new → forward 顺序各 20 独立几何（forest_e1 sparse，test），一次 1 个 gz，infer 二进制快照在 `…/bin/`；看 `run.log` / `eval-<组>.log`，结束落 `DONE` + `summary.md`；停 `kill -- -941204`。教训：gz 必须 `UAVRGB_RENDER_BACKEND=software DISPLAY=:20 XDG_RUNTIME_DIR=/tmp/xdg`（同 `e1_pipeline.GZ_ENV`），默认 gpu(EGL) 后端在本容器段错误（nvidia EGL 库是 0 字节桩）；bash 里不能用 `GROUPS` 作变量名（只读数组）。
- 13:19 用户新要求：第五阶段改完并推 GitHub 后，加派多个 agent 按 **GitHub diff** 审核**全部代码**。已草拟第六阶段简报 `tmp/phase3-20261107/BRIEF_REVIEW2.md`：基线 ALVLN `8e7d488`（= uav_rgb `552daac`），6 个审核员按模块分域（R2-SRC / R2-SIMTOOLS / R2-3DGS / R2-SITL / R2-UIDOCS / R2-REPRO 从 GitHub 克隆按文档从零跑），启动时填 HEAD。启动条件：当前 6 个 agent 交付 → 合并 review-* 修复、student-p2（视 REVIEW-P2 + DISTILL 结论）、viz-layout → `check.sh` → 重建 `build/check` → 推 GitHub → 建 worktree `tmp/wt-r2-*` 派出。
- 13:20 scene-mipnerf 已提交 ea62e1f 并合并进 main（c435b49）；teacher-p1 已在分支落提交 a4b932e（**未合并**，等 W2 改向决定）；PLAN 追加 13:40 更新（99161b1）；GitHub 镜像推到 b2d7230。
- 13:25 收 REVIEW-3DGS、REVIEW-P2 两份报告。合并：`review-3dgs`（demo 续跑核对 run.json 配置，83edb8f → 2c49fac）；`review-p2`（含 student-p2 全部 + dilate_by_envelope 网格截断，75e314e → 7587e18）；主会话补 REVIEW-P2 唯一 Must fix：`StudentAdapter.__init__` 每集 `student.reset()` + 测试（6749eb2，test_collect_eval 17/17）。REVIEW-3DGS Must fix #2（Callinstrasse r0/r1/r2/r5 下方无重建地面）按「文字收口」处理：新建 `docs/experiments/3dgs-site-callinstrasse.md` 写清逐路线核实结果与使用口径（demo 可用、定量 2 m AGL 只用 r3/r4、P2 深度辅助目标优先 Wanderland/garden/bicycle）；数据盘 scene.json notes 等 VIZ-LAYOUT 渲染结束再改。
- 13:55 合并后 main 全量 `check.sh` 构建到 `tmp/build-main-check`（日志 `tmp/main-session/check-full-6749eb2.log`）；`build/check` 暂不重建（DISTILL 可能在用 uavrgb_train），过后再重建并推 GitHub。第六阶段先行派出 R2-SRC（`tmp/wt-r2-src`，src/ + 数据格式链，基线 552daac..6749eb2）；其余 5 个 R2 审核员等 SITL/EVAL/VIZ-LAYOUT 合并后派。
- 14:00 收 REVIEW-SITL / REVIEW-EVAL / DISTILL。合并：`review-sitl`（速度环积分随偏航反转 u̇=−ω×u，+ 主会话采纳 Should fix #3：YAW 期间也开位置保持；新 CTest yaw_in_place 0.02–0.10 m；0ac525b）、`review-eval`（评测 seed 同时排除旧 X3 训练几何 t5-full-1155，新 20 seed `1,113,122,153,172,176,180,230,250,536,555,628,683,798,929,990,992,997,1113,1654`；767900c）、`teacher-p1`（d1a170b，无冲突；补 DaggerPolicy.reset f581c8d）。**SITL 库 v3** 重建到 `tmp/build-cf-sitl`（旧 v2 移到 `build-cf-sitl-v2-20261107`），ctest 7/7、selftest 33/33、gz 插件已链 v3。
- 森林跨场景评测（lib v2）在教师组 20/20（13 成功 / 7 碰撞）后由我停掉，目录改名 `xeval-forest-sparse-20261107-1310-libv2-partial`，等 eval3 结束后按 lib v3 重跑三组。
- 14:15 **eval3** 守护进程：`e1-pipeline-20261107-0417-eval3`（PGID 1032381，`run.pid`），lib v3 + 新 20 seed（两份训练集零重叠）+ SPL 列 + 第 5 臂 `student-e1-trunc`（DISTILL 建议 1：成功线截断重训 ckpt，`ckpt_trunc_distill.bin`，e1_pipeline 新增 `extra_students`），teacher / e1-new 录像；预计 ~16:00。停：`kill -- -1032381`。
- DISTILL 结论（`reports/DISTILL_20261107.md`）：建议 ① 采集在成功线处终止（18% 帧是越线后朝看不见的目标回正航向，占 YAW 标签 37.8%，学生学成「空画面→转」；截断重训离线误转 22%→5%，eval3 第 5 臂验证闭环）；② DAgger 且专家唯一（collect.py 学生模式加影子教师打 action_expert；3 轮×100 集 β 0.5→0 + 「再采 300 集」对照臂）；③ 教师 L/R 平局按可见几何决定（approach 区 24.6% 转弯帧左右代价差 <0.5 步，18% 靠视锥外的柱）。不建议：P1 现软标签/温度、类权重调参、label smoothing/增强、无深度数据上开 depth-aux、纯 BC 下开 prev-action（反事实探针：prev L↔R 翻转使 YAW_L 帧预测 34:5→18:19，复读机成立）。P2 已合并但 `--prev-action` / `--depth-aux` 不进流水线。
- 14:30 R2-SRC 报告（撞速率限制前已写完）：无 Must fix，7 条 Should fix 多为重列；落了其中「tools/test_*.py 进 check.sh 门禁」（5e2e0c1）。
- 15:00 VIZ-LAYOUT 第一轮合并（cdac554）：`sim/tools/view_layout.py` 两域共用 1280×720 版式；48 集 3DGS 重合成 `views_1280.webm`；**demo 短片 v1** `demo-e1-20261107/reel/demo_reel_v1.mp4`（239 s，22 段，代表帧 `reel/stills_v1/`）；Gazebo 版式逐像素不变。GitHub 推到 e8ed497。VIZ-LAYOUT 第二轮已派（BRIEF_VIZ_LAYOUT §6：E1 部件表两域统一机体、FOLLOW 机位改近、TOP 四旋翼图标、chase_cam 录像补丁、VIDEO_QUALITY 三档 + ffmpeg、重录旧片/重采 3 集异常集、短片 v2 + 60 s 精简版）。R2-3DGS 已派（基于 cdac554）。
- 根分区 `/` 只剩 4.8 GB（/tmp 1.1 GB 是 IDE AppImage 解包、/opt 13 GB，都不是我们的）；所有进程只写数据盘。
- 15:10 R2-SITL 报告：approve、无 Must fix，固件假设逐条核实为真。两条 Should fix 待办（**eval3 结束后做**，因为 `sim/dynamics/e1_mini.json` 被跑着的 gz 每集读取，中途改会让 eval3 口径不一）：① `vel_ki` 0.15→0.30（FORWARD 稳态侧偏 b/ki 减半，7 m 航程偏 0.8→0.4 m；selftest 仍 33/33；dynamics_profile sha 会变，记为 lib v3.1）；② selftest 阈值按 40 种子扫描修（场景 1 加计链阈值 1.0° 实为 2σ、6a 缺光流随机游走项、6b 97 s 真饱和超 README 69 s 包络），脚本在 `tmp/agent7-r2-sitl/seeds/`。Nice：E1 模板护罩四角 0.120 m 伸出碰撞半径 0.102（交 VIZ-LAYOUT 二轮部件表时一并对齐）；`templates/uav_rgb_e1.118fa38c.sdf` 无代码引用但它是 0417 训练集的模板存档，**保留**（provenance）。
- 15:20 R2-SIMTOOLS 报告：Must fix 1 条已修并合并（e1_pipeline.evaluate 等齐各组再查 eval.json，否则首组缺文件抛出留孤儿 gz；ac1d049）。审核后的修复批次汇总在 `tmp/phase3-20261107/FIXLIST_R2.md`（A：sim/tools 流水线 7 条，含**评测器在成功线停、metric_version 升版**、seed 清单单一来源、helper 去重、SPL 参考净空改机体半径；B：src 5 条；C：SITL v3.1 主会话做；D：3DGS 等 R2-3DGS）。批次 A/B 在 DEV-DATA、R2-3DGS 交付后派 2 个 FIX agent。
- 15:35 GitHub 镜像推到 6d7c258（= uav_rgb 9dbe07b）。派 R2-UIDOCS / R2-REPRO（基于 9dbe07b，`BRIEF_REVIEW2` §4 已填）。
- 15:50 R2-3DGS 报告：Ship、无 Must fix、Should fix 6 / Nice 7（A* 教师「对准后前向 0.4 m 被堵」L/R 死锁，voxel 0.1 场景构型真实存在，修法 `PLAN_HARD_M=0.1` 要升 TEACHER_VERSION → 并入 W2 教师改版；eval 学生集 `executed_by` 错标；video.py 标题恒 teacher；`step_probe` 重复实现；scene.json notes 未同步）。worklog 合并 6c4a0b5；拍板写进 `FIXLIST_R2.md` 批次 D（D5–D12）。
- 15:40 **eval3 DONE rc=0**（lib v3、20 零重叠几何）：教师 20/20、**截断重训 13/20**（乱飞 2、碰撞 5、SPL 0.59）、硬标签 BC 10/20（乱飞 6、碰撞 2、SPL 0.39）、旧 X3 4/20、盲前进 2/20。配对：截断 vs BC b=6/c=3 p=0.51；Cochran's Q p<0.001。`stats/eval3.md`。填 demo-plan §3.3；新建 `docs/experiments/2026-11-07-approach-scoreboard.md`。
- 16:00 森林跨场景 **lib v3 重跑**：`xeval-forest-sparse-20261107-1600/run_xeval.sh`，PGID 1195540，两车道（teacher→forward；e1-new→e1-trunc），冻结 worktree `tmp/wt-xeval-forest`@6c4a0b5，插件 `tmp/build-cf-sitl`（v3），infer 快照 `OUT/bin`。跳过条件 = eval.json 且 failed_count==0（lib v2 那轮学生组 20/20 EGL 失败的 eval.json 被当「已评」跳过，教训）。停：`kill -- -1195540`。
- 16:10 DEV-DATA 交付（12 文件 +735/−37）：`collect --stop-at-goal`（成功线 = 最远柱 x+1.0）、`--tiebreak visible`、`--policy student` 影子教师 + `--beta/--dagger-round`；audit `episode_length`；默认 12000 帧逐位不变。主会话复跑六套件全绿后合并 **bd4f626**。派 FIX-SITL（批次 C，`tmp/wt-fix-sitl`，构建 `tmp/build-fix-sitl`）、FIX-3DGS（批次 D，`tmp/wt-fix-3dgs`），简报 `BRIEF_FIX.md`。
- 16:17 **sgvis 流水线**：`e1-pipeline-20261107-1620-sgvis`，PGID 1216165，`E1_STOP_AT_GOAL=1 E1_TIEBREAK=visible E1_EXTRA_STUDENTS=student-e1-trunc=…`，从 pilot 起全流程；冻结 worktree `tmp/wt-e1-sgvis`@c8b9ccf（e1_pipeline CFG 加环境变量覆盖），`UAV_RGB_BUILD_DIR=OUT/bin`（train/infer 快照）；teacher / x3-old / forward / e1-trunc 四个 eval 目录软链到 eval3（同 seed 同库同二进制，按「已有 eval.json」跳过），只评本轮学生并录像。停：`kill -- -1216165`。预计 19:00。
- 16:40 PLAN 追加更新（W2 实施顺序：标签定义层 → DAgger 层 → 统一代价模型层；M0 关闭；M3 过线判据相对 eval3 基准 n≥60）。
- 16:45 R2-REPRO 报告（从 ALVLN 镜像 6d7c258 克隆按文档从零跑）：代码每步都能跑通，但只带 GitHub + 文档的人会卡在 README 第 4 行 `check.sh`（venv 缺 cv2）和 README 第一条 Gazebo 命令（默认 gpu 后端段错误）；固件来源无文档。4 Must fix / 7 Should fix 全部处理：文档修补 6 文件合并（ae0b031）；代码侧主会话修 `env.sh` PATH 拼接 bug（`${!var:+:${!var}}`，干净 shell 实测 nvcc 可见、二次 source 幂等）、`tools/requirements.txt` 加 `opencv-python-headless>=4.8,<6`、`check.sh` SKIP 进 stderr + 末行 PASS 列出未检查段。
- 16:55 **check.sh --python-only 抓到 DEV-DATA 合并的回归**：`collect_one` 现在给 `student.act(msg, prev_action=…)`，`sim/tools/test_rendering.py` 的 mock Student 没有该参数 → 3 failures。修：mock 签名对齐 `StudentPolicy.act(msg, prev_action=None)`；test_rendering 6/6 OK，重跑 python-only 全量见 `tmp/main-session/check-python-only-1658.log`。教训：子 agent 只跑自己域的套件，合并前主会话要跑一遍 `check.sh --python-only`（4–5 min）。
- 17:10 **第七阶段：按大方向优化算法**（用户 17:01 要求）。简报 `tmp/phase3-20261107/BRIEF_ALGO.md`（§0 算法 agent 公共规则：什么算优化 / 禁止项 / 冻结口径表 / gz 闸门；§1–§4 四个 agent）。先派两个（并发 6）：**TEACHER-COST**（`wt-teacher-cost`：teacher.py `geodesic_field` + `plan_costs` + `plan_action_costmap`，接 `--teacher-planner costmap`，离线重标分析，闭环 ① costmap 教师 20 seed 预注册 SR≥19/20 碰撞 0，闭环 ② trunc 重标学生对照 eval3 截断臂 13/20，软标签 α∈{0.25,0.5,1} 离线）、**DAGGER-GZ**（`wt-dagger-gz`：`tools/dagger_gz_pipeline.py` 3 轮 β 0.5/0/0 × 100 集 + more_demos 对照臂 + 基线复用条件 + 60 seed 清单 + 专家不一致率；测试；森林 DONE 后 2 gz smoke；正式跑由主会话在 sgvis DONE 后起）。排队：**STUDENT-SELECT**（逐轮 ckpt + `select_ckpt.py` 空画面 YAW 率判据 + 训练噪声 3 seed + 双帧反事实探针）、**FIX-A**（批次 A：评测器成功线停 + metric_version 等）。gz 闸门：森林 DONE 前任何 agent 不起 gz；sgvis DONE 前每 agent ≤2。
- **异常**：`tmp/wt-fix-b`（分支 fix-b）+ `tmp/agent8-fix-b` 于 15:54:46 从 main 6c4a0b5 建出，空、无进程、无提交，不是本会话或其子 agent 建的（记录里都没有）。未删；派 FIX-B 前先确认来源与内容。
- 主会话 worklog：`docs/worklog/2026-11-07-0515-phase3-main-session.md`（08:00 第五阶段、14:00 恢复与清理、16:50 审核收口与 eval3 小节）。
- 待办（16:50 起）：收 VIZ-LAYOUT 二轮 → 合并 → D7（video.py 标题/结果字）与 D8（scene.json notes）→ 重录四组视频 → 短片 v2；收 R2-UIDOCS / R2-REPRO → 合并文档修补 → 按清单删废弃文件；收 FIX-SITL → 等两个守护进程 DONE → `mv tmp/build-cf-sitl tmp/build-cf-sitl-v3-20261107` 就地重建 v3.1 → 森林/后续评测都用 v3.1；收 FIX-3DGS → 合并；派 FIX-A（含评测器成功线停 + metric_version 升版，改完 eval3 五组同 seed 重算）/ FIX-B；sgvis 出数 → 对照截断臂 13/20 与碰撞 → 起 DAgger 第 0 轮（3 轮 × 100 集，β 0.5→0，带再采 300 集对照臂）；TEACHER-P1b 统一代价模型。
- 旧待办：eval3 后做 SITL v3.1（ki 0.30 + selftest 阈值）并重建库；收 R2-SIMTOOLS / R2-3DGS / DEV-DATA / VIZ-LAYOUT-2 报告 → 合并 → 推 GitHub → 派 R2-3DGS / R2-UIDOCS / R2-REPRO；收 R2-SRC / R2-SITL / R2-SIMTOOLS；DEV-DATA（DISTILL ①②③ 的 opt-in 实现）→ 评审 → Gazebo 对照实验 → 按 Must fix 修/合并 review-* 分支的改动 → 收 TEACHER-P1 / SCENE-B 报告并合并 → 流水线结束后逐个合并分支到 main（先跑 check.sh）→ 真 Gazebo 验证 agent 列的清单 → 填四组对照数字 → demo 汇总页 → worklog → 镜像推送 GitHub（`bash tools/git_mirror_alvln.sh`）→ 清理 worktree。

---

- 上一段更新：2026-11-07 04:05
- 代码仓库：`/root/claude-code-backup-20261028/code/uav_rgb`（main）；GitHub 镜像 `git@github.com:xu967/ALVLN.git` 的 `uav_rgb/` 子目录，用 `bash tools/git_mirror_alvln.sh` 推
- 数据盘：`$DATA_ROOT/uav_rgb`（`/root/rivermind-data/uav_rgb`）；构建产物、数据集、实验输出都在这里，不进仓库
- 任务边界：`$DATA_ROOT/uav_rgb/grill-me/boundary-v4.txt` + `boundary-v5-addendum.txt`；任务板 `docs/TASKS.md`（SIM-E1）；实验计划 `docs/experiments/2026-11-07-e1-demo-plan.md`；长期规划 `docs/ROADMAP.md`、`docs/TEACHER_LINE_PLAN.md`

## 11-07 的守护进程（全部已结束；现役见头部）

| 实验 | 启动 | 进程 | 看进度 | 停 |
| --- | --- | --- | --- | --- |
| （已完成 19:31，rc=0；结果见 demo-plan §3.4）sgvis 流水线 `e1-pipeline-20261107-1620-sgvis`（`--stop-at-goal --tiebreak visible` 重采 300 集 → 审计 → 打包 → 训 30 轮 → 20 seed 评本轮学生 + 录像；其余四组软链 eval3） | 2026-11-07 16:17 | PGID 1216165，`…-sgvis/run.pid` | `tail -f …-sgvis/run.log`、`status.json`；结束落 `DONE` + `summary.md` | `kill -- -1216165` |
| （已完成 17:47，rc=1 = 盲前进 seed 39 一集 gz 段错误；结果见 demo-plan §3.5）森林跨场景 lib v3 `xeval-forest-sparse-20261107-1600/run_xeval.sh`（两车道：teacher→forward、e1-new→e1-trunc；forest_e1 sparse 20 独立几何） | 2026-11-07 16:00 | PGID 1195540，`…-1600/run.pid` | `tail -f …/run.log`、`…/eval-<组>.log`；结束落 `DONE` + `summary.md` | `kill -- -1195540` |
| （已完成 15:40）eval3 `e1-pipeline-20261107-0417-eval3`（lib v3、20 零重叠几何、五组） | 14:11 | PGID 1032381 | `…-eval3/summary.md`、`stats/eval3.md` | — |
| （已停，lib v2 部分）森林跨场景 `xeval-forest-sparse-20261107-1310-libv2-partial`（教师 13/20、盲前进 1/20；学生组因 EGL 后端 20/20 失败） | 13:11 | — | `summary.md` | — |
| （已完成 08:46）第二轮四组重评 `e1-pipeline-20261107-0417-eval2`（20 独立几何，lib v2） | 2026-11-07 07:11 | PGID 694826 | `…-eval2/run.log` 末尾 summary；视频 `eval-teacher/videos/`、`eval-student-e1-new/videos/` | — |
| （已完成 06:40）E1 流水线 `tools/e1_pipeline.py`（300 集采集 → 审计 → 打包 → 训练 30 轮 → 20 seed 四组闭环含三视角视频 → 汇总；pilot 已过） | 2026-11-07 04:25（`--from collect`） | PID/PGID 424699，`$DATA_ROOT/uav_rgb/e1-pipeline-20261107-0417/run.pid` | `tail -f …/run.log`；每步状态 `…/status.json`；结束落 `…/DONE`（rc + 最后一步）；评测各组日志 `…/eval-<组>.log`，视频 `…/eval-teacher/videos/`、`…/eval-student-e1-new/videos/` | `kill -- -424699`（collect_parallel 已装 SIGTERM 处理器，会把 gz 一起收掉） |
| 子 agent「Gazebo forest_e1 场景接入」（随机圆柱森林三档密度接进 scene_gen/collect/eval/audit/e1_pipeline，真 Gazebo 测教师，录 1 段三视角） | 04:19 | 工作目录 `$DATA_ROOT/uav_rgb/tmp/agent-forest/`，断点 `PROGRESS.md` | 同左 | 它自己的 run.pid |
| 子 agent「3DGS 多路线 demo 与数据」（Callinstrasse ≥4 条带转弯路线、三视角视频、20 集 3DGS E1 pilot 数据集） | 04:19 | 工作目录 `$DATA_ROOT/uav_rgb/tmp/agent-3dgs-routes/`，断点 `PROGRESS.md`；产物 `$DATA_ROOT/uav_rgb/demo-e1-20261107/3dgs-callinstrasse-routes/` | 同左 | 它自己的 run.pid |

第一轮 pilot（03:57，旧教师余量）：20/20 集采到，audit FAIL 2 项（8/20 集教师在柱旁 SAFE 死锁后漂进柱子；label_recompute 47/800 是 audit 用 X3 半宽复算的假阳性）。修 teacher/audit（5af664a）后第二轮 pilot（04:17）：17/20 集干净穿过 x≈7 m，label_recompute 0/800；剩 `class_share`（SAFE 3.9%）与 `safe_collision`（3 集柱旁左右摆后擦柱）两项在 E1 口径下放行（擦柱步由 preprocess --drop-collision 丢弃，教师真实 SR 由评测 teacher 组报）。

已有视频：3DGS Callinstrasse 教师闭环三视角（机载/跟随/顶视）3 集，`$DATA_ROOT/uav_rgb/demo-e1-20261107/3dgs-callinstrasse-teacher-48steps/collect/ep_0000{0,1,2}/views.webm`（48 步全 FORWARD，3/3 到达 0 碰撞；路线是直线，正由 3DGS agent 加转弯路线）。Gazebo 三视角视频由流水线评测步的 `--record-video` 产出（teacher 与新学生组），预计 06:30 前后。

另有用户自己的 YOLO 训练（`/root/rivermind-data/YOLOVOmodal_3871538535/train.py`，PID 82761）在用 GPU 约 16 GB、2 核，不要动。

## 已完成

- SITL：`sim/cf_sitl/` 固件在环库（CF-Drone e7f507f 原样编入，1 kHz，ToF/光流/电池/执行器），自检 27 项、打杆阶跃；`tof_airborne_m=0.15` 修起飞前误判 FAILSAFE（13b26df、0c26967、e103a9b）
- Gazebo：`sim/cf_sitl/gz/` CfSitlSystem 插件 + E1 模板 + `collect/collect_parallel/eval_closed_loop/audit --dynamics cf_sitl --vehicle e1_mini`；真 Gazebo 冒烟 0 FAILSAFE；1/4/6 实例采集链路通（cc8bbe6）。真库插件构建在 `$DATA_ROOT/uav_rgb/tmp/build-cf-sitl/gz/`，库在 `…/build-cf-sitl/libcf_sitl.so`
- 3DGS：Callinstrasse 发雾修复（SH3 + 2× 超采样 + 去 >3 m 巨型高斯）、碰撞代理 v2、`--dynamics cf_sitl` 经 `cf_sitl_proc`、三视角视频、`tools/demo_3dgs_callinstrasse.py`（f2e9e0f、c99b97c）
- 可视化：Studio/录像 REVIEW #5–#13/#17/#18 等（a221278）
- 学生 C++/CUDA（已合并 3f27c61）：训练 60 → 2669 样本/秒，推理 p50 6.57 → 0.43 ms，同 seed 逐位可复现；A/B 开关全部默认关（没有一项过门槛）
- 教师线：`sim/tools/teacher_kino.py`（E1 运动原语 kinodynamic A*）+ 新旧教师离线对比；`scene_forest.py` forest_e1 场景族；FAST Lab 精读报告两份
- 采集器健壮性：`collect_parallel` SIGTERM/Ctrl-C 后不留孤儿 gz、不重试、不起下一集（c171106，AUDIT Q1/Q2）
- 一键流水线 `tools/e1_pipeline.py`（552daac）；`tools/check.sh` 在合并后 main 上全过（CTest 27/27 + Python 全绿，2026-11-07 03:52）
- GitHub：ALVLN `main` 已推到 `8e7d488`（对应 uav_rgb `552daac`）

## 关键决策

- E1 与 X3 数字分档，不混报；E1 评测 20 seed 唯一来源是 `tools/e1_pipeline.py` `CFG["eval_seeds"]`（eval3 起；最初的 `180,206,…,1282` 按 gid 去重只有 11 个独立几何，已弃用，eval2 的 `1,58,…,536` 与 X3 训练集重叠，也弃用）；采集 seed 从 3000/3100 起避开它们
- 评测语义 observation、hold 1.0、E1 机体四组对照（教师 / 旧 X3 学生 / 新 E1 学生 / 盲前进）；SR 分母 = 请求集 20
- `calibrated=false`：所有 E1 参数是硬件草案/假设值，demo 必须如实标注；悬停油门杆 0.894 余量只剩 10%，真机称重与推力曲线是下一阶段第一件事
- 采集默认锁 RTF 1.0 + `--no-aux-cameras` + 4 实例；仓库里没有解锁 RTF 的开关（性能余量只做了测量）
- 学生算法 A/B：平移增强对导航标签有破坏性（−0.054 macro_f1），其余在种子噪声内；默认全关
- 镜像脚本按 `--first-parent` 镜像：合并进来的分支在 GitHub 上是一个提交
- 本仓库纯个人学习用途，文档不写商业授权声明

## 用户 04:31 的新要求（两数据集对比）

- 数据集 A = Gazebo「柱阵 → 森林三档」，数据集 B = 3DGS「Callinstrasse 转弯路线」；学生 S_A / S_B / S_AB 在两个域的测试集上交叉评测（教师、盲前进、旧 X3 学生作参照）。计划与矩阵：`docs/experiments/2026-11-07-dataset-compare-plan.md`。对比入口 `tools/compare_datasets.py` 等两个 agent 的 CLI 定下来再写。
- 3DGS 画质结论（04:45）：Callinstrasse 是街面手持采集、2M 高斯铺一整条街，中景可用（Laplacian 方差 472，比 Gazebo 柱阵 140 还高），但靠近墙/绿篱的近景发糊重影、路线最长只有 8–15 m，是数据集本身的限制，不是渲染 bug。更好的选择：H3DGS Campus/SmallCity 预训练（Inria，2.3–9.8 GB，街面 1.5 km 级）、Mill-19/UrbanScene3D 无人机航拍自训 3DGS（gsplat 1–2 h/场景）、或自采校园（最贴合真机试飞场地）。
- 定位结论：当前是「微型无人机单目 RGB 的语言条件反应式导航」，按 AerialVLN/CityNav/OpenFly 口径还不算 VLN；最短补齐路径见计划文档 §6。

## 未完成 / 待办

0. 两数据集对比（上面）：等 forest agent 与 3DGS agent 交付 → B 放量 ≥300 集（建议 hold 统一 1.0）→ 写 `tools/compare_datasets.py` → 守护进程跑 → 填 §2 矩阵
1. 等 E1 流水线跑完（预计 04:00 起 ≈ 2 h）：看 `summary.md`，把四组数字填进 `docs/experiments/2026-11-07-e1-demo-plan.md` §3 的表；teacher / 新学生组的三视角视频在 `eval-<组>/videos/`
2. 若 pilot 的 audit FAIL（`class_share` 之类样本量问题 vs. 执行器问题）：先看 `pilot/audit.json`，确认是样本量再把检查名写进 `CFG["audit_ignore"]` 用 `--from collect` 续跑
3. demo 素材：SITL 自检曲线 PNG（`$DATA_ROOT/uav_rgb/tmp/agent-sitl-tools/selftest-run5/out/*.png`）、3DGS Callinstrasse 视频、Gazebo 三视角视频，汇总成一页给老师看
4. `docs/TASKS.md` SIM-E1 行在流水线出数后改 done 并链 worklog；`sim/README.md` 补 E1 用法
5. 清理：`fastlab-20261106`、`src-algo-20261106` 两个分支已全部进 main，worktree 在 `$DATA_ROOT/uav_rgb/tmp/wt-*`，确认不再用后 `git worktree remove` + 删分支（未删，等用户点头）
6. 教师线下一步（`docs/TEACHER_LINE_PLAN.md`）：DAgger 数据聚合、价值软标签、可见性权重；`teacher_kino` 接入 collect 的 `--teacher-planner`
7. 真机：称重、推力曲线、ToF/光流噪声实测，更新 `sim/dynamics/e1_mini.json` 并把 `calibrated` 置 true
