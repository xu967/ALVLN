# 无人机视觉语言导航审查与下一轮交接

> 文档说明：本文包含多个日期的连续快照。顶部审查阶段的 Git、磁盘和未完成事项不是当前状态；执行操作前以最新带日期的小节、`progress.md` 和现场 `git status`/磁盘检查为准。

- 时间为 2026-11-18，CST。审查范围为 `code/uav_rgb` 当前工作树、`code/ALVLN` 的 GitHub 镜像和已有仿真产物。
- 结论为审查完成。下一轮从 11 月 17 日的 G3 本地版本继续，先修实验契约，再验证语言是否真的改变航线和停靠点。

## 做了什么

- 三个子代理分别审查语言、训练和评测，3DGS 场景、长航线和渲染，以及控制、回放和文件生命周期。主线程核对 GitHub、现有运行、真实推理入口、样例关键帧和既有计划 §10.18–§10.19。
- 复查 `exp-vln-3dgs-g3-1117-1718` 与 `exp-vln-3dgs-g3-1117-1817`，两次均有 `DONE rc=0`，核心结果一致。两次复跑使用同一配置种子，不能计为独立种子。
- 读取 OpenFly 本地同口径对照和公开评测来源，核对流程、反馈帧与指标含义。

## 任务与现有实现

输入是一条导航指令，例如「从客厅起飞，穿过走廊右侧的门洞，找到书桌旁的落地灯，在它前方停稳」。智能体输入为用户文本、前视 RGB 和可公开取得的机载历史。输出为执行中的动作和停靠结果。成功需要按顺序通过指定阶段，识别正确的目标实例，无碰撞，并自主停稳。对同一个起点，把指令中的门洞或最终地标换掉，决策和终点也应改变。SAGE 中「把遥控器移到沙发」之类的句子应保存原文，另设清晰的导航化指令。当前评测只覆盖飞到目的地，机械操作不在任务范围。

现有 3DGS G3 从 `train.py` 定义评测任务，经 `run_vln.py::VlmBeliefTracker` 把图像与文本变成方位和阶段信号，再经 `collect_3dgs.py::StudentAdapter` 送入 `uavrgb_infer`。C++ 学生使用双帧 RGB、上一动作和 15 维条件，G3 语言在上游影响这些条件。VLM worker 当前实际消费最后一帧和一段文本历史。S1 的 `G0-direct` 用真值终点和当前真值位姿，`G0-subgoal` 另外用占据 A*。二者只能量局控，教师也仅作采集、选路及上界。OpenFly 是独立的 RGB+文本模型线，AirSim 本地闭环为运动学位姿步进。现有 3DGS CLI 批量跑场景内的指令，Studio 活跃的仿真入口主要为旧 Gazebo 实演。自由输入应复用 3DGS 的既有闭环入口。

### 最近实测结果

| 11 月 17 日 19:11 已完成运行 | 自主成功 | 过程进入目标圈 | 碰撞 |
| --- | ---: | ---: | ---: |
| S1 室内 `G0-direct` | 0/10 | 0/10 | 1/10 |
| S1 室内特权教师 v5 | 9/10 | 10/10 | 0/10 |
| S1 户外 Wanderland `G0-direct` | 1/3 | 1/3 | 2/3 |
| G3 `840865` 正确文本 | 0/4 | 2/4 | 3/4 |
| G3 `840865` 错配文本 | 0/4 | 2/4 | 2/4 |
| G3 `840865` 空文本 | 0/4 | 0/4 | 0/4 |
| G3 `841980` 正确文本 | 0/5 | 0/5 | 1/5 |

`840865` 的 `tr_23` 和 `tr_86` 在 correct/swap 两臂的动作和轨迹逐步相同。`841980` 有 4 集只执行 `YAW_RIGHT`，分别连续 67、128、107、191 步。三组有文本的 G3 运行共 440 次 VLM 调用，`near_goal` 全为 0。11 月 16 日 G0/A* 上下文中学生室内 7/10、黑屏 8/10，11 月 17 日移除 A* 局部子目标后的早期 PureDirect 室内 1/10、户外 0/3。已做的 G2 冻结近距探针约为随机水平，现行 G3 工作树已经移除该路线。 [G3 运行汇总](/root/rivermind-data/uav_rgb/exp-vln-3dgs-g3-1117-1817/summary.json) [52 段录像](/root/rivermind-data/uav_rgb/exp-vln-3dgs-g3-1117-1817/index.html) [历史进度](../../progress.md)

## 下一轮执行卡

### 0. 先保全本地版本，再开始改动

`code/uav_rgb` 的 HEAD 是 `eac418f`，读取时有 389 个已跟踪删除、49 个修改、6 个未跟踪文件，均为本轮开始前已有。其 HEAD 与 `code/ALVLN` 的已提交 `uav_rgb/` 树逐对象比对，只有镜像来源标记差异。`git ls-remote` 已确认 GitHub `main` 为 `d4b2a514e14cc2a6d9b373044172d31303ced8c8`。`train.py`、G3、三带列池化、深度门控及大批清理仍在本地工作树。

复现了真实权重兼容问题。新版 `build/check/uavrgb_infer` 读取 19:11 G3 权重可正常输出元信息，读取 `exp-full_1019-1117-0828` 的旧 S1 权重报 `checkpoint: param[6]: 形状与模型不符`。`model.hpp` 把 120×160 输入的全连接输入从 19200 改为 3840，而两代均显示 `UAVRCK01 v7`。现有兼容用例从当前写出的文件剪头字段，不能代替旧权重回归。

下一轮先审查并保全既有源码差异、旧二进制/权重配对和两次 G3 的产物。给新模型架构显式版本标识，验证实际旧权重、新权重及清晰的拒绝路径。现有 `train.py` 续跑遇到 `vln_eval.json` 就复用产物，应按源版本或工作树指纹、权重、场景、任务集合和配置核对身份；不匹配时用新 run。`DONE rc=0` 与导航任务是否通过分别报告。实现完成后在源仓按主题验证和提交，经 `tools/git_mirror_alvln.sh` 逐提交同步 GitHub。 [镜像脚本](../../tools/git_mirror_alvln.sh) [权重加载](../../src/checkpoint.cpp#L261) [既有清理记录](2026-11-17-0638-s1direct-g2calib-lean-trainpy.md)

### 1. 修 STOP、避障和可视化的证据链

- `StudentAdapter` 先接收原始 STOP，又允许接近 final 的历史锁加全图中央障碍深度触发 STOP，近目标还可以旁路避障。用 `SUBGOAL` 下 STOP、`FINAL` 丢失后正对墙、三扇区都近、目标仍在稍远处而前方有障碍等输入做回归。让任务 STOP 只在一个位置执行，要求当前目标实例的区域证据。避障保留独立决策，任务 STOP 后由评测器检查一段低速稳定状态、目标圈和碰撞。经验阈值只在开发集校准。 [StudentAdapter](../../sim/3dgs/collect_3dgs.py#L195) [当前停机窗口](../../sim/3dgs/collect_3dgs.py#L595)
- 收紧 `grounder.py` 解析，未知 mode、非法 near 或置信度转为搜索并记原因。将 VLM 历史动作更新放在真正执行动作确认后。校验观测时间和最大信号年龄，避免把按仿真步数的更新频率当作实时性能。 [输出解析](../../sim/3dgs/grounder.py#L338) [信念更新](../../sim/3dgs/run_vln.py#L82)
- 回放重新合成时优先读取 `supplied_text`，显式保留空文本，旧 `text` 只作为该字段缺失时的回退。记录原始策略动作、几何干预、执行动作、当前路标/目标证据、STOP 来源和终止原因。沿用四格布局，下面的机载视角明确区分原策略帧和重新渲染帧，顶视标明全高度占据投影或飞行层切片，真值圆和位姿只作为诊断显示。先用 `tr_23_2` 的 correct/swap/zero 对拍首次与重合成字幕，继而核对同一帧的动作与 trace。 [首次渲染](../../sim/3dgs/run_vln.py#L399) [重放入口](../../sim/3dgs/video.py#L569)

### 2. 重做同起点反事实，再接一个自由指令入口

- `train.py` 目前按数组位置挑四条路线，再覆盖其中两个起点。第一对目标仅相距 0.906 m，两个目标圈各 1 m，部分配对预算不同。改成固定 `task_id`、相同起始帧/状态/种子/飞行配置/时间预算，以及互斥目标区。按场景划分训练、开发和冻结测试任务。`correct/swap/zero` 一起跑，并保留独立训练 RGB-only 和黑屏对照。
- 每条轨迹分别评估原目标和实际提示目标。记录首个有效分岔选择、正确目标停止、错误目标停靠和两臂动作完全相同的比例。先在开发小集实际看到同样图像换一条指令能切换分岔并停向对应目标，再冻结顺序、选模规则和测试任务。小集用分子和分母，正式结果按路线配对、场景分层并报区间。
- 自由输入在现有 `run_vln` 增加一集模式，最少参数为场景、起飞点、用户指令。展示当次指令、阶段、实际轨迹和终止原因。人工试玩只记录结果，固定评测任务继续使用独立真值；不得用测试目标坐标给 Grounder。 [任务构造](../../train.py#L440) [当前闭环 CLI](../../sim/3dgs/run_vln.py#L415)

### 3. 在同一控制器上验证自己的算法

保留现有 C++ 双帧网络和 3DGS 仿真。研究假设是用小量有视觉证据的阶段状态，让指令影响门洞选择和目标实例停靠。先对拍三组：真值阶段路标 + 现有局控，RGB/文本阶段路标 + 同一局控，视觉语言阶段路标 + 已通过路标记忆与目标区域判停。若第一组仍过不了门洞，先解决动作执行和局部避障。训练样本优先做同图异目标、同名异实例、目标遮挡时应选的通道、近墙但未到目标，并保持 DAgger 的专家标签与实际执行动作分离。推理路径只使用 RGB、指令、历史和已验证的机载状态，真值深度、占据图和目标坐标用于采集及打分。先做一个有转弯的双阶段任务，确认乱序失败，再扩大到跨房间任务。现有 `multi_stage_routes` 元数据尚未接入 `run_vln`，并需要把连接段实际纳入参考轨迹和时间预算。 [多段导入](../../tools/scene_import_sage3d.py#L501) [现有控制与算法执行卡](../PLAN_2026-11-13_vln.md#1018-全仓纠偏后的下一代实现计划写给接手-ai-与工程师2026-11-16-1330)

### 4. 3DGS 与抖动先分因

- SAGE 六场景导入开启门洞的碰撞网格后已有 578 条通过几何检查的单段候选、123 条 30–55 m 的跨房间候选。Wanderland 两个本地场景合计 28 条导入路线，已有约 53 m 的教师运行。候选通过几何筛选不能代替机载视角通过。按现有资产先各挑一条跨房间和一条街道长线，固定路线版本、碰撞网格、相机姿态和内参，走原始采集路径与有偏离的实际机体轨迹。对比航线中段、转弯扫视、起飞高度与俯角、第一人称和 FOLLOW 的覆盖。
- 123 条 SAGE 配方中 119 条为训练候选，留出只有 4 条。子代理复现 `841980/lh_ts_00_33m` 的参考桥段穿过硬占据，同两端之间的 A* 路径需要 113 个栅格点。使用实际连接折线和预算，校验逐段扫掠。在多阶段结果里将现有成功前缀比例按本地定义命名，要引用公开 CSR 时需采用相邻阶段加权公式。 [LH-VLN 指标](https://github.com/HCPLab-SYSU/LH-VLN/blob/master/contest/metrics.md)
- Wanderland 52.86 m 样例的 88 个正向帧均过锐度门，204 个扫视帧过扫视门，但有一帧真实 GPU 复现有效深度为 89.04%，低于 90% 门槛。该位姿离最近采集相机 4.29 m，原采集相机高度中位 1.29 m，当前路线固定航高 2 m。同一条原生参考路线在 2 m 下距最近采集相机的最大值为 2.20 m。优先对拍原生参考路径与 A* 路径，按 20/35/50 m 建开发验收任务。在 `step_smoke` 读取当集 manifest 中的终点，当前只读顶层 waypoint 会用错后续路线。按场景或走廊划分留出，现有 `episode_id % 5` 留出的六条路线有 20%–83.3% 的参考点在训练参考点 1 m 内。 [长线画质记录](/root/rivermind-data/uav_rgb/exp-s1-g2-scenelong-20261116/probe_wl_r0/routes_quality.json) [Wanderland 冒烟入口](../../tools/scene_import_wanderland.py#L777)
- `scene_probe_quality.py` 记录锐度、深度有效率、下半幅 alpha 和扫视覆盖。当前 `last_alpha` 来自 `alpha_d`，当 RGB 走 3DGUT、深度走标准 ED 或按不透明度另筛时，不能代替实际 RGB alpha。先按同位姿分别比较 RGB/深度覆盖、网格对齐和图像质量。再对照裁剪/过滤、`near_plane`、标准渲染/3DGUT，联合查地面和门洞薄物体是否误删。已有 `tr_23_2` 首帧与撞墙终帧可作样例，录像的跟随相机也可能越出重建视域。 [探针](../../tools/scene_probe_quality.py#L122) [RGB 和深度渲染](../../sim/3dgs/renderer.py#L173) [碰撞末帧](/root/rivermind-data/uav_rgb/exp-vln-3dgs-g3-1117-1817/g3_subgoal_vlm/vlm_student_correct/sage3d_840865/tr_23_2/views_key_03.png)
- 固定 `cf_sitl` 电量、动作周期和初速做同轨迹对照，记录原始四元数、速度、yaw rate、正反转密度、滑移与全段扫掠净空。再看开关策略滞回和速度相关刹停的差别，按相同路线比较碰撞和停止误差。现有 54 组平地响应测量中，0.5s 切 SAFE 或左右转后中位前移约 0.10m，最远约 0.156m。近期三个户外回合没有左右反转，`841980` 的四条持续右转说明有些观感问题来自决策层。用原始 trace 判定机体运动；FOLLOW 已做偏航平滑，OpenFly 决策录像是位置步进。现有 profile `calibrated=false`。 [控制原始数据](/root/rivermind-data/uav_rgb/exp-control-response-20261115/response_results.json) [控制计划](../PLAN_2026-11-13_vln.md#1011-2026-11-15-并行-debug-后的继续执行卡)

### 5. 跑公开对照前先纠正本地口径

- 已有 AirVLN 架构的 Seq2Seq/CMA、纯视觉和文本三种对照来源，并有固定前进基线和三种子训练结果。OpenFly 本地 v2 权重 `seen20` 中语言 7/20、纯视觉 5/20 自主停进 20m；`env23` 正确/错配各 4/4，`env16` 三臂均 0/3。当前 `train.py` 用最后一帧在 20m 内的计数填 OSR，实际按过程最近距离复算，`seen20` 两组均曾进圈 18/20。`env23 ep000` 还有正确臂首帧全黑。先在现有 `eval_openfly_subset.py` 校验 reset 后非黑且新鲜的观测，写真实过程最近距离，回归「先进圈再离开」。补同一 `seen20` 的错配、置空和盲臂。 [本地协议](../OPENFLY_LOCAL_EVAL.md) [OSR 汇总代码](../../train.py#L686) [已有实验汇总](/root/rivermind-data/uav_rgb/exp-full_1019-1117-0828/summary.json)
- OpenFly-Agent 是公开航拍基准的直接对照，AirVLN 是公开架构基线，SAGE-3D 用于室内导航和多阶段连续性参考。先在各自固定 split 和一致观测、动作、预算、距离定义下运行，报告 SR、OSR、NE、SPL。带参考路径的长指令加报 nDTW/SDTW。另报碰撞、错目标 STOP、有效/请求集和延迟。内部 AirSim 子集的步进诊断和 3DGS 原有 xy/目标圈协议均保留版本，正式榜单使用上游协议重新跑。 [OpenFly 官方评测](https://github.com/SHAILAB-IPEC/OpenFly-Platform) [AerialVLN](https://github.com/AirVLN/AirVLN) [SAGE-3D](https://sage-3d.github.io/) [nDTW/SDTW 原文](https://arxiv.org/abs/1907.05446)

### 6. 空间和清理

数据盘当前约 18 GiB 可用，根分区约 5.5 GiB。JuiceFS 虽有约 68 GiB 空间但 inode 已用尽。已有 SAGE/Wanderland 足够跑上面的诊断。后续只增一个满足目标航高和真实视角覆盖、具备 `episodes.json`/碰撞资源的高质量 Wanderland 场景，先核对官方清单与文件大小。当前公开 v2 展示场景缺原生 `episodes.json` 和 `scene.usdz`，下载前要检查资产配置。若要扩到几座新增场景并保留新录像，可将空余 50–100 GiB 作为扩盘规划量，选定场景后再按文件清单核算；UE5 消融另算。 [Wanderland 数据说明](https://huggingface.co/datasets/ai4ce/wanderland/blob/main/README.md)

仓库已在途删除 389 个文件，先用入口、动态路径、镜像差异和逆向引用核实这批清理。历史基线分支留在 Git，历史工作日志和结果先保留来源链接。不能按 `tmp` 名称批量清理，`tmp/build-cf-sitl` 有运行依赖。两个 G3 run 各约 3.4 GiB，其中同相对路径、同 SHA-256 的常规产物约 2.18 GiB，可以做可逆去重；各自权重哈希不同。UE5 下载目录约 106 GiB 当前未用于这套 UE4 闭环，先列出平台、解包状态、依赖和恢复来源，再决定归档或删除。新版只保留根 `train.py` 的训练入口，沿用小函数和已存在测试，避免新包装脚本、额外运行框架和跨仓复制修改。

## 验证到哪一步

| 项 | 结果 |
| --- | --- |
| `git diff --check` 和 `git ls-remote --symref origin HEAD refs/heads/main` | 前者通过，后者核准实际远端 SHA |
| `tools/test_train_entry.py`、`tools/test_preprocess_cond.py`、`sim/3dgs/test_grounder.py`、`sim/3dgs/test_vln.py` | 主线程短验证分别 6、13、24、49 项通过 |
| 定向 OpenFly、控制、Studio | 子代理测试 OpenFly 76 项、控制/录像/VLN 124 项、Studio 55 项通过，各集合部分重叠。Studio 有资源关闭提示 |
| 渲染、录像、导入和探针 | 子代理对两个代码树各执行 84 项，均为 82 项通过、2 项按环境开关跳过，并执行真实 GPU 三帧对照。主线程独立运行探针 13 项通过 |
| `build/check/uavrgb_infer --ckpt ... </dev/null` | 新版权重可加载，旧版同标 v7 出现 `param[6]: 形状与模型不符` |
| 两次已有 G3 的 `DONE` 与实际回放 | 两次退出码 0；19:11 运行 52/52 个 MP4 首帧可解码，抽查关键帧及全部 G3 动作日志 |

## 没做什么与遗留

- 按本轮要求只交审查/交接，没有修改源码或配置，没有删除或移动数据，没有提交、推送及启动新训练。审查聚焦活跃 3DGS、OpenFly 和控制链。冻结的 `ALVLN` 根管理台、历史分支、第三方快照及 `CF-Drone` 固件只确认角色和相关依赖，本轮未逐文件通读。
- 本轮没有新跑官方全集、真机或跨配置飞行长测。11 月 17 日已有 `DONE` 足以推翻「等待第一次 G3 结果」这一状态，成功率均为现有小样本诊断。下一轮冻结新配对任务后才可以量化语言贡献。

## 实施更新（2026-11-18 23:40 CST）

本节覆盖上面的审计阶段，记录用户同意开始执行后的实现与验证。原审查计划仍是实现背景，不代表本轮所有后续任务已完成。

### 已实施

- `run_vln.py` 增加一条自由文本、单场景、单回合的手动 VLN 演示入口。无人机策略只接收 RGB 与语言 Grounder 的方位，手动演示不会读取 scene waypoint，也不伪造 `SR / NE / SPL`。支持明确的起飞位置和步数上限，并在仿真启动前检查生成场景的边界与碰撞代理。
- 根据真实视角对照，为自由输入入口增加 `--spawn-yaw-deg`，和已有 `--spawn` 一起指定任务起点与朝向。
- 270° 真实短跑发现起飞漂移会把原先仅通过名义点碰撞检查的 v1 起点带入占据区。自由模式现在还要求名义净空大于机体半径加漂移余量，碰撞风险在启动渲染与执行前拒绝。
- 语言阶段状态、目标连续观测确认、真实执行动作反馈、停止来源、VLM 模式/置信度与深度避障覆盖记录已补齐。视频可显示原始用户指令、决策 RGB、VLM 方位与实际动作。手动演示地图隐藏 waypoint 真值，离线合成也保持未评分标签。
- 3DGS Grounder 与中文/英文提示、长航线导入及分段评价、OpenFly 初始帧有效性和 OSR 最近距离统计、C++ checkpoint 架构版本拒绝等相关实现与回归测试已完成。OpenFly 的 OSR 字段明确标成本地估算，不冒充上游正式指标。
- 删除审计发现仍有文档、脚本和测试直接引用的一批文件。本轮从 HEAD 恢复了 `scene_course`、`openfly_download.supervisor.conf`、实验模板，以及 `build_demo_assets`、`import_asset`、纹理生成、checkpoint 平均和参数变体工具及其测试。批量删除中的其余文件未提交，避免把未经逐项审阅的清理一并落库。

### 本轮实际测试

- `sim.3dgs.test_vln` 与 `sim.3dgs.test_video`：新增朝向和起飞净空门禁后重跑，79 项通过。
- `sim.3dgs.test_grounder` 与 `sim.3dgs.test_collect_eval`：52 项通过。
- `tools.test_scene_import_sage3d`、`tools.test_scene_import_wanderland`、`tools.test_preprocess_cond`：56 项通过。
- `tools.test_eval_openfly_subset` 与 `tools.test_train_entry`：50 项通过。
- `sim.tools.test_scene_course`：15 项通过。
- `tools.test_average_ckpt` 与 `tools.test_make_params_variant`：62 项通过，1 项跳过。初次运行时，已有删除导致一个测试依赖的历史实验脚本缺失；恢复该脚本后复跑通过。
- C++ `test_checkpoint_versions` 通过。Python 编译检查和 `git diff --check` 通过。
- 在真实 SAGE-3D 场景 `sage3d_840865` 上完成 12 步中文自由指令烟测并生成视频。闭环可跑通，但轨迹没有导航成功，细节见 `docs/results.md`。该烟测只验证入口、观测、日志和渲染链路，不构成导航指标。

### 仍未完成

- 同起点四向静态渲染显示 180° LapVar=18.2，270° LapVar=1110，且清晰帧看到沙发；SITL 与静态 180°相机矩阵一致。默认路线起点的原指令也不对应本次中文指令。4 步当前代码诊断显示 step 0、3 的 FORWARD 被 `depth_avoidance` 改为左转，step 2 的 VLM 右转原样执行。270°真实短跑又证明该位置净空不足，起飞漂移后第一步即碰撞，因此加入起飞漂移净空门禁。下一阶段应另选安全起点后再检查避障方向滞回，不能直接把首轮左右反转归因给 VLM 或硬件。
- 本轮没有重新训练端到端学生，没有跑完整 SAGE/OpenFly 官方基准、真机或长时控制，也没有声称新算法胜过已有基线。公开基准数字继续沿用 11 月 16–17 日已记录的内部子集结果，不能当作官方榜单。
- 3DGS 场景扩充只保留既有 SAGE/Wanderland 多阶段导入和路线接口改进，没有下载新的大型公开数据集。硬盘需求须待视锥覆盖诊断和选定数据清单后再算。
- 初始工作树已有大批删除、修改和未跟踪文件。删除审计已恢复确认仍被调用的文件，但剩余历史实验与工具删除尚未逐项验收。本轮不得把这些删除整体提交。
- 本节记录时，改动尚未提交或推送 GitHub。提交前需按 VLN、3DGS、OpenFly、C++ checkpoint 等主题选择文件，检查暂存差异并只提交测试覆盖的实现，随后通过 `tools/git_mirror_alvln.sh` 镜像。

## 下一阶段执行卡（先有视角门禁，再做语言和算法结论）

### A. 冻结自由指令的起点和相机视角

1. 用户或任务集先指定真实起点、机头朝向、目标门洞和终点地标。当前 `--spawn` / `--spawn-yaw-deg` 是自由演示输入，不从 scene waypoint 推断这些量。
2. 起飞位置先通过 occupancy/collision 检查，再对候选朝向渲染 RGB、深度和 alpha。记录 RGB 标准差、LapVar、中心深度分位数、无效深度占比与目标区域可见性。使用项目现有低清晰度阈值 60 做诊断，不将低质量帧从评测样本中静默删除。
3. 确认当前起点的渲染朝向与飞行器体坐标、相机 mount 和 nav/world 对齐。若矩阵相同但路线朝向不可见，应修任务起点或场景相机覆盖。只有 XYZ/姿态已知而门洞投影仍错位时，才回查 NuRec/COLMAP 外参。
4. 先跑 2–4 步无 VLM 动态学与图像采集，再开 VLM。起点方向确认后将步数提高到足以越过第一门洞的任务预算，短烟测不报 VLN SR。

### B. 分析安全动作仲裁，再调飞行平滑

当前实现记录 `action_proposed`、`action_intervention`、`action_executed`、Grounder 模式和置信度。4 步记录显示深度 safety gate 覆盖发生在 step 0 和 3；在对应观测中央扇区最小深度约 0.297 m，左/中/右分别为 `2.779/0.297/0.222 m` 和 `2.553/0.295/0.290 m`。这是避障策略选左通道，随后目标策略右转产生的切换。先用干净的已知视角复现并记录 L/C/R 扇区值。

若多次新种子复现“目标策略向一侧、避障层立即向另一侧”且无明显安全收益，再加避障转向锁存。锁存条件应是明确的危急深度，释放条件应是中央净空恢复到 caution 区间并经过至少一次新鲜观测；候选侧向本身被占用时必须释放并重新选边。用相同场景/起点/随机种子比较原策略和候选策略的碰撞、净空、动作反转/米、前进距离与路径效率，不能只优化 action-switch 数。

### C. 证明语言是任务变量

1. 对同一 scene、同一 spawn/yaw、同一步数上限建立 `correct / swapped-goal / zero-instruction` 配对集。保持系统提示、VLM 版本和图像历史完全一致。
2. 先测感知端的目标方向准确率、目标进入视野后的确认延迟、STOP precision/recall、VLM 置信度分桶校准。任务指令包含阶段时逐阶段统计 `stage_reached`、顺序和 CSR。
3. 闭环再报 SR、OSR、NE、SPL、nDTW、SDTW、碰撞、错目标 STOP、STOP F1、正确/错配成功率差、每米反转数及延迟分位数。人工 demo 不因轨迹靠近任何未标注目标而计成功。
4. `VlmBeliefTracker` 当前以 bearing bin 和 `near_goal` 把 Grounder 接到 4-action reactive 控制器，`student` 则吃 15 维动态 VLN 条件。学生 CNN 没有原始语言 token 输入。现阶段准确表述为 VLM-grounded / VLM-conditioned closed-loop policy。若目标要求学生模型本体直接从语言到动作，须在上述配对评测通过后另开文本编码器模型和数据合同，不把现有 15 维输入称作 raw-language end-to-end。

### D. 长航线与公开对照

现有导入器已有 SAGE 多阶段路线和 Wanderland 原生长航线入口，因此先利用已下载路线而不是把彼此断开的场景拼成连续世界。逐场景核对 PLY 视锥覆盖、相机姿态、碰撞网格门洞和路线首尾连续性；一个 route 的场景资源和参考路径不完整时只标注无效，不跨 scene 接线。路线长度/阶段数按固定 split 汇总，再决定新增公开场景和存储配额。

公开比较使用各项目自身正式 split 和动作/观测合同。AirVLN/AerialVLN 与 OpenFly 是模型/任务基线来源，SAGE-3D 提供室内长语言路径和多阶段任务，内部 `cf_sitl` 作为动力学诊断。内部 SAGE 子集 SR/OSR/SPL 不充当官方 OpenFly 或 AirVLN 榜单。新增报告固定列出有效任务数、SR、OSR、NE、SPL、nDTW/SDTW、碰撞、wrong-stop、语言错配差与时延。

### E. 仓库整理和提交边界

目前 375 项删除仍未完成逐项引用审核，工作树还包含多类已有修改。先以已归档的开工前 patch 作基线，把删除分类为运行依赖、实验复现依赖、可恢复历史、确定死文件。确认仍被活跃文档/脚本提到的已恢复工具先保留。后续每个删除主题单独提交并跑入口/回归，不与 VLN 模型改动混在一起。当前允许提交已审阅实现，但暂存区必须显式按文件加入，避免 `git add -A`。

## 实施收尾（2026-11-19）

### 做了什么

- 按功能拆成四个源仓提交：`1e2c6d0` 自由指令 3DGS 演示，`bc83430` 连通长航线校验，`619bc88` OpenFly RGB/OSR 本地评测修正，`48f3b1d` 学生模型视觉导航条件与 checkpoint 架构版本。
- 通过 `tools/git_mirror_alvln.sh` 将四个功能提交逐个镜像并推送到 `xu967/ALVLN` 的 `main`，交接文档提交也已同步。收尾核验时，源仓 HEAD 与 ALVLN 的 `.mirror_src_commit` 一致，ALVLN 本地 `main` 与 GitHub `origin/main` 一致。
- 收尾复跑 Python 编译检查、C++ `test_checkpoint_versions` 和 `git diff --check`，均通过。上文列出的定向 Python 测试结果仍是本轮测试记录。
- 开工前工作树快照保存在 `/root/rivermind-data/uav_rgb/archive/vln-implementation-input-20261118/`，用于追溯未纳入本轮提交的已有改动。

### 没做什么

- 未提交或推送工作区原有的大批删除及其他未审阅修改。收尾时仍有 375 个已跟踪删除、16 个已跟踪修改和 2 个未跟踪文件，均留在本地，暂存区为空。
- 未完成完整公开基准训练/评测、真机飞行、安全新起点上的完整语言配对任务或长航线导航成功验证。12 步人工指令烟测只验证闭环与可视化链路，没有导航成功，不可作为模型指标。
- 未下载新数据集，未清理实验文件与结果，也未宣称学生策略本体直接接收原始语言 token。该策略通过 Grounder 生成的动态 15 维条件接收上游语言信息。

## 交接摘要（2026-11-19 18:55 CST）

这份章节是下一次对话的当前状态入口。前面的章节保留历史审查、实现和实验背景，若其中的磁盘容量、Git 计数或下载状态与本节冲突，以本节和实际文件检查结果为准。

### 当前结论

- OpenUAV 首轮下载已经完成，下载范围是 `ModernCityMap` 单场景的 Seen 元数据、轨迹分卷和仿真环境分卷。
- OpenUAV 官方完整 Seen/Unseen 评测还没有准备完成。当前没有全量官方分数，也没有在 OpenUAV 环境上训练或复跑公开基线。
- 下载归档已经由 7-Zip 识别为完整的 Zip64 多卷结构，但还没有执行全量 CRC 测试和解压。
- 下一步应先做归档完整性检查，再选择性解压 `ModernCityMap`，启动单路线仿真联调，最后才扩大到公开评测。不要直接把当前内部 3DGS 结果填入 OpenUAV 论文表格。

### OpenUAV 下载资产

根目录是 `/root/rivermind-data/uav_rgb/datasets/openuav-moderncity`。下载使用 `hf-mirror.com`，固定版本如下。

- TravelUAV 数据版本为 `faa8f2514156455ea7423464cc1295e6f92575cb`。
- TravelUAV 环境版本为 `44de5739a95a2f6a88767446421cddada9606642`。
- 元数据版本为 `5a1ed4c99d3e7bb2b35fa34135910cb7687fc831`。

已经下载的元数据如下。

| 文件 | 字节数 |
| --- | ---: |
| `data/uav_dataset/seen_valset.json` | 9,149,920 |
| `data/meta/map_spawnarea_info.json` | 901,418 |
| `data/meta/object_description.json` | 8,700 |
| 元数据合计 | 10,060,038 |

轨迹分卷位于 `assets/traveluav/`。

| 文件 | 字节数 |
| --- | ---: |
| `ModernCityMap.z01` | 4,037,017,600 |
| `ModernCityMap.z02` | 4,037,017,600 |
| `ModernCityMap.zip` | 1,773,021,965 |
| 轨迹分卷合计 | 9,847,057,165 |

仿真环境分卷位于 `assets/environment/`。

| 文件 | 字节数 |
| --- | ---: |
| `closeloop_envs.z01` | 4,026,531,840 |
| `closeloop_envs.z02` | 4,026,531,840 |
| `closeloop_envs.z03` | 4,026,531,840 |
| `closeloop_envs.z04` | 4,026,531,840 |
| `closeloop_envs.zip` | 2,539,575,135 |
| 环境分卷合计 | 18,645,702,495 |

总压缩资产为 28,492,759,660 字节。下载完成标记位于 `DONE`，当前内容为 `rc=0 traveluav_rc=0 environment_rc=0 completed=2026-11-19T12:24:34+08:00`。进度说明位于 `progress.md`，日志位于 `run.log`、`traveluav.log` 和 `environment.log`。原下载进程已经退出，不需要恢复。

下一对话先执行以下只读检查，再进行解压。

```bash
DATA=/root/rivermind-data/uav_rgb/datasets/openuav-moderncity
7z t "$DATA/assets/traveluav/ModernCityMap.zip"
7z t "$DATA/assets/environment/closeloop_envs.zip"
7z l -slt "$DATA/assets/environment/closeloop_envs.zip" | rg '^(Path =|Size =|ModernCityMap|Engine)'
```

`7z t` 可能需要较长时间，结果必须记录到下一份结果文档。环境包同时包含 `ModernCityMap` 与其他环境内容，先从目录清单确认路径，再选择性解压，避免无必要地扩大运行目录。

### 当前磁盘与运行环境

- `/root/rivermind-data` 总容量约 492 GiB，当前可用约 177 GiB。
- `/root/rivermind-fs` 的 inode 使用率为 100%，`IFree=0`。不要把下载、解压、模型缓存或实验输出写到这个挂载点。
- 当前 GPU 为 NVIDIA GeForce RTX 2080 Ti。涉及真实推理或训练时，先重新检查显存占用，不要默认可以同时运行多个 UE/渲染进程。
- OpenUAV 首轮压缩包和后续解压应继续放在 `/root/rivermind-data`。解压前先估算场景、共享 Engine、日志和运行产物的峰值空间。

### 当前模型架构和真实含义

- 3DGS 闭环路径是 RGB 观测进入 VLM Grounder，Grounder 输出目标方位、阶段和接近目标信号，再由反应式控制器或 C++ 学生执行离散动作。
- C++ 学生当前接收双帧 RGB、上一动作和 15 维动态 VLN 条件。它没有直接接收原始语言 token，因此论文表述应使用“VLM-grounded / VLM-conditioned closed-loop policy”。不能把当前实现写成语言直接到动作的端到端文本模型。
- S1 的 `G0-direct` 使用真值终点和真值位姿，`G0-subgoal` 还使用占据 A*。这两条路径用于教师采集、上界和诊断，不能作为零特权视觉语言导航结果。
- 自由指令入口已经支持单场景、起点、朝向和语言输入，能够生成视频和 trace。它目前主要验证输入、渲染、日志和控制链路，人工烟测没有导航成功指标。

### 已有内部结果

这些结果是本项目内部小规模实验，不是 OpenUAV、HUGE-Bench 或 UAV-Flow 官方成绩。

| 实验 | 结果 | 解释 |
| --- | --- | --- |
| S1 室内留出集学生 | `SR=0.70`，`SPL=0.587`，`nDTW=0.444`，`SDTW=0.441` | 10 集，教师为 `SR=0.90` |
| S1 Wanderland 长航线 | `SR=1.000`，`SPL=0.974`，`nDTW=0.666` | 3 集零样本户外长航线 |
| G2 零特权 VLM 室内 | `OSR=0.25`，`NE=1.19 m` | 12 集反事实测试，`near_goal` 没有触发 |
| OpenFly v2 验证集 | STOP F1 `0.650` | v1 为 `0.333`，20 条空间隔离验证序列完成 parity |
| G3 语言反事实 | correct、swap、zero 之间仍存在动作和轨迹重合 | 说明语言变量尚未形成可靠的闭环因果证据 |

当前主要算法问题仍是三项。第一，Grounder 的语言信号没有稳定改变分岔和终点选择。第二，避障仲裁会把目标策略动作改成另一侧转向，需要通过同一观测记录分解目标动作、干预动作和执行动作。第三，`near_goal` 在室内近景没有可靠触发，STOP 不能只依赖预训练航拍模型的输出。

### 公开评测现状

- OpenUAV/TravelUAV 是当前优先推进的长程公开评测。已下载的是单场景首轮资产，尚未完成官方服务器兼容性确认、单路线闭环、全量 Seen/Unseen 和公开权重复跑。
- HUGE-Bench 和 UAV-Flow 仍处于协议调研阶段，尚未下载对应完整数据、启动官方仿真或生成成绩。
- 论文公开数值只能作为文献参照，不能直接写成我们的复现实验。正式结果需要区分原文报告、作者权重复跑和本项目训练结果。
- OpenUAV 正式表至少要固定任务清单、相机和状态输入、L1 辅助级别、动作接口、最大步数、STOP 规则、有效任务分母，并报告 `NE`、`SR`、`OSR`、`SPL`。有参考路径时再报告 `nDTW` 和 `SDTW`。

### 下一对话的执行顺序

#### 1. 验证归档

运行上面的两个 `7z t`，保留真实退出码和日志。若 CRC 失败，先检查镜像缓存和分卷大小，不要删除完整分卷。当前所有分卷大小已经与预期完全一致。

#### 2. 解压单场景

从 `7z l -slt` 的真实路径中筛选 `ModernCityMap` 及其必要的共享 Engine 文件。解压目标放在 `/root/rivermind-data/uav_rgb/datasets/openuav-moderncity/runtime/`。保留原始分卷，等单路线和服务器验证完成后再考虑归档。

#### 3. 检查启动器兼容性

Native TravelUAV 启动脚本可能没有注册 `ModernCityMap`，ProtoVis 的启动器已知支持该地图。先检查本地或快照中的地图注册表、端口和场景根目录，再决定使用现有启动器还是增加最小配置。不要先改模型代码。

#### 4. 单路线联调

只选择一个固定的 Seen 路线，核对起点、坐标系、相机图像、每次动作后的新观测、停止动作和轨迹保存。第一轮可以用公开权重或固定动作检查环境链路。单路线通过后，才接入自研模型和评分器。

#### 5. 冻结评测合同

固定测试 ID、版本、随机种子、动作步长、最大步数、观测输入、辅助信息和 STOP 阈值。保存每条路线的预测轨迹、终止原因、碰撞、错误目标停止和有效分母。自研模型不能读取目标坐标、真值深度或 A* 子目标作为推理输入。

#### 6. 做对比实验

至少保留 TravelUAV/CMA 作者基线、纯视觉基线和当前语言条件策略。相同任务、相同传感器、相同辅助级别下比较。公开模型的论文数字和本机复跑数字分开记录。OpenFly 权重迁移到 OpenUAV 时要单独标记为跨数据集迁移，不能和同域训练结果混排。

#### 7. 再扩大数据和模型

当前 177 GiB 可用空间足够单场景解压和联调，但不代表足够完整 Seen/Unseen 数据、多个 UE 场景、模型权重和录像同时落盘。扩大下载前重新列出压缩、解压、缓存、权重和结果峰值，必要时先扩容。

### Git 与清理边界

- 当前仓库是 `code/uav_rgb`，分支为 `main`，HEAD 为 `463be09`。
- 当前工作树已有 375 个受跟踪文件删除、17 个受跟踪文件修改和 2 个未跟踪文件。删除涉及源码、测试、配置和实验脚本，不能视为清理候选，也不要用 `git checkout` 或 `git reset` 整体恢复。
- 本次下载阶段只删除了 `code/` 下 8 个 `__pycache__` 目录。三个约 27 MB 的忽略构建目录 `build/g0-2312`、`build/g1-0008`、`build/g2-l0-0055` 保留。
- OpenFly 专属下载数据和独立运行环境已经在前一阶段删除，但 OpenFly 代码、权重、实验结果和复核记录保留。未解压 UE 城市包和 AirVLN 资产没有在本阶段删除。
- 本阶段没有提交或推送。下一对话若要提交，必须按功能逐文件暂存，先检查 `git diff --stat`、`git diff --check` 和暂存差异，不能使用 `git add -A` 把既有删除带进去。

### 关键文件索引

- 总审查与历史实现交接：[本文件](2026-11-18-1935-vln-audit-handoff.md)
- 最近下载和清理记录：[2026-11-16-2355-s1-g2-openfly-scenelong-and-cleanup.md](2026-11-16-2355-s1-g2-openfly-scenelong-and-cleanup.md)
- OpenUAV 下载进度：`/root/rivermind-data/uav_rgb/datasets/openuav-moderncity/progress.md`
- OpenUAV 下载完成标记：`/root/rivermind-data/uav_rgb/datasets/openuav-moderncity/DONE`
- 现有实验结果汇总：`/root/rivermind-data/uav_rgb/docs/results.md`
- 3DGS 场景：`/root/rivermind-data/uav_rgb/3dgs-scenes/`
- 现有长航线结果：`/root/rivermind-data/uav_rgb/exp-s1-g2-scenelong-20261116/`
- OpenFly v2 结果：`/root/rivermind-data/uav_rgb/exp-openfly-v2-20261116/`
- 自由语言入口：`code/uav_rgb/sim/3dgs/run_vln.py`
- VLM Grounder：`code/uav_rgb/sim/3dgs/grounder.py` 与 `code/uav_rgb/sim/3dgs/vlm_grounder_worker.py`
- 学生采集与执行：`code/uav_rgb/sim/3dgs/collect_3dgs.py`
- 当前统一训练入口：`code/uav_rgb/train.py`

### 本交接阶段的验证

| 项目 | 结果 |
| --- | --- |
| OpenUAV `DONE` | `rc=0 traveluav_rc=0 environment_rc=0` |
| OpenUAV 压缩分卷字节数 | 实际值与预期值均为 28,492,759,660 |
| 7-Zip 目录识别 | 两套归档均识别为 Zip64 多卷，退出码 0 |
| 数据盘 | 177 GiB 可用 |
| GPU | RTX 2080 Ti 可见 |
| 根数据挂载 inode | `/root/rivermind-fs` 为 100% 使用，不能写入缓存 |
| 本次过程文档 `git diff --check` | 通过 |

### 交接时明确没有完成的事项

- 没有完成全量 OpenUAV Seen/Unseen 下载、解压、服务器启动、单路线评测和官方指标生成。
- 没有下载 HUGE-Bench、UAV-Flow 的完整评测资产，也没有启动其官方测评。
- 没有训练新的端到端语言到动作模型，没有把当前 15 维条件策略改写成原始语言 token 直接输入。
- 没有完成全量 CRC 校验和场景解压后的视角、碰撞、坐标系验收。
- 没有恢复或提交工作树中已有的大批删除，没有删除剩余实验结果、权重、未解压场景包或其他项目目录。
- 没有把内部小样本 SR、OSR、SPL、nDTW 写成公开排行榜成绩。
