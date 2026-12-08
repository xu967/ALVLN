# 外部 UAV VLN 工作调研：高飞团队、OpenFly 与主流开源平台（2026-12-08）

> 调研方式：WebSearch/WebFetch，检索日 2026-12-08。只写有论文/仓库/项目页支持的事实；未找到或未开源处明确标注。
> 与本项目的关系：本项目是 100 g 室内微型四轴、单目 RGB、四动作 + STOP、3DGS + CF-SITL 固件在环；
> 外部工作多为室外 20 m 级、6/8 动作、7B 级 VLM。数字不可直接对标，只借设计范式、数据管线和评测口径。

## 1. “高飞团队”是谁

公开材料中的高飞是**浙江大学**控制学院长聘副教授（HKUST 2019 博士），领导 FAST Lab / Aerial Embodied Intelligence Lab，并创办微分智飞；VLN-AR 项目页与论文作者简介标注“浙大工业控制技术国家重点实验室 + 微分智飞”。不是北航高飞；北航另有 UAV-Flow（NeurIPS 2025）这条语言引导无人机线。西湖大学同名者未检索到该方向工作。

- VLN-AR 项目页：https://wyz000.github.io/VLN-AR/ ，arXiv 2611.23930（2026-11-18），IEEE T-RO 2026。
- UAV-Flow：https://arxiv.org/abs/2505.15725 ，代码 https://github.com/buaa-colalab/UAV-Flow 。

## 2. 高飞团队的代表工作

### 2.1 VLN-AR（T-RO 2026，arXiv 2611.23930）

- 输入：一句指令 + 机载 RGB（含历史帧）；输出：机体坐标系 3D 位姿命令 `(x, y, z, yaw)`、2D 框、CoT、replan/finish 标志。
- 分层：高层 Qwen3-VL-4B（三阶段：通用 SFT → 导航 SFT → RL，加记忆型 cognitive agent 做子任务分解），低层轻量 action expert 结合深度图把位姿变成动力学可行轨迹（>200 Hz）。Orin NX（约 80 g、100 TOPS）上 VLM 2 Hz。
- 数据：Unity + 3DGS，自建室内约 10K 样本；零样本测 AerialVLN/OpenFly。
- 指标：室内 SR 92.66%@1m；AerialVLN 78.15%、OpenFly 76.88%@5m（OpenFly 官方 20 m 口径，不可直接比）；真机 90.1%（91/101）；长程任务加 agent 后 57.4%→88.0%。
- 开源：只有项目页，未找到代码/权重；论文称测试集将开源。

### 2.2 VLA-AN（arXiv 2512.15258，2025-12-17，同组）

- 3DGS + Unity 生成 10 万+轨迹、100 万+多模态样本（前/后/左/右四路 RGB + 深度）。
- 输出 3D waypoint + yaw；三阶段 SFT + GRPO；深度图做几何安全修正；2B/3B/7B 在 Orin NX 上 2–3 Hz。
- 关键消融：**只用 3DGS 数据与只用真实数据效果相当**——这是本项目坚持 3DGS 路线的最直接外部证据。
- 未找到官方代码/权重。

### 2.3 CrossFly（arXiv 2610.18381，2026-10-13）与 FlyMirage（arXiv 2605.19600）

- CrossFly：23 个重建场景、15,263 条轨迹，室内/室外/跨室内外；Isaac Sim + 3DGS/网格；6-DoF 位姿；语言 + waypoint + 子任务标注；指标 SR/NE/OSR + IRR；最强 agent 跨域未见场景 SR 仅 9.7%。代码、2 个场景和权重部分开放：https://github.com/Natural-Horse/Crossfly 。
- FlyMirage：LLM 设计场景 + Marble 生成 3DGS 世界 + GCOPTER 生成动力学可行轨迹；1100 场景、11 万+轨迹；微调 π0；成功判定 0.5 m + yaw<45°；真机室内 5/10、室外 5/10；项目页给 HuggingFace 数据集，代码未见。

### 2.4 其它相关工作

- NavFoM（arXiv 2509.12129，PKU-EPIC + 浙大）：8.02M 跨具身导航样本、Qwen2-7B、8 个 `(x,y,z,yaw)` waypoint、OpenUAV 429K；远程 4090 推理 0.5 s，非机载，未见代码。
- NavGen（arXiv 2609.30770，2026-09-25）：文生视频数据引擎，40 万 episode，真机零样本 75%；承诺录用后开源。
- USS-Nav（arXiv 2602.00708，北航 + 浙大）：零样本物体导航，场景图 + LLM，Orin NX 15 Hz；代码称将开源。
- 单目 3DGS sim2real（arXiv 2512.17349）：60×80 RGB + 20 维状态，CNN+GRU，RL，3DGS + 对抗域适应，真机零样本。

## 3. OpenFly 与主流开源平台

### 3.1 OpenFly（上海 AI Lab 牵头，arXiv 2502.18041，ICLR 2026）

- 场景与数据：UE 8 场景 >100 km²、GTA V、Google Earth 4 城 53.6 km²、3DGS 5 校园 >7 km²；18 场景、10 万轨迹、均长 99.1 m、指令均 59 词。
- 动作与观测：4-DoF 六离散——前进（3/6/9 m）、左转、右转、上升、下降、停止；前视 RGB + 位姿（LiDAR 用于建图/碰撞检查）。
- 模型：OpenVLA-7B 全量微调 + 关键帧选择 + 视觉 token 合并；batch 64、lr 2e-5。
- 指标：NE/SR/OSR/SPL，成功半径 20 m，碰撞即失败；seen/unseen SR 34.3%/22.6%。
- 开源：平台、数据、7B 权重、训练代码公开（https://github.com/SHAILAB-IPEC/OpenFly-Platform ，https://huggingface.co/IPEC-COMMUNITY/openfly-agent-7b ）；3DGS 场景包与 GTA V 工具链仍标 “coming soon”；完整复现需 ROS2 Humble、SIBR viewer，单卡不现实。
- 数据管线：点云 → 体素/占据栅格 → A* 生成 3/6/9 m 动作轨迹 → 按动作切换切子轨迹 → 末 3 帧交 GPT-4o 写子指令 → LLM 合并；3K 抽检合格率 91%。
- 注意：公开资料中未见名为 “3D-UniSim” 的单一仿真器；OpenFly 实际是 `env_bridge.py` 统一封装多引擎（运动/LiDAR/图像 3 个接口）。

### 3.2 其它平台（硬指标）

| 工作 | 机构/时间 | 平台与数据 | 动作与观测 | 模型/训练 | 评测与开源 |
|---|---|---|---|---|---|
| AerialVLN/-S | NWPU+阿德莱德，ICCV 2023 | AirSim+UE4，25 城市场景；8,446 轨迹、25,338 指令；-S 17 小场景、10,113 训练指令 | 8 离散：前/左/右 5 m、转 15°、升/降 2 m、停；前视 RGB+深度 | ResNet-50+LSTM+GRU；Seq2Seq/CMA/LingUNet/LAG；DAgger | SR/OSR/SDTW，20 m；CMA 未见 1–4%；代码+35 GB 仿真器+数据开源，test 目标不公开、有评测服务器 |
| CityNav | 科学东京/东大/ATR/NII，ICCV 2025 | CityFlight（Potree），SensatUrban 4.65 km²；32,637 人演示轨迹 | 5D 位姿；六动作：前 5 m、转 ±30°、升/降 2 m、停；RGB+深度+语义地图 | ResNet-50+BiLSTM；单张 4090、5 epoch、batch 12 | NE/SR/OSR/SPL，20 m；人类 87–90%，模型约 6–10%；代码/数据开源 |
| OpenUAV/TravelUAV | 北航+港中文等，ICLR 2025 | UE4+AirSim，22 场景；12,149 轨迹（50–400 m） | 连续 6-DoF；RGB+深度+LiDAR、多视角 | Vicuna-7B + 分层解码（远目标位姿→细轨迹）；LoRA 4%、8×A100 | NE/SR/OSR/SPL，20 m；seen SR 16.1%；代码/数据/环境/模型全开源 |
| UAV-Flow | 北航/NUS/港中文，NeurIPS 2025 | 真实校园 3 处 5.02 km² + UnrealZoo；30,692 真实轨迹 | 连续 6-DoF 位姿序列，视频 5 Hz；单目 RGB+6-DoF 状态+原子指令 | OpenVLA-UAV（LoRA r32，8×A100）、Pi-0-UAV（8×4090） | 人工语义成功 + nDTW；真机 Orin NX；代码/数据/权重开源 |
| AirNav | 中山大学等，arXiv 2026-01 | SensatUrban+CityRefer+CityFlight；137K 样本 | 4-DoF；动作前/左/右/停（无升降）；RGB+历史图+位姿 | Qwen2.5-VL-7B，SFT+GRPO，8×A100 | NE/SR/OSR/SPL，20 m；unseen SR 51.82%；代码/数据开源 |

## 4. 四个关键结论（对本项目直接相关）

### A. 语言接地与三维避障怎么耦合

主流仍是端到端离散动作（OpenFly、AerialVLN、CityNav、AirNav），避障靠数据分布“教会”模型，碰撞在评测时判失败；真正解耦的是分层路线：OpenUAV 的 MLLM 输出远目标位姿、低层轨迹补全 + 飞控执行；UAV-Flow 输出 6-DoF 位姿 chunk、底层位置控制器跟踪；VLN-AR 输出 3D 位姿 + finish/replan，低层 action expert >200 Hz。2026 年综述明确把“LLM 规划器 + 传统飞控”列为与现有无人机栈最兼容的路线。

### B. 数据与指令从哪来

1. **真人遥操作**：AerialVLN 用 AOPA 飞行员；CityNav 用 171 名 MTurk；OpenUAV 用真人连续飞行；UAV-Flow 用 800+ 小时飞手。
2. **程序化合成**：OpenFly 用点云 → 体素 → A* 轨迹 → 动作段 → GPT-4o 子指令；AirNav 用 CityRefer + 10 种用户人设。
3. **3DGS 实景重建**：OpenFly 用 DJI M30T 倾斜摄影重建 5 个校园；VLA-AN 证明 3DGS-only 与 real-only 效果相当。

未见以随机游走为主数据源；DAgger 只作增广。

### C. 闭环评测与视频

五个室外基准统一“仿真器逐步执行 → 20 m 内判成功”；OpenFly 额外把碰撞计失败；AerialVLN 用隐藏测试集 + 评测服务器。UAV-Flow 例外：人工看轨迹是否语义满足指令，再算 nDTW。动作频率多数论文不写；UAV-Flow 明确 5 Hz 视频、Pi-0 一次推理 10 步。Demo 主要靠项目页/补充视频；OpenFly 有真机飞行视频，但需要 Q250 + Jetson Xavier NX。

### D. 对“单卡 32 GB + 3 个室内 3DGS + 100 g 微型机 + 4 动作 + STOP”的取舍

**可直接借**：
- OpenFly 的“点云 → 占据栅格 → A* 无碰撞轨迹 → VLM 分段写指令”数据流水线；
- CityNav 的单卡轻量基线（ResNet-50+GRU，4090 即可）；
- OpenUAV 的“高层 VLM 出子目标/位姿、低层飞控跟踪”接口；
- OpenFly-Agent 的关键帧 + token 合并（省显存）；
- UAV-Flow 的 5 Hz 采数与动作 chunk。

**不现实**：
- 10 万轨迹/18 场景/UE+GTA 的数据规模；
- OpenVLA-7B 全量微调（实际远超单卡）；
- 20 m 成功半径（室内应改 0.5–1.5 m）；
- 6-DoF 连续控制与 7B 上机（100 g 机型无算力，必须地面站/卸载）；
- OpenFly 的 3DGS 场景包目前未公开下载，且是室外校园大场景。

## 5. 对本项目的 4 条可执行建议

1. **先做“3DGS 数据工厂”，不要先训大模型**：用 COLMAP/深度图建占据栅格，按 4 动作 + STOP 做 A* 专家轨迹（室内步长 0.3–0.5 m、转角 15–30°），每场景 1–2k 条；按 OpenFly 的“动作切换切段 + 末 3 帧”用本地 Qwen2.5-VL 或 GPT-4o 生成子指令再合并；抽 10% 人工校验。不必上 ROS2/UE，只保留占据栅格 + A* + 3DGS 渲染。
2. **闭环用分层，不用端到端直出**：高层 VLM 每 1–2 s 输出一个离散动作或短航点，底层飞控 20–50 Hz 做位置/速度跟踪；碰撞查询用 3DGS 点云/深度；STOP 判据用“距目标 0.5–1.5 m + 连续两帧稳定”，不是 20 m。
3. **模型走“轻基线 → LoRA”两步**：先用 CityNav 式 ResNet-50+GRU 打通数据与评测，再上 Qwen2.5-VL-3B/7B 4-bit + LoRA（32 GB 可跑），动作头改成 5 类；不要全量微调 7B，也不要直接套 OpenFly-Agent 的 6 动作头。
4. **评测/演示按“小样本可复现”做**：3 场景固定 train/val/test，每场景 20–50 episode，报 NE/SR/OSR/SPL + 碰撞率 + STOP 误差 + 端到端延迟；录第一视角视频并叠加 3D 轨迹，和人工遥操作对照，失败案例也保留。

## 6. 本项目已有的相关历史（避免重复踩坑）

- 2026-11-14/16 的 OpenFly v2 外部基线：6 场景 100 路线、CMA、RGB+language；语言版 val acc 0.570 / mF1 0.353，**低于纯 RGB 版的 0.605 / 0.354**；结论“语言版没有超过纯视觉版”，该线已删除（commit `1bc93f0`，约 4,500 行）。
- 2026-11-16 的 G2 零特权 VLM grounder + C++ 46K 学生：`correct` OSR 0.25、SR 0（VLM 近景始终 `near_goal=0`）；底层学生自己的 STOP 头在收到 `near_goal=1` 时召回 100%。说明**瓶颈在高层目标选择 + 到达判定，不在底层控制**。
- 2026-11-16 的 S1 `student_g0_subgoal`：C++ 46K 学生 + A* 子目标，室内留出 10 集 SR 0.700（指令未见 0.800、场景未见 0.600），户外长线 1.000。说明**只要子目标方位可靠，底层控制器足够好**。
- 2026-11-30 的 M2-7：目标选择错误中 18.6% 是“同类的另一个物体”；指令本身常不区分同类多实例；前 5 名含真目标 0.94，前 3 名 0.90。说明**评测要同时报“精确目标”和“同类目标”成功，并考虑 top-3 候选/用户确认**。
- 2026-12-02 的 E2：零训练停机半径/连续两步/弃权三臂全部未达 +3 pp，说明**停机不是阈值问题，需要可学习的到达头**。

## 7. 不确定项

- 未检索到名为 “3D-UniSim” 的公开仿真器；OpenFly 实际是多引擎桥接。
- OpenFly 转角、训练卡数未在论文给出；3DGS 场景包仍标 coming soon。
- CrossFly/UAV-Flow 的“开源”以 README 为准，部分资产（机器人/相机/评测轨迹）未给全。
- AirNav 标 4-DoF 但动作集无升降；UrbanFly 并非 VLN 基准。
