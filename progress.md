# progress

## 已完成

- 在分支 `research/aerialvln-next-generation-20261205` 建立 `research/aerialvln_next_generation/`，交付 12 类研究材料：README、HANDOVER、版本审计、论文对比、GeoECPT 复用审计、统一 schema、多任务监督、STOP 标签、架构候选、评估协议、来源表、EVIDENCE。
- 核实本地 AerialVLN 是原始 ICCV 2023 版本（sha256/git blob 与 HF `LeonMiao/AerialVLN` 一致），不是 S/Verified；下载并核对了 S、Verified、S-Verified 的 12 个注解文件。
- 核清 AerialVLN-S 的 10,113/333/531/770 规模、episode 级重排、S val_seen 与 train 的 293 trajectory/305 episode/321 episode path/308 path 重叠、S val_unseen 的 354 条原始 test。
- 复核 GeoECPT 1,886 traj / 384,722 frames / 4,104 episodes，动作/起点/终点对齐 1.0，poses 为动作前状态；clean S-train 792 traj / 1,853 ep / 90,082 frames。
- 调研 AeroAct 与 4 篇 2026 AerialVLN-S 论文，核实 AeroAct 使用 S、RGB-only、8 帧、动作合并 3 步、NVILA-2B/8B 全参微调，以及权重不生效等复现缺口。
- 给出方案 A/B/C 架构、STOP 正负样本、公开/部署两套评估协议。

## 关键决策

- 主版本建议 AerialVLN-S（公开 benchmark 与主训练）；原始 AerialVLN 做长轨迹/跨数据集；Verified 只作部署训练的清洗候选，需 simulator 抽查，不能混表。
- 内部开发集必须按 trajectory/path 切分；S val_seen 只作同路径指令泛化，不作未见路径泛化；val_unseen 不作调参。
- GeoECPT 不原样混入 S；只取 792 条/90,082 帧做小规模预训练，或用于原始 AerialVLN 独立预训练。
- STOP 用“专家末帧 + 20 m”作主标签，同时单独报早停率、过早成功率、OSR=1/SR=0；不把 STOP 当任务完成。
- 架构先做方案 A，B 作第二臂，AeroAct 式 VLM 只作参照。

## 未完成的待办

- 渲染 AerialVLN-S 的 RGB，核对 224×224/FOV 90°/帧时序与 AeroAct 是否一致。
- 决定 S val_seen 路径重叠的处理方式，建立 path-disjoint 内部 dev。
- 评估 Verified/S-Verified 的 368/66/54 条 goal 位移 >1 m 是否可执行。
- 用官方 simulator 跑通随机/动作采样闭环，确认 SR/OSR/NE/SDTW 分母。
- 训练方案 A 的最小版本，并做记忆/STOP/辅助任务/CLIP 适配消融。
- 验证 8→4 动作映射后的部署成功率。
- 核实 AerialVLN 原始许可与镜像许可的合规边界。

## 更新 2026-12-05 09:30

- 独立复核 G2 完成，修复 90,082 帧字段、文件完整性范围、11 条 path-unseen 与 STOP 措辞。
- 分支已推送：`research/aerialvln-next-generation-20261205`，远端 commit `fe7dd26`（复核提交；研究内容提交 `1c1ca4c`）。
- 远端 `HANDOVER.md`、`INDEPENDENT_REVIEW.md`、`EVIDENCE/json/geoecpt_clean_frames.json` 已用 GitHub contents API 核实存在。

## 更新 2026-12-05 09:43

- 新增可运行的 AerialVLN-S 统一 schema 转换器与合成测试，生成 `unified_schema_manifest.json` 和一条 schema 示例。
- S 全量转换 status=pass；train/val_seen/val_unseen/test 为 10,113/333/531/770。
- 未提交完整 JSONL，未训练，未渲染 RGB。

## 更新 2026-12-05 09:50

- 新增官方指标评分器 `tools/eval_metrics.py` 与 mock 闭环 `tools/rollout_harness.py`，合成测试全部通过。
- mock oracle 5 集 SR 1.0 仅用于接口验证，不是 AerialVLN benchmark。
- 未接 Unreal/3DGS/CF-SITL，未训练。

## 更新 2026-12-05 10:05

- 补齐运行时 25 个 AirVLN env 软链；新增 AirVLN/AirSim 适配器与测试。
- dry-run expert replay 在 S val_seen 333 / val_unseen 531 上 SR 1.0、NE 0，证明动作-路径-评分对齐。
- 真实 AirSim 启动在本机阻塞：无可用 NVIDIA GL/Vulkan 用户态库，UE4 段错误或挂起；未产出真实 RGB/闭环结果。

## 更新 2026-12-05 10:15

- 实际启动 env_1 三次（llvmpipe GL4.5、OpenGL、无 crash reporter），均未监听 41451；判定为本机 GL/渲染环境阻塞。
- 已清理所有 AirVLN 进程；没有真实 AirSim RGB 或分数。

## 更新 2026-12-05 11:05

- 确认 GPU 计算可用：RTX 4080 SUPER，conda torch 2.5.1+cu124 与 airvln venv torch 2.1.2+cu118 都通过 CUDA 矩阵乘。
- 新增 `tools/offline_baseline.py`，用 GeoECPT 真帧 + 冻结 CLIP 跑通第一条 GPU 离线动作基线。
- 轨迹互斥数据：train 822 轨迹/1,905 样本/94,635 帧；val_seen 60 轨迹/63 集；val_unseen 13 轨迹/37 集。
- 结果：val_seen acc 0.4893、macro F1 0.3000；val_unseen acc 0.4151、macro F1 0.2171；末帧 STOP 率 0.508/0.541。
- 指令错配对照几乎不掉点（val_seen -0.68pp，val_unseen +0.02pp），说明基线没有使用指令。
- 驱动问题定位到用户态 595.112.07 与内核 595.99.02 不匹配；精确版 deb 已确认存在，后台断点续传中，UE4 闭环仍阻塞。
- 仍未产出真实 AirSim RGB 或官方闭环 SR。

## 更新 2026-12-05 11:36

- 用 Aliyun 镜像的精确版 `libnvidia-gl-595_595.99.02`（139 MB）修好图形用户态，解包到 `/opt/nvidia595`；UE4 还需要 `DISPLAY`，用 `Xvfb :99` 提供。
- 真实 AirSim 闭环跑通：`env_N` 与 `scene_id` 一一对应；适配器新增 `--scene`。
- val_seen 全部 8 个场景、333 条 episode 专家回放：SR 1.0、OSR 1.0、NE 0、nDTW 1.0、主动 STOP 1.0。
- scene 3：goal oracle official SR 1.0 但主动 STOP 仅 1/3；随机策略 SR 0、NE 78.9 m。
- GeoECPT 与当前 AirSim 同起点渲染帧灰度 Pearson 0.9855，几何/相机对齐，颜色曝光不同。
- 未跑 val_unseen/test、物理碰撞、depth 输入、训练模型的视觉闭环。

## 更新 2026-12-05 12:05

- 适配器新增 `--policy model`，把离线基线 checkpoint 接进真实 AirSim 闭环。
- scene 3 的 29 集：SR 0.0345（1/29）、NE 65.1 m、nDTW 0.196；29 集全部主动 STOP。
- 动作分布由 UP/DOWN/RIGHT 主导，FORWARD 只占 7.7%，说明策略没有学会朝目标前进，也没有用指令。
- 离线 acc 0.4893 与闭环 SR 0.0345 的差距已记录，下一步是语言/子指令监督与闭环训练数据。

## 更新 2026-12-05 12:22

- 场景 3 的 29 集里有 16 集存在同起点、不同目标的配对集（起点距离 0 m，目标距离 11.2–88.7 m），可作为指令反事实测试。
- 适配器新增 `--swap-instruction`：只跑有配对的 episode，喂配对集的指令；预测记录写入 `instruction_used`、`partner_goal`、`partner_ne_m` 等字段。
- 新增 `tools/counterfactual_analysis.py`：对比真实指令与交换指令两次闭环，统计动作是否完全相同、首次分歧步、到真实/配对目标的距离与符号检验。
- 守护进程已启动：`setsid nohup bash /home/ubuntu/airvln-smoke/run_counterfactual.sh`，pid 299473，PGID 299472，日志 `/root/rivermind-data/uav_rgb/airvln-smoke/counterfactual.log`，完成标记 `counterfactual.DONE`。
- 预计 20–25 分钟（控制组 29 集 + 交换组 16 集），预计 12:45 左右完成；停止用 `kill -- -299472`。

## 更新 2026-12-05 12:31

- 指令反事实实验完成：scene 3 的 16/29 集有同起点（0 m）、不同目标（11.2–88.7 m）配对。
- 固定帧配对指令（确定性）：val_seen 4 集/280 帧，只有 3 帧 argmax 改变（1.07%），acc 0.5250 → 0.5214；val_unseen 无可用配对。
- 闭环控制组 29 集：SR 0.0、NE 60.6；交换组 16 集：SR 0.0625、NE 47.9；到配对目标更近 6/16（p=0.4545）。
- 发现闭环渲染噪声：同指令重跑 24/29 集动作不同，首帧平均像素差 0.575/255；交换组的动作分歧不能归因于指令。
- 结论：现有模型基本不读指令；单次闭环不能用于条件对比，协议已写入 `EVALUATION_PROTOCOL.md` 第 10 节。
- 产出：`tools/counterfactual_analysis.py`、`tools/offline_baseline.py` 的 `--counterfactual-text`、`eval/counterfactual_text.json`、`counterfactual_scene3.json`。
