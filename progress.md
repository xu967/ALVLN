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

## 更新 2026-12-05 12:45

- 并行实验矩阵（4 个训练同时跑，共用同一份 GeoECPT 特征，各自独立 OUT，v1 原产物未覆盖）：
  - `alvln-offline-baseline-v2`：aux + 配对指令 CF，seed 20261205（12:37 启动）
  - `-v2-nocf`：aux、无 CF，seed 20261205（隔离 CF 的作用）
  - `-v2-seed2`：aux + CF，seed 20261206（种子方差）
  - `-v1-seed2`：无 aux，seed 20261206（基线种子方差）
- 新增 `ALVLN_AUX`、`ALVLN_CF`、`ALVLN_SEED`、`ALVLN_OUT` 环境变量；checkpoint config 记录 aux/cf/seed。
- 修回一处兼容性：动作头接 LayerNorm、STOP 头保持原始输入，v1 checkpoint 的 STOP P/R 复算与之前完全一致。
- 适配器新增 `--save-frames`；scene 3 专家回放正在保存 29 集逐帧 RGB 到 `airvln-smoke/frames_scene3`，用于帧匹配反事实。
- 新增 `tools/frame_counterfactual.py`：同一批保存帧、两条指令、同一 checkpoint，确定性比较逐帧 argmax 与准确率。

## 更新 2026-12-05 13:42

- 并行瓶颈定位：6 个训练同时跑时 GPU 利用率只有 9%，每个 Python 进程默认 49 个 OMP 线程，线程数远超 88 核；限制 `OMP_NUM_THREADS=4` 后利用率回到 32%。
- v2（aux+CF）结果：val_seen acc 0.4828、val_unseen 0.4135；GeoECPT 固定帧指令改变率仍为 1.07%，真实渲染帧从 7.44% 升到 9.93%，动作准确率 0.3631→0.3540。辅助头学到方位（MAE 58.5°/48.7°）但没有改变动作头。
- 新增 v3：配对指令 + 几何控制器生成动作标签，直接对动作头做反事实交叉熵。两个权重 0.25 / 1.0。
- 当前 7 个训练并行：v2-nocf、v2-seed2、v1-seed2 收尾；v2-cfonly、v2-cfstrong、v3-oracle-w025、v3-oracle-w100 新跑。
- v2-light 已撤销，理由：辅助头不改动作时低权重版本边际信息最低。

## 更新 2026-12-05 14:05

- 8 个配置全部跑完：v1 seed2、v2、v2-nocf、v2-seed2、v2-cfonly、v2-cfstrong、v3-oracle-w025、v3-oracle-w100。
- 关键结果：指令敏感性有剂量响应。真实渲染帧 1,209 帧上，v1 7.44%、v1-seed2 4.30%、v2 9.93%、cfstrong 17.12%、v3-w025 19.35%、v3-w100 23.57%。
- 代价：渲染帧准确率从 v1 的 0.3631 降到 cfstrong 0.3027、v3-w025 0.3433；v3-w100 的 GeoECPT val_acc 0.2825。
- 辅助头单独存在（v2、v2-nocf）不改变动作：GeoECPT 固定帧改变率仍 1.07%，但方位 MAE 58°。trunk 对指令的相对响应约 5.1%，动作头可以在正交子空间忽略它。
- 反事实动作标签分布：LEFT 45.4%、RIGHT 42.8%、DOWN 7.6%、UP 3.0%、FORWARD 1.2%、STOP 0%，转向占 88.4%，是 v3-w100 准确率崩塌的主要嫌疑。
- 所有 best.pt 都在第 5–6 epoch（验证损失最低），后段准确率更高但损失更大；模型选择准则需要改。
- 文档：`docs/worklog/2026-12-05-1400-aerialvln-instruction-supervision.md`、`tools/OFFLINE_BASELINE.md` 第 10 节、`tools/AIRVLN_ADAPTER.md`、`EVALUATION_PROTOCOL.md`、`HANDOVER.md`、`README.md`。

## 更新 2026-12-05 14:30

- 新文档 `research/aerialvln_next_generation/EXPERIMENT_PLAN_20261205.md`：6 条假设、本批 8 个配置、5 条决策规则、下一阶段候选。
- 新增 token 级文本：`offline_baseline.py features_tokens` 抽出 2005×77×512 文本 token；模型支持 77 个文本 token + 交叉注意力（text 只看 text，frame 看全部 text 与历史 frame）。
- 新增容量与选模开关：`ALVLN_D`、`ALVLN_LAYERS`、`ALVLN_SELECT=loss|acc`、`ALVLN_TOKEN_TEXT`。
- 本批并行 8 个训练：
  - 池化文本：v5-aligned-w03、v5-aligned-w05-seed2、v5-wide-aligned（d=512/6 层）、v5-small-aligned（d=256/2 层）、v5-accsel-aligned（按 acc 选模）
  - token 文本：v5-token-aligned、v5-token-cf、v5-token-nocf
- 闭环重复仍在跑 v1/v3-w025 各 3 次；结束后用 `analyze_cl.py` 统计 SR/NE 极差与动作分布。

## 更新 2026-12-05 14:40

- 闭环重复完成：scene 3、29 集、v1 与 v3-w025 各 3 次。
- SR：v1 0.0345/0.0690/0.0345（均值 0.046），v3 0.0690/0.0345/0.1034（均值 0.069）。
- NE：v1 均值 61.1 m，v3 均值 49.7 m；逐集配对后 v3 更近 17/29，符号检验 p=0.458，中位差 5.0 m，均值差被少数漂远 episode 拉动。
- v3 步数 1,643–1,765，v1 2,710–3,102；v3 更早 STOP，NE 更低来自少漂移，不是更准确接近目标。
- 结论：指令敏感性没有转化为可检测的导航提升；下一阶段按计划转向闭环数据或域适配。
- 已启动 v4-aligned-w05 的 3 次闭环重复。

## 更新 2026-12-05 15:10

- v4-aligned-w05 闭环 3 次：SR 0.0/0.0345/0.0，NE 均值 53.0 m，转向占比 0.475–0.496。逐集配对比 v1 更近 18/28，p=0.185；与 v3 无差异。
- 结论：指令改变率与闭环 SR/NE 不共变；v4 的转向行为被 88.4% 转向标签带偏，SR 最低。
- token 文本（77 token）：token-nocf val_seen 0.5048、val_unseen 0.4374、渲染帧改变率 21.8%、准确率 0.3615；池化 v1 为 0.4893/0.4151/7.4%/0.3631。表示层是瓶颈之一。
- 已启动 token-nocf seed2、token-nocf accsel、token-cf seed2。
- 待补：同场景随机指令对照，区分文本扰动与目标语义。

## 更新 2026-12-05 15:20

- 随机指令对照完成：配对指令与同场景随机指令造成的改变率相当。
  - v1：7.44% 对 8.44%
  - token-nocf：21.84% 对 19.69%
  - v3-w025：19.35% 对 19.44%
  - v4-aligned-w05：30.02% 对 33.75%
- 结论：改变率衡量文本扰动敏感性，不是目标条件化。之前“指令敏感性”的表述已在 README/HANDOVER/文档中修正。
- 仍成立：token 文本把 val_seen 0.4893→0.5048、val_unseen 0.4151→0.4374，渲染帧准确率持平。
- 方向调整：继续加反事实权重无意义；转向跨 episode 指令-目标对比监督或预训练 VLM。

## 更新 2026-12-05 15:25

- token 批次完整结果：
  - token-nocf：0.5048/0.4374（seed1）、0.4908/0.4187（seed2）
  - token-nocf-accsel（epoch 37）：0.5111/0.3984，渲染帧准确率 0.3763
  - token-cf：0.5033/0.4387
  - token-aligned：0.4516/0.3382；seed2 0.4607/0.3371；accsel 0.4851/0.3982
- token 的 val 提升在种子噪声内：v1 两个 seed 是 0.4893/0.4898 与 0.4151/0.4351；token-nocf 是 0.5048/0.4908 与 0.4374/0.4187，没有稳定优势。
- 按准确率选模会把 val_seen 推到 0.5111，但 val_unseen 掉到 0.3984，属于对 val_seen 过拟合。
- CLIP 文本相似度与目标距离相关：4,049 对，Pearson -0.0216，Spearman -0.0128；token 均值池化 -0.0325/-0.0157。
- 小投影对比探针在跑，用来判断信号是否能被非线性提取。

## 更新 2026-12-05 15:30

- 文本-目标检索探针（同起点多目标单元，cell-disjoint）：
  - 留出 40 个单元、263 个 anchor，随机基线 0.2883
  - 原始 CLIP 最近邻检索 0.3232
  - 小投影对比适配后 0.3688
- 说明 CLIP 文本里有弱目标信号（+3.5pp 原始，+8pp 适配），但远不足以支撑导航。
- token 注意力适配器在跑，判断词级注意能否把信号提得更高。
- token-cf 两个 seed：0.5033/0.4387 与 0.4876/0.4322，渲染帧改变率 23.8%/24.7%，准确率 0.334/0.342，配置间差异在种子噪声内。

## 更新 2026-12-05 15:45

- 文本-目标适配完成第一阶段：
  - 同起点多目标单元检索：随机 0.2883、原始 CLIP 0.3232、小投影 0.3688、token 注意 0.3042、微调文本最后一层峰值 0.4677。
  - 微调 30 epoch 曲线 0.4068/0.4106/0.4259/0.4373/0.4677/0.4449；最好权重在 epoch 25。
  - 4,049 对同起点指令的文本余弦与目标距离 Pearson -0.0216。
- 生成 `feats/text_ft.npy`（2,005×512），新增 `ALVLN_TEXT_FILE`。
- 启动 v6 策略：`v6-ft-nocf`、`v6-ft-cf`、`v6-ft-aligned`，用适配后的文本特征训练。
- 关键检验：配对指令改变率是否高于同场景随机指令；工具已支持 `--text-ft`。
- 文档：`docs/worklog/2026-12-05-1540-aerialvln-text-goal-adaptation.md`、`OFFLINE_BASELINE.md` 第 12 节、`HANDOVER.md`、`README.md`。

## 更新 2026-12-05 15:58

- v6 三个适配文本策略完成：
  - v6-ft-nocf：val 0.4972/0.4247，A→B 27.96%，A→R 31.10%，帧准确率 0.3135
  - v6-ft-cf：0.4757/0.3953，22.00% 对 35.15%，0.2829
  - v6-ft-aligned：0.3793/0.2488，27.05% 对 46.07%，0.2548
- 随机指令改变率仍高于配对指令，帧准确率低于池化 v1 的 0.3631；文本侧适配是负迁移。
- 整体结论：CLIP-B/32 + 小 Transformer + 8 动作这条路已到上限。六条线（池化/token、辅助头、反事实动作、容量、选模、文本微调）都试过，改变率可推高但配对指令不优于随机。
- 下一步建议：预训练 VLM 的空间语义，或大规模真实“同起点不同目标”数据；本机不再继续调这条管线的权重。

## 更新 2026-12-05 21:30（四线并行阶段启动）

- 用户新指令：四条实验线 A/B/C/D 并行，统一 AerialVLN-S、只用 RGB+语言、统一 STOP 评估；暂停引入其他数据集、暂停扩大模型规模。Qwen2.5-VL 线暂停，下载进程已停（缓存 5.2 GB，未完成）。
- 新增/修改工具：
  - `tools/frame_counterfactual.py` 扩为 true/partner/opposite/random/empty 五条件，输出 toward/away 转向一致率；无 GeoECPT NPZ 的 episode 用 `pred_frames_replay.jsonl` 的位姿。
  - `tools/stop_diagnosis.py`：离线 STOP 头阈值扫描、到达召回、远帧误停、末帧提前/漏停。
  - `tools/closed_loop_analysis.py`：官方 SR、stopped SR、提前停止、错误目标停止、到达不停、转向振荡。
  - `tools/dagger_build.py`：把闭环采集帧与几何专家动作转成 DAgger 训练行。
  - `offline_baseline.py`：`ALVLN_W_STOP`、`ALVLN_INIT_CKPT`、`ALVLN_EXTRA_INDEX`、`ALVLN_LR`。
  - `airvln_adapter.py`：`--instruction-mode`、`--require-control`、`--stop-threshold`、`--step-log`。
- 已启动：
  - C 线四臂训练，driver pid 见 `/root/rivermind-data/uav_rgb/exp-alvln-nextgen-20261205-C/driver.pid`，30 epoch，四进程并行。
  - 闭环串行队列 `/home/ubuntu/airvln-smoke/run_queue.sh`，pid 628593：C 离线评估 → C 12 次闭环 → D 采集 → B 9 次闭环 → A 12 次闭环 → D 3 次闭环。
  - 仿真器：Xvfb :99 + env_3，端口 41451；一次只跑一个 episode 序列。
- 预计：C 训练 21:33 完成；C 闭环约 22:40；D 采集约 22:47；B 约 23:35；A 约 00:05；D 约 00:25。总耗时约 3 小时。
- 停止方式：`kill 628593` 停队列；训练 driver pid 单独 kill；Unreal 进程按 `ps -eo pid,args | grep AirVLN-Linux-Shipping` 精确 pid kill。不要用模糊 pkill。
- 已知限制：闭环只有 scene 3 的 29 条 val_seen；单次渲染不可复现，全部报 3 次均值和极差；离线准确率不等于导航成功。

## 更新 2026-12-05 23:10（四线完成）

- A/B/C/D 四条线全部完成并分别推送：
  - A `91630a4`：固定帧 6 模型 ×29 集 ×2,123 帧；V1 true/empty/random 朝向率 0.277/0.258/0.256；闭环 5 集 ×4 条件 ×3 次，partner progress −0.030，empty 17.5 步停止。
  - B `3632c2b`：离线 6 模型阈值扫描；闭环 V1 argmax SR 0.046、提前停止 0.897；V5 argmax SR 0.103；STOP 头 0.01 让 V1 SR 0、提前停止 1.0。
  - C `dff73ec`：四臂 SR 0.046/0.069/0.115/0.080，C3 提前停止 0.713、步数 167；离线 val_seen 0.502–0.509 无区分度。
  - D `bf707a8`：一轮 DAgger，SR 0、NE 50.0 m、提前停止 0.954、正确 STOP 0。
- 每个实验目录含 README/HANDOVER/config.json/RESULTS.json；跨线索引在 `experiments/README.md`。
- 统一口径：官方 20 m SR 与 stopped SR 分开；29 集分辨率 3.45 个百分点，所有结论报 3 次均值和各次值。
- 未完成/暂停：val_unseen 闭环、多 seed、多轮 DAgger、Qwen2.5-VL 预训练线（下载已停）。
- 环境：AirSim env_3 与 Xvfb :99 在全部运行结束后关闭；无残留训练/队列进程。

## 更新 2026-12-06 01:05（第二轮启动：数据底账与渲染计划）

- 新增 `research/aerialvln_next_generation/ROUND2_PLAN_20261206.md`，按三条线组织：A 全量 S 数据与训练、B 语言诊断与新架构、C DAgger 重构。
- S 全量底账：train 10,113 指令/4,406 轨迹/1,171,047 指令加权步；val_seen 333/320/32,699；val_unseen 531/197/57,220；test 770/336/0。
- GeoECPT 覆盖 train 19.9%（878 条），并集待渲染 4,051 条轨迹、432,206 步，约 7.5 GB。
- train 与 val_seen 共享 293 条 trajectory；内部开发集必须按 trajectory 分组。
- 新增工具：`full_data_audit.py`、`render_trajectories.py`、`language_diagnostic_set.py`。
- 语言诊断集：同起点、共同前缀、随后分叉的配对 92,434 对；同目标不同表达 10,601 对。
- F 线跨场景队列仍在跑（scene 10 完成，scene 12 进行中），结束后先写 F，再启动渲染校验与批量渲染。
- 渲染门槛：3 条已覆盖轨迹的位姿、动作、图像校验通过后才批量。

## 更新 2026-12-06 01:10（CLIP 文本诊断）

- 诊断集 92,434 对同起点分叉配对；fork 中位数第 4 步。
- CLIP 池化文本在 val_seen 单动作准确率 0.3558（多数类 0.2635），配对双对 0.1134；val_unseen 0.3218 / 0.0963。
- 字符 n-gram 基线 val_seen 0.5711 / 0.3139，val_unseen 0.2598；方向词信号在文本里，但 CLIP 池化没有保住。
- 49.7% 指令超过 77 token 被截断；train 有 12 条导航无关随笔文本（scene 4）。
- 新增 `TRAINING_AND_DATA_AUDIT_20261206.md`：现有训练 1,905 样本/822 轨迹，40 epoch 9,560 step，6 分 27 秒；val loss 第 5 epoch 起上升。

## 更新 2026-12-06 01:25（全量接入钩子）

- `offline_baseline.py` 支持多渲染根、official/internal 两套轨迹划分、内部 dev、`MAX_FRAMES`、排除清单与输入消融；训练日志记录轨迹数、监督步数与峰值显存。
- `dagger_build.py` 新增官方动作教师：最近专家位姿动作，20 m 内才停，远离专家时回退几何并计数。
- 新增 `fork_counterfactual.py`，在分叉帧上固定图像换指令，已在 63 对覆盖 val_seen 上冒烟通过。
- 默认 index 与旧产物一致（1,905/63/37）；official 比 internal 多 105 条共享轨迹。

## 更新 2026-12-06 01:30（数据质量、验收与严格指标）

- 数据质量清单：269 条标记（12 随笔、6 仅 STOP、251 超长、13 无导航词），原始数据不改。
- 渲染验收工具在 GeoECPT 上试跑：895/895 结构通过，位姿误差 3e-5 m，近黑帧 10 条。
- 闭环指标加入严格 SR、STOP precision/recall/F1、经过目标继续飞、超时未停。
- 输入消融四臂启动（full/text/image/last_frame），full 臂与 V1 日志逐位一致。
- 分块文本特征已生成（2,005 条，均值 1.68 块），训练排队等待消融结束。
- 新建 20261206 A/B/C 三条实验线目录，含 README 与 config。

## 更新 2026-12-06 01:45（并行执行）

- 仿真拆 4 个端口：41451 F 线；41452 val 场景 10/2/14/3/8/17/9/7/21；41453 val 5/13/24/12；41454 train 4/20。
- 4 实例聚合约 10–14 步/秒，单实例约 18 步/秒；GPU 6%–14%、Xvfb 0%、CPU 未饱和，瓶颈未定位。
- 输入消融三臂并行（每臂 0.57 GiB 显存），epoch 从 18 秒变 73 秒，总吞吐接近串行。
- 分块文本探针为负结果：val_seen 0.3371/0.0969，低于截断文本 0.3558/0.1134；均值池化稀释方向词。
- 修正增量特征脚本的 GeoECPT 路径；为保 F 线先停掉，等负载下降再跑。
- F 线 C3 scene 12 第二次重复在并发下超过 30 分钟，有 3600 秒超时风险。

## 更新 2026-12-06 02:45（B 线消融与分叉帧）

- 文本置零几乎不掉点（val_seen 0.4881 对 0.4893），图像置零 val_seen 掉 5.9 点、val_unseen 升 1.6 点。
- 分块文本训练无收益（0.4904 / 0.3995）。
- 分叉帧换指令：V1 配对双对 0/0.012；V5 0.061/0.060；C3 0.042/0.028；多数类 0.2635。
- 最后一帧置零产生人为结束标记，STOP P/R 变 1.0，不能当历史消融；已改脚本加 history 臂。
- B 线 RESULTS.json 已写 partial。

## 更新 2026-12-06 02:50（history 消融）

- history（每步只用上一帧）val_seen 0.4747 / val_unseen 0.3714，比完整输入低 1.5 / 4.4 个百分点。
- 图像置零 0.4308 / 0.4312；当前观测对 val_seen 有作用，对 val_unseen 没有。
- 结论：现有模型主要靠动作先验与历史，语言贡献接近 0。

## 更新 2026-12-06 04:55（F 线完成）

- F 线 5 个场景、2 个模型、计划各 2 次完成；C3 在 scene 10/12 各缺 1 次，因并行下超过 3600 秒。
- V5 加权 SR：val_seen 0.0259，val_unseen 0.1231；C3：0.0144 / 0.0746。
- V5 OSR 0.095 / 0.231，C3 OSR 0.103 / 0.265；C3 更接近目标但常常不停。
- val_unseen 的 SR/OSR 高于 val_seen，未做逐集归因，暂不解释为泛化。
- F 的 README/HANDOVER/RESULTS 已更新，worklog 2026-12-06-0455。

## 更新 2026-12-06 09:13（第二轮三线主体完成）

- 全量渲染：3,735/3,735，结构校验全过，位姿误差 2.9e-5 m，近黑帧 57 条。
- A：固定 epoch 下 val_seen 0.464→0.590（10%→100%），val_unseen 0.438→0.399；固定 9,560 step 下 0.456→0.532，unseen 持平。官方 3 seed：val_seen 0.966（记忆）、disjoint 28 条 0.727、val_unseen 0.411。
- A 闭环：scene 13 SR 0.057/OSR 0.324/NE 55.9，scene 10 SR 0.043。配对 bootstrap：SR/OSR 差异不显著，scene 13 NE 比 V5 显著差 8.9 m。
- B：全量文本置零 F1 0.4516 对完整 0.4501；图像置零 val_unseen 0.399→0.475；分叉帧配对双对 0.021，交换改变 0.084。token 文本融合臂运行中。
- C：两轮 DAgger。第一轮 SR 0.0575/NE 49.6，第二轮 SR 0.0345/NE 49.7、振荡翻倍；提前停止仍 92%–95%。
- 已推送：eed8ae2、38e68c9、75591b1、e4e184d、4bcaa52 等。

## 更新 2026-12-06 10:35（根因验证）

- 数据契约：official 10,101/10,101 保留，0 丢弃、0 截断、STOP 每集一个；12 条随笔为唯一排除，轨迹仍被 17 条正常指令使用；帧-位姿 Pearson 0.990。
- 路径隔离：val_seen 仅 12/333 路径不相交；official disjoint 准确率 0.490，overlap 0.982；internal train 仍含 56 条不同 ID 重复路径（10 条在 dev）。
- 语言：pooled 文本置零 seen F1 只掉 0.3 点；token 融合分叉配对双对 +10.5/+7.2 点，p<0.001；固定权重文本置零 token seen F1 掉 8.3 点；梯度比 0.096→0.422。
- DAgger：33/42、34/45 条采集轨迹曾被静默丢弃；76% 状态朝向差 >30°；帧按最短长度截断；不可恢复掩码误伤全部 13 个教师 STOP。
- 教师验收：路径教师近/中距离有效，远距离所有教师不前进；15.5% 状态不可恢复。
- 闭环：官方教师+全量 42 条 SR 0.046；路径教师+掩码三次 SR 0；token vs pooled scene 10 首次 SR 0.074 vs 0.025，OSR 相同。

## 更新 2026-12-06 11:02（根因收尾）

- 路径不相交：official 12 条 0.490，internal 289 条 0.5433；规模曲线 10%→100% 0.461→0.543。
- 文本截断：12 条全部方向词在第 77 token 后，4,034 条部分方向词在后，111 条全部地标在后。
- 固定权重屏蔽：pooled 文本置零 F1 −0.3 点，token −8.3 点；梯度比 0.096→0.422。
- DAgger 对照：V1 0.023；仅多训 3 epoch 0.023（NE 49.3）；官方教师全量 42 条 0.046；路径教师保留 STOP 仍 0.000、NE 50.9。
- 掩码 bug：STOP 标签被当成不可恢复全部掩掉；已修，pathmask2 保留 13 个 STOP，仍未改善。
- token vs pooled scene 10 两次：SR 0.056 对 0.025，严格 0.043 对 0.019，OSR 均 0.148。
- 分叉加权臂首次两进程共用目录，结果作废，已在 alvln-fork-weighted2 重跑。

## 更新 2026-12-06 11:32（根因验证完成）

- 分叉加权干净重跑与首次一致：配对双对 seen 0.042、unseen 0.028，弱于 token 融合 0.126/0.086。
- token 融合闭环：scene 10 两次均值 SR 0.056 对 0.025；scene 13 单次 0.125 对 0.080，OSR 0.443 对 0.409。
- DAgger 完整对照：V1 0.023、仅多训 0.023、官方教师原始 0.058、官方全量 0.046、路径教师保留 STOP 0.000。
- 仿真器全部关闭，端口 41451–41454 已释放，GPU 空闲。
- 根因报告、A/B/C RESULTS、实验索引、过程文档均已更新。
