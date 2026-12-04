# ALVLN 科研交接网页版报告

> 2026-12-04 调查、2026-12-05 补充 D1/D2 与 STOP 探针。  
> 本报告是 GitHub 友好的单页索引；详细证据在文末链接的专项文档中。  
> 只读审计：未改数据/阈值/权重；D1/D2 代码与实验单独在 `feat/stop-aware-d1-d2` 分支。

## 1. 一句话结论

**ALVLN 现在能跑通两套直接 VLN 原型（v1/v2），但 STOP 仍然不可用：13 个 val 正例全部 TP=0；这不是单一阈值问题，数据对齐也没有发现错位。当前最强证据指向“STOP 标签是 1 m 几何薄壳 + 相当一部分终点目标在相机 FOV 外 + 单帧视觉特征缺少稳定边界信号”。** D2 的 STOP-aware 选模能把 STOP AUC 从 0.723 提到 0.744，但阈值 0.5 下仍 0/13；D1 只是补上了 STOP 概率诊断记录，不是行为修复。

## 2. 工程与版本

| 项 | 值 |
|---|---|
| 主开发仓库 | `/root/claude-code-backup-20261028/code/uav_rgb` |
| 主仓库 HEAD | `7073ea1`（main，工作区干净） |
| GitHub 镜像 | `xu967/ALVLN`；`main = 49393fb`，对应 uav_rgb `7073ea1` |
| 审计分支 | `audit/2026-12-04-alvln` |
| D1/D2 代码分支 | `feat/stop-aware-d1-d2`（最新测试 commit `1165839`） |
| 机器 | RTX 4080 SUPER 32 GB；文档中的 RTX 2080 Ti / sm_75 已过期 |
| 审计根目录 | `/root/claude-code-backup-20261028/audit-2026-12-04-alvln` |

> GitHub 远端 main 已经是最新代码镜像；本地 `code/ALVLN` 克隆停在 `59205e5` 且工作区有旧 `direct_vlm` 残片，**不要直接在这个脏克隆上跑镜像**。

## 3. 全量数据盘点

- **14 个数据集家族 / 27 条记录，约 202.1 GB**（含 teacher/DAgger；模型权重 22.4 GB 单列）。
- 核心 ALVLN/uav_rgb 数据约 **91.6 GB**；另有 AerialVLN 40.9 GB、Drone-PUR 62.5 GB、geoecpt 37.4 GB。
- **t5-full-1155 是纯 metadata 数据集**：599 manifest / 23,960 步，**0 个 RGB/深度文件**；23,960 是动作步数，不是图像数。当前读取器/preprocess 都无法使用。
- **t5-640-batch 是 SAGE 3DGS teacher 数据的 1:1 640 重渲染**：90 集 / 8,941 帧（train 75 / val 15），不是 t5-full 的重渲染。
- compass v1→v4 是增量超集 + 符号链接，不是四次独立渲染；v4 逻辑 241k 位姿，353k 物理 JPEG。
- AerialVLN 注解 + 25 个模拟器完整；Wanderland 只下载 2/335 场景；SAGE 7 场景/671 可行路线；Drone-PUR 训练源仅 1 个分片；geoecpt benchmark rc=1。
- 封存项只记录存在性：t5-full test 66 集、AerialVLN test 3,548,819 B、SAGE test 5 文件/2,831,111 B；未读样本。

详见 [DATASET_INVENTORY.md](DATASET_INVENTORY.md)、[DATASET_VERSION_GRAPH.md](DATASET_VERSION_GRAPH.md)、[DATASET_REPORTS/](DATASET_REPORTS/)。

## 4. STOP：核心证据

### 4.1 标签是什么

STOP 不是第 5 个动作类，而是独立 bool：

```text
stop_requested = (pose_before.xy 到 waypoint.xy 的欧氏距离 <= stop_radius)
```

- t5-640 实际 `stop_radius=1.0 m`（不是代码默认 0.5）。
- 72 个正例（train 59 + val 13）逐行复算 **0 错配**；72/72 都是最后一行、动作 SAFE、stop_expert/near_goal=1。
- 正例距离 0.8602–0.9909 m；前一帧全部 1.0002–1.1786 m；半径 0.8 m 时正例为 0。标签是 0.86–1.0 m 的薄壳。

### 4.2 13 个 val 正例

| 阈值 | TP/13 | FP/1,006 | precision | recall |
|---:|---:|---:|---:|---:|
| 0.5 | **0** | 2 | 0 | 0 |
| 0.4 | 1 | 5 | 0.167 | 0.077 |
| 0.1 | 3 | 47 | 0.060 | 0.231 |
| 0.02 | 7 | 237 | 0.029 | 0.538 |

v1 AUC **0.7230**；v2 AUC **0.7069**，v2 仍 TP=0/13。没有可用工作点；这不是“阈值略高”能解释。

### 4.3 目标可见性

- val 13 个正例：**5/13** 最近同类目标 bbox 完全在 60°×60° FOV 外；4 个是 ceiling/track light（仰角 55–78°，相机 pitch=0），1 个 painting。
- 扩展到 **72 个正例（train 59 + val 13）**：**26/72 = 36.1%** 完全在 FOV 外（train 21/59、val 5/13）；43/72 部分/全部可见；3/72 无同类标签。
- 天花板灯在 1.2 m、pitch=0 下天然看不到；这些正例的 STOP 只能依赖“灯下区域/地面光斑”等替代线索。
- 8/13 部分/全部可见的正例中，6/8 STOP 分数 <0.14（5/8 <0.13）；可见也不是充分条件。

### 4.4 冻结 DINO 线性探针

冻结 DINOv3 ViT-B/16，取 patch 均值特征，线性 logistic 探针（train→val scene-held-out，另有按 episode 5 折 CV）：

| 设置 | n_test | 正例 | AUC | AP | accuracy |
|---|---:|---:|---:|---:|---:|
| band：1.0–1.2 m 负例，val holdout | 37 | 13 | **0.609** | 0.514 | 0.541 |
| band，5 折 group CV | 172 | 59 | **0.549** | 0.386 | 0.576 |
| paired：正例 vs 同集前一帧，val holdout | 26 | 13 | **0.592** | 0.627 | 0.538 |
| paired，5 折 group CV | 118 | 59 | **0.573** | 0.577 | 0.576 |

结论：**当前冻结均值特征没有显示稳定的 1 m 边界信号**，AUC 接近随机。均值池化/小样本/线性探针限制结论，但支持“STOP 不是只靠调阈值或选模能解决”。

### 4.5 数据对齐与记忆

- t5-640 源→重渲染 **8,941/8,941 行** action/stop/pose/时间戳 0 差异；8,941/8,941 帧 640×640；72/72 STOP 在最后一帧。**未发现数据错位/标签错位证据。**
- `frame_quality` 仍复制 320 源统计，抽查 11/160 个 `low` 标记会翻转；这是元数据问题，不是标签错位。
- v1 memory ablation：reset16 与 carry_episode 都 TP=0/13；carry 只把 FP 从 2 增到 6。**“记忆不足”不是充分解释。**
- task73 75 步：LEFT 38 / RIGHT 37 / FORWARD 0 / STOP 0；路径 0.5485 m，到目标 4.5389→4.5769 m；它从未接近目标，0 STOP 主要反映 0 FORWARD。
- 离线重放：carry 复现 75/75；reset16 71/75；reset_each 65/75；三者 FORWARD 均 0。单帧/16 帧重置仍不前进，说明该单集不是“记忆跨 75 步漂移”才出现的左右振荡。

详见 [STOP_ANALYSIS.md](STOP_ANALYSIS.md)、[STOP_CALLCHAIN.md](STOP_CALLCHAIN.md)、[STOP_PROBE_RESULTS.md](STOP_PROBE_RESULTS.md)、[STOP_ANOMALY_INDEX.md](STOP_ANOMALY_INDEX.md)。

## 5. 动作链路与 75 步振荡

- 动作枚举 0/1/2/3 在 Python、C++、UART 占位协议中一致；task73 走 `cf_sitl_proc`，**没有经过 UART，也没有真实飞控确认**。
- task73 预测/选择/发送/执行/仿真回报 75/75 一致；无缺失窗口、无重复/过期帧、无“动作未完成即推理”证据。
- 40/74 L/R 反转；段长仅 1/2/3；LEFT 平均 dyaw +10.71°、RIGHT −10.63°；路径 0.5485 m。
- 同路线专家（tr_1_1，collect_val 开发样本）：FORWARD 41/75、终点 0.8931 m、显式 STOP；模型同 step 一致 18/75，专家 41 个 FORWARD 一个也没复现。
- 最强未确认候选：v1 inverse 类权重把 FORWARD 压到 0.086（LEFT 0.448/RIGHT 0.411/SAFE 3.055）；t5-640 过渡窗 599/5,541（10.8%）FORWARD 标签前向投影 ≤0。需消融，不能写成已确认根因。

详见 [ACTION_ANALYSIS.md](ACTION_ANALYSIS.md)、[ACTION_CALLCHAIN.mmd](ACTION_CALLCHAIN.mmd)。

## 6. 指令与视觉语义

- SAGE raw train：5 场景、656 轨迹、**12,089 条指令**；导入可行 12,036 条；t5-640 只使用 **90 条**，v1/v2 只训练 **75 条**（75/12,089 = **0.62%** SAGE raw）。
- 90 条 collect 指令：**45/90（50%）是 manipulation-only**（只有搬运/放置动词、没有导航动词）；**0/90 明确写 stop/land**；但数据有 72 个几何 STOP 正例。
- 指令文本是上游 `generated_instruction`，项目没有改写；具体生成器（模板/LLM/混合）没有本地源码，未确认。
- SAGE 原始轨迹 z=0.5 m（地面机器人高度），项目按 1.2 m 飞行；很多小物体/天花板目标在飞行高度和 60° 相机下不可见。这是任务可行性/可观测性问题，不只是语言问题。
- AerialVLN 20,514 条指令，94.19% >32 token；Wanderland 36/36 >32；v1/v2 都没用它们。t5-full 0 指令。

详见 [INSTRUCTION_ANALYSIS.md](INSTRUCTION_ANALYSIS.md)、[INSTRUCTION_SAMPLES/samples.md](INSTRUCTION_SAMPLES/samples.md)。

## 7. 数据生成与时序对齐

- **t5-full**：533 个 train+val manifest / 21,320 步，0 RGB/深度，0 指令/0 stop；当前读取器和 preprocess 都无法使用。历史 audit 不检查 PNG，所以它的 PASS 不能证明图像可用。
- t5-full 用历史教师 v3 复算 **0/21,320** 标签不一致；但当前 HEAD 教师 v7 在 160 步子集与 v3 有 **26/160** 不同——复算必须钉历史 blob `d8fe092`。
- t5-full 相邻 oracle 窗口 20,618/20,787 重叠（中位 −40 ms，−60..+80 ms），位置连续性中位 5.5 mm；像旧采集器记录时基偏移，不是帧索引错位。
- t5-640 是严格 1:1 重渲染：8,941/8,941 行 action/stop/pose/时间戳 0 差异；pose 0.0；两集像素 Pearson 0.9978/0.9970。
- t5-640 有 6 个 collision（含 2 个 SAFE+collision）、12 个 budget、3 集“进圈未 STOP”；训练读取器都不过滤。
- 15/15 val 的 `vln.split="train"`，但场景是留出的 839992；按字段筛 split 会误用。

详见 [DATA_ALIGNMENT_ANALYSIS.md](DATA_ALIGNMENT_ANALYSIS.md)、[DATA_ALIGNMENT_CALLCHAIN.md](DATA_ALIGNMENT_CALLCHAIN.md)。

## 8. 模型、记忆与训练史

- DirectVLN 输入只有 RGB 640×640 + 指令 token + 内部 hidden；无 pose/depth/goal/oracle 入口；4 动作 + 独立 STOP sigmoid。
- 训练 clip 16/stride 8，每 clip 零初态；验证 16 帧 chunk 零初态；闭环整集 carry。训练/验证/推理状态长度不一致。
- 543 vs 544 的差异边界已定位到混淆矩阵：gold=YAW_RIGHT 的 1 帧；历史预测 RIGHT（对），本次 reset16 预测 FORWARD（错）；其余 14 格相同。
- v1：动作 544/1,019、macro-F1 0.3698、STOP 0/13、AUC 0.7230；v2：684/1,019、macro-F1 0.3301、STOP 0/13、AUC 0.7069；v2 名义单变量但 trainer SHA 不同，不能严格归因。
- M3 重训退步；当前 E3 参数不采纳。

详见 [MODEL_INPUT_ANALYSIS.md](MODEL_INPUT_ANALYSIS.md)、[MEMORY_ARCHITECTURE_ANALYSIS.md](MEMORY_ARCHITECTURE_ANALYSIS.md)、[TRAINING_HISTORY.md](TRAINING_HISTORY.md)。

## 9. OpenFlyV2 对照

- 本地没有 OpenFlyV2 源码/权重；已下载官方源码 commit `b9ebb073` 和官方 PDF v3（arXiv 2610.39287v3），未执行第三方代码、未下载权重。
- 实际发布配置：`chunk_size=12`、`history_steps=240`、`M=12`、`P=6`、`causal`、`tau=0.25`、`max_seg=40`、`min_gap=4`；模型类默认却是 10/48/16/2/window。
- 论文正文只写 M/P 符号，不能把 12/6 写成论文声明；旧 ar5iv 镜像与 PDF v3 内容不同，本报告以 PDF v3 为准。
- OpenFlyV2 是 1B 模型 + 连续 12×4 动作；和本地旧 `openfly-v2`（CMA/Seq2Seq，6 场景 100 路线）不是同一条线。

详见 [OPENFLY_V2_COMPARISON.md](OPENFLY_V2_COMPARISON.md)。

## 10. D1/D2 代码与实验

### D1：STOP 概率诊断

- `DirectDinoResult` 增加 `stop_prob`；`DirectDinoEpisodePolicy.last_decision` 写入 `stop_prob`，后续 `actions.jsonl` 可直接记录。
- 不改变动作、STOP 阈值 0.5、权重或数据。D1 只补证据，不是行为修复。

### D2：STOP-aware checkpoint 选择

- 新增 `--select-metric action_macro_f1|stop_auc|combined`；默认 action_macro_f1，旧行为不变。
- D2 单臂 `stop_auc`：best epoch=2，动作 **529/1,019 = 0.5191**，macro-F1 **0.3034**；STOP TP=0/13、FP=5/1,006、AUC **0.7438**；epoch4 动作最优 macro-F1 0.3674、AUC 0.7228。
- 选模确实从 epoch4 移到 epoch2，STOP AUC +0.021；但阈值 0.5 下 TP 仍 0/13。0.4 阈值 TP=1/13、FP=14/1,006；0.05 阈值 TP=4/13、FP=88/1,006。
- task73 75 帧离线重放（D2）：LEFT 60/RIGHT 15/FORWARD 0/STOP 0，STOP max 0.0327（v1 38/37/0/0、0.0301）。
- 34 项 CPU 单测通过；完整门禁未完成；未改阈值/权重，未跑闭环/真机，未读 sealed test。

详见 [D1_D2_CODE_HANDOFF.md](D1_D2_CODE_HANDOFF.md)、[STOP_PROBE_RESULTS.md](STOP_PROBE_RESULTS.md)。

## 11. GitHub 交接

| 内容 | 位置 |
|---|---|
| 审计包分支 | `audit/2026-12-04-alvln`（最新 `850cb1d`） |
| 审计包网页入口 | https://github.com/xu967/ALVLN/tree/audit/2026-12-04-alvln |
| D1/D2 代码分支 | `feat/stop-aware-d1-d2`（最新 `1165839`） |
| D1/D2 分支入口 | https://github.com/xu967/ALVLN/tree/feat/stop-aware-d1-d2 |
| 发布边界/不可上传清单 | [GITHUB_HANDOFF.md](GITHUB_HANDOFF.md) |
| 执行记录 | [EXECUTION_LOG.md](EXECUTION_LOG.md) |

- `main` 未改；两个分支都是基于 `main@49393fb`。
- 不发布原始数据、权重、视频、sealed test 样本、凭据。
- 本地可发布包：`PUBLISHABLE/`（117 文件，约 2.8 MB）；tarball `ALVLN_AUDIT_20261204_PUBLISHABLE.tar.gz`（528 KB）。

## 12. 关键限制

- 所有主结果都是 3DGS 仿真；碰撞是占据代理，没有真机数据。
- 13 个 val 正例参与过 v1 模型选择；D2 val 也是同一集；不是独立泛化。
- task73 是 1 集、来自 collect_val、参与过 v1 模型选择；只能当 smoke，不能估计 SR。
- D2 没有接进 `run_vln`；入口仍只授权 v1 best.pt。
- 冻结 DINO 探针只测均值特征 + 线性分类；没有测 patch-level/目标检测/非线性。
- 完整 `tools/check.sh` 未完成；针对性 34 项 CPU 单测通过。

## 13. 下一步（按证据强度）

1. **目标可见性分层/终点重定义**：把 26/72 FOV 外正例单列；对 ceiling 目标改成“进入灯下区域”的可观测标签，或采集时让相机能看到目标。
2. **patch-level / 检测式 STOP 探针**：均值特征接近随机，不能排除局部视觉信号；先做 DINO patch token 的候选目标区域探针。
3. **独立 STOP 诊断集**：预先冻结未参与模型选择的路线，再报 TP/FP 和阈值敏感性；不要继续在 839992 上既选模又评估。
4. **D2 checkpoint 受控闭环**：接进 `run_vln` 需要显式授权/闸门；先做单集 smoke，不做总体 SR 结论。
5. **动作塌缩**：在同一 75 帧上做 FORWARD logit margin/注意力/遮挡诊断；多集测 forward_fraction，再决定 DAgger/动作历史。

---

**阅读完整证据**：从 [README.md](README.md) 进入 `PROJECT_CONTEXT.md`、`PROJECT_FILE_INDEX.md`、`STOP_ANALYSIS.md`、`ACTION_ANALYSIS.md`、`DATA_ALIGNMENT_ANALYSIS.md`、`INSTRUCTION_ANALYSIS.md`、`MODEL_INPUT_ANALYSIS.md`、`MEMORY_ARCHITECTURE_ANALYSIS.md`、`TRAINING_HISTORY.md`、`OPENFLY_V2_COMPARISON.md`。
