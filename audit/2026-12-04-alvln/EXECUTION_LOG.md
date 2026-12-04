# ALVLN 调查执行日志（2026-12-04）

## 0. 任务与边界

- 任务：ALVLN 全量数据集调查、技术审计、STOP/动作/对齐/模型对照，并准备 GitHub 科研交接。
- 原始边界：只读原始数据、模型、历史实验；不修改模型、不重训、不改部署阈值、不发真实飞行指令、不融合/重生成数据；封存测试集只记录已有清单中的存在性与版本。
- 新增文件只写本目录 `audit-2026-12-04-alvln/`；仓库代码与数据盘未因本轮审计修改。
- 用户补充“请 subagent 并行”“修改代码后写好交接给 GitHub”：本轮用 8 个并行 Agent 做调查；只新增审计/诊断脚本，**没有改产品代码/模型/阈值/权重**；GitHub 交接清单见 `GITHUB_HANDOFF.md`，推送状态明确标为“未推送”。

## 1. 环境基线

| 项 | 值 |
|---|---|
| 日期 | 2026-12-04（Asia/Shanghai） |
| 主仓库 | `/root/claude-code-backup-20261028/code/uav_rgb` |
| 主仓库 HEAD | `7073ea161aa9090db6eb5a5e4ca5e11674902772`（2026-12-04 19:49:13 +0800） |
| 主仓库分支 | `main`，工作区干净 |
| GitHub 镜像 | `/root/claude-code-backup-20261028/code/ALVLN`，本地 HEAD `59205e5`；**远端 main 已是 `49393fb`**（对应 uav_rgb `7073ea1`） |
| 本地 ALVLN 状态 | 落后远端、工作区有 5 项旧 `direct_vlm` 残片；未直接在上面跑镜像 |
| 数据根 | `/root/rivermind-data/uav_rgb`（数据盘 46G 可用；根盘约 1G 可用） |
| 审计工作区 | `/root/claude-code-backup-20261028/audit-2026-12-04-alvln` |
| GPU | RTX 4080 SUPER 32GB（UUID `GPU-b6779aa8-...`）；离线重放用 GPU/CPU，但未训练/未跑仿真 |

## 2. Agent 分工与状态

| Agent | 范围 | 主要产出 | 状态 |
|---|---|---|---|
| context | 上下文、Git、入口、实验映射、文档冲突 | `PROJECT_CONTEXT.md`、`PROJECT_FILE_INDEX.md` | 完成 |
| inventory | 全量数据集、版本、封存、扫描 | `DATASET_INVENTORY.md/.json`、`DATASET_VERSION_GRAPH.md`、27 份报告 | 完成 |
| stop | STOP 生成/标签/训练/推理、13 正例、75 步 | `STOP_ANALYSIS.md`、`STOP_CALLCHAIN.md`、`STOP_ANOMALY_INDEX.md` | 完成 |
| alignment | 采集→重渲染→训练读取时序/标签对齐 | `DATA_ALIGNMENT_ANALYSIS.md`、`DATA_ALIGNMENT_CALLCHAIN.md`、统计/anomalies | 完成（Agent 的 callchain/统计已合并） |
| model | 模型输入、记忆、训练历史、v1/v2 | `MODEL_INPUT_ANALYSIS.md`、`MEMORY_ARCHITECTURE_ANALYSIS.md`、`TRAINING_HISTORY.md` | 完成 |
| openfly | OpenFlyV2 本地/公开源码与论文对照 | `OPENFLY_V2_COMPARISON.md`、`STATISTICS/openfly_evidence.json` | 完成 |
| action | 动作链路、动作统计、75 步振荡 | `ACTION_ANALYSIS.md`、`ACTION_CALLCHAIN.*` | 完成 |
| instruction | 真实指令、长度/重复/类型、视觉语义 | `INSTRUCTION_ANALYSIS.md`、`INSTRUCTION_SAMPLES/`、统计 | 完成 |
| 主 Agent | 共享证据、离线重放、复核、合并 | `scripts/replay_task73_*`、统计、最终文档 | 完成 |

独立复核：主 Agent 对 STOP 的 5/13 FOV 结论做了独立几何复算；对 task73 做了 GPU bf16 + CPU float32 两套离线重放；action Agent 对同一结果独立重算汇总；model Agent 独立定位 543 vs 544 的两个混淆矩阵单元格。分歧/限制均写入各报告。

## 3. 已执行的关键命令（只读）

```bash
# 仓库/环境
git -C code/uav_rgb status --short --branch; git -C code/uav_rgb log -1
git -C code/ALVLN status --short --branch; git -C code/ALVLN rev-parse HEAD
git ls-remote git@github.com:xu967/ALVLN.git refs/heads/main
nvidia-smi --query-gpu=name,uuid,memory.total,memory.free --format=csv
df -h / /root/rivermind-data

# 数据
python3 -I scripts/inventory_scan.py ...
find /root/rivermind-data/uav_rgb/t5-full-1155 -type f ...
python3 -I scripts/stop_scan_stop_labels.py ...
python3 -I scripts/stop_check_data_integrity.py
python3 -I scripts/stop_verify_goal_visibility.py
python3 -I scripts/action_verify.py

# task73 离线重放（冻结 v1；只读 75 张保存帧）
/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python scripts/replay_task73_memory.py
/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python scripts/replay_task73_language.py
/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python scripts/cpu_task73_replay.py

# 脚本语法
python3 -I -m py_compile scripts/*.py
```

GPU 重放使用 `CUDA_VISIBLE_DEVICES` 默认卡；只加载 v1 checkpoint/DINO 做前向，不训练、不写数据盘。CPU 重放 `CUDA_VISIBLE_DEVICES=""`，耗时约 261 s。

## 4. 关键核实结果

### 4.1 项目/版本

- uav_rgb HEAD `7073ea1`，工作区干净；ALVLN 远端 main `49393fb` 已镜像该提交；本地 ALVLN 克隆过期，不要直接镜像。
- 当前机器是 RTX 4080 SUPER，不是文档写的 RTX 2080 Ti；`train.py` 默认 GPU UUID 已失效；`env.sh`/CLAUDE.md 的 sm_75 假设过期。见 `PROJECT_CONTEXT.md` §2、§8。
- Direct DINO 是独立线：`proto/train_direct_vln.py`；v1/v2 使用 `t5-640-batch` 75 train/15 val；v1/v2 的 val 参与过 v1 模型选择，不是独立 holdout。
- `run_vln --policy direct_dino` 只接受 v1 `best.pt` 路径；v2 没有闭环入口。

### 4.2 数据集

- 14 家族 / 27 条记录，约 202.1 GB（含 teacher/DAgger）；核心 ALVLN/uav_rgb 91.6 GB；模型权重 22.4 GB 单列。见 `DATASET_INVENTORY.md`。
- **t5-full-1155 无 RGB/深度**：599 manifest / 23,960 步，0 图像；23,960 是步数，不是图像数；test 66 集封存。
- **t5-640 是 SAGE teacher 数据 1:1 重渲染**：90 集 / 8,941 帧；stop 72；train 75 / val 15。
- compass v1→v4 是增量超集 + 符号链接，不是四次独立渲染；v4 逻辑 241k 位姿，353k 物理 JPEG。
- AerialVLN 注解 + 25 个模拟器完整；Wanderland 仅 2/335 场景；SAGE 7 场景/671 可行路线；Drone-PUR benchmark 完整、训练源仅 1 分片；geoecpt_vln 是 AerialVLN 派生且 benchmark rc=1。

- 对齐 Agent 独立复核：t5-full 非 test 21,320 步 label_recompute 0 不一致（历史教师 v3），但当前 HEAD 教师 v7 在 160 步子集与 v3 有 26/160 不同；任何复算必须钉历史 blob `d8fe092`。历史 `audit_dataset.py` 不检查 PNG，因此 audit.json 的 PASS 不能证明图像可用。
- t5-640 源→重渲染 90/90 集、8,941/8,941 行 action/stop/pose/时间戳 0 差异；pose 0.0；两集像素 Pearson 0.9978/0.9970；`frame_quality` 仍是 320 源统计（抽查 11/160 low 翻转），不是 640 重算。
- t5-640 的 2 个 SAFE+collision 行（tr_5_16 step245、tr_5_17 step9）、6 个 collision 行、12 个 budget（train10/val2）、3 集“进圈未 STOP”（tr_19_8/tr_27_2/tr_4_5）；训练读取器都不过滤。
- t5-640 88/90 输出 scene.json 顶层 spawn/waypoint 是原始默认路线，不是 manifest 选中路线；忽略 `manifest.route.index` 会错起点。15/15 val `vln.split=train`，但场景留出（839992 不在 train）。
- t5-full 相邻 oracle 窗口 20,618/20,787 重叠（中位 −40 ms，−60..+80 ms），pose 连续性中位 5.5 mm；是旧采集器记录时基偏移，不是帧索引错位。

### 4.3 STOP

- STOP 是独立 bool；判据为动作前 xy 距 waypoint ≤ stop_radius；t5-640 实际 1.0 m（不是代码默认 0.5）。
- 72/72 正例逐行复算一致：val 13/13，train 59/59；全部是最后一行、SAFE、stop_requested/stop_expert/near_goal=1。
- v1：TP=0/13、FP=2/1,006、AUC 0.7230；v2：TP=0/13、FP=5/1,006、AUC 0.7069。
- 阈值 0.4 → TP1/FP5；0.1 → TP3/FP47；0.02 → TP7/FP237；没有可用工作点（仅诊断，不改部署）。
- 13 正例动作前距离 0.8602–0.9909 m；前一帧全部 1.0002–1.1786 m；半径 0.8 m 时 0 正例。
- 5/13 最近同类目标 bbox 完全在 60°×60° FOV 外；4 个 ceiling/track light（仰角 55–78°）+ 1 个 painting；8/13 部分/全部可见，但 6/8 <0.14（5/8 <0.13）。
- 10/13 goal 类别未作为训练 75 集的 goal 出现；但多数在训练场景 non-goal labels 中存在，只有 track_light 完全不在 3 个训练场景 labels。
- 数据错位：t5-640 源→重渲染 8,941/8,941 行 action/stop/pose 一致；0 错配；未发现错位证据。
- 记忆不足：reset16/carry 均 TP=0/13；AUC 0.7229/0.7300；carry 只增加 FP 2→6。不是充分解释。
- task73：75 步 38/37/0/0，budget_exhausted，无碰撞；路径 0.5485 m，到目标 4.5389→4.5769 m；它从未接近目标，0 STOP 主要反映 0 FORWARD。

### 4.4 task73 离线重放（主 Agent 新增）

| 模式 | LEFT/RIGHT/FWD/SAFE | 与实际一致 | STOP max |
|---|---|---:|---:|
| carry | 38/37/0/0 | 75/75 | 0.0301 |
| reset16 | 34/41/0/0 | 71/75 | 0.0591 |
| reset_each | 28/47/0/0 | 65/75 | 0.0591 |

- CPU float32：carry 36/39、match 73/75；仍 0 FWD/SAFE，STOP max 0.0310。
- 5 种指令（含“Go forward”“Stop now”）FORWARD 均为 0；stop 文本 STOP max 0.162。
- 结论边界：off-policy 干预，不是反事实闭环；只证明该单集/该 checkpoint 的行为，不外推。

### 4.5 动作

- 动作枚举 0/1/2/3 在所有层一致；UART 是占位协议，本次闭环走 cf_sitl_proc，不是 UART，也不是真实飞控。
- task73 预测/选择/发送/执行/仿真回报 75/75 一致；无缺失窗口、无重复/过期帧、无“动作未完成即推理”证据。
- 40/74 L/R 反转，段长仅 1/2/3；LEFT dyaw +10.71°、RIGHT −10.63°；路径 0.5485 m，净漂移 0.113 m。
- 同路线专家（tr_1_1，collect_val 开发样本）：FWD 41/75、终点 0.8931 m、显式 STOP；模型同 step 一致 18/75、FWD 0/41。
- 最强未确认候选：v1 inverse 类权重把 FORWARD 压到 0.086（LEFT 0.448/RIGHT 0.411/SAFE 3.055）；t5-640 过渡窗 599/5,541（10.8%）FORWARD 标签前向投影 ≤0。需要消融，不能写成已确认根因。

### 4.6 模型/记忆/OpenFly

- DirectVLN 输入只有 RGB + token + hidden；无 pose/depth/goal/oracle 入口；4 动作 + 独立 STOP。
- 训练 clip 16/stride 8，每 clip 零初态；验证 16 帧 chunk 零初态；闭环整集 carry；训练/推理状态长度不一致。
- `val_metrics.json` 的“episode 内 GRU 延续”与代码 `hidden_reset_per_chunk=true` 矛盾，以代码为准。
- 543 vs 544：gold=YAW_RIGHT 的 1 帧；历史预测 RIGHT（对），本次 reset16 预测 FORWARD（错）；另有 1 个单元格（RIGHT vs FORWARD）相应变化；其余 14 格相同。
- OpenFlyV2 官方 PDF v3 与旧 ar5iv 镜像内容不同；本报告以 PDF v3 为准。实际配置 `chunk_size=12, history=240, M=12, P=6, causal, tau=0.25, max_seg=40, gap=4`；模型类默认 10/48/16/2/window；论文正文只写 M/P 符号。OpenFlyV2 是 1B 模型/连续 12×4 动作，不是本地旧 `openfly-v2` CMA/Seq2Seq 实验。

## 5. 代码改动与验证

- **产品代码未改**：`git -C code/uav_rgb status --porcelain` 与本轮开始一致（空）；未改模型/权重/阈值/数据。
- 新增代码仅在本目录 `scripts/`：盘点、STOP、动作、指令、对齐、离线重放、报告生成；全部只读。
- `python3 -I -m py_compile scripts/*.py` 通过；未运行完整 `tools/check.sh`（不改产品代码，且根盘空间紧）。
- 离线重放实际运行：GPU bf16（carry 75/75）+ CPU float32（carry 73/75）；不是训练/闭环。
- 封存 test 未读：t5-full test、AerialVLN test、SAGE test_* 只记录存在性/聚合。

## 6. 失败/限制/未确认

- 未做完整 `tools/check.sh`；未验证当前机 C++/CUDA 门禁（文档 GPU/sm_75 过期）。
- 未重训、未跑新闭环；v2 无闭环入口；task73 单集且参与 v1 模型选择，不能外推。
- 未读 t5-full images（不存在）；t5-full 图像对齐无法检查。
- 未对 13 正例做逐句 VLM 语义评分；视觉结论来自人工 PNG/label。
- 未证明 STOP 失败单一根因；未证明“目标可见”是充分条件；未证明“记忆不足”。
- GitHub 审计包已推送：分支 `audit/2026-12-04-alvln`，commit `c6f331a`（基于 `main@49393fb`）；`main` 未改。

## 7. 最终产物

可发布包：`PUBLISHABLE/`（108 文件，约 2.7 MB）、`ALVLN_AUDIT_20261204_PUBLISHABLE.tar.gz`（约 492 KB）；未推送。

顶层文档：`PROJECT_CONTEXT.md`、`PROJECT_FILE_INDEX.md`、`DATASET_INVENTORY.md/.json`、`DATASET_VERSION_GRAPH.md`、`INSTRUCTION_ANALYSIS.md`、`DATA_ALIGNMENT_ANALYSIS.md`、`STOP_ANALYSIS.md`、`ACTION_ANALYSIS.md`、`MODEL_INPUT_ANALYSIS.md`、`MEMORY_ARCHITECTURE_ANALYSIS.md`、`TRAINING_HISTORY.md`、`OPENFLY_V2_COMPARISON.md`、`GITHUB_HANDOFF.md`。

索引/证据：`DATASET_REPORTS/`（27 份）、`STATISTICS/`、`INSTRUCTION_SAMPLES/`、`scripts/`、`evidence/`、`DATA_ALIGNMENT_CALLCHAIN.md`、`STOP_CALLCHAIN.md`、`STOP_ANOMALY_INDEX.md`、`ACTION_CALLCHAIN.*`。

## 8. D1/D2 代码与实验（用户 2026-12-04 追加授权）

- D1（诊断，不改行为）：`proto/direct_dino_adapter.py` 的 `DirectDinoResult` 增加 `stop_prob`；`sim/3dgs/run_vln.py` 的 `DirectDinoEpisodePolicy.last_decision` 写 `stop_prob`，`collect_3dgs` 会带进 actions.jsonl。
- D2（选模，不改 loss/阈值/结构）：`proto/train_direct_vln.py` 新增 `--select-metric action_macro_f1|stop_auc|combined`，默认 action_macro_f1。
- 测试：`proto.test_direct_vln` 15 + `proto.test_direct_dino_adapter` 19 = **34 tests OK**（CPU）。
- D2 实验：`/root/rivermind-data/uav_rgb/exp-direct-dino-stopselect-v1-20261204-225442`，`--select-metric stop_auc`，4 epochs early stop，825.65 s；best epoch=2，动作 529/1,019=0.5191364，macro-F1 0.3034313；STOP TP=0/13、FP=5/1,006、AUC 0.7438446。epoch4（动作最优）macro-F1 0.3673982、AUC 0.7228169；选模确实从 epoch4 移到 epoch2，但 0.5 阈值下 STOP recall 仍 0。
- 对照：v1 action-only epoch4 macro-F1 0.3697665、STOP AUC 0.7230463、TP=0/13、FP=2/1,006。D2 epoch4 接近但不逐位相同，不能作严格单变量；val 参与过 v1 选模。
- GitHub：审计分支 `audit/2026-12-04-alvln`（`c6f331a` + `8551976` + `e5f1c60` + `d593acf` + `8b2a5dd`）；代码分支 `feat/stop-aware-d1-d2`（`e2c1ed8` + `b309786`），均基于 `main@49393fb`。
- 未做：完整 `tools/check.sh` 未完成；`--python-only` 门禁运行中/超时（rc=143）不是测试失败；未改阈值/权重，未跑闭环/真机，未读 sealed test。

## 9. STOP 特征探针 / 72 正例可见性 / D2 逐帧复核（2026-12-05）

- **冻结 DINO 线性探针**（`scripts/stop_feature_probe.py`）：train 59 正 + 113 个 1.0–1.2 m 负，val 13 正 + 24 负；均值 patch 特征 + 线性 logistic。
  - band holdout：AUC **0.609**、AP 0.514、TP/FP/FN/TN=9/13/4/11（n=37，13 正）。
  - band 按 episode 5 折 CV：AUC **0.549**、AP 0.386。
  - paired（正例 vs 同集前一帧）holdout：AUC 0.592；paired CV：AUC 0.573。
  - 结论：当前冻结均值特征没有显示稳定的 1 m 边界信号；不是“视觉绝不可能”，但支持“不是调阈值/选模能单独解决”。
- **72 个 STOP 正例可见性**（`scripts/stop_visibility_72.py`）：train 59 + val 13；最近同类 bbox、60°×60°、pitch=0。
  - 完全在 FOV 外 **26/72 = 36.1%**（train 21/59、val 5/13）；部分/全部在 FOV 43/72；3/72 无同类标签。
  - 与 val 既有 5/13 一致；仍是“最近同类 bbox”筛查，不是实例身份。
- **D2 逐帧复核**（`scripts/d2_stop_scores.py`）：val 1,019 帧，AUC **0.7436**；0.5 下 TP=0/13、FP=5/1,006；0.4 下 TP=1/13、FP=14/1,006；task73 75 帧重放 D2 为 LEFT60/RIGHT15/FWD0/STOP0，stop_max 0.0327（v1 38/37/0/0，0.0301）。
  - 结论：D2 选模提高 STOP 排序 AUC，但没有把阈值决策从 0/13 救回；task73 仍不前进、不停。
- GitHub 审计分支已更新到 `d593acf`；代码分支仍 `1165839`。
