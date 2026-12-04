# GitHub 科研交接（2026-12-04）

## 0. 状态

- 远端仓库：`git@github.com:xu967/ALVLN.git`；`main` = `49393fb78de32d1b64affd49be2df74724d09a57`（2026-12-04T11:52:14Z，message 写明镜像 `uav_rgb` 源提交 `7073ea161aa9090db6eb5a5e4ca5e11674902772`）。
- 本地 `code/ALVLN` 克隆停在 `59205e5`、`origin/main` 引用未更新，且工作区有 5 项旧 `direct_vlm` 残片；**不要直接在这个脏克隆上跑镜像脚本**。
- 本审计目录之外的产品代码/数据/权重未修改；本轮没有重训、没有改部署阈值、没有发飞控指令。
- 本目录的审计产物已推送到 GitHub 新分支 `audit/2026-12-04-alvln`（最新 commit `8b2a5dd`，基于 `main@49393fb`）；`main` 未改。分支：https://github.com/xu967/ALVLN/tree/audit/2026-12-04-alvln 。
- D1/D2 代码与实验记录已推送到 `feat/stop-aware-d1-d2` 分支（代码 commit `e2c1ed8`，文档 commit `b309786`，测试 commit `1165839`，基于 `main@49393fb`）；`main` 未改。D1 是 STOP 概率诊断，D2 是可选 STOP-aware 选模；D2 单臂 `stop_auc` best epoch=2，STOP AUC 0.7438，但阈值 0.5 下 TP=0/13。详见 `D1_D2_CODE_HANDOFF.md`。本文件是交接清单和发布边界，不是对模型/数据/实验结果的重新授权。

## 1. 本次可发布的审计包

建议发布路径（新分支，不动 `main`）：`audit/2026-12-04-alvln/`，内容来自本目录：

| 文件/目录 | 内容 | 发布 |
|---|---|---|
| `WEB_REPORT.md`、`WEB_REPORT.html` | 网页汇报版单页摘要/关键表/证据链接 | 是 |
| `PROJECT_CONTEXT.md`、`PROJECT_FILE_INDEX.md` | 项目实际版本、入口、实验映射、文档冲突 | 是 |
| `EXECUTION_LOG.md` | 分工、命令、输入版本、失败/复核 | 是 |
| `DATASET_INVENTORY.md/.json`、`DATASET_VERSION_GRAPH.md` | 14 家族/27 条记录、版本关系、封存/未访问 | 是 |
| `DATASET_REPORTS/` | 27 份逐数据集报告 | 是 |
| `STATISTICS/` | 机器可读统计（去掉大体积逐步行） | 是；见 §3 |
| `INSTRUCTION_ANALYSIS.md`、`INSTRUCTION_SAMPLES/` | 真实原文+索引+10 条语义样本；不含大图/视频 | 是 |
| `DATA_ALIGNMENT_ANALYSIS.md`、`DATA_ALIGNMENT_CALLCHAIN.md` | 生成→训练时序/标签对齐、源码级调用链 | 是 |
| `STOP_ANALYSIS.md`、`STOP_CALLCHAIN.md`、`STOP_ANOMALY_INDEX.md` | STOP 专项、13 正例、75 步、可观测性 | 是 |
| `ACTION_ANALYSIS.md`、`ACTION_CALLCHAIN.*` | 动作链路、75 步振荡、专家对照 | 是 |
| `MODEL_INPUT_ANALYSIS.md`、`MEMORY_ARCHITECTURE_ANALYSIS.md`、`TRAINING_HISTORY.md` | 模型输入/记忆/训练史 | 是 |
| `OPENFLY_V2_COMPARISON.md`、`STATISTICS/openfly_evidence.json` | 上游源码/论文对照 | 是（只放证据表，不放源码包） |
| `scripts/` | 只读审计/重放/统计脚本 | 是（不含凭据） |
| `README.md` | 本包索引和边界 | 是 |

## 2. 明确不要上传

- 原始/派生数据：SAGE-3D、compass、t5-640、AerialVLN、Wanderland、Drone-PUR、geoecpt、teacher/DAgger 数据。
- 模型权重/checkpoint：`best.pt`、`ckpt_best.bin`、UAV-PUR、DINOv3、OpenFlyV2 源码包/权重。
- 视频/大图：`evidence/` 的 PNG 可只上传少量关键图并注明许可；默认不传；`work/` 原始中间产物不传。
- 凭据/令牌：无；不要把 SSH key、API key、cookie、Hugging Face token 写入任何文件。
- 封存测试样本：`t5-full-1155/test`、AerialVLN `test.json`、SAGE-3D `test_*` 的内容一律不发布；只发布存在性/聚合统计。

## 3. 建议的发布内容裁剪

| 本目录 | 发布建议 |
|---|---|
| `work/` | **不发布**（Agent 原始中间产物、17MB 逐步行、OpenFly 源码快照等） |
| `evidence/stop/*.png` | 可选：少量 STOP 正例拼图；SAGE/InteriorGS 为 CC-BY-NC-4.0 且“不得再分发”，默认**不发布**，只在内部使用 |
| `STATISTICS/stop_steps.jsonl`（17MB） | **不发布**；如要发布，先脱敏/聚合，并确认许可 |
| `STATISTICS/terminal_examples.json`（252KB） | 含轨迹位姿/动作；默认不发布 |
| `STATISTICS/*.json` 聚合统计 | 可发布：不含原始图像/视频；`instruction_stats.json`/`instruction_anomaly_index.json` 含原文摘录，默认从公共包移除，只留本地 |
| `INSTRUCTION_SAMPLES/frames/*.png` | **不发布**；只发布 `samples.md` + `samples_index.json` 的文本/路径索引 |
| `INSTRUCTION_SAMPLES` 文本 | **默认不发布**；含 AerialVLN/Wanderland 原文，许可需人工确认；只发布 `INSTRUCTION_ANALYSIS.md` 的统计与少量 SAGE 引文（CC-BY-4.0，保留来源） |
| `scripts/` | 可发布；不含数据、权重、凭据；不直接执行第三方代码 |

## 4. 发布前检查

```bash
# 在干净克隆上（不要用 code/ALVLN 的脏工作区）
git clone --branch main git@github.com:xu967/ALVLN.git /root/rivermind-data/uav_rgb/audit-github-clean
cd /root/rivermind-data/uav_rgb/audit-github-clean
git switch -c audit/2026-12-04-alvln
mkdir -p audit/2026-12-04-alvln
# 只复制本目录的发布清单，不复制 work/、evidence/ 大图、原始数据
# 检查：
rg -n -i 'api[_-]?key|token|password|secret|BEGIN (RSA|OPENSSH)|hf_[A-Za-z0-9]' audit/2026-12-04-alvln || true
find audit/2026-12-04-alvln -type f -size +5M -printf '%s %p\n'
git status --short
git add audit/2026-12-04-alvln
git commit -m "docs(audit): 2026-12-04 ALVLN 数据/STOP/动作/模型审计交接"
# 只有用户确认后才 push：
# git push -u origin audit/2026-12-04-alvln
```

如果要合入 `main`，按仓库约定在 `GITHUB_RELEASE_NOTES.md` 顶部加一条中文说明；本次没有改产品代码，因此不要写成“修复了 STOP”或“模型已提升”。

## 5. 本次没有做的代码修改

- 未改 `proto/direct_vln.py`、`proto/train_direct_vln.py`、`sim/3dgs/*` 的行为；
- 未改 STOP 阈值 0.5、动作表、类权重、checkpoint 选择；
- 未训练、未重跑闭环、未改数据/标签。

原因：审计没有确认“可直接修复的代码缺陷”。已确认的是：

1. 标签/时序没有发现错位（8941/8941 行一致，0 错配）；
2. 记忆 carry 不是 STOP 失败或 task73 左右振荡的充分解释（reset_each 仍 0 FORWARD，STOP 仍 0/13）；
3. STOP 正例是 0.86–1.0 m 的几何薄壳；5/13 最近目标 bbox 完全在 FOV 外；13 个正例分数远低于 0.5；
4. task73 的 0 STOP 主要因为从未接近目标（4.54–4.58 m），不是“到点不停”；
5. v1/v2 的 checkpoint 只按动作 macro-F1 选择，STOP 头没有选择压力。

在上述证据下直接改阈值/加记忆/强制前进，都会把未确认假设写进产品行为，违反本次只读审计边界。建议的下一步是**先做 §6 的离线/受控实验**，再决定代码改动。

## 6. 有证据的下一步（按优先级）

1. **STOP 可观测性/特征探针**：72 个正例 + 前一帧，冻结 DINO 特征做 episode-grouped 线性探针；若 AUC≈0.5，说明单帧视觉不含 1 m 边界，应该改标签/输入，而不是调阈值。
2. **STOP 模型选择**：训练时同时记录 STOP AUC/AP，比较“按 action macro-F1 选 best”与“按 STOP-aware 组合选 best”；需要重训（另行授权）。
3. **目标可见性**：把 5/13 的 FOV 筛查扩展到 72 正例 + 1.0–1.2 m 负例；对 ceiling goal 明确“是否要求看见灯本体”，否则标签不可学。
4. **动作塌缩**：在同一 75 帧上做 FORWARD logit margin/遮挡/注意力诊断；多集测 forward_fraction；再决定是否加显式动作历史或 DAgger。
5. **标签过渡窗**：t5-640 train 599/5,541（10.8%）FORWARD 标签在“上一动作是 YAW”的窗口前向位移 ≤0；做丢弃/重标/加权消融，验证是否影响闭环。
6. **协议**：先冻结未参与模型选择的新路线，再做 reset16/carry/显式历史闭环对照；不要继续用 839992 既选模又报 STOP。

## 7. 复现

见本目录 `README.md`、`EXECUTION_LOG.md` 和各专项报告的“复现”节。关键脚本：

```bash
python3 -I scripts/stop_scan_stop_labels.py ...
python3 -I scripts/stop_verify_goal_visibility.py
python3 -I scripts/action_verify.py
/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python scripts/replay_task73_memory.py
/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python scripts/replay_task73_language.py
python3 -I scripts/inventory_scan.py ...
```

所有脚本只读原始数据/模型；输出写入本审计目录。未验证的字段在报告中明确标“未确认”，不填零冒充结果。

## 7.1 可发布包

- `PUBLISHABLE/`：从本目录裁剪出的可发布文件（约 120 个，约 3 MB；不含 work/、原始图像/视频、证据拼图、逐步轨迹明细）。
- `ALVLN_AUDIT_20261204_PUBLISHABLE.tar.gz`：约 0.5 MB；sha256 由 `sha256sum ALVLN_AUDIT_20261204_PUBLISHABLE.tar.gz` 现算（不要写死在文档里，重建后会变）。
- 发布前仍按 §4 扫描凭据/大文件。

## 8. 可选的最小代码改动（未实施，供下一轮拍板）

如果用户要求“现在改代码”，按风险从低到高：

| 方案 | 改哪里 | 是否改行为 | 验证 | 备注 |
|---|---|---|---|---|
| D1 STOP 诊断字段 | `proto/direct_dino_adapter.py` 的 `DirectDinoResult` 增加 `stop_prob`；`sim/3dgs/run_vln.py` 的 `DirectDinoEpisodePolicy` 写 `last_decision["stop_prob"]`；`collect_3dgs` 自动带进 actions.jsonl | 否 | CPU 单测 + 一集 smoke | 解决“task73 trace 没有 stop_prob”的证据缺口；不改阈值/动作 |
| D2 STOP-aware checkpoint 选择 | `proto/train_direct_vln.py` 的 epoch 选择从纯 action macro-F1 改为可配置的组合（如 macro-F1 + STOP AUC/AP） | 是（选模） | 需要重训 v1 对照 | 可能让 best epoch 2 而不是 4；必须固定 trainer SHA，不能用现有 v1/v2 归因 |
| D3 目标可见性/标签重定义 | 数据生成/转换阶段给 STOP 增加“目标在 FOV / 目标可见”条件，或把 ceiling goal 的“看见灯本体”改成“进入灯下区域”的可观测定义 | 是（监督） | 需要重采集/重渲染 + 重训 | 这是解决 5/13 FOV 外样本的根因候选；不能用现有权重直接验证 |
| D4 动作历史/DAgger | 模型加 `prev_action` 或显式 4 帧历史；训练改为学生状态回放/DAgger | 是（架构/训练） | 需要重训 + 多集闭环 | 针对 task73 的 FORWARD 塌缩；不是只加“强制前进”规则 |

本审计**只执行了 D1 对应的只读诊断**（离线 replay），没有改产品代码；D2–D4 都需要新的训练/采集授权，不能把审计结论直接写成已修复。
