> 本文件是审计包根目录的说明入口；详细内容在 `audit/2026-12-04-alvln/`。

# ALVLN 调查与科研交接（2026-12-04）

本目录是 ALVLN 全量数据集调查、STOP/动作/时序/模型审计的独立工作区。原始仓库、数据、权重、实验输出均未修改。

## 快速入口

| 文件 | 内容 |
|---|---|
| [WEB_REPORT.md](WEB_REPORT.md) / [WEB_REPORT.html](WEB_REPORT.html) | **网页汇报版**：单页摘要、关键表、证据链接 |
| [EXECUTION_LOG.md](EXECUTION_LOG.md) | 环境基线、Agent 分工、命令、失败与独立复核 |
| [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) | 项目实际状态、版本、实验映射、文档冲突、未确认项 |
| [PROJECT_FILE_INDEX.md](PROJECT_FILE_INDEX.md) | 可定位的文件索引与 5 分钟路径 |
| [DATASET_INVENTORY.md](audit/2026-12-04-alvln/DATASET_INVENTORY.md) / [DATASET_INVENTORY.json](audit/2026-12-04-alvln/DATASET_INVENTORY.json) | 14 家族 / 27 条数据记录、封存/未访问、版本关系 |
| [DATASET_COMPLETENESS_OFFICIAL_VS_LOCAL.md](audit/2026-12-04-alvln/DATASET_COMPLETENESS_OFFICIAL_VS_LOCAL.md) | **官方清单 vs 本地实际**：逐数据集下载完整度、缺失、可用量、语言/图像/轨迹/动作/子任务/进度/STOP 覆盖 |
| [DATASET_VERSION_GRAPH.md](DATASET_VERSION_GRAPH.md) | Mermaid 版本关系图 |
| [DATASET_REPORTS/](DATASET_REPORTS/) | 27 份逐数据集报告 |
| [STATISTICS/](STATISTICS/) | 可复现 JSON/CSV；索引见 `STATISTICS/README.md` |
| [INSTRUCTION_ANALYSIS.md](INSTRUCTION_ANALYSIS.md) | 真实指令、长度/重复/类型、视觉语义、训练使用量 |
| [INSTRUCTION_SAMPLES/](INSTRUCTION_SAMPLES/) | 真实原文+轨迹索引+contact sheet（默认不随 GitHub 上传图片） |
| [DATA_ALIGNMENT_ANALYSIS.md](DATA_ALIGNMENT_ANALYSIS.md) | 采集→重渲染→读取器的时序/标签对齐 |
| [DATA_ALIGNMENT_CALLCHAIN.md](DATA_ALIGNMENT_CALLCHAIN.md) | 采集/重渲染/训练读取器/闭环的源码级调用链 |
| [STOP_ANALYSIS.md](STOP_ANALYSIS.md) | STOP 专项（优先）：标签链、13 正例、可观测性、75 步、v1/v2 |
| [STOP_CALLCHAIN.md](STOP_CALLCHAIN.md) / [STOP_ANOMALY_INDEX.md](STOP_ANOMALY_INDEX.md) | 源码级调用链、异常样本索引 |
| [STOP_PROBE_RESULTS.md](STOP_PROBE_RESULTS.md) | 冻结 DINO 线性探针、72 正例可见性、D2 逐帧/ task73 复核 |
| [ACTION_ANALYSIS.md](ACTION_ANALYSIS.md) | 动作链路、动作统计、75 步振荡、专家对照 |
| [ACTION_CALLCHAIN.mmd](ACTION_CALLCHAIN.mmd) / [ACTION_CALLCHAIN.svg](ACTION_CALLCHAIN.svg) | 动作链路图 |
| [MODEL_INPUT_ANALYSIS.md](MODEL_INPUT_ANALYSIS.md) | DirectVLN 输入/张量/训练-推理一致性 |
| [MEMORY_ARCHITECTURE_ANALYSIS.md](MEMORY_ARCHITECTURE_ANALYSIS.md) | GRU 记忆、reset/carry、543 vs 544、task73 replay |
| [TRAINING_HISTORY.md](TRAINING_HISTORY.md) | v1/v2/overfit/memory/task73/M3 训练史 |
| [OPENFLY_V2_COMPARISON.md](OPENFLY_V2_COMPARISON.md) | OpenFlyV2 官方源码/PDF v3 对照 |
| [GITHUB_HANDOFF.md](GITHUB_HANDOFF.md) | GitHub 发布边界、可上传/不可上传清单、可选代码改动 |
| `PUBLISHABLE/`、`ALVLN_AUDIT_20261204_PUBLISHABLE.tar.gz` | 117 个可发布文件（约 2.8 MB）/ 528 KB 包；不含 work、原始图像/视频、逐步轨迹 |
| [scripts/](scripts/) | 只读审计/统计/重放脚本 |
| [evidence/](evidence/) | 本地诊断拼图/图；默认不随 GitHub 上传 |

## 三句话结论

1. **STOP 失败不是单一阈值问题**：13 个 val 正例全部低于 0.5；阈值 0.4 只有 1 TP/5 FP，0.02 只有 7 TP/237 FP；AUC 0.72，排序本身差。标签是 0.86–1.0 m 的几何薄壳，5/13 最近目标 bbox 完全在 FOV 外。
2. **数据错位/记忆不足没有获得支持**：t5-640 源→重渲染 8,941/8,941 行标签/位姿一致；task73 carry 复现 75/75，reset16/reset_each 仍 0 FORWARD、0 STOP。当前最可信的是“特权坐标标签 + 单帧 RGB 输入”的可观测性/监督问题，以及动作策略分布偏移；不是已确认根因。
3. **GitHub 远端已是最新代码镜像**：`xu967/ALVLN` main = `49393fb`，对应 uav_rgb `7073ea1`；本审计包**尚未推送**。没有改产品代码/阈值/权重；只新增独立审计脚本和文档。

## 证据等级

- **已核实**：本轮用命令、源码、原始文件或离线重放直接确认。
- **观察**：直接看图像/日志/数据，但不做超出证据的语义断言。
- **推断/假设**：由证据支持但未闭环验证，不能写成结论。
- **待验证**：证据不足，明确留空，不填零。

## 边界

- 只读原始数据/模型/历史实验；未训练、未改权重、未改部署阈值、未发飞控指令。
- 封存测试集（t5-full test、AerialVLN test、SAGE test_*）只记录存在性/聚合，不读取样本、不导出。
- `/root/rivermind-fs` 只读；未全盘扫描；大文件未复制。
- 本目录之外的仓库和数据盘未因本轮审计而修改。
