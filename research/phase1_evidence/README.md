# ALVLN Phase 1 Evidence

本目录是 ALVLN 第一阶段的**原始科研材料交接包**，面向网页端 AI 独立阅读、复核和引用。

- 仓库：https://github.com/xu967/ALVLN
- 分支：`research/phase1-evidence`（`main` 不变）
- 审计/调查根目录：`/root/claude-code-backup-20261028/audit-2026-12-04-alvln`
- 服务器数据根：`/root/rivermind-data/uav_rgb`
- 生成日期：2026-12-05（Asia/Shanghai）

## 文件入口

| 文件 | 用途 |
|---|---|
| [HANDOVER.md](HANDOVER.md) | 给网页端 AI 的交接说明、阅读顺序、能/不能得出的结论 |
| [EXPERIMENT_STATUS.md](EXPERIMENT_STATUS.md) | 实验完成情况：完成/未通过/部分/运行中/未执行 |
| [EXPERIMENT_RESULTS/](EXPERIMENT_RESULTS/) | v1/v2、memory、D2、overfit 的原始配置、指标、日志、曲线 |
| [STOP_EVIDENCE/](STOP_EVIDENCE/) | 13 个 STOP 正例、逐帧 STOP 分数、可见性、探针结果 |
| [CLOSED_LOOP_EVIDENCE/](CLOSED_LOOP_EVIDENCE/) | task73 单集闭环的 actions/trace/pose/worklog/step table |
| [DATASET_INVENTORY.md](DATASET_INVENTORY.md) | 服务器相关数据集清单（完整审计版） |
| [DATASET_INVENTORY.json](DATASET_INVENTORY.json) | 机器可读数据集记录 |
| [DATASET_VERSION_GRAPH.md](DATASET_VERSION_GRAPH.md) | 数据版本关系图 |
| [DATASET_SAMPLES/](DATASET_SAMPLES/) | 少量可共享真实样本；图像受许可证限制未上传 |
| [SOURCE_REFERENCES.md](SOURCE_REFERENCES.md) | 实验 ↔ 源码版本/路径/SHA 对应 |
| [MISSING_EVIDENCE.md](MISSING_EVIDENCE.md) | 未上传/缺失材料及原因、重导方法 |
| [VERIFICATION.md](VERIFICATION.md) | 上传前证据核验记录（MANIFEST/指标/行数/许可证边界） |
| [MANIFEST.json](MANIFEST.json) | 每个上传文件的来源、大小、SHA-256、实验/类别 |
| [TOOLS/](TOOLS/) | 证据整理、导出、核验脚本 |

## 证据等级

- **原始产物**：实验目录原文件逐字节复制（JSON/CSV/JSONL/LOG/DONE）。
- **派生表**：由原始产物生成的 `task73_step_table.csv`、`stop13_val.csv`、`d2_val_per_step.csv`，脚本在 `TOOLS/`；生成规则在对应 README。
- **汇总/索引**：本 README、HANDOVER、STATUS、INVENTORY；不替代原始文件。
- **未上传**：SAGE/InteriorGS 图像/视频（不得再分发）、模型权重、sealed test 样本、缺失的 v1/v2 逐帧预测；见 `MISSING_EVIDENCE.md`。

## 关键边界

- 本包不修改模型、不训练、不调阈值，不包含任何真实飞行指令。
- 所有主结果来自 3DGS 仿真；没有真机数据。
- 13 个 val 正例和 D2 的 val 都参与过 v1 模型选择；不是独立泛化。
- task73 是 1 集、来自 collect_val、参与 v1 模型选择；只能当 smoke。
- `main` 未改；本包是独立分支。
