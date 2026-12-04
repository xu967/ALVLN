# 源码、实验与数据对应关系

> `$D=/root/rivermind-data/uav_rgb`。

## 1. 实验 ↔ 源码版本

| 实验 | 训练配置记录的 Git HEAD | 训练配置记录的代码 SHA-256 | 说明 |
|---|---|---|---|
| Direct DINO v1 | `1d3b4a6651351f8862255e8d9562595abf44a494`，dirty=true | `direct_vln.py 688acc39…`；`train_direct_vln.py 1d961b13…`；`dino_encoder.py 50e899b6…` | v1 trainer 源码未保存在 Git；只能按配置 SHA 复现 |
| Direct DINO v2 | `1c9233a5c2c795a09357bbc5b8c20bc54b50dd43`，dirty=true | `direct_vln.py 688acc39…`；`train_direct_vln.py f6bbf592…`；`dino_encoder.py 50e899b6…` | v2 与 v1 trainer SHA 不同，不是严格单变量 |
| D2 stop_auc | `7073ea161aa9090db6eb5a5e4ca5e11674902772`，dirty=true | `direct_vln.py 688acc39…`；`train_direct_vln.py e9ae5cb1…`；`dino_encoder.py 50e899b6…` | D2 只改 best checkpoint 选择；训练/模型/数据未改 |
| task73 smoke | 运行于 HEAD 前后未提交工作树；当前审计 HEAD `7073ea1` | `run_vln.py` 当前 `2fec1631…`；task73 的 trace 字段来自预修复版 `run_vln` | 行为可由离线 replay 复现；原始 trace 不能逐字由 HEAD 复现 |
| 当前代码分支 `feat/stop-aware-d1-d2` | 基于 `main@49393fb`，代码 commit `e2c1ed8`、测试 `1165839` | D1/D2 后的 `train_direct_vln.py` 与 `direct_vln.py` | 与 v1/v2 运行快照不同，见分支 |

## 2. 当前仓库与 GitHub

- 本地主仓库：`/root/claude-code-backup-20261028/code/uav_rgb`，HEAD `0d617bc`（本包生成时）。
- GitHub `main`：`49393fb`，对应 uav_rgb 源提交 `7073ea1`。
- 审计分支：`audit/2026-12-04-alvln`（含完整调查/网页报告）。
- 本证据分支：`research/phase1-evidence`（基于 `main@49393fb`）。
- D1/D2 代码分支：`feat/stop-aware-d1-d2`（代码 `e2c1ed8`、文档 `b309786`、测试 `1165839`）。

## 3. 关键源码位置（GitHub 已有，不重复上传；快照见 `SOURCE_SNAPSHOTS/`）

| 层 | 路径 | 版本/说明 |
|---|---|---|
| 视觉编码 | `uav_rgb/proto/dino_encoder.py` | DINOv3 ViT-B/16，冻结；SHA `50e899b6…` |
| 语言/融合/GRU/动作/STOP | `uav_rgb/proto/direct_vln.py` | 4 动作 + 独立 STOP；SHA `688acc39…` |
| 训练/验证/overfit | `uav_rgb/proto/train_direct_vln.py` | 版本因实验而异；v2 快照 `SOURCE_SNAPSHOTS/train_direct_vln_v2_f6bbf592.py`；v1 SHA 未保存 |
| Direct DINO 适配 | `uav_rgb/proto/direct_dino_adapter.py` | 单帧 + instruction + hidden；D1 后带 stop_prob |
| 训练数据读取/切片 | `uav_rgb/proto/train_direct_vln.py:184-347` | 16 帧 clip/stride 8；每 clip 零初态 |
| 重渲染 | `uav_rgb/tools/rerender_640.py` | 320→640 1:1 replay；SHA `3a45b905…` |
| 采集/闭环 | `uav_rgb/sim/3dgs/collect_3dgs.py` | 渲染→策略→动力学→actions/oracle/trace |
| 闭环入口 | `uav_rgb/sim/3dgs/run_vln.py` | direct_dino 入口；当前 SHA `2fec1631…` |
| 动作执行 | `uav_rgb/sim/cf_sitl/exec/executor.c` | 0 SAFE、1 FWD 0.3 m/s、2/3 ±0.6 rad/s |
| STOP 生成 | `uav_rgb/sim/3dgs/planner.py:419-431` | xy 距 waypoint ≤ stop_radius |
| STOP 写盘 | `uav_rgb/sim/3dgs/collect_3dgs.py:531-637` | 强制 SAFE，最后一行，agent_stop |
| 预处理（B 栈） | `uav_rgb/tools/preprocess.py` | 不用于 Direct DINO 训练 |

## 4. 数据 ↔ 实验

| 数据 | 路径 | 用途 |
|---|---|---|
| t5-640 训练/验证 | `$D/t5-640-batch-20261204-0205/collect_train|val` | v1/v2/D2 的唯一训练/验证数据 |
| SAGE 源采集 | `$D/exp-m3-retrain-20261202/s1_subgoal/collect_train|val` | t5-640 的 1:1 重渲染源 |
| t5-full | `$D/t5-full-1155` | 历史程序化 metadata；0 RGB/指令/stop，当前不可训练 |
| SAGE VLN raw | `$D/pubdata/sage3d/vln` | 路线/指令；本包只含一个轨迹样本（CC-BY-4.0） |
| task73 | `$D/task73-v1-cfsitl-Yqw7XH` | 单集 CF-SITL smoke；本包含 actions/trace/pose，不含图像/视频 |

## 5. Checkpoint（不上传权重）

| 实验 | checkpoint | SHA-256 |
|---|---|---|
| v1 | `exp-direct-dino-v1-20261204-025625/best.pt` | `0cea7cf67e32b0f99e632964e0e05509944c6ea08ffe947a18f04190ffa705a0` |
| v2 | `exp-direct-dino-sqrtinv-v2-20261204-155000/best.pt` | `0a6629a9c8398b72ba1241bfaa9fa12ffac62297a526a6407a09994265e9abc7` |
| D2 | `exp-direct-dino-stopselect-v1-20261204-225442/best.pt` | `7f826f27643c6f7b446b4a1ac9679eb1b2bc0960e87291c883301fb9fd3ad45f` |
| task73 使用 | v1 best.pt | 同上 `0cea7cf6…` |
