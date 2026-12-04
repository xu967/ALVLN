# 缺失/未上传材料及原因

> `$D=/root/rivermind-data/uav_rgb`。

## 1. 因许可证/共享权限未上传

| 材料 | 为何不上传 | 本地位置/替代 |
|---|---|---|
| SAGE-3D InteriorGS 原始图像/3DGS 场景/task73 连续图像 | InteriorGS 条款：仅非商业科研教学、**不得再分发**；SAGE-3D 场景 CC-BY-NC-4.0 | `$D/t5-640-batch.../collect_*`、`$D/3dgs-scenes/sage3d_*`、`$D/task73.../rgb_*.png` 本地只读 |
| task73 `views.mp4` | 同上；3DGS 渲染视频包含受限场景 | `$D/task73.../views.mp4`；SHA-256 `95662181…`、2,734,568 B；本包只上传 `VIDEO_INFO.json` |
| compass-v1..v4 图像库 | 派生自 SAGE/InteriorGS，受限 | `$D/datasets/compass-v*` 本地 |
| AerialVLN 原始样本 | 镜像标注 Apache-2.0 与原始学术条款冲突，再分发未确认 | `$D/downloads/AerialVLN`；本包只做 inventory |
| Wanderland 图像/点云 | 只下载 2/335 场景；图像/点云大；本包只含 1 条 episode JSON（Apache-2.0） | `$D/downloads/wanderland` |
| Drone-PUR 原始图像/benchmark | CC-BY-NC-SA-4.0；test-only；本包不发布 | `/root/rivermind-fs/data/Drone-PUR` |
| 模型权重 `best.pt` / checkpoint / DINOv3 | 体积和权重共享权限；不发布 | 本地；SHA 见 `SOURCE_REFERENCES.md` |
| sealed test | 任务边界：不读、不导出 | t5-full test、AerialVLN test、SAGE test_* |

## 2. 服务器本身缺失

| 材料 | 事实 |
|---|---|
| v2 `run.log` | v2 实验目录没有 `run.log`；不能伪造。只有 run_summary/val_metrics/curves/DONE |
| v1/v2 逐帧预测 | v1/v2 只保存 aggregate `val_metrics.json`；没有逐帧 STOP 分数/预测文件。v1 的 memory `per_step.csv` 是冻结 v1 的额外离线评估，不是训练时逐帧预测 |
| v2 逐帧预测 | 没有；`MISSING_EVIDENCE` 提供重导方法 |
| D2 闭环 | 未跑；D2 只做离线训练/验证 |
| 第一阶段完整闭环 | 未完成；task73 只有 1 集 |
| `final` 组 | 未飞 |
| complete `tools/check.sh` | 本包生成时未完成；针对性 34 项 CPU 单测通过 |

## 3. 重导逐帧预测的方法（不训练）

v1/v2 没有保存 per-step。可在有 GPU 的本地环境加载 checkpoint、跑同一 val 读取器并导出：

1. 使用 `uav_rgb/proto/train_direct_vln.py` 的 `scan_episodes` / `load_frames` / `evaluate` 逻辑；`evaluate` 会返回 aggregate，需改成收集 `stop_logit`/`action_logits`。
2. 或在 `TOOLS/export_val_stop_scores.py --ckpt <best.pt> --out <dir>` 上运行；脚本不训练、不改权重。
3. 必须用与训练相同的 checkpoint、16 帧 chunk、每 chunk 清零 GRU；报告帧级分母 1,019。
4. 运行后把 CSV/JSON 追加到 `STOP_EVIDENCE/`，并在 MANIFEST 记录 SHA；不要覆盖原始文件。

## 4. 图像/视频替代

- 本包保留 `task73_step_table.csv`：每步帧文件名、文件字节、帧 SHA-256、动作、STOP 分数、位姿；网页端可核对帧身份，但看不到像素。
- `DATASET_SAMPLES` 提供 t5-full 真实标签 episode（无图像）、SAGE 一条真实 VLN 轨迹（文本/轨迹点，CC-BY-4.0）、Wanderland 一条 episode JSON（Apache-2.0）。
- 若网页端需要图像证据，必须先获得 SAGE/InteriorGS 的再分发许可；否则只能在有权限的环境读取本地文件。
