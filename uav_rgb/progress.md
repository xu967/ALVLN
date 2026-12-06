# 项目进度（更新于 2026-12-07）

## 已完成的事项

1. **全盘冗余清理与目录归整**：根分区释放至 2.2 GB 可用；数据盘 `/root/rivermind-data` 清理重复权重、废弃 GeoECPT R50 特征、已淘汰实验的冗余渲染帧与视频（完整保留全部 JSON/日志指标），可用空间从 21 GB 恢复至约 117 GB。
2. **代码库彻底瘦身与门禁修复**：在打好 `archive/pre-slim-20261207`、`archive/branches/*` 与 `archive/pre-sg-pgformer-20261207` 归档标签后，移除 `uav_rgb` 约 2.1 万行旧 Gazebo 栈及旧版 `ui/studio.py`；修复 `env.sh` 宿主环境污染、`train.py` 4080 SUPER 单卡 UUID 与 `test_cuda_alloc_errors` 并发显存竞争；补全 `ALVLN` 浅克隆历史。
3. **飞控防抖与电子云台增稳**：`sim/cf_sitl/exec/` 新增协调弧线转向指令（`CF_EXEC_ARC_LEFT/RIGHT`），`sim/dynamics/e1_mini.json` 恢复敏捷加减速档位，`sim/3dgs/scene.py` 增加 `level_horizon` 双轴电子云台与 `stabilize_roll_pitch` 单应性增稳。
4. **`SG-PGFormer` 与公开基线实现**：在 `repo_next/research/aerialvln_next_generation/` 实现 `sg_pgformer/` 与唯一入口 `train.py`（含 `SG-PGFormer`、`Official-CMA`、`Seq2Seq`、`Pooled-Transformer`），修正 `eval_metrics.py` 的 `SPL <= 1.0` 公式并补齐 `CLS` 与 `Strict-SR`，接入 `pure_pursuit_teacher_action` DAgger 教师与跨模态注意力热力图诊断面板，全部静态 AST 与 GPU 单测/冒烟门禁通过。

## 关键决策

1. **主战场聚焦公开基准 AerialVLN-S**：保持单前视 RGB 相机与官方 8 动作契约以确保与公开论文同台公平对比，通过冻结 CLIP `7x7x512` 空间补丁、相机射线与 IMU 重力对齐编码、`225` 词无截断滑窗序列和 `prev_action` 历史完成输入扩容。
2. **解耦运动与终止决策**：将运动头固定为 7 类非终止动作，单独设立软到达终止头与进度预测头，并在轨迹互斥的 `internal_dev` 上自动校准停机阈值，根治 `STOP` 与前飞的类别竞争。
3. **统一单一入口与马尾辫规范**：废除散落的 `run_*.sh` 包装脚本，所有对照基线与消融开关均收口至 `train.py` 顶部配置区，并由 `test_sg_pgformer.py` 中的 AST 静态检查强制锁定嵌套深度不超过 2 层。

## 未完成的待办

1. 等待后台守护任务 `/root/rivermind-data/uav_rgb/exp-sg-pgformer-20261207/pipeline.sh` 顺序跑完全量特征抽取及 7 组对照/消融训练（含 `SG-PGFormer`、`Official-CMA`、`Seq2Seq`、`Pooled-Transformer` 与关键消融），汇总生成正式离线与分叉评测总表。
2. 基于全量训出的最优权重，在 AirSim 仿真器中通过 `tools/airvln_adapter.py` 执行 `val_seen / val_unseen` 在线闭环评测，并使用 `tools/dagger_build.py --teacher pursuit` 完成 1 至 2 轮机体系 Pure-Pursuit DAgger 纠偏微调。
