# AerialVLN-S 下一代端到端导航进度（更新于 2026-12-07）

## 已完成的事项

1. **根因审计与仓库瘦身**：打标签 `archive/pre-sg-pgformer-20261207` 后，清理 `legacy/V7_1_patched/`、`EVIDENCE/scripts/`、18 个散落 `run_*.sh` 包装脚本与冗余文本探测脚本；合并收敛交接与计划文档。
2. **指标与教师缺陷修复**：修正 `research/aerialvln_next_generation/tools/eval_metrics.py` 中 `SPL > 1.0` 分母缺失错误，补齐 `CLS` 与 `Strict-SR`；在 `sg_pgformer/geometry.py` 与 `tools/dagger_build.py` 实现机体系胡萝卜点 `pure_pursuit_teacher_action`，根治背向目标 180 度误标 `UP` 的坐标变换缺陷。
3. **`SG-PGFormer` 与三种同口径基线落地**：实现 `sg_pgformer/` 模块包与唯一实验入口 `train.py`，涵盖冻结 CLIP `7x7x512` 空间补丁、相机射线与 IMU 横滚俯仰重力对齐编码、`225` 词无截断滑窗长指令、单调阶段高斯门控、因果 ALiBi 时序层、解耦 7 运动头与软到达终止头，并内置 `Official-CMA`、`Seq2Seq`、`Pooled-Transformer` 同特征对照及注意力热力图诊断面板。
4. **门禁验收与全量守护启动**：`test_sg_pgformer.py`（含马尾辫 AST 嵌套 <= 2 静态门禁、因果无泄漏、左右空间对称破缺、GPU 单批 100% 过拟合）及 48 轨迹真实数据冒烟全部通过；已启动后台单卡顺序全量训练管线 `/root/rivermind-data/uav_rgb/exp-sg-pgformer-20261207/pipeline.sh`。

## 关键决策

1. **坚守官方单前视相机公平契约**：不引入深度、真值位姿或地标库，依靠 CLIP `7x7` 空间补丁网格 + 机载相机射线几何编码 + `225` 词完整序列扩充感知带宽，确保与公开 AerialVLN 论文完全同口径可比。
2. **运动与终止解耦加开发集自动校准**：将 `STOP(0)` 从运动交叉熵中剥离，改用终段距离高斯软标签训练独立终止头，并在轨迹互斥的 `internal_dev` 上自动扫描最优停机阈值写入权重，杜绝偷看验证集调阈值。
3. **单一配置入口取代脚本碎片**：全部模型切换与消融开关统一由 `train.py` 顶部 `ENV_REGISTRY` 控制，拼错 `SGPG_*` 变量即刻报错拒绝。

## 未完成的待办

1. 等待 `/root/rivermind-data/uav_rgb/exp-sg-pgformer-20261207/DONE` 生成后，读取 `comparison_table.json` 与各子目录 `eval/offline_eval.json`、`eval/fork_eval.json` 验收 7 组完整对照结果。
2. 使用产出的最优 `SG-PGFormer` 与 `Official-CMA` 权重，在 AirSim 仿真器中通过 `tools/airvln_adapter.py` 运行在线闭环评测，并执行机体系 Pure-Pursuit DAgger 纠偏微调。
