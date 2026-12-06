# SG-PGFormer 算法方案与后续推进计划（2026-12-07）

## 1. 研究目标与公开基准对标协议

在公开无人机视觉语言导航基准 **AerialVLN-S**（10,434 条有效指令轨迹，遵循单前视 RGB 相机、离散 8 动作契约）上，验证端到端 **CLIP + Transformer** 架构创新方案 **SG-PGFormer**（Stage-Gated Patch-Geometry Transformer），在不引入深度图、真值位姿或地标目录等特权输入的前提下，系统解决以下四项核心问题：

1. **视觉与文本表征瓶颈**：突破单向量 `CLS` 全局池化与 77 词截断；
2. **语言有效驱动方向决策**：提升同起点共享前缀分叉点的双对率（`Fork Pair-Both-Correct`）与置零指令正向增益；
3. **`STOP` 精准终止**：解除 `STOP` 与前飞动作的类别竞争及终点圈内同图异标冲突；
4. **偏航恢复与自主纠错**：消除 DAgger 离线重标在反向状态下的坐标变换错误，平滑机载飞控轨迹。

### 同口径对比矩阵（由 `train.py` 统一调度）

| 组别 | 架构标识（`SGPG_ARCH` 与消融键） | 对比目的 |
| :--- | :--- | :--- |
| 公开基线 1 | `SGPG_ARCH=seq2seq` | 对标经典 VLN BiGRU + 注意力解码基线 |
| 公开基线 2 | `SGPG_ARCH=cma` | 对标 AerialVLN 官方跨模态注意力（CMA）双阶 GRU 基线 |
| 旧版基线复现 | `SGPG_ARCH=pooled_tf` | 复现整改前「全局 CLS + 77 词截断 + 绝对位置 + 耦合 8 类头」下界 |
| 本文主模型（内部无泄漏口径） | `SGPG_ARCH=sg_pgformer`（`SGPG_PROTOCOL=internal`） | 验证完整创新模块组合在轨迹互斥划分下的泛化提升 |
| 消融 1：去阶段门控 | `SGPG_NO_STAGE_GATE=1` | 独立量化单调阶段高斯门控对长指令分段执行的贡献 |
| 消融 2：耦合 `STOP` 头 | `SGPG_COUPLED_STOP=1` | 独立量化解耦 7 运动头 + 软到达终止头对 `STOP F1` 的贡献 |
| 本文主模型（官方公开口径） | `SGPG_ARCH=sg_pgformer`（`SGPG_PROTOCOL=official`） | 与公开论文（Liu et al., ICCV 2023 AerialVLN）直接同表对比 |

## 2. 执行阶段划分与当前进度

### 阶段一：磁盘急救、死代码清理与代码仓瘦身（已完成）
- 释放根分区空间至 2.2 GB 可用，释放数据盘冗余视频、废弃 R50 特征与重复权重共 96 GB（现可用约 117 GB），完整保留历史实验全部 JSON 与日志指标。
- 清理 `uav_rgb` 旧 Gazebo 栈与旧版 `ui/studio.py`，修复 `ALVLN` 浅克隆断层，收敛 `repo_next` 为单一 `train.py` + `sg_pgformer/` 模块。

### 阶段二：`SG-PGFormer` 与同口径基线实现及门禁验证（已完成）
- 完成 `geometry.py`、`encoder.py`、`model.py`、`baselines.py`、`data.py`、`visualize.py`、`train.py`、`test_sg_pgformer.py`。
- 通过马尾辫 AST 规范门禁、左右空间对称破缺门禁、因果无泄漏门禁、Pure-Pursuit 掉头门禁、GPU 单批过拟合门禁与 48 轨迹真实数据端到端冒烟验证。

### 阶段三：全量数据集特征抽取与 7 组对照/消融守护训练（后台运行中）
- 守护脚本路径：`/root/rivermind-data/uav_rgb/exp-sg-pgformer-20261207/pipeline.sh`
- 顺序执行全量 `7x7x512` 空间补丁与 `225` 词特征抽取（只抽一次、全组共享），随后依次训练并评估上述 7 组模型，自动产出 `offline_eval.json`、`fork_eval.json`、四格注意力诊断图与顶层汇总表 `comparison_table.json`。

### 阶段四：AirSim 在线闭环验证与 Pure-Pursuit DAgger 纠偏微调（待阶段三完成后接力）
1. 从阶段三选出 `internal_dev` 综合得分最优的 `SG-PGFormer`、`CMA` 与 `Seq2Seq` 权重；
2. 启动 AirSim 环境，运行 `tools/airvln_adapter.py`（已内置 `SG-PGFormer` 进度门限 + 连续两步确认停机逻辑），采集 `val_seen` 与 `val_unseen` 在线闭环轨迹并用修复后的 `tools/eval_metrics.py` 计算 `SR / OSR / SPL / SDTW / CLS / Strict-SR`；
3. 在训练集子集上采集学生闭环轨迹，运行 `tools/dagger_build.py --teacher pursuit` 生成机体系 Pure-Pursuit 纠偏样本，微调 8 轮验证闭环恢复能力提升。
