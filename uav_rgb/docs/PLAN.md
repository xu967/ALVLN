# 端到端 CLIP-448 + 图文联合自注意力 + 因果 ALiBi Transformer 推进计划（2026-12-07）

## 1. 算法定位与硬约束

在 [uav_rgb](file:///root/claude-code-backup-20261028/code/uav_rgb) 的 `3DGS + CF-SITL` 物理闭环仿真体系中，构建纯端到端视觉语言导航网络 `DirectVLN`（`640x640 RGB + 自然语言指令 -> 4 离散飞行动作 + 独立 STOP`）：
- **严守纯端到端契约**：运行时不读取深度图、真值位姿、地面站图像检索库或两阶段局部控制器；
- **严守同超参并行消融规范**：所有对比与消融实验锁定同一组训练超参（`PARALLEL_LOCKED_ARGS`），通过冻结主干特征预缓存充分利用 32 GiB RTX 4080 SUPER 并行吞吐；
- **严守马尾辫代码规范**：全部新增与修改 Python 模块通过 `test_ponytail_ast_max_nesting_gate` 静态 AST 检查（函数内控制流最大嵌套不超过 2 层）。

## 2. 已完成里程碑

### 阶段一：代码审计、640px DAgger 重渲染与零泄漏特征库（已完成）
- 将 45 集 `collect_dagger` 恢复轨迹重渲染为原生 `640x640`（位姿对齐误差 `0.00e+00 m`）；
- 提取 `DINO640`、`CLIP224`、`CLIP448` 与 4 公寓非验证位姿 `pose_graph_448` 特征缓存，严格剔除全部 `test_*`、`final`（`skip=70`）及所有闭环评测集实际使用的指令文本。

### 阶段二：锁死超参递进消融与根因验证（已完成）
- 完成 `E0`（DINO+GRU16）至 `E8c`（CLIP-448 + 4层图文联合自注意力 + GPU米级预对齐 + 4层因果 ALiBi Transformer）全链路对照；
- 实证确认四项核心机制：
  1. 4 层因果 ALiBi Transformer 消除 16 帧清零失配与原地摆头；
  2. `448x448`（`14x14` 补丁 + MaskCLIP 值旁路）将离线 `STOP PR-AUC` 提升 `4.1x–5.4x`；
  3. 图文全词元联合自注意力配合连续米级 `goal_vec / log_path` 与同位姿双目标边际损失，将离线同图异目标动作准确率由 `0.303` 推升至 `0.838`；
  4. 帧级与时序解耦停机头配合 `min_stop_steps = 5` 根除第 `0` 步起飞误停。

### 阶段三：7 组闭环评测、统一入口接入与全仓门禁（已完成）
- 在 `val_unseen_apt` 上 `SR` 由 `0.067` 提升至 `0.333`（`5.0x`）、`SPL` 由 `0.043` 提升至 `0.258`（`6.0x`）；在 `sage_test_unseen` 上 `SR` 翻倍至 `0.154` 并攻克 `sage3d_839992/ti_0/0`（`NE = 0.43m, SPL = 0.934`）；在 `pairs_20` 上原任务 `SR` 由 `0.000` 升至 `0.250`（`5 vs 0`）；
- 接入根 [train.py](file:///root/claude-code-backup-20261028/code/uav_rgb/train.py) 的 `direct_vln` 模式，通过全量 [check.sh](file:///root/claude-code-backup-20261028/code/uav_rgb/tools/check.sh) 门禁。

## 3. 下一阶段计划

1. **多场景数据扩容突破完全未知公寓泛化（`unseen_3apts`）**：当前 Stage-0 预对齐仅覆盖 4 个公寓，下一步引入跨场景室内三维资产（20+ 独立户型）合成非验证位姿图，验证 `unseen_3apts` 零样本 `SR` 突破 `0.15+`。
2. **以 `E8c` 为学生策略执行第二轮在线 DAgger**：在训练公寓前 25 条航线采集 `E8c` 真实闭环偏航状态并由 A* 刹停教师重标转向动作，进一步压低狭窄门框碰撞率。
3. **封存集 `final` 一次性终验**：待跨户型泛化与第二轮在线 DAgger 定稿后，通过 `UAVRGB_EVAL_GROUPS=final` 执行唯一一次正式报数评测。
