# 项目进度（更新于 2026-12-07）

## 已完成的事项

1. **端到端 `CLIP-448 + 图文联合自注意力 + 因果 ALiBi Transformer` 实现与规范落地**：新增 [clip_encoder.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/clip_encoder.py)、[direct_vln_data.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/direct_vln_data.py)、[pose_graph_data.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/pose_graph_data.py)、[eval_direct_vln_suite.py](file:///root/claude-code-backup-20261028/code/uav_rgb/tools/eval_direct_vln_suite.py)，升级 [direct_vln.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/direct_vln.py)、[direct_dino_adapter.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/direct_dino_adapter.py)、[train_direct_vln.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/train_direct_vln.py) 并接入根 [train.py](file:///root/claude-code-backup-20261028/code/uav_rgb/train.py) 的 `direct_vln` 模式；将大显存显卡同超参多实验并行规范写入个人 skill §6.11，全部模块通过 29 项单元测试与马尾辫 AST 最大嵌套 2 层门禁。
2. **零泄漏特征缓存与锁死超参递进消融**：重渲染 45 集原生 `640x640` DAgger 轨迹，预提取 `DINO640 / CLIP224 / CLIP448 / pose_graph_448` 特征并剔除全部封存及闭环评测指令；通过 `E0` 至 `E8c` 受控实验定位出语言盲区、16 帧清零失忆、离散分类鞍点、`T=1` 首帧停机污染与采样转向偏置五项根因。
3. **多基准 `3DGS + CF-SITL` 闭环大幅提分与全仓门禁通过**：`val_unseen_apt` 成功率由基线 `0.067` 提升至 `0.333`（`5.0x`）、`SPL` 由 `0.043` 提升至 `0.258`（`6.0x`）、碰撞率由 `0.33` 降至 `0.13`（置零指令回落至 `0.000`）；`sage_test_unseen` 成功率翻倍至 `0.154` 并攻克历史失败航线 `sage3d_839992/ti_0/0`（`NE = 0.43m, SPL = 0.934`）；`pairs_20` 同起点任务对原任务 `SR` 由 `0.000` 升至 `0.250`（`5` 次正确到停、`0` 次误停异目标）；全仓 [check.sh](file:///root/claude-code-backup-20261028/code/uav_rgb/tools/check.sh) 门禁通过。

## 关键决策

1. **采用 4 层全词元图文联合自注意力 + 连续米级几何预对齐**：实验证明在小步数纯离散三分类下跨房间图文融合会停留在 `0.303` 随机鞍点；改为保留 `CLIP-448` 局部空间特征与完整 BPE 词元联合自注意力，并在 GPU 常驻库上联合监督米级 `goal_vec`、`log_path` 与同位姿双目标边际损失后，同图异目标动作准确率升至 `0.838`。
2. **解耦帧级视觉到达头与时序停机头并对齐前向动作先验**：单帧位姿图只训练 `visual_stop_logit(fused)` 而不触碰时序停机头，配合 `min_stop_steps = 5` 彻底消除第 `0` 步起飞误停；同时按 `70%` 真实前飞比例校正位姿图类别权重，消除过度左右转向。
3. **保留双工作点供下游按需选用**：`E8c`（标准零调参 `tau = 0.50`）提供最高召回与总成功率（`val_unseen_apt SR = 0.333`），`E8b`（验证集校准 `tau = 0.72`）提供最高停机精确率与同起点抗干扰能力（`pairs_20 SR = 0.250`，`same_start_pairs` 零早停）。

## 未完成的待办

1. 引入更多独立三维室内场景扩充 Stage-0 图文空间预对齐场景覆盖度，提升完全未知新公寓（`unseen_3apts`）零样本成功率。
2. 以 `E8c` 权重在训练公寓前 25 条航线执行第二轮在线闭环 DAgger 采集与微调，待方法彻底定稿后解锁唯一一次 `final` 封存集正式报数。
