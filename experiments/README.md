# AerialVLN 下一代四线实验（2026-12-05）

四条线共用 AerialVLN-S、RGB + 语言输入、官方 20 m 成功半径；模型推理不使用深度、位姿、目标坐标或专家路径。闭环只在 scene 3 的 29 条 val_seen 上做，单次运行不可复现，全部报 3 次均值和各次值。

| 线 | 目录 | 状态 | 提交 | 结果文件 |
|---|---|---|---|---|
| A 语言理解对照 | `alvln-next-gen-20261205-A` | 完成 | `91630a4` | `RESULTS.json` |
| B STOP 专项诊断 | `alvln-next-gen-20261205-B` | 完成 | `3632c2b` | `RESULTS.json` |
| C 多任务消融 | `alvln-next-gen-20261205-C` | 完成 | `dff73ec` | `RESULTS.json` |
| D 一轮 DAgger | `alvln-next-gen-20261205-D` | 完成 | `bf707a8` | `RESULTS.json` |

每个目录包含：

- `README.md`：问题、条件、指标口径、复现命令。
- `HANDOVER.md`：结果、失败原因、没做什么、下一步。
- `config.json`：数据、模型、种子、轮次、阈值、闭环设置。
- `RESULTS.json`：机器可读的聚合指标、资源、产物路径、复现命令、限制。

## 统一口径

- 官方 SR：`ended and final XY distance <= 20 m`，不要求主动 STOP。
- stopped SR：主动 STOP 且最终 ≤20 m。
- 提前停止：主动 STOP 且最终 >20 m。
- 错误目标停止：主动 STOP、离真实目标 >20 m，但离同起点配对目标 ≤20 m。
- 到达不停：曾经进入 20 m，结束时不是 STOP。
- 路径效率：`spl_gt_path = success_official * gt_path_length / pred_path_length`。
- 所有离线准确率只作诊断，不能替代闭环 SR。

## 跨线结论

1. 语言没有目标条件化。固定帧上 V1 的朝向正确率 true 27.7%、empty 25.8%、random 25.6%，partner/opposite 更低；六个模型没有一致地按指令目标转向。改变率能到 20%–49%，但随机指令同样能造成 10%–35% 的改变。闭环里换成 partner 指令后，到被指令目标的进度从 +13.2% 变成 −3.0%，没有朝新目标移动。
2. STOP 阈值不能靠离线校准迁移。STOP 头离线 AUC 0.81–0.86，阈值 0.01 的远帧误停只有 7%–10%，闭环却让 V1 全部 episode 提前停止，SR 0。
3. 多任务消融里没有稳定赢家。C3（动作 + 进度）闭环 SR 11.5%、提前停止 71.3%；C4（加 STOP）8.0%、87.4%；C2（加 STOP）6.9%、86.2%；C1（纯动作）4.6%、89.7%。C3 与 C1 只差 2 条 episode，四臂离线 val_seen 准确率 0.502–0.509，离线指标没有区分度。C3 的平均步数 167，明显高于其他臂的 91–122。
4. 一轮 DAgger 让 NE 从 61.1 m 降到 50.0 m、转向振荡从 8.0 降到 4.9 次/100 步，但 SR 从 4.6% 降到 0，正确 STOP 从 4.9% 降到 0。原因是专家标签里没有 STOP，策略从未接近目标。

共同结论：这条 CLIP-B/32 + 小 Transformer + 8 动作管线的问题在目标条件化和停止判定，不在离线单步准确率。继续调损失权重或 STOP 阈值没有依据。

## 没有做

- 没有 val_unseen 或 test 闭环；本机只有 scene 3 的 Unreal 环境。
- 没有多 seed 消融；C 线同 seed 只保证初始化一致，不能分离种子噪声。
- 没有多轮 DAgger。
- 没有引入新数据集，没有扩大模型规模（Qwen2.5-VL 线暂停）。
