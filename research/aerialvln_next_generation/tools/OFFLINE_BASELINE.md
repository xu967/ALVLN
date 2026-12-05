# AerialVLN-S 离线动作基线（GeoECPT 真帧）

日期：2026-12-05。定位：模拟器不可用期间的第一条真实数据 GPU 实验链路，不是 benchmark 结果。

## 1. 这条实验回答什么

- GeoECPT 的 224×224 RGB 帧与 AerialVLN-S 的 `trajectory_id`/`actions` 是否能直接用于训练。
- 冻结 CLIP + 因果时序 Transformer 在真实航拍帧上能做到多少离线单步动作准确率。
- STOP 在学习到的策略里是否会在末帧出现，而不是只会输出运动动作。
- 为后续闭环策略提供一个可复现的离线下界与数据管线。

不回答：闭环成功率、泛化到新场景的导航能力、与 AeroAct 的可比性。这些都需要模拟器或官方评测。

## 2. 数据协议

- 帧与动作来自 GeoECPT `compact_rgbd`：每条轨迹一个 NPZ，`rgb_jpeg[t]` 对应 `poses[t]`（动作前）和 `actions[t]`（该帧要执行的动作）。
- 指令来自 AerialVLN-S 对应 split 的 episode；同一轨迹的多条指令各自成样本。
- 划分按轨迹互斥：
  - train：822 条轨迹 / 1,905 条 episode-instruction / 94,635 帧。
  - val_seen：60 条轨迹 / 63 条 episode。
  - val_unseen：13 条轨迹 / 37 条 episode。
- 出现在 val_seen / val_unseen 的轨迹整条从 train 移除，避免同轨迹泄漏。
- val_seen 的 60 条轨迹本来也在 S train 的 episode 里，这是 S 重划分造成的；本实验按轨迹剔除后使用，报告时仍要注明它不是官方 val_seen 全集（官方 333 集里只有 60 条轨迹有 GeoECPT 帧）。

## 3. 模型与训练

- 图像：冻结 CLIP ViT-B/32，224×224，fp16 前向；特征 512 维缓存到磁盘。
- 指令：同一 CLIP 文本编码器，512 维缓存。
- 时序：指令 token + 帧 token 拼接，4 层因果 Transformer（d=384，8 头，pre-LN），输出每帧 8 动作 logits 与独立 STOP logit。
- 损失：8 类交叉熵（类别权重 1/sqrt(频率) 归一化）+ 0.2 倍 STOP BCE。
- 优化：AdamW，lr 3e-4，OneCycle，40 epoch，批 8，梯度裁剪 1.0。
- 只训练时序头，CLIP 不更新；没有用深度、位姿、目标坐标或专家路径作为输入。

## 4. 指标口径

- 单步动作准确率、8 类 macro F1、混淆矩阵。
- STOP 精确率/召回率（逐帧二分类）。
- `final_step_stop_rate`：每条轨迹最后一步预测为 STOP 的比例。这是离线代理指标，不等于任务完成率。
- 明确不计算 SR/OSR/NE：没有闭环执行，也没有位置更新。

## 5. 实际结果（2026-12-05 11:04，RTX 4080 SUPER）

训练：40 epoch，单 epoch 约 10 秒，总耗时 6 分 28 秒；按 val_seen loss 选模，best 是 epoch 6（val loss 1.591）。之后 train loss 降到 0.05，val loss 升到 4.70，模型记忆了训练轨迹。

| split | episodes | acc | macro F1 | STOP P | STOP R | 末帧 STOP 率 |
|---|---:|---:|---:|---:|---:|---:|
| val_seen | 63 | 0.4893 | 0.3000 | 0.100 | 0.048 | 0.508 |
| val_unseen | 37 | 0.4151 | 0.2171 | 0.125 | 0.081 | 0.541 |

指令错配（同一 split 内随机打乱指令特征）：

| split | acc | macro F1 | 末帧 STOP 率 |
|---|---:|---:|---:|
| val_seen | 0.4825 | 0.2902 | 0.413 |
| val_unseen | 0.4153 | 0.2206 | 0.568 |

val_seen 准确率只掉 0.68 个百分点，val_unseen 完全不变。**这个基线基本没有使用指令**，动作主要由当前帧和动作先验决定。这与 `MULTITASK_SUPERVISION_DESIGN.md` 的判断一致：整句指令配全轨迹帧的弱监督不足以让模型学到语言-动作对应，需要子指令/地标/阶段标签或更强的对比约束。

分类别准确率（val_seen / val_unseen）：

| 动作 | val_seen | val_unseen |
|---|---:|---:|
| STOP | 0.508 | 0.541 |
| FORWARD | 0.770 | 0.692 |
| LEFT | 0.173 | 0.159 |
| RIGHT | 0.202 | 0.183 |
| UP | 0.513 | 0.342 |
| DOWN | 0.469 | 0.148 |
| MOVE_LEFT | 0.014 | 0.000 |
| MOVE_RIGHT | 0.000 | 0.000 |

左右转向与横移几乎没学会，混淆矩阵里大量转向被判成 FORWARD。这个结果不能当导航能力，只说明数据链路可用、任务确实难、以及语言监督是当前瓶颈。

产物：

- 索引与统计：`/root/rivermind-data/uav_rgb/alvln-offline-baseline/index/`
- CLIP 特征：`feats/img/*.npy`（895 条轨迹）、`feats/text.npy`
- 权重：`ckpt/best.pt`、`ckpt/last.pt`
- 评估：`eval/report.json`、`eval/report_shuffle.json`

## 6. 命令

```bash
PY=/root/rivermind-data/uav_rgb/envs/airvln/bin/python
$PY tools/offline_baseline.py index
$PY tools/offline_baseline.py features
setsid nohup $PY tools/offline_baseline.py train > $OUT/train.log 2>&1 < /dev/null &
$PY tools/offline_baseline.py eval --ckpt $OUT/ckpt/best.pt
```

产物：`/root/rivermind-data/uav_rgb/alvln-offline-baseline/`（索引、特征、权重、`eval/report.json`）。

## 7. 已知局限

- GeoECPT 只覆盖 822 条可用于训练的 S 轨迹，约为 S train 的 18.7%；不能代表全量数据规模。
- val_unseen 只有 37 条 episode、13 条轨迹、4 个场景，方差大。
- 离线准确率会被动作先验抬高（前进/转向占比高），必须和类别权重、混淆矩阵一起看。
- 冻结 CLIP 没有领域适配；LoRA/全量微调是后续消融，不在这一版。
- 指令只作为一个全局向量，没有做子指令/地标对齐；指令敏感性检查在闭环前单独做。

## 8. 第一次闭环结果（scene 3，29 集）

把 `best.pt` 接进真实 AirSim 闭环，`--policy model`，每步只给当前 RGB 和指令，max 500 步：

| 指标 | 数值 |
|---|---:|
| episodes | 29 |
| SR | 0.0345（1/29） |
| OSR | 0.0345 |
| NE | 65.1 m |
| nDTW | 0.196 |
| SDTW | 0.0158 |
| 碰撞率 | 0.0 |
| 主动 STOP 率 | 1.0 |

行为统计（全部 2,441 步）：

| 动作 | 占比 |
|---|---:|
| UP | 24.5% |
| DOWN | 24.6% |
| RIGHT | 29.0% |
| LEFT | 13.0% |
| FORWARD | 7.7% |
| STOP | 1.2% |
| MOVE_LEFT | 0.04% |
| MOVE_RIGHT | 0% |

离线 val_seen 准确率 0.4893，闭环 SR 0.0345。差距来自三处：

1. 闭环是自回归的，训练时用的是专家帧，推理时看到自己的轨迹，分布很快偏离。
2. 模型没有学到指令，`UP/DOWN/RIGHT` 这类数据集高频动作主导，前进只占 7.7%。
3. GeoECPT 与当前渲染存在颜色/曝光差，冻结 CLIP 没有做域适配。

这条结果说明：离线动作分类不能当作导航能力，下一步的重点是语言/子指令/阶段监督和闭环训练数据，而不是继续调动作头。
