# D 线交接：DAgger 对照

- 状态：完成。一轮采集、一轮续训、3 次闭环评估。
- 结论：没有提升。DAgger 后 3 次闭环 SR 都是 0，V1 基线是 0.046；NE 从 61.1 m 降到 50.0 m，转向交替从 7.99 降到 4.87 次/100 步，但提前停止从 89.7% 升到 95.4%，正确 STOP 从 4.9% 降到 0。离线 val_seen 准确率 0.4846（V1 0.4893），val_unseen 0.3751（V1 0.4151）。这一轮 DAgger 只让轨迹更接近目标，没有让停止变对。

## 协议

1. V1 在 scene 3 的 29 条 episode 上自主飞行，保存每步 RGB、位姿、策略动作、STOP 概率。
2. 在同一状态上，用几何控制器按真实目标生成专家动作，作为训练标签。专家动作只出现在训练标签里，不进入推理输入。
3. `tools/dagger_build.py` 生成 29 条新轨迹、2,312 帧，原 1,905 条训练样本保留，共 1,934 条训练行。
4. 从 V1 权重续训 3 epoch，lr 1e-4，batch 8，八类动作 CE + 独立 STOP BCE 0.2，按 val_seen 准确率选模。
5. 同一 29 条 episode，闭环 3 次，与 V1 的 3 次已有结果比较。

## 采集统计

| 项 | 值 |
|---|---:|
| episode | 29 |
| 保存步数 | 2,312 |
| 策略动作与专家动作一致 | 465（20.1%） |
| 策略 STOP 动作 | 29 |
| 专家 STOP 动作 | 0 |
| 专家 LEFT / RIGHT | 1,193 / 1,022 |
| 专家 FORWARD | 2 |
| 专家 UP / DOWN | 45 / 50 |

专家在策略访问的状态上几乎只给转向：策略离目标远，方位角普遍超过 15°。这不是一个会直飞的教师，训练信号以转向为主。

## 离线

| 指标 | V1 | D（V1 + DAgger） |
|---|---:|---:|
| val_seen acc | 0.4893 | 0.4846 |
| val_seen macro F1 | 0.3000 | 0.3049 |
| val_unseen acc | 0.4151 | 0.3751 |
| val_unseen macro F1 | 0.2171 | 0.2311 |

连续训练 3 epoch 后，val_seen 从 0.4846（epoch 1）降到 0.4794（epoch 3）；`best.pt` 落在 epoch 1。也就是说，续训没有在离线指标上带来净收益。

## 闭环（scene 3，29 集，3 次）

| 指标 | V1 | D | 变化 |
|---|---:|---:|---:|
| 官方 SR | 0.046 | 0.000 | −4.6 pp |
| NE | 61.1 m | 50.0 m | −11.1 m |
| OSR | 0.046 | 0.000 | −4.6 pp |
| 主动 STOP 率 | 0.943 | 0.954 | +1.1 pp |
| 提前停止率 | 0.897 | 0.954 | +5.7 pp |
| 正确 STOP / 停止 | 0.049 | 0.000 | −4.9 pp |
| 错误目标停止 | 0.000 | 0.011 | +1.1 pp |
| 转向交替 / 100 步 | 7.99 | 4.87 | −3.12 |
| 平均步数 | 101.1 | 86.5 | −14.6 |

三次 SR 都是 0，NE 分别为 48.7、51.0、50.4 m；V1 三次 SR 为 0.034、0.069、0.034。

## 解释

- DAgger 数据只占 29/1934 条轨迹，却明显改变了闭环行为：NE 降低、振荡减少、步数减少，说明策略确实学到了专家更直接的转向。
- 但它仍然在离目标约 50 m 处停止。专家标签里没有 STOP（0 个），模型没有学到“何时停”；独立 STOP 头继续用原 V1 的信号，动作 argmax 的 STOP 类也没有得到新监督。
- 正确 STOP 从 4.9% 降到 0，说明更直接的转向反而让少数碰巧停对的 episode 消失。
- 这一轮不能说明 DAgger 范式无效，只能说明“只用几何教师的转向标签、3 epoch、单轮”不足以改善停止与到达。

## 资源

- 采集：AirSim 单实例，29 集，保存 2,312 张 224×224 PNG（约 150 MB）与逐步骤 JSONL；22:11–22:15。
- 构建：CLIP 特征抽取 2,312 帧，22:15:41 完成。
- 续训：3 epoch，22:15:46–22:16:14，约 28 秒；OMP/MKL 4 线程。
- 闭环：3 次，22:42–22:51。
- 产物：`/root/rivermind-data/uav_rgb/alvln-nextgen-20261205-D`；采集与日志在 `exp-alvln-nextgen-20261205-D`。

## 复现

```bash
python3 -I tools/airvln_adapter.py --backend airsim --split val_seen --scene 3 \
  --policy model --ckpt .../v1/best.pt --save-frames frames_dagger1 \
  --step-log steps_dagger1.jsonl --out capture_dagger1.jsonl
python3 -I tools/dagger_build.py --steps steps_dagger1.jsonl --frames frames_dagger1 \
  --gt ... --base-run ... --out-run ... --tag dagger1
env ALVLN_OUT=... ALVLN_AUX=0 ALVLN_CF=0 ALVLN_W_STOP=0.2 ALVLN_EPOCHS=3 \
  ALVLN_LR=1e-4 ALVLN_SELECT=acc ALVLN_INIT_CKPT=.../v1/best.pt \
  python3 -I tools/offline_baseline.py train
```

## 没做什么

- 没有做第二轮 DAgger，也没有把模型新访问的状态再次聚合。
- 没有给专家标签加 STOP：几何教师在 2 m 内才停，策略从未接近，因此采集里没有 STOP 样本。
- 没有调 lr、epoch 或 DAgger 数据权重；3 epoch 与 1e-4 是预先固定值。
- 没有换教师（例如基于专家轨迹的 waypoint 教师）或加入人类演示。
- 没有 val_unseen 闭环。

## 下一步

- 若继续 DAgger，先解决停止监督：采集必须覆盖接近目标的 states，否则 DAgger 只能改转向，不能改 STOP。
- 需要把 DAgger 数据按状态加权，而不是 29 条轨迹与 1,905 条等权。
- 在停止问题解决前，不应把 NE 降低当作导航能力提升。
