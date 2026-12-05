# A 线完成：语言理解对照

- 时间：2026-12-05 23:00
- 范围：`experiments/alvln-next-gen-20261205-A`、`tools/frame_counterfactual.py`、`tools/instruction_path_analysis.py`、AirSim scene 3
- 结论：完成。固定帧 6 个模型、2,123 帧，闭环路径 5 条 episode × 4 条件 × 3 次；没有证据表明模型按指令目标转向。

## 做了什么

- 固定帧五条件：true / partner / opposite / random / empty，同一批专家回放帧、同一历史、同一 checkpoint。
- 无 GeoECPT NPZ 的 episode 用 `pred_frames_replay.jsonl` 的位姿与动作重建 yaw，覆盖 29 条、2,123 帧。
- 指标：15°–60° 方位帧上的 toward/away 率、动作分布、相对 true 的改变率、对专家动作的准确率；逐 episode 配对符号检验。
- 闭环路径：V5 token 模型在 5 条同时有 partner 与 opposite 控制的 episode 上跑 4 个条件 ×3 次，新增 `tools/instruction_path_analysis.py` 按“实际指令的目标”计算 progress、最小距离、闭环朝向率。
- 修复 adapter 的两个选择池问题：require-control 过滤后仍用原场景 29 条选指令；partner 映射也从原场景建。第一次 A 路径因此只有 4 条 partner、0 条 opposite，已整体重跑。

## 没做什么

- 没有把 opposite 限制在同一起点 ≤5 m；scene 3 没有这样的配对，opposite 用同场景、方向 ≥120° 的另一条指令。
- 闭环只有 5 条 episode，SR 分辨率 20%，不支持 SR 排序。
- 没有人类改写、合成指令、词序/否定对照。
- 没有 val_unseen 固定帧或闭环。

## 验证到哪一步

| 项 | 结果 |
|---|---|
| 固定帧 | 29 集、2,123 帧、6 个模型 |
| V1 true/empty/random toward | 0.277 / 0.258 / 0.256 |
| V1 partner/opposite toward | 0.202 / 0.175 |
| V1 配对检验 | partner −6.0 pp（p=0.45），opposite −16.6 pp（p=0.51） |
| 闭环 true progress | +0.132，最终 41.5 m |
| 闭环 partner progress | −0.030，最终 50.0 m |
| 闭环 opposite progress | −0.958（初始 19.8 m，分母小，不可直接比） |
| 闭环 empty | 17.5 步停止，0 次转向 |
| 闭环朝向率 | true 0.205、partner 0.167、opposite 0.214 |

## 风险与遗留

- V3/V4 的 empty 条件转向率反而更高（0.130/0.342），是去掉文本后的固定偏置，不是理解空指令。
- V5 empty 的朝向率 0.043、停止率 0.158，文本缺失会让模型停住或乱转。
- 闭环 5 条 episode 的官方 SR 为 true 0.133、partner 0.133、opposite 0.267、empty 0，差异全部在 1–4 条 episode 内，不作能力排序。
