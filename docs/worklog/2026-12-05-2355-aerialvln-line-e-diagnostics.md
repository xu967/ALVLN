# E 线完成：闭环对照基线与表示探针

- 时间：2026-12-05 23:55
- 范围：`experiments/alvln-next-gen-20261205-E`、`tools/state_probe.py`、AirSim scene 3
- 结论：完成。几何 oracle 的官方 SR 1.0，forward/random 都是 0；策略状态可解码距离和到达，不能解码可用方向。

## 做了什么

- 闭环基线：scene 3 的 29 集，oracle（目标坐标，500 步）、forward（目标盲，200 步）、random（目标盲，200 步），各 3 次。
- 表示探针：V1、V5 token、C3 的最后一层 LayerNorm 状态与冻结 CLIP 特征，轨迹不相交 5 折，预测方位、log 距离、进度、到达；73 集、9,906 帧。
- `TemporalPolicy.forward` 增加 `return_state`；adapter 增加 `forward` 策略。
- 结果写入 `experiments/alvln-next-gen-20261205-E/RESULTS.json` 与 `HANDOVER.md`。

## 没做什么

- oracle 停止半径固定 1.5 m，没有做 20 m 停的干净上界。
- forward/random 200 步，少于模型 500 步，且没有 STOP 动作。
- 探针只做最后层线性回归，没有逐层、非线性或跨场景探针。
- 没有把探针结论反馈到训练。

## 验证到哪一步

| 项 | 结果 |
|---|---|
| oracle 官方 SR | 1.000（3 次全是 1.0），OSR 1.000，NE 1.63 m |
| oracle 主动 STOP | 0.586，41.4% 在 20 m 内以 500 步结束 |
| forward SR / OSR | 0.000 / 0.069，NE 1008.0 m |
| random SR / OSR | 0.000 / 0.241，NE 152.9 m |
| V1 状态探针 | 方位 57.96°，log 距离 R² 0.225，到达 AUC 0.759 |
| V5 状态探针 | 57.53°，0.294，0.786 |
| C3 状态探针 | 60.87°，0.254，0.737 |
| CLIP 基线 | 61.48°，0.024，0.707 |

## 风险与遗留

- 目标盲基线没有 STOP，官方 SR 为 0 是结构性的；它们的 OSR 更适合比较“接近目标”的能力。random 的 OSR 0.241 高于 V5 的 0.172，说明 V5 不是更会接近目标，只是更会触发 STOP。
- oracle 的 SR 1.0 说明环境与动作接口可用，不代表动作策略可用。
- 探针的方位 MAE 58°–61° 只比随机 90° 好约 30°，离 15° 转向粒度差一个数量级。
