# 实验线 B：STOP 专项诊断

- 日期：2026-12-05
- 状态：运行中
- 数据：AerialVLN-S，GeoECPT 专家帧（离线段）与 scene 3 闭环（在线段）

## 问题

现有模型的 STOP 行为是“到达后正确停止”，还是提前停止、错误目标停止、到达后不停止。主动 STOP 不等于导航成功。

## 离线段

`tools/stop_diagnosis.py` 在专家轨迹上逐帧计算独立 STOP 头的 sigmoid 概率，与到真实目标的二维距离比较。阈值 0.005–0.95 扫描。

指标：

- arrival_recall：距离 ≤20 m 的帧上预测 STOP 的比例。
- false_stop_rate：距离 >20 m 的帧上预测 STOP 的比例。
- final_early_stop_rate：最后帧 STOP 且距离 >20 m 的 episode 比例。
- final_missed_stop_rate：最后帧未 STOP 且距离 ≤20 m 的比例。
- argmax_stop：直接用八类动作 argmax（当前闭环的实际口径）。

注意：专家帧上的提前停止只说明模型会在专家路径的中途输出 STOP，不等于闭环一定会停在那里。

## 闭环段

同一模型、同一 scene 3、29 条 episode，3 次重复：

| 组 | 模型 | STOP 口径 |
|---|---|---|
| v1（已有） | V1 | 动作 argmax |
| v5 | V5 token | 动作 argmax |
| v1t | V1 | 独立 STOP 头阈值 0.01 |
| v5t | V5 token | 独立 STOP 头阈值 0.01 |

0.01 来自离线 val_seen 的阈值扫描：v1 到达帧召回 0.436、远帧误停 0.095；v5 为 0.424/0.074。0.005 召回更高但误停 12%–14%，闭环风险更大。

`tools/closed_loop_analysis.py` 把每条 episode 分为：

- success_official：ended 且最终 ≤20 m（官方口径，不要求主动 STOP）。
- success_stopped：主动 STOP 且最终 ≤20 m。
- early_stop：主动 STOP 且最终 >20 m。
- wrong_goal_stop：主动 STOP、离真实目标 >20 m，但离同起点配对目标 ≤20 m。
- arrival_no_stop：曾经进入 20 m 但没有 STOP。
- final_success_no_stop：结束时 ≤20 m 但不是 STOP 结束。
- turn_flips_per_100：LEFT/RIGHT 交替次数，作为振荡代理。

## 复现

```bash
ALVLN_OUT=... ALVLN_TEXT_FILE=text.npy python3 -I tools/stop_diagnosis.py \
  --ckpt .../best.pt --out stop_v1.json
python3 -I tools/closed_loop_analysis.py --gt ... --scene 3 --preds ... --out closed_loop.json
```
