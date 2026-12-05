# 实验线 A：语言理解对照

- 日期：2026-12-05
- 状态：运行中
- 数据：AerialVLN-S val_seen，scene 3
- 输入：RGB + 语言，不使用深度、位姿或目标坐标作为模型输入

## 问题

固定同一批 AirSim 渲染帧和同一段历史动作，只替换指令，观察动作是否朝指令目标变化。动作变化率本身只说明文本敏感；这里同时看左右转向是否与该指令目标的方位一致。

## 条件

| 条件 | 指令 | 参考目标 |
|---|---|---|
| true | 本 episode 指令 | 本 episode 目标 |
| partner | 同起点（≤1 m）、目标最远（≥10 m）的另一条指令 | 配对目标 |
| opposite | 同场景、起点 ≤5 m、目标方向与真实目标夹角 ≥120° 的指令 | 那个目标 |
| random | 同场景随机另一条指令 | 那个目标 |
| empty | 空字符串 | 本 episode 目标（仅作转向参考） |

## 固定帧

`/root/rivermind-data/uav_rgb/airvln-smoke/frames_scene3`，专家回放保存的 29 条 episode 帧，按动作长度截断，共 2,123 帧。同一 episode 的多个条件复用同一组 CLIP 图像特征。

## 模型

V1 池化，V2 辅助头，V3 oracle 反事实，V4 aligned oracle，V5 token 文本，V6 微调文本编码器。均取各自 `ckpt/best.pt`。

## 指标

- toward_rate：|方位角| 在 15°–60° 的帧上，预测 LEFT/RIGHT 与方位符号一致的比例。
- away_rate：方向相反的比例。
- changed_rate：相对 true 条件的逐帧动作改变率。
- left/right/stop/forward rate：动作分布。
- accuracy_vs_expert：相对专家动作的单步准确率，仅作诊断。

## 闭环路径补充

V5 token 模型在同时具备 partner 与 opposite 控制的 13 条 episode 上，以 true/partner/opposite/empty 四种指令各跑 3 次。闭环单次受渲染噪声影响，报 3 次均值和极差，不报最好一次。

## 复现

```bash
python3 -I tools/frame_counterfactual.py --frames ... --gt ... --scene 3 \
  --ckpt .../best.pt [--text-ft ...] --out frame_cf_v1.json
```

闭环：

```bash
python3 -I tools/airvln_adapter.py --backend airsim --split val_seen --scene 3 \
  --policy model --ckpt .../best.pt --instruction-mode true \
  --require-control both --out cl_A_true_r1.jsonl --score
```

## 产物

- `frame_cf_<model>.json`：五条件固定帧结果。
- `cl_A_<mode>_r<k>.jsonl`：闭环预测。
- `closed_loop.json`：闭环聚合。
- `RESULTS.json`：机器可读汇总。
