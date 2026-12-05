# 实验线 E：闭环对照基线与表示探针

- 日期：2026-12-05
- 状态：探针完成，闭环基线运行中
- 数据：AerialVLN-S val_seen（闭环 scene 3）、val_seen + val_unseen（探针）
- 输入：模型仍然只用 RGB + 语言；oracle 基线使用目标坐标，只作诊断上界，不是可部署模型

## 问题

现有模型的闭环 SR 是 0–11.5%，但没有对照物：不知道动作接口能否到达目标，也不知道 10% 是否高于乱飞，更不知道目标信息在表示里是否存在。

## 闭环基线（scene 3，29 集，3 次）

| 基线 | 动作 | 最大步数 | 说明 |
|---|---|---:|---|
| oracle | 朝目标转向、前进、1.5 m 内 STOP | 500 | 使用目标坐标，诊断上界 |
| forward | 永远 FORWARD | 200 | 目标盲，从不 STOP |
| random | 1–7 随机，从不 STOP | 200 | 目标盲，从不 STOP |

基线最大步数 200 小于模型的 500，对 forward/random 不利；它们没有停止动作，官方 SR 只能靠结束时恰好落在 20 m 内。结论按“是否有导航能力”解释，不按步数对齐做精细比较。

## 表示探针

对 V1、V5 token、C3 三个 checkpoint，取 Transformer 最后一层 LayerNorm 输出（384 维）与冻结 CLIP 图像特征（512 维），用轨迹不相交的 5 折线性探针预测：

- 目标方位 sin/cos：角度 MAE，随机约 90°。
- log1p 距离：R²。
- 路径进度：MAE。
- 到达（距离 ≤20 m）：AUC。

标签来自专家位姿，只在探针训练时使用，不进入策略输入。

## 初步结果（73 集、9,906 帧，val_seen+val_unseen）

| 模型 | 特征 | 方位 MAE | log 距离 R² | 进度 MAE | 到达 AUC |
|---|---|---:|---:|---:|---:|
| V1 | 策略状态 | 57.96° | 0.225 | 0.125 | 0.759 |
| V1 | CLIP | 61.48° | 0.024 | 0.258 | 0.707 |
| V5 | 策略状态 | 57.53° | 0.294 | 0.121 | 0.786 |
| V5 | CLIP | 61.48° | 0.024 | 0.258 | 0.707 |
| C3 | 策略状态 | 60.87° | 0.254 | 0.123 | 0.737 |
| C3 | CLIP | 61.48° | 0.024 | 0.258 | 0.707 |

解释：策略状态比 CLIP 多出“离目标多远、是否接近到达”的信息，log 距离 R² 从 0.02 升到 0.23–0.29，到达 AUC 从 0.71 升到 0.74–0.79。但方位 MAE 仍有 58°–61°，只比随机 90° 好 30° 左右，远不足以支撑 15° 转向。表示里有“远近”，没有可用的“方向”。

## 复现

```bash
ALVLN_OUT=... python3 -I tools/state_probe.py --ckpt .../best.pt \
  --splits val_seen,val_unseen --out probe_v1.json
python3 -I tools/airvln_adapter.py --backend airsim --split val_seen --scene 3 \
  --policy oracle --max-steps 500 --out oracle_r1.jsonl --score
python3 -I tools/closed_loop_analysis.py --gt ... --scene 3 --preds ... --out closed_loop.json
```

## 没做什么

- 探针只在最后层做线性回归，没有做非线性探针或逐层扫描。
- 探针训练与测试都来自 GeoECPT 覆盖的 100 条 val 轨迹，没有用 train 轨迹。
- forward/random 没有 STOP 动作，不能与 stopped SR 直接比较。
- oracle 使用目标坐标，不能写进论文作为模型结果。
