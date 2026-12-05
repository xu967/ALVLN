# 实验线 D：DAgger 对照

- 日期：2026-12-05
- 状态：等待采集（闭环队列中）
- 数据：AerialVLN-S val_seen scene 3，29 条 episode
- 基线：现有 V1，固定不变
- 输入：RGB + 语言，不使用深度、位姿或目标坐标作为模型输入

## 协议

1. 用 V1 在 AirSim 中自主飞行一遍，保存每步 RGB、位姿、策略动作、STOP 概率，并用几何控制器在**同一状态**上生成专家动作。专家动作只作训练标签。
2. `tools/dagger_build.py` 把访问过的状态转成训练样本：CLIP 图像特征、专家动作、位姿、episode 指令。原始 1,905 条训练样本保留。
3. 从 V1 权重继续训练 3 epoch，lr 1e-4，batch 8，仍用八类动作 CE + 独立 STOP BCE 0.2。
4. 用同一 29 条 episode 闭环 3 次，与 V1 的 3 次已有结果比较。

## 指标

官方 SR、stopped SR、NE、SPL、提前停止、错误目标停止、到达不停、LEFT/RIGHT 交替次数。报 3 次均值和极差。

## 边界

- 只做一轮 DAgger，不迭代。
- 专家动作来自几何控制器，不是人类演示；它使用目标坐标，只出现在训练标签里。
- 采集帧与训练帧来自同一次闭环，存在状态分布相关性；结果只说明这一轮是否有改进，不构成收敛结论。

## 复现

```bash
python3 -I tools/airvln_adapter.py --backend airsim --split val_seen --scene 3 \
  --policy model --ckpt .../v1/best.pt --save-frames frames_dagger1 \
  --step-log steps_dagger1.jsonl --out capture.jsonl
python3 -I tools/dagger_build.py --steps steps_dagger1.jsonl --frames frames_dagger1 \
  --gt ... --out-run ... --tag dagger1
env ALVLN_OUT=... ALVLN_INIT_CKPT=.../v1/best.pt ALVLN_EPOCHS=3 ALVLN_LR=1e-4 \
  ALVLN_AUX=0 ALVLN_CF=0 python3 -I tools/offline_baseline.py train
```
