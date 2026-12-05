# 实验线 C：多任务消融

- 日期：2026-12-05
- 状态：训练中（2026-12-05 21:26 启动）
- 数据：AerialVLN-S train / val_seen / val_unseen 的 GeoECPT 覆盖集
- 输入：RGB + 语言，不使用深度、位姿或目标坐标作为模型输入

## 四个臂

同一初始权重（同一 seed 与模块构造顺序）、同一数据顺序、同一 30 epoch、同一按 val_seen 单步准确率选模。

| 臂 | 损失 | 独立 STOP 头 BCE 权重 | 进度头权重 | 方位/距离头权重 | 反事实 |
|---|---|---|---|---|---|
| C1 | 八类动作 CE | 0 | 0 | 0 | 关 |
| C2 | 八类动作 CE + 独立 STOP | 0.2 | 0 | 0 | 关 |
| C3 | 八类动作 CE + 进度 | 0 | 0.1 | 0 | 关 |
| C4 | 八类动作 CE + STOP + 进度 | 0.2 | 0.1 | 0 | 关 |

进度标签是专家轨迹的累计路径比例，只在训练时使用。C1 的独立 STOP 头不接收梯度，闭环仍以八类动作 argmax 决定 STOP，与现有 V1 口径一致。

## 训练配置

- seed 20261205，batch 8，AdamW，lr 3e-4，weight decay 0.05，OneCycle，30 epoch。
- 模型：CLIP ViT-B/32 冻结特征，4 层因果 Transformer，d=384，8 头。
- 训练样本 1,905 条 episode-instruction；val_seen 63 条。
- 四进程并行，每进程 OMP/MKL 4 线程。
- 产物：`/root/rivermind-data/uav_rgb/alvln-nextgen-20261205-C{1..4}`。

## 评估

1. 离线 val_seen / val_unseen 单步动作准确率、macro F1、STOP 精确率/召回率。
2. 离线 STOP 阈值诊断。
3. scene 3 闭环 29 条 episode × 3 次重复，官方 SR、stopped SR、NE、SPL、提前停止、到达不停、转向振荡。

离线准确率只作对照；结论以闭环 SR 和错误 STOP 为准。

## 复现

```bash
env ALVLN_OUT=... ALVLN_AUX=0 ALVLN_CF=0 ALVLN_W_STOP=0.0 ALVLN_EPOCHS=30 \
  ALVLN_SELECT=acc python3 -I tools/offline_baseline.py train
```
