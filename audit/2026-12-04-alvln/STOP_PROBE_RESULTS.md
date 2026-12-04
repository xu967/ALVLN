# STOP 可观测性探针与 D2 复核（2026-12-05）

- 输入：`t5-640-batch-20261204-0205` 的 train 59 正例 / 113 个 1.0–1.2 m 带负例、val 13 正例 / 24 个带负例；D2 checkpoint `exp-direct-dino-stopselect-v1-20261204-225442/best.pt`（SHA `7f826f27…`）。
- 只读：不训练策略、不改数据/权重/阈值；DINO 冻结，只做前向。
- 脚本：`scripts/stop_feature_probe.py`、`scripts/stop_visibility_72.py`、`scripts/d2_stop_scores.py`；输出：`STATISTICS/stop_probe/`、`STATISTICS/stop_visibility_72.json`。

## 1. 冻结 DINO 线性探针：1 m 边界可分吗？

方法：DINOv3 ViT-B/16 冻结，640×640，取 1600 个 patch token 的均值（768 维）；标准化后用线性 logistic probe（400 步，class-balanced）。训练用 train，测试用 scene-held-out 的 val；另做按 episode 分组 5 折 CV。标签来自距离/`stop_requested`，不是人工视觉标签。

| 设置 | n_train | n_test | test 正例 | AUC | AP | accuracy | TP/FP/FN/TN |
|---|---:|---:|---:|---:|---:|---:|---|
| band：train 59 正 + 113 个 1.0–1.2 m 负 → val 13 正 + 24 负 | 172 | 37 | 13 | **0.609** | 0.514 | 0.541 | 9/13/4/11 |
| band 5 折按 episode 分组 CV | 172 | — | 59 | **0.549** | 0.386 | 0.576 | 28/42/31/71 |
| paired：正例 vs 同集前一帧（1.0–1.2 m）→ val 13 对 | 118 | 26 | 13 | **0.592** | 0.627 | 0.538 | 8/7/5/6 |
| paired 5 折按 episode 分组 CV | 118 | — | 59 | **0.573** | 0.577 | 0.576 | 36/27/23/32 |

**观察**：冻结 DINO 均值特征的线性探针在 scene-held-out val 上 AUC 0.59–0.61，分组 CV 0.55–0.57；接近随机。它没有显示出“1 m 边界在单帧均值特征中稳定可分”的证据。
**边界**：均值池化会丢失空间信息；线性探针不能排除非线性/局部 patch/目标检测式的可读性。样本只有 13 个 val 正例，AUC 置信区间很宽。因此这是“当前特征/当前探针没有强信号”，不是“视觉上绝不可能”。

## 2. 72 个 STOP 正例的目标可见性

用 `stop_visibility_72.py` 对 train 59 + val 13 全部正例复算：最近同类 InteriorGS bbox、7×7×7 采样、60°×60° 相机 FOV（pitch=0）。

| split | 正例 | bbox 完全在 FOV 外 | 部分/全部在 FOV | 无同类标签 |
|---|---:|---:|---:|---:|
| train | 59 | **21** | 35 | 3 |
| val | 13 | **5** | 8 | 0 |
| 合计 | 72 | **26/72 = 36.1%** | 43/72 | 3/72 |

- 观察：**26/72（36.1%）** 的 STOP 正例在最后一步看不到最近同类目标 bbox；val 的 5/13 与既有 STOP 报告一致。
- 观察：3 个 train 正例在对应场景 labels 中找不到同类 bbox（不是“不可见”，是标签缺失/类别映射缺失），单列 unknown。
- 方法 caveat：最近同类 bbox 不是经验证的目标实例；只能作为可观测性筛查，不能证明模型一定看不到目标或一定学不会。

## 3. D2 checkpoint 的逐样本 STOP 与 task73 复核

### 3.1 val 逐帧

`d2_stop_scores.py` 用 D2 best.pt 重跑同一 val 15 集 / 1,019 帧（16 帧 chunk、每 chunk 清零，和训练验证协议一致）：

| 阈值 | TP/13 | FP/1006 | FN | precision | recall |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 0 | 5 | 13 | 0 | 0 |
| 0.4 | 1 | 14 | 12 | 0.067 | 0.077 |
| 0.35 | 2 | 18 | 11 | 0.100 | 0.154 |
| 0.3 | 2 | 19 | 11 | 0.095 | 0.154 |
| 0.2 | 2 | 27 | 11 | 0.069 | 0.154 |
| 0.1 | 2 | 46 | 11 | 0.042 | 0.154 |
| 0.05 | 4 | 88 | 9 | 0.043 | 0.308 |

- AUC **0.7436**（与 D2 `val_metrics.json` 的 0.7438 差 2e-4，来自实现/数值路径）；0.5 下仍 TP=0/13、FP=5/1,006。
- 与 v1 reset16：AUC 0.7230、TP=0/13、FP=2/1,006。D2 提高了排序 AUC，但阈值决策仍没有正例命中。

### 3.2 task73 75 帧离线重放

同一 75 张保存帧、D2 best.pt、carry hidden：

- 动作：LEFT **60/75**、RIGHT **15/75**、FORWARD 0、SAFE 0；v1 为 38/37/0/0。D2 选模改变了动作平衡（更偏左），仍不前进。
- STOP 最大概率 **0.0327**（v1 0.0301）；仍远低于 0.5。
- 这是离线重放，不是重新闭环；只说明该 checkpoint 在这 75 帧上的输出。

## 4. 结论

1. **STOP 标签的可观测性仍有明显缺口**：26/72 正例最近目标 bbox 完全在 FOV 外；36% 不是小数目。ceiling/track light 目标在 1.2 m、pitch=0 的相机下不可见。
2. **冻结 DINO 均值特征 + 线性探针没有找到稳定的 1 m 边界信号**（AUC≈0.55–0.61，13 val 正例）。这支持“STOP 不是只靠调阈值/选模就能解决”，但均值池化和小样本限制了结论。
3. **D2 选模有效但不够**：stop_auc 把 best 从 epoch4 移到 epoch2，AUC 0.7438，TP 仍 0/13；task73 仍 0 FORWARD/0 STOP。D2 不是 STOP 修复，只是把选择目标改成 STOP 排序质量。
4. 下一步有证据的方向：目标可见性分层/重新定义终点；DINO 局部 patch 或目标检测式探针；STOP 正例重采样/独立诊断集；不是继续扫 0.5 阈值。

## 5. 限制/未做

- 未改 STOP 阈值、未训练新策略、未跑闭环/真机、未读 sealed test。
- 探针只测线性均值特征；未测 patch-level、attention pooling、CLIP/检测器、非线性核。
- 72 可见性用最近同类 bbox，不是实例身份；3 个 train 正例标签缺失。
- D2 task73 重放是 off-policy，不是反事实闭环；不能外推总体。
- 13 val 正例参与过 v1 模型选择，不是独立 test。
