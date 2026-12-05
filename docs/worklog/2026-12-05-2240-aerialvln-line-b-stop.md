# B 线完成：STOP 专项诊断

- 时间：2026-12-05 22:40
- 范围：`experiments/alvln-next-gen-20261205-B`、`tools/stop_diagnosis.py`、`tools/closed_loop_analysis.py`、AirSim scene 3
- 结论：完成。独立 STOP 头的离线阈值不迁移到闭环；动作 argmax 与 STOP 头 0.01 都在约 90%–100% 的 episode 上提前停止。

## 做了什么

- 离线：6 个 checkpoint 在 val_seen 63 集、val_unseen 37 集上做 STOP 阈值扫描，阈值 0.005–0.95，报告 AUC、到达帧召回、远帧误停、末帧停止率、末帧漏停。
- 闭环：scene 3 的 29 集，3 次重复，4 组：
  - V1 动作 argmax（复用已有三次）；
  - V5 token 动作 argmax；
  - V1 独立 STOP 头阈值 0.01；
  - V5 token 独立 STOP 头阈值 0.01。
- 统一用 `tools/closed_loop_analysis.py` 分类：官方 SR、stopped SR、提前停止、错误目标停止、到达不停、转向交替。
- 结果写入 `experiments/alvln-next-gen-20261205-B/RESULTS.json`，分析写入同目录 `HANDOVER.md`。

## 没做什么

- 没有在闭环扫 0.005、0.02、0.05 等更多阈值；0.01 已足以说明方向错误，继续扫只会增加运行次数。
- 没有把 STOP 头接入部署用的四动作接口。
- 没有 val_unseen 闭环。
- 没有对 C 线的 STOP 头做闭环扫描；C1/C3 的 STOP 头未训练。

## 验证到哪一步

| 项 | 结果 |
|---|---|
| 离线 AUC val_seen | V1 0.826，V2 0.840，V3 0.849，V4 0.857，V5 0.836，V6 0.812 |
| 阈值 0.01 val_seen 到达召回 | 0.370–0.516 |
| 阈值 0.01 val_seen 远帧误停 | 0.074–0.104 |
| 闭环 V1 argmax | SR 0.046，提前停止 0.897，正确停止/停止 0.049 |
| 闭环 V5 argmax | SR 0.103，提前停止 0.897，正确停止/停止 0.103 |
| 闭环 V1 阈值 0.01 | SR 0.000，提前停止 1.000，平均步数 46.1 |
| 闭环 V5 阈值 0.01 | SR 0.080，提前停止 0.920，平均步数 49.5 |
| 到达但未 STOP | 四组均为 0 |

## 风险与遗留

- 29 集的分辨率是 3.45 个百分点；V1 与 V5 的 SR 差 5.7 个百分点，不到两条 episode，不能当稳定排序。
- 闭环只有 scene 3，不能外推到其他场景。
- 离线 STOP 指标基于专家状态，闭环基于策略自身状态，两者分布不同，这是阈值不迁移的直接原因。
