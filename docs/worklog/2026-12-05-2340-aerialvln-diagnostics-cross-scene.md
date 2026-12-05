# 新增 E/F 两线：闭环对照基线、表示探针与跨场景

- 时间：2026-12-05 23:40
- 范围：`experiments/alvln-next-gen-20261205-{E,F}`、`tools/state_probe.py`、`tools/airvln_adapter.py`、`offline_baseline.py`、AirSim 多场景
- 结论：部分完成。表示探针已跑完，闭环基线与跨场景队列运行中。

## 做了什么

- 新增 `tools/state_probe.py`：在策略最后一层 LayerNorm 输出与冻结 CLIP 特征上做轨迹不相交 5 折线性探针，预测目标方位、log 距离、路径进度、到达。
- `TemporalPolicy.forward` 增加 `return_state`，返回归一化后的序列状态；动作与 STOP 路径不变。
- adapter 增加 `forward` 目标盲基线（永远 FORWARD）。
- E 线：scene 3 的 oracle（目标坐标诊断上界，500 步）、forward、random（200 步）各 3 次，统一闭环分析。
- F 线：V5 token 与 C3 在 val_seen scene 10/12/5 与 val_unseen scene 13/24 上各 2 次，不调参；每个场景单独启动、独占 41451。
- 新增 `experiments/alvln-next-gen-20261205-{E,F}/README.md` 与 `config.json`。

## 没做什么

- 没有跑全部 8 个 val_seen 场景或 5 个 val_unseen 场景，只选了 3+2 个。
- forward/random 最大 200 步，少于模型的 500 步；它们没有 STOP，不能与 stopped SR 精细对齐。
- oracle 使用目标坐标，只能作为诊断，不是可部署结果。
- 探针只做最后一层线性回归，没有逐层或非线性探针。
- 没有在跨场景结果上重新选模。

## 验证到哪一步

| 项 | 结果 |
|---|---|
| 探针 V1 | 方位 MAE 57.96°，log 距离 R² 0.225，进度 MAE 0.125，到达 AUC 0.759 |
| 探针 V5 | 57.53°，0.294，0.121，0.786 |
| 探针 C3 | 60.87°，0.254，0.123，0.737 |
| CLIP 基线 | 方位 61.48°，log 距离 R² 0.024，进度 0.258，到达 AUC 0.707 |
| 探针规模 | 73 集、9,906 帧、5 折轨迹不相交 |
| 闭环基线 | 运行中 |
| 跨场景 | 运行中 |

探针的解释：策略状态比 CLIP 多出距离与到达信息，但没有可用的方向信息。方位 MAE 58°–61°，只有 15° 转向粒度所需的四分之一左右。

## 资源与调度

- 探针：3 个进程串行，约 30 秒完成，GPU 与闭环共用。
- E/F 队列：`/home/ubuntu/airvln-smoke/run_E_F.sh`，pid 705268；日志 `exp-alvln-nextgen-20261205-E/run.log`。
- 仿真器：Xvfb :99 + 按场景启动的 Unreal，端口 41451，同一时间一个实例。
- 预计：基线 30–60 分钟；跨场景约 2–3 小时；完成后关闭仿真器。
- 停止：`kill 705268`，再按 `ps -eo pid,args | grep AirVLN-Linux-Shipping` 的精确 pid 停 Unreal；不要用模糊 pkill。

## 风险与遗留

- forward/random 的 SR 受 200 步上限影响，只能作为“是否高于乱飞”的粗对照。
- 跨场景每个模型每场景只有 2 次，单场景 SR 的分辨率取决于该场景 episode 数；scene 12/5 仍有 46–47 条，比 scene 3 的 29 条好。
- val_unseen scene 13/24 的 env 是否与标注完全对齐没有额外核验；scene 3 的历史回放 SR 1.0 是唯一契约证据。
