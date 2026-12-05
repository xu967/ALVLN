# 评估与闭环 harness（可运行骨架）

本目录把“官方指标评分”和“环境/策略接口”从具体 simulator 中拆出来。当前只验证指标契约与闭环接口，不包含 AerialVLN 渲染、训练或模型结果。

## 文件

| 文件 | 用途 |
|---|---|
| `eval_metrics.py` | 官方风格 SR/OSR/NE/nDTW/SDTW，另含 paper-stop、deployment 两种诊断口径 |
| `test_eval_metrics.py` | 合成测试：完美轨迹、远停、碰撞、超时、缺失预测 |
| `rollout_harness.py` | mock 三维点世界 + random/forward/oracle 策略，验证 reset→step→end→score 链路 |
| `airvln_adapter.py` | S 标注 + dry-run/AirSim 后端；`replay` 验证动作-路径对齐，`oracle` 是诊断上界，`--swap-instruction` 做配对指令反事实 |
| `counterfactual_analysis.py` | 对比真实/配对指令两次闭环：动作一致性、首次分歧、到两个目标的距离与符号检验 |
| `AIRVLN_ADAPTER.md` | 25 个场景、运行时软链、AirSim 环境、本机 GL/Vulkan 阻塞证据与可用主机命令 |
| `test_rollout_harness.py` | 合成测试：oracle 应成功、forward 不主动 STOP、random 结束且形状一致 |
| `test_airvln_adapter.py` | 合成测试：左右/升降符号、yaw、replay 精确到 goal、oracle 停止 |
| `offline_baseline.py` | GeoECPT 真帧 + 冻结 CLIP + 因果 Transformer 的离线动作基线；index/features/train/eval 四阶段；`eval --counterfactual-text` 做固定帧配对指令检验；辅助头 / 配对指令 / 反事实动作监督见第 10 节 |
| `frame_counterfactual.py` | 同一批保存的 AirSim 帧、五条指令（true/partner/opposite/random/empty）、同一 checkpoint 的确定性反事实；输出左右转向是否朝向条件目标 |
| `stop_diagnosis.py` | 专家帧上的 STOP 头阈值扫描：到达召回、远帧误停、末帧提前停止与漏停 |
| `closed_loop_analysis.py` | 闭环官方 SR、stopped SR、提前停止、错误目标停止、到达不停、转向振荡 |
| `dagger_build.py` | 把闭环采集帧与几何专家动作转成 DAgger 训练行 |
| `text_goal_probe.py` | 同起点多目标单元上的 CLIP 文本检索探针；原始、投影适配与随机基线 |
| `text_goal_adapter.py` | 77 token 注意力适配器，检验词级注意能否提取目标信息 |
| `text_goal_finetune.py` | 微调 CLIP 文本最后一层与投影，单元级对比学习 |
| `text_ft_features.py` | 用微调后的文本编码器重抽 `text_ft.npy` |
| `OFFLINE_BASELINE.md` | 上述实验的数据协议、模型、指标口径、闭环结果与渲染噪声局限 |

## 指标口径

官方口径按 AirVLN 代码，不按论文措辞：

- `success_official = ended and XY_distance(final, goal) <= 20`
- `ended` 可以由 STOP、碰撞或 max steps 触发，调用方必须在预测记录里写 `ended`
- `OSR = any(XY_distance(point, goal) <= 20)`
- `NE = XY_distance(final, goal)`
- `nDTW = exp(-DTW_3D(pred, gt) / (len(gt) * 20))`
- `SDTW = success_official * nDTW`

另列：

- `success_paper_stop = stopped and NE <= 20`，用于区分论文“agent stops”的措辞
- `success_deployment = stopped and not collision and NE <= radius and stable_termination is not False`，默认 radius 1.5 m
- `spl_gt_path = success_official * gt_path_length / pred_path_length`，参考路径不是最短路，字段名保留 `gt_path`

缺失预测按失败计入分母；`sr_scored` 只对已提交预测求均值，便于区分“模型差”和“没交”。

## 预测格式

JSONL，一行一集：

```json
{"episode_id":"...", "positions":[[x,y,z],...], "actions":[1,2,0],
 "stopped":true, "ended":true, "collision":false,
 "stable_termination":true, "deployment_radius_m":1.5}
```

`positions` 是动作执行后的位姿序列；STOP 不追加新位姿。若 `ended` 缺失，评分器会用 `stopped or collision` 推断，但正式实验必须显式写。

## 用法

```bash
# 对 AerialVLN-S 的 val_unseen 标注给一批预测打分
python3 -I tools/eval_metrics.py \
  --gt /root/rivermind-data/scratch_audit/nextgen/variants/AerialVLN-S_val_unseen.json \
  --pred /path/to/predictions.jsonl \
  --protocol official \
  --out /path/to/score.json

# mock 闭环，仅验证接口
python3 -I tools/rollout_harness.py --policy oracle --episodes 5 --max-steps 30
python3 -I tools/rollout_harness.py --policy random --episodes 5 --max-steps 30

# 测试
python3 -I tools/test_eval_metrics.py
python3 -I tools/test_rollout_harness.py
```

## 边界

- mock 环境不是 AerialVLN，不含 Unreal、RGB、深度、碰撞网格、风扰或飞控。它的 SR 不能写进论文或与 AeroAct 比较。
- `oracle` 策略使用目标坐标，是诊断上界，不是可部署模型。
- 评分器不读 test 的 goals，因为 test 没有标签；test 只能由官方服务器评分。
- 后续接 AirVLN/Unreal 时，实现 `reset/step` 适配器并输出同样的预测 JSONL；接本地 3DGS/CF-SITL 时，把四动作策略包成同一接口，但 `protocol=deployment` 单独报。
