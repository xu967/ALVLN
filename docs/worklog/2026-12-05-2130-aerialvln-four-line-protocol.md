# AerialVLN-S 四线并行实验：协议、工具与启动

- 时间：2026-12-05 21:30
- 范围：`research/aerialvln_next_generation/tools`、`experiments/alvln-next-gen-20261205-{A,B,C,D}`、AirSim scene 3
- 结论：部分完成。四条实验线的工具、目录与配置已落地；C 线训练运行中，A/B 离线分析部分完成，闭环队列已启动。闭环与 D 线结果尚未产生。

## 做了什么

- 暂停 Qwen2.5-VL 预训练线：停止下载进程（缓存 5.2 GB，模型不完整），符合“暂停扩大模型规模”。`tools/vlm_direction_probe.py` 保留为未提交脚本，不进入本轮。
- 扩展 `tools/frame_counterfactual.py`：
  - 五条件 true / partner / opposite / random / empty，同一批保存帧、同一历史，只换指令。
  - 输出 toward_rate / away_rate（15°–60° 方位帧上的左右转向一致率）、动作分布、相对 true 的改变率。
  - GeoECPT 没有覆盖的 scene 3 episode 用 `pred_frames_replay.jsonl` 的位姿和动作重建 yaw，覆盖 29 条 episode、2,123 帧。
- 新增 `tools/stop_diagnosis.py`：专家帧上扫描 STOP 头阈值 0.005–0.95，报告到达帧召回、远帧误停、末帧提前停止、末帧漏停、概率 AUC；同时报告八类动作 argmax 的 STOP 口径。
- 新增 `tools/closed_loop_analysis.py`：官方 SR、stopped SR、提前停止、错误目标停止、到达不停、结束时未 STOP 的成功、LEFT/RIGHT 交替次数、SPL、NE；按重复次数报均值和分布。
- 修改 `tools/airvln_adapter.py`：
  - `--instruction-mode true|partner|opposite|random|empty`；
  - `--require-control partner|opposite|both`，让 A 的闭环条件使用同一批 episode；
  - `--stop-threshold`，用独立 STOP 头覆盖动作 argmax；
  - `--step-log`，逐步记录位姿、策略动作、STOP 概率、几何专家动作、到真实/配对目标的距离。
- 新增 `tools/dagger_build.py`：把闭环采集的 RGB 帧、位姿、专家动作转成 DAgger 训练行，原训练集保留，特征写入独立 run 目录，不污染已有实验。
- 修改 `tools/offline_baseline.py`：新增 `ALVLN_W_STOP`（独立 STOP BCE 权重，可为 0）、`ALVLN_INIT_CKPT`（DAgger 从 V1 续训）、`ALVLN_EXTRA_INDEX`、`ALVLN_LR`；checkpoint 记录这些字段。
- 建立 `experiments/alvln-next-gen-20261205-{A,B,C,D}/`，每个目录含 `README.md`、`config.json`；`HANDOVER.md` 与 `RESULTS.json` 在结果出来后写入。
- 启动 C 线四臂训练：同 seed 20261205、同一数据顺序、30 epoch、按 val_seen 单步准确率选模。
  - C1 八类动作 CE，独立 STOP BCE 权重 0，进度权重 0。
  - C2 加独立 STOP，权重 0.2。
  - C3 加进度头，权重 0.1，方位/距离权重 0。
  - C4 加 STOP + 进度。
- 启动串行闭环队列（单仿真器实例、端口 41451、每次运行独占）：
  1. C 四臂离线 eval 与 STOP 诊断；
  2. C 四臂 × 3 次闭环；
  3. D 线 V1 采集（保存每步帧与专家动作）；
  4. B 线 V5 argmax 3 次、V1/V5 STOP 头阈值 0.01 各 3 次；
  5. A 线 V5 token 模型 true/partner/opposite/empty，13 条同时有 partner 和 opposite 控制的 episode，各 3 次；
  6. D 线 V1+DAgger 3 次闭环。

## 没做什么

- 没有跑 val_unseen 或 test 的闭环；闭环只有 scene 3 的 29 条 val_seen，原因是本机只有该场景的 Unreal 环境与渲染帧。
- 没有同时开多个仿真器实例。单卡上 C 四进程训练与 Unreal 渲染已并行，闭环采用一个实例串行，避免端口、日志和显存冲突。原因：稳定性优先。
- 没有做多轮 DAgger；D 线只做一轮采集、一轮续训、一轮评估。
- 没有把 C 四臂扩到不同 seed；同一 seed 保证初始权重一致，但无法区分种子噪声。
- 没有在闭环里跑 C 线的 STOP 头阈值扫描；B 线的阈值结果先给 C 线提供参考。
- 没有修改 `downloads/AerialVLN`、`geoecpt_vln` 或任何已有 checkpoint。
- 没有把离线 STOP 诊断当成闭环提前停止率；两者口径分开写在 B 线 README。

## 待确认

- 闭环结果出来后，是否需要对 C 线最优臂补第二个 seed。
- 如果 B 线 0.01 阈值导致大量提前停止，是否再扫 0.005 与 0.02 两个点。
- D 线只续训 3 epoch 是时间预算下的选择；若离线准确率明显下降，需要改为混合采样或更低学习率重跑。

## 验证到哪一步

| 项 | 结果 |
|---|---|
| 工具语法检查 | 6 个脚本 `py_compile` 通过 |
| AirSim 专家回放 1 集 | SR 1.0，NE 0，链路正常 |
| 四条件固定帧（V1，正式） | 29 集、2,123 帧；true toward 0.2771，empty 0.2578，random 0.2565，opposite 0.1750 |
| V1 离线 STOP 扫描 val_seen | 63 集、6,056 帧；AUC 0.826；阈值 0.005 时到达召回 0.564、远帧误停 0.141、末帧漏停 0.143 |
| 新 adapter 单集闭环 | 56 步，step log 含位姿、STOP 概率、专家动作 |
| 闭环分析脚本复算已有 V1 三次 | SR 0.0460，提前停止 0.8966，正确停止 0.0489，转向交替 7.99 次/100 步 |
| C 线训练 | 运行中，写入时约 20/30 epoch |
| C/B/A/D 闭环 | 队列已启动，尚未产生结果 |

## 资源与调度

- GPU：RTX 4080 SUPER 32 GB。C 线 4 个训练进程，每进程 OMP/MKL 4 线程；闭环与离线分析共用同一张卡。
- 仿真器：Xvfb :99 + `env_3`，Unreal 以 `ubuntu` 用户运行；AirSim RPC 41451。
- 队列脚本：`/home/ubuntu/airvln-smoke/run_queue.sh`，pid 628593；日志 `exp-alvln-nextgen-20261205-queue.log`。
- C 训练 driver：`exp-alvln-nextgen-20261205-C/driver.pid`。
- 预计完成：C 训练 21:33；C 闭环 22:40；D 采集 22:47；B 闭环 23:35；A 闭环 00:05；D 闭环 00:25。
- 停止：`kill 628593` 停队列；训练进程按 `exp-alvln-nextgen-20261205-C/driver.pid` 与子进程精确 pid；Unreal 按 `ps -eo pid,args | grep AirVLN-Linux-Shipping` 得到的精确 pid。

## 风险与遗留

- 单次闭环不可复现，所有闭环结论只报 3 次均值和极差，不报单次最好。
- AirSim 渲染与训练共用 GPU，闭环可能比历史 5–6 分钟/29 集更慢；ETC 以实测为准。
- C 线按离线准确率选模，可能选到不最适合闭环的 epoch；这是预先固定的协议，不在看到闭环结果后改。
- A 线闭环只有 13 条 episode，SR 的分辨率是 1/13，单条 episode 就能改变 7.7 个百分点；转向与改变率比 SR 更可读。
- D 线专家是几何控制器，使用目标坐标生成标签；该坐标不进入模型输入。

## 更新 2026-12-05 23:10（四线完成）

- 状态从“部分完成”改为“完成”。四条线均已跑完并分别推送：
  - A `91630a4`：固定帧 6 模型 ×29 集 ×2,123 帧；闭环 5 集 ×4 条件 ×3 次。
  - B `3632c2b`：离线 6 模型阈值扫描；闭环 4 组 ×3 次。
  - C `dff73ec`：四臂训练与各 3 次闭环；C1 第二次重复补跑成功。
  - D `bf707a8`：一轮 DAgger，采集 29 集/2,312 步，续训 3 epoch，闭环 3 次。
- 结果正文在 `experiments/alvln-next-gen-20261205-{A,B,C,D}/HANDOVER.md` 与 `RESULTS.json`；跨线结论在 `experiments/README.md`。
- 队列实际 pid 为 630326（最初 628593 因脚本需要修正 require-control 被替换），post-queue 为 670089；两者均已结束。
- AirSim env_3 与 Xvfb :99 已在全部运行结束后关闭，GPU 占用回到 1 MiB，无残留实验进程。
- 与原 ETA 的偏差：闭环单次比预估快（约 2–4 分钟/29 集），B 与 D 在 22:51 前完成；A 因选择池 bug 重跑一次，C1 补跑一次，最终 23:02 全部结束。
