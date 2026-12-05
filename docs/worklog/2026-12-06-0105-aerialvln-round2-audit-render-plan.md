# 第二轮启动：S 全量数据底账、渲染管线与语言诊断集

- 时间：2026-12-06 01:05
- 范围：`research/aerialvln_next_generation/{ROUND2_PLAN_20261206.md,tools/}`、`/root/rivermind-data/uav_rgb/alvln-data-audit/`、`/root/rivermind-data/uav_rgb/alvln-diagnostics/`
- 结论：部分完成。数据底账和诊断集已产出，渲染器已写好，等 F 线跨场景队列释放仿真器后先做校验再批量渲染。

## 做了什么

- 新增 `tools/full_data_audit.py`：统计 S 四个 split 的指令、轨迹、指令加权步、场景分布；扫描 1,886 个 GeoECPT NPZ 的长度与可读性；计算 split 间轨迹重叠；抽样解码 240 帧检查尺寸与亮度；输出 `audit.json`、`coverage.csv`、`render_plan.json`。
- 新增 `tools/render_trajectories.py`：按官方起点和动作在 AirSim 重放，逐帧保存 224×224 JPEG 与动作前位姿，NPZ 原子写入、可断点续跑；带 `--validate` 模式，与 GeoECPT 比较位姿、动作和图像。
- 新增 `tools/language_diagnostic_set.py`：从标注构造同起点、共同动作前缀、随后分叉的配对阵，输出 fork 步与两条指令各自的参考动作；同时统计同目标不同表达配对和指令要素覆盖。
- 新增 `ROUND2_PLAN_20261206.md`：A 全量数据、B 语言诊断、C DAgger 重构的计划、门槛与不做什么。

## 没做什么

- 没有启动批量渲染：F 线跨场景队列仍占用端口 41451，场景切换会截断正在跑的结果。
- 没有渲染校验：需要仿真器空闲后先重渲染 3 条已覆盖轨迹。
- 没有训练：全量数据未就绪。
- 没有做 B 线固定帧反事实评价：诊断集已构造，但需要 fork 帧图像。
- 没有改现有训练/适配器代码；没有动 F 线正在写的数据目录。
- 没有提交 `tools/vlm_direction_probe.py`，VLM 线仍暂停。

## 验证到哪一步

| 项 | 结果 |
|---|---|
| S split 计数 | train 10,113/4,406/1,171,047；val_seen 333/320/32,699；val_unseen 531/197/57,220；test 770/336/0 |
| 动作合法性 | 仅 0–7；每条指令末尾都有 STOP；train 6 条仅 STOP 指令 |
| trajectory 一致性 | 同一 trajectory 的动作与起点在三个 split 内完全一致，0 条冲突 |
| train ∩ val_seen 轨迹 | 293 条 |
| GeoECPT 覆盖 | train 878/4,406（19.9%）；val_seen 60/320；val_unseen 13/197 |
| 待渲染规模 | 4,051 条轨迹、432,206 步，约 7.5 GB |
| NPZ 可读性 | 1,886/1,886 |
| 长度不一致 | 0 条 |
| 帧抽样 | 240 帧全部 224×224，0 条近黑 |
| 诊断配对 | 92,434 对（train 88,151、val_seen 2,615、val_unseen 1,668），fork 中位数 4 |
| 同目标不同表达 | 10,601 对，同起点 10,179 对 |
| 工具编译 | `py_compile` 通过 |

## 风险与遗留

- 磁盘剩余 33 GB，渲染与特征缓存预计占 8–10 GB；渲染期间需要监控，低于 5 GB 要停。
- 渲染吞吐按闭环实测估算，未在空闲仿真器上实测；校验通过后按每 scene 的 summary 重新估时。
- 92,434 对诊断样本里 train 占多数，评价不能直接用全量，需要按 scene 与分叉动作分层抽样，val_seen 与 val_unseen 分开。
- F 线完成后要先写 F 的 HANDOVER/RESULTS 并推送，再开渲染。

## 下一步

- F 线队列结束后：渲染校验 3 条轨迹 → 通过则按 scene 批量渲染。
- 渲染期间并行做 B1 抽样评价集、B2 tokenizer 与输入消融、A4 训练速度审计。
