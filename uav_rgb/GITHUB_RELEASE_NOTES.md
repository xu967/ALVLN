# GitHub 发布说明

每次发布都在本页顶部添加中文说明，保留历史条目，不按日期另建提交说明。详细实验及验证记录从相应条目链接。

## 2026-12-04：Direct DINO STOP 概率诊断与 STOP-aware 选模

- D1：`DirectDinoResult` 增加 `stop_prob`，`DirectDinoEpisodePolicy` 通过 `last_decision` 把它写进后续 `actions.jsonl`；不改变动作、STOP 阈值 0.5、权重或数据。此前 task73 的 trace 没有 STOP 分数，只能靠离线重放补。
- D2：`proto/train_direct_vln.py` 新增 `--select-metric action_macro_f1|stop_auc|combined`；默认仍是 action macro-F1，旧命令行为不变。`curves.jsonl`/checkpoint/run_summary 记录选择指标和分数。
- D2 单臂（`stop_auc`，数据/seed/超参与 v1 相同）：4 epochs early stop，best epoch=2；动作 529/1,019、macro-F1 0.3034313；STOP TP=0/13、FP=5/1,006、AUC 0.7438446。动作 macro-F1 最高的 epoch 4 为 0.3673982 / STOP AUC 0.7228169，但未被 stop_auc 选为 best。选模确实保留更高 STOP AUC，但阈值 0.5 下召回仍为 0。
- v1 action-only 对照：epoch4、macro-F1 0.3697665、STOP AUC 0.7230463、TP=0/13、FP=2/1,006。D2 的 epoch4 指标接近但不逐位相同，不能作严格单变量；val 参与过 v1 模型选择，不是独立泛化。
- 验证：D1+D2 针对性 CPU 单测 34 项通过；完整门禁未完成。未改阈值/权重，未跑闭环/真机，未读 sealed test。

[详细工作日志](docs/worklog/2026-12-04-2310-d1-d2-stop-diagnostics-selection.md)

## 2026-12-04：Direct DINO 离线对照与一次闭环失败

- 同一验证集（15 集、1,019 帧）：v1 动作正确 544/1,019，macro-F1 0.3697665；v2 正确 684/1,019，macro-F1 降至 0.3301250。两版 STOP 召回均为 0/13，负例误报分别为 2/1,006 和 5/1,006。v2 名义上仅更换动作类别权重，但训练脚本 SHA 不同，不能严格归因。
- 冻结 v1，仅改变 GRU 状态：reset16 与 carry_episode 的动作正确数分别为 543/1,019（0.5328754）和 571/1,019（0.5603533），macro-F1 为 0.3685450 和 0.3888863。阈值 0.5 下两者 STOP 召回均为 0/13，误报为 2/1,006 和 6/1,006，AUC 为 0.7228934 和 0.7300046，AP 为 0.060999 和 0.052241。该验证集参与过 v1 模型选择，不是独立泛化评测。
- task73 是 agent-88 实跑的 CF-SITL 单集：agent-89 逐步核对，agent-62 记录评估、动作、trace 和工作日志四份文件的 SHA。agent-90 后续运行没有启用新的可选 trace，不否定此前的记录。路线来自参与过模型选择的 collect_val。请求并完成 1/1 集，n_failed=0 指运行记录完整；任务成功 0/1。75/75 步耗尽：左转 38、右转 37，前进、STOP 和碰撞均为 0/75。NE 4.5768806356 m，OSR 0/1，SPL 0，nDTW 0.0891438935。这个有选择偏差的失败案例不能估计全路线成功率。
- 发布范围为可选 direct_dino 适配器、单路线隔离检查、运行入口和回归测试。系统 Python 缺少 PIL；切换到项目已有 3dgs-venv，在禁用 CUDA 下运行适配器、路线和集成测试，unittest 报告 41 次执行通过。未重训、未重跑完整 CF-SITL 或 GPU 评测，未上传权重、数据、媒体或工作归档。

[详细工作日志与原始证据摘要](docs/worklog/2026-12-04-1912-direct-v1-v2-memory-closure.md)

## 2026-12-04：固定发布说明入口

新增本页，并在 [CLAUDE.md](CLAUDE.md) 中登记维护方式。本次只改文档，未改代码、未训练。

## 2026-12-04：单阶段直接 VLN v1

冻结 DINO-B 离线验证：动作正确 544/1019，macro F1 0.3698；13 个应停样本均未命中，另有 2 次误停。没有实际 CF-SITL 闭环成功率或视频，全量门禁未完成。

源提交：db9bd8e33e62a6cbcae420f3f6dadcc9c54cb17a；[GitHub 镜像提交 2541d36efc535137c4a42275a785cee2a1f353b8](https://github.com/xu967/ALVLN/commit/2541d36efc535137c4a42275a785cee2a1f353b8)；[详细工作日志](docs/worklog/2026-12-04-1221-direct-v1.md)。
