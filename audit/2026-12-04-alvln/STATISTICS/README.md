# STATISTICS 索引

本目录是审计的机器可读事实源。所有数字都带来源；缺失值不填零。

| 文件 | 内容 | 来源/备注 |
|---|---|---|
| `dataset_scale.csv` | 数据集/划分的集数、帧/步数、角色、路径 | 盘点 + 实验配置 |
| `training_scale.json` | 直接训练/验证规模、STOP 正例、终态、SAGE 指令使用比例 | t5-640 / v1-v2 |
| `scan_all.json`、`scan_deep.json`、`scan_downloads.json` | 有界扫描的目录/文件统计 | 盘点扫描器；不跟符号链接 |
| `hashes.json`、`hashes_more.json` | 抽样 sha256 | 小样本；不碰封存 test |
| `stop_stats.json` | STOP 标签复算、半径敏感性、可观测性、v1/v2、task73 | STOP 专项 |
| `stop_label_scan.json` | t5-640/t5-full 的 STOP 字段扫描 | 只读 |
| `v1_stop_scores.json` | v1 13 正例/负例分数与阈值扫描 | `per_step.csv` 重算 |
| `goal_visibility_independent.json` | 13 正例的 bbox/FOV 独立复核 | 5×5×5 采样 |
| `goal_category_coverage.json` | 13 正例 goal 类别与训练 goal/labels 覆盖 | 840139/841012/841150 labels |
| `data_integrity.json` | 源 collect→640 的逐行标签/位姿/帧核验 | 90 集/8,941 行 |
| `terminal_examples.json` | 正常成功/预算/碰撞/task73 代表轨迹 | 只读；默认不发布 |
| `action_stats.json` | 动作枚举/UART、四数据集统计、75 步逐步、专家对照、replay 交叉核对 | action 专项 |
| `failure_track_index.json` | 1 条闭环失败 + 18 条采集终止 + 动作退化集 | action 专项 |
| `instruction_stats.json` | SAGE/t5-640/AerialVLN/Wanderland/t5-full 指令统计 | instruction 专项 |
| `model_facts.json` | 模型输入/记忆/训练事实 | model 专项 |
| `task73_memory_replay.json` | task73 75 帧 carry/reset16/reset_each 逐帧结果 | 主 Agent GPU 离线重放 |
| `task73_language_replay.json` | task73 75 帧 ×5 指令 | 主 Agent GPU 离线重放 |
| `task73_cpu_replay.json` | task73 75 帧 CPU float32 独立复核 | model 专项 |
| `openfly_evidence.json` | OpenFlyV2 论文/源码/配置 50 条证据 | 只读；不含源码包 |
| `t5_full_raw.json`、`t5_full_audit_recheck.json` | t5-full 非 test 统计、历史教师 v3 复算、audit 复核 | 只读；test 未读 |
| `t5_640_raw.json` | 源采集→640 重渲染 1:1、时间、STOP、动作、语言、采样 | 只读 |
| `reader_construction.json` | 训练读取器实际构造的 clip/张量/掩码；preprocess 对照 | CPU 只读 |
| `scale_comparison.json` | 原始规模 vs 训练采样规模 | 只读 |
| `alignment_anomaly_index.json`、`alignment_anomalies/` | 对齐异常索引（缺帧、SAFE+碰撞、frame_quality 过期等） | 只读 |
| `instruction_anomaly_index.json`、`instruction_prefix_stats.json` | 指令异常/模板前缀 | 只读 |
| `stop_positive_samples.jsonl`、`stop_episodes.jsonl` | STOP 正例/每集摘要 | 默认不发布（含轨迹/位姿） |
| `stop_steps.jsonl` | 90 集逐步 STOP 距离 | 17MB；默认不发布 |
