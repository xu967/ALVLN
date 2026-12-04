# ALVLN 训练历史（审计稿）

- 审计日期：2026-12-04
- 代码仓库：`/root/claude-code-backup-20261028/code/uav_rgb`，HEAD `7073ea1`（main）
- 范围：直接 DINO/VLN（v1、v2、overfit gate、memory ablation、task73 smoke、语言/记忆 replay）与 M3 重训（C++/s1_subgoal 线）。
- 约束：只读已有产物，未重训、未改权重、未占用共享 GPU；封存 test 未读取。
- 标注：**正式训练** = 产出可复用 checkpoint 的训练；**overfit gate** = 小样本拟合门槛；**离线评估** = 冻结权重的前向/评分；**单集 smoke** = 单个开发集闭环试跑；**数据准备** = 只重渲染不训练。

## 1. 数据来源与规模

### 1.1 640 重渲染批次

来源文件：`/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/batch_report.json` 与 `NOTES.md`。

| 项 | 数值 | 证据 |
| --- | ---: | --- |
| 输入集 | 90 集（train 75 + val 15） | `batch_report.json:59-79` |
| 成功/跳过/失败 | 90 / 0 / 0 | `batch_report.json:59-79` |
| 总帧数 | 8,941（train 7,922 + val 1,019） | `batch_report.json:82-84` |
| STOP 正例 | 72（train 59 + val 13） | `batch_report.json:86-92` |
| 源数据 | `exp-m3-retrain-20261202/s1_subgoal/collect_train|collect_val` | `batch_report.json:18-19` |
| 源相机 | 320x240 -> 640x640；fx=fy=554.256，cx=cy=320，HFOV 60 | `NOTES.md`；`batch_report.json` spot check |
| 重渲染耗时 | 989 s（train 882 s + val 107 s） | `batch_report.json` run_window |
| 深度 | 未输出（`SAVE_DEPTH=0`，manifest `depth_ref=null`） | `NOTES.md` |

训练集场景构成（观察，读取 75 个 manifest）：

| 场景 | 集数 | 帧数 | STOP 正例 | 长度 min/max |
| --- | ---: | ---: | ---: | ---: |
| sage3d_840139 | 25 | 3,680 | 21 | 17 / 246 |
| sage3d_841012 | 25 | 1,843 | 22 | 20 / 160 |
| sage3d_841150 | 25 | 2,399 | 16 | 10 / 160 |
| 合计 train | 75 | 7,922 | 59 | 10 / 246 |

验证集：`sage3d_839992`，15 集 / 1,019 帧 / 13 个 STOP 正例，长度 14–178（中位数 39）。来源：`t5-640-batch-20261204-0205/collect_val` 的 manifest 与 actions.jsonl。

### 1.2 数据边界

- 该 8,941 帧全部是教师/采集管线轨迹的重渲染，不是学生闭环轨迹；训练输入分布是教师状态分布（`batch_report.json:18-19`；M3 记录 `docs/experiments/2026-12-02-m3-retrain.md:26-38`）。
- 验证集 15 集（839992）同时参与过 v1 模型选择、v2 对照、memory ablation 和 task73 路线选择；它不是独立泛化集（`docs/worklog/2026-12-04-1912-direct-v1-v2-memory-closure.md:45,53,67`）。
- 封存 test（840818）未读取；本轮所有数字都不是 sealed test。

## 2. 直接 DINO/VLN 训练

### 2.1 v1 正式训练

| 项 | 值 | 证据 |
| --- | --- | --- |
| 运行目录 | `/root/rivermind-data/uav_rgb/exp-direct-dino-v1-20261204-025625` | 目录 |
| 类型 | 正式训练（train mode），非 overfit | `train_config.json:2-3,186-205` |
| 起止 | 2026-12-04 03:01–03:26（24.8 min） | `run_summary.json:33-37`；`DONE` |
| Git HEAD | `1d3b4a6651351f8862255e8d9562595abf44a494`，dirty_worktree=true | `train_config.json:165-166` |
| 代码 SHA-256 | direct_vln `688acc39...`；train_direct_vln `1d961b13...`；dino_encoder `50e899b6...` | `train_config.json:168-171` |
| 数据 | train 75 集 / 7,922 帧；val 15 集 / 1,019 帧；词表 300 | `train_config.json:89-128`；`run.log:2-4` |
| 采样 | clip_len=16，clip_stride=8，batch_clips=8，119 steps/epoch，947 clips | `train_config.json:189-196`；`run.log:9` |
| 损失 | 动作 CE，inverse 类权重 `[3.0555,0.0860,0.4476,0.4109]`；STOP BCE pos_weight=133.2712；stop_loss_weight=1.0 | `train_config.json:133-141` |
| 优化 | AdamW lr=2e-4，wd=0.01，grad_clip=1.0，bf16 autocast，seed=0，8 epochs 上限，patience=2，min_delta=1e-3，25 min 上限 | `train_config.json:189-196` |
| 实际轮次 | 6 epochs，best epoch=4，early_stop；总 1,488.64 s | `run_summary.json:33-37`；`curves.jsonl` |
| best.pt | `0cea7cf67e32b0f99e632964e0e05509944c6ea08ffe947a18f04190ffa705a0`，4,393,059 B | `run_summary.json:3-7`；本轮 SHA 复核 |
| last.pt | `d18a0d93dba26e7344f8198c7d49c93ef4b44cf800b9bb706e7e7aa33625a8ed` | `run_summary.json:9-12` |
| 验证动作 | 544/1,019 = 0.5338567；macro-F1 0.3697665 | `run_summary.json:14-16`；`val_metrics.json:23-27` |
| 验证 STOP | TP/FN/FP/TN = 0/13/2/1004；recall 0/13；AUC 0.7230463 | `run_summary.json:17-21`；`val_metrics.json:101-110` |
| 语言检查 | passed=true；50 对/5 帧；动作 argmax 改变 12/50=0.24 | `language_check.json` `summary` |
| GPU | RTX 4080 SUPER；启动空闲 19,784 MB；峰值 alloc 5,012.9 MB，reserved 9,230 MB | `run_summary.json:26-32`；`train_config.json:run` |

v1 的 `--allow-existing` 是因为目录里先放了 `overfit/`；正式训练参数没有传 `--action-weighting`，使用默认 inverse（`train_config.json:4-28,133-141`）。

### 2.2 v2 正式训练（名义单变量）

| 项 | 值 | 证据 |
| --- | --- | --- |
| 运行目录 | `/root/rivermind-data/uav_rgb/exp-direct-dino-sqrtinv-v2-20261204-155000` | 目录 |
| 类型 | 正式训练 | `train_config.json:3` |
| 起止 | 2026-12-04 15:50–16:12（20.2 min） | `run_summary.json:33-37`；`run.info` |
| Git HEAD | `1c9233a5c2c795a09357bbc5b8c20bc54b50dd43`，dirty_worktree=true | `train_config.json:194-195` |
| 代码 SHA-256 | direct_vln `688acc39...`；train_direct_vln `f6bbf592...`；dino_encoder `50e899b6...` | `train_config.json:197-200` |
| 数据 | 同 v1：75/7,922；15/1,019；词表 300 | `train_config.json:117-128` |
| 采样/优化 | 同 v1：clip16/stride8/batch8，lr2e-4，wd0.01，grad_clip1.0，8 epochs，patience2，25 min | `train_config.json` `args`/`planned` |
| 唯一显式配方差异 | `--action-weighting sqrt_inverse`；类权重 `[2.0863,0.3501,0.7985,0.7651]` | `train_config.json:46,65,161-167` |
| 实际轮次 | 6 epochs，best epoch=4，early_stop；1,212.95 s | `run_summary.json:33-37` |
| best.pt | `0a6629a9c8398b72ba1241bfaa9fa12ffac62297a526a6407a09994265e9abc7`，4,393,123 B | `run_summary.json:3-7`；本轮 SHA 复核 |
| last.pt | `3f01efd737f9956138c994a42893388a7d09c6966824c4e004946c2e9b57530f` | `run_summary.json:9-12` |
| 验证动作 | 684/1,019 = 0.6712463；macro-F1 0.3301250 | `run_summary.json:14-16`；`val_metrics.json:23-27` |
| 验证 STOP | TP/FN/FP/TN = 0/13/5/1001；recall 0/13；AUC 0.7069124 | `run_summary.json:17-21` |
| 语言检查 | passed=true；50 对/5 帧；动作 argmax 改变 0/50 | `language_check.json` `summary` |
| overfit gate | 目录内未发现 `overfit/`；v2 只跑了 train mode | 目录 listing；`train_config.json` |

v2 的第一次尝试 `exp-direct-dino-sqrtinv-v2-20261204-152900` 因输出目录已存在且非空而退出，`run.log` 只有一行拒绝信息；正式结果是 155000 目录（`exp-direct-dino-sqrtinv-v2-20261204-152900/run.log`）。

### 2.3 逐 epoch 曲线（`curves.jsonl`）

| epoch | v1 train loss | v1 val acc | v1 val macro-F1 | v1 STOP AUC | v2 train loss | v2 val acc | v2 val macro-F1 | v2 STOP AUC |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.2455 | 0.6595 | 0.2530 | 0.7044 | 2.1058 | 0.6801 | 0.2228 | 0.7019 |
| 2 | 1.8981 | 0.5201 | 0.3073 | 0.7441 | 1.7904 | 0.6595 | 0.2894 | 0.7212 |
| 3 | 1.6787 | 0.4769 | 0.2995 | 0.6438 | 1.5714 | 0.6487 | 0.3226 | 0.6669 |
| 4 | 1.5270 | 0.5339 | **0.3698** | 0.7230 | 1.3954 | 0.6712 | **0.3301** | 0.7069 |
| 5 | 1.2547 | 0.4975 | 0.3018 | 0.6681 | 1.1624 | 0.6683 | 0.2962 | 0.6069 |
| 6 | 1.1395 | 0.5584 | 0.3125 | 0.5862 | 1.0441 | 0.5623 | 0.2789 | 0.5454 |

观察：两次训练 train loss 都单调下降；v1/v2 的 best 都由 val macro-F1 选在第 4 epoch。v2 的 train accuracy 升到 0.7241（epoch 6），但 val accuracy 在 epoch 6 掉到 0.5623、STOP AUC 掉到 0.5454；这是早停/选模的依据，不代表泛化。来源：两个实验目录的 `curves.jsonl`。

### 2.4 v1/v2 名义单变量对比的实际差异

**名义上**：同一数据、同一 seed=0、同一 split、同一模型/config、同一训练超参；只有动作类别权重从 inverse 改为 sqrt_inverse。  
**实际上**：

1. 两次训练的 **trainer 代码 SHA 不同**：v1 `1d961b13275dea2de25e2ecc3b005021789e4c9bbdcdf91480c715d36df5e2f4`，v2 `f6bbf5926d5deb3b1337dac3b72ec162e40c259a68210df3a8e95d7a40afe186`（各自 `train_config.json` 的 `code_sha256`）。
2. **v1 的 trainer 源码没有保存在 Git 里**：`git show db9bd8e:proto/train_direct_vln.py`、`git show 7073ea1:...`、`HEAD:...` 的 SHA 都是 `f6bbf5...`；release mirror 也是 `f6bbf5...`。因此只能确认“不同”，不能逐行列出差异。
3. v1 的 `train_config.json` **没有 `action_weighting` 字段**，`args` 里也没有 `--action-weighting`；v2 有该字段并记录了 `sqrt_inverse`（v1 `train_config.json:133-141` vs v2 `:65,161`）。这说明 v1 trainer 至少没有把该开关写进配置；最少的必要代码差异是“增加 action-weighting 开关及其记录/实现”，但不能排除其它未保存改动。
4. 两次都在 dirty worktree 上跑，HEAD 不同（v1 1d3b4a6，v2 1c9233a）；v1 训练时 HEAD 早于 v1 发布提交 db9bd8e。
5. v1 在训练前跑过小样本 overfit gate 且未通过（见 §3），v2 没有 overfit gate。

**结果（描述性，不是因果）**：v2 相对 v1 动作正确 +140/1,019（+13.74 pp），但 macro-F1 −0.0396415；SAFE_NEUTRAL 从 3/13 降到 0/13；STOP recall 仍 0/13，FP 从 2/1,006 增到 5/1,006，AUC 0.7230→0.7069。accuracy 上升主要来自多数类 FORWARD（v2 预测 845 次 FORWARD，TP 622；v1 预测 560 次，TP 431），而 YAW_LEFT/RIGHT 的 TP 分别从 53/57 降到 27/35。  
**结论**：不能把 v1/v2 差异严格归因于 `sqrt_inverse`；代码快照不同、单 seed、同一验证集参与过选择、无独立 test。只能作为“动作加权的一次探索性对照”。

## 3. Overfit gate（直接 DINO）

四个小样本 run 都在 `exp-direct-dino-v1-*` 下，使用 4 个训练集 episode（`sage3d_841012/tr_9_19,tr_15_12,tr_3_3,tr_29_16`，173 帧，含 4 个 STOP 正例），100 steps。

| 目录 | batch | plain loss 相对下降 | final action acc | STOP AUC | 门槛结果 |
| --- | ---: | ---: | ---: | ---: | --- |
| `exp-direct-dino-v1-20261204-024727/overfit` | 4 | −0.4703（变差） | 0.7283 | 0.8225 | 未通过（loss 未降一半） |
| `exp-direct-dino-v1-20261204-025019/overfit` | 4 | 0.6454 | 0.7341 | 0.7574 | 未通过（acc/STOP AUC） |
| `exp-direct-dino-v1-20261204-025231/overfit` | 8 | 0.8119 | 0.9191 | 0.7604 | 未通过（STOP AUC < 0.8） |
| `exp-direct-dino-v1-20261204-025625/overfit` | 8 | 0.8469 | **0.8959538** | **1.0000** | **未通过（acc < 0.90）** |

证据：各目录 `overfit/metrics.json`、`overfit/run_summary.json`、`overfit.log`；025625 的 `metrics.json:17-18,46-47,284-291`。  
**观察**：v1 最终 overfit gate 的 `passed=false`，唯一未达标项是 action accuracy 0.8959538 < 0.90（差 0.00405）；STOP AUC=1.0、plain loss 相对下降 0.8469。  
**推断/流程事实**：该 gate 失败后 v1 正式训练仍然启动并完成；v2 没有 overfit gate。历史记录也写明“v1 小样本 overfit gate 未通过，任务交接记 rc=4”（`progress.md:397`；worklog 第 25 行）。

## 4. 冻结 v1 的离线 memory ablation（不是训练）

- 目录：`/root/rivermind-data/uav_rgb/exp-memory-ablation-v1-best-20261204-182700`
- 类型：离线评估，`no_training=true`，冻结 v1 best.pt `0cea7cf6...`；15 集 / 1,019 帧；阈值 0.5；未拟合阈值（`config.json:70-81`；`results.json`）。
- 代码/HEAD：`source_git_head=1c9233a...`，`source_worktree_dirty=true`（`config.json:5-6`）。
- 评估脚本：`evaluate_memory_ablation.py`；DINO 特征每帧只算一次，按 episode 顺序缓存；两臂共享特征；无 padding/future/episode mixing（`config.json:72-76`；脚本 63-77 行）。
- 两臂实现：
  - `reset16`：每 16 帧 `h=model.reset_hidden(1)`，GRU 只跑当前 chunk；
  - `carry_episode`：每个 episode 只在开头 `h=model.reset_hidden(1)`，GRU 跑完整 episode；不同 episode 之间仍重置。
  - 脚本 `evaluate_memory_ablation.py:88-96`。
- 结果与详细分析见 `MEMORY_ARCHITECTURE_ANALYSIS.md`。摘要：
  - reset16 543/1,019（0.5328754），macro-F1 0.3685450；
  - carry_episode 571/1,019（0.5603533），macro-F1 0.3888863；
  - STOP 两臂均 TP 0/13，FP 2 vs 6（负例 1,006），AUC 0.7228934 vs 0.7300046，AP 0.060999 vs 0.052241。
- 历史参考：同一 `results.json` 嵌入 v1 历史 reset16 544/1,019（0.5338567），本次 543/1,019；差 1 帧的边界见 memory 文档。

## 5. task73 单集闭环 smoke（直接 DINO）

| 项 | 值 | 证据 |
| --- | --- | --- |
| 运行目录 | `/root/rivermind-data/uav_rgb/task73-v1-cfsitl-Yqw7XH` | 目录 |
| 类型 | 单集 CF-SITL 闭环 smoke | `WORKLOG.md` |
| checkpoint | v1 best.pt `0cea7cf6...` | `WORKLOG.md` |
| 路线 | 本地 fixture `sage3d_839992/tr_1_0`；canonical source 为 route index 5 / instruction 1（`tr_1/1`），见 §7 | `episode_manifest.json`；fixture proof |
| 指令 | `Please bring the book from the shelf over to the section illuminated by track lighting.` | manifest |
| 步数 | 75/75，预算耗尽；无碰撞、无 STOP | `episodes.jsonl`；`actions.jsonl` |
| 动作 | YAW_LEFT 38/75，YAW_RIGHT 37/75，FORWARD 0/75，SAFE 0/75；切换 40 次 | `episodes.jsonl`；本轮复核 |
| 轨迹 | path 0.5485 m；NE 4.5768806356 m；nDTW 0.0891438935；SPL 0；SR 0/1 | `episodes.jsonl`；`vln_eval.json` |
| 选择偏差 | 路线取自 collect_val 且参与过 v1 模型选择；仅 smoke，不是泛化证据 | `WORKLOG.md`；`direct_dino_route.py:16`；worklog 第 53 行 |

**观察**：这是 `n=1` 的失败 smoke，不是多集成功率；`n_failed=0` 只表示运行记录完整。  
**推断**：75 步中持续左右偏航、零前进、零 STOP，说明该策略在该状态下动作分布已经塌缩；不能仅归因于记忆（见 memory 文档的 reset/carry replay）。

## 6. 直接 DINO 相关的离线 replay（不是训练）

| 实验 | 类型 | 数据/检查点 | 关键结果 | 证据 |
| --- | --- | --- | --- | --- |
| task73 memory replay（GPU） | 离线，冻结 v1 | task73 75 张保存帧；`0cea7cf6...` | carry 75/75 匹配实际；reset16 71/75；reset_each 65/75；三者 FORWARD 均 0；carry stop_max 0.0301 | `audit-.../STATISTICS/task73_memory_replay.json`；`scripts/replay_task73_memory.py` |
| task73 language replay（GPU） | 离线，冻结 v1 | 同一 75 帧，5 种指令 | 五种文本下 FORWARD 均 0；stop 文本 stop_max 0.162；right 文本 75/75 右转 | `audit-.../STATISTICS/task73_language_replay.json`；`scripts/replay_task73_language.py` |
| task73 CPU replay（本轮） | 离线，CPU float32 | 同一 75 帧；3 模式 | carry 73/75；reset16 70/75；reset_each 65/75；三者 FWD/SAFE 均 0；261.15 s | `scripts/cpu_task73_replay.py`；`STATISTICS/task73_cpu_replay.json` |
| task65 预修复快照 | 代码快照，不是实验 | `run_vln.pre-repair.bfeee1ca.py`；`direct_dino_route.pre-route-fix.current.py` | 早于 route-isolation 修复的版本；无训练/指标 | `exp-direct-dino-task65-20261204/` |
| task78 CPU/mock | mock 检查 | 32 calls / 23 independent cases | 不是 GPU/真实仿真证据；无实验日志路径 | `progress.md:388`；worklog 第 53 行 |

说明：task73 的 `direct_dino_trace.jsonl` 字段是 `step/kind/action_name/action_code/stop_requested/latency_ms/reason`，字段与**预修复快照** `DirectDinoEpisodePolicy` 记录的结果级 trace 一致（`exp-direct-dino-task65-20261204/run_vln.pre-repair.bfeee1ca.py:110-124,669-670`），不含 hidden/RGB 统计；当前版本的 `DirectDinoAdapter._record_trace` 才会记录 hidden hash/图像统计（`proto/direct_dino_adapter.py:96-126`）。task73 没有启用当前详细 trace，所以它的 trace 不能直接证明 hidden 连续；hidden 连续性由 carry replay 75/75 与代码路径共同支持。

## 7. task73 元数据 remap：`tr_1/0` 与 `tr_1/1`

**观察**：

- task73 目录/`episodes.jsonl` 的本地 key 是 `sage3d_839992/tr_1/0`，route_index=0，instruction_index=0，文本是书架取书指令（`task73.../episode/episodes.jsonl`；`episode_manifest.json` `vln.key="sage3d_839992/tr_1/0"`）。
- 同一 fixture 的 `direct_dino_isolation` proof 记录 canonical source：`source_route_index=5`、`source_route_name="tr_1"`、`source_instruction_index=1`、`episode_key="sage3d_839992/tr_1/1"`，源场景 SHA 与 episode manifest SHA 均已校验（`exp-m3-retrain.../collect_val/direct-dino-fixtures/task65-tr1-canonical-20261204-1643.scene.json`；`proto/direct_dino_route.py:42-158`）。
- WORKLOG 也写明：canonical source key `tr_1/1` 的 route index 5/instruction 1 被 remap 到 isolated pool 的 0/0（`task73.../WORKLOG.md` 第 3 行；worklog 第 51 行）。

**解释（推断但由 proof 支撑）**：这是**两个 ID 命名空间**，不是数据错位：

1. canonical SAGE 源场景里，这条路线是 route 5、instruction 1，源 episode key 是 `tr_1/1`；
2. 隔离 fixture 只保留这一条 route/instruction，重新编号为本地 0/0，因此本地目录是 `tr_1_0`，本地 manifest/episodes key 是 `tr_1/0`；
3. `direct_dino_route.py` 在构建/校验 fixture 时同时保存 source indices 与 source hashes，并检查 instruction 文本、spawn、waypoint、max_steps、collision 配置与源一致；文本、场景、几何都未变（`proto/direct_dino_route.py:111-157`；fixture proof）。

**边界**：下游若用 key 做 join，必须知道 `tr_1/0` 是 fixture 本地 key，`tr_1/1` 是 canonical source key；不能把两者当成同一 key 的两个样本，也不能把 `tr_1_0` 目录名当成源路线编号。当前 task73 产物没有在 `episode_manifest.json` 里重复写 source indices（只写在 fixture proof/WORKLOG），所以脱离 fixture 单看 manifest 会产生“key 对不上”的假象。

## 8. M3 重训（C++/s1_subgoal 线，非 DirectVLN）

### 8.1 配置与数据

| 项 | 值 | 证据 |
| --- | --- | --- |
| 运行目录 | `/root/rivermind-data/uav_rgb/exp-m3-retrain-20261202` | 目录 |
| 类型 | 正式训练（r0 + DAgger），C++ 学生线 | `run_config.json`；`summary.json` |
| 时间 | 2026-12-02 10:17–11:19（62 min） | `DONE`；`docs/experiments/2026-12-02-m3-retrain.md:3` |
| 代码 | `source_git=577795dd1031dd942d3d7b9c23f59b33b6ad363f` | `run_r0/config.json`；`run_dagger/config.json` |
| 数据 | 教师 75 集/7,922 步；DAgger 45 集/4,935 步；val 15 集（839992，选模） | 文档表；`run_config.json` |
| 数据集 SHA | r0 `e88644446af58095c85f7dd1de729dc2cef6fe36ef2ae458ff3b126511acf1fc`；dagger `2d3cee66cfbc36fdcc8355b55ed4a41f4ca22aacf1ec4c183ba5d557c7f9e13f` | 两个 `config.json` |
| 训练 | r0 15 epochs，dagger 25 epochs；batch 32，lr 1e-3 余弦；class_weights 1.0/0.75/1.35/1.35；two_frame=true，prev_action=false，vln_nav=true，stop_head=true，depth_aux=true，augment=all | `run_r0/config.json`；`run_dagger/config.json`；文档第 28 行 |
| 样本数 | r0 118,740；dagger 321,000 | `metrics.jsonl`；文档第 44-47 行 |
| best checkpoint | `s1_subgoal/run_dagger/ckpt_best.bin`，SHA-256 `b08aff08f2404bba979a18829fae6f78b4f15ca96a9b0dc047e1b45592dc733e`，549,953 B | 本轮 SHA 复核；`summary.json` |
| r0 checkpoint | `run_r0/ckpt_best.bin`，SHA-256 `6d8dc9df69f6b052949f3f97e069da02594c48818c51603ef7095a8c0f001b86` | 本轮 SHA 复核 |

### 8.2 指标

| 阶段 | dev acc | macro-F1 | balanced acc | 证据 |
| --- | ---: | ---: | ---: | --- |
| r0（教师） | 0.8096 | 0.7684 | 0.7331 | `docs/experiments/2026-12-02-m3-retrain.md:44-47` |
| dagger（教师+DAgger） | 0.7949 | 0.7566 | 0.7244 | 同上 |

内置留出闭环（`test_Instruction_Unseen` + `test_Scene_Unseen`，各 5 集，n=10）：

| 臂 | SR | 撞墙率 | 停率 |
| --- | ---: | ---: | ---: |
| 学生 + A* 子目标方位 | 0.6 | 0.2 | 0.7 |
| 学生蒙眼 RGB | 0.8 | 0.2 | 0.8 |
| 学生无方位 | 0.0 | 0.1 | 0.0 |
| 教师 | 0.6 | 0.1 | 0.6 |

证据：`summary.json` `s1_subgoal.heldout_eval`；文档第 51-62 行。文档明确说 n=10 噪声压过信号，只能证明流程跑通，不能说明学生好坏。

开发集验收（三种子均值，`exp-m3-dev-20261202`，只飞三臂）：

| 臂 | fresh (60) | seen_test (13) | unseen (21) |
| --- | ---: | ---: | ---: |
| 定位罗盘旧 | 0.500 | 0.436 | 0.302 |
| 定位罗盘新 | **0.444** | **0.436** | **0.254** |
| 教师旧 | 0.883 | 0.923 | 0.810 |
| 教师新 | 0.861 | 0.744 | 0.667 |
| 真值方位旧 | 0.778 | 0.872 | 0.540 |
| 真值方位新 | 0.717 | 0.872 | 0.587 |

证据：`docs/experiments/2026-12-02-m3-retrain.md:68-77`；`progress.md` 2026-12-02 15:05 节。结论：E3 动作契约导致全线退步，当前参数不采纳；教师也退步，退步集中在停率而非避障。

### 8.3 与 DirectVLN 的可比性

- M3 重训是 C++ 学生线（`train.py s1_subgoal`，两帧输入、vln_nav 条件、depth_aux），不是 DirectVLN 的 GRU + DINO 架构；`text_dim=0`，不含 DirectVLN 的语言编码器/跨注意力。
- 数据、动作契约（E3 0.7 m/s² / 4.8 rad/s² / 迟滞 0.03）、指标（闭环 SR/SPL/停率）与 DirectVLN 的离线单步指标不同口径。
- 因此 M3 的 0.444/0.436/0.254 不能拿来评价 DirectVLN；它只能作为“同一项目另一条线的训练历史”。

## 9. 训练历史总表

| 实验 | 类型 | 日期 | 数据/分母 | checkpoint | 关键指标 | 结论/用途 |
| --- | --- | --- | --- | --- | --- | --- |
| t5-640 重渲染 | 数据准备 | 2026-12-04 02:05–02:21 | 90 集 / 8,941 帧 | 无 | 90/90 成功；72 STOP | 训练/验证数据根 |
| direct v1 overfit ×4 | overfit gate | 2026-12-04 02:47–03:00 | 4 集 / 173 帧，100 steps | 各 `overfit/checkpoint.pt` | 025625: acc 0.89595，STOP AUC 1.0，passed=false | 门槛未过；训练仍启动 |
| direct v1 train | 正式训练 | 2026-12-04 03:01–03:26 | 75/7,922；15/1,019 | best `0cea7cf6...`；last `d18a0d93...` | 544/1,019；macro-F1 0.36977；STOP 0/13 | v1 基线 |
| direct v2 train | 正式训练 | 2026-12-04 15:50–16:12 | 同 v1 | best `0a6629a9...`；last `3f01efd7...` | 684/1,019；macro-F1 0.33013；STOP 0/13 | 名义单变量探索；无 overfit gate |
| memory ablation | 离线评估 | 2026-12-04 18:29–18:30 | 15/1,019 | 冻结 v1 `0cea7cf6...` | reset16 543；carry 571；STOP 0/13 两臂 | 记忆状态对照，非训练 |
| task73 smoke | 单集闭环 smoke | 2026-12-04 18:37–18:38 | 1 集 / 75 步 | v1 `0cea7cf6...` | SR 0/1；FWD 0；STOP 0；ne 4.5769 | 失败诊断，选择偏差 |
| task73 memory replay | 离线 replay | 2026-12-04 21:50 | 75 帧 | v1 `0cea7cf6...` | carry 75/75；reset16 71/75；reset_each 65/75 | 记忆不是该集振荡的必要条件 |
| task73 language replay | 离线 replay | 2026-12-04 21:51 | 75 帧 × 5 文本 | v1 `0cea7cf6...` | FWD 0；stop_max 0.162 | 语言不能救动作塌缩 |
| task73 CPU replay（本轮） | 离线 replay | 2026-12-04 | 75 帧 × 3 模式 | v1 `0cea7cf6...` | carry 73/75；reset16 70/75；reset_each 65/75；三者 FWD/SAFE 均 0 | 独立定性核对 |
| M3 retrain r0+dagger | 正式训练（另一条线） | 2026-12-02 10:17–11:19 | 75/7,922 + 45/4,935；val 15 | `b08aff08...` | dev acc 0.8096/0.7949；macro-F1 0.7684/0.7566 | C++ 学生线；E3 验收退步 |
| M3 dev eval | 闭环验收（另一条线） | 2026-12-02 | fresh 60 / seen 13 / unseen 21；三种子 | 上述 best | locator 0.444/0.436/0.254 | 不采纳当前动作契约 |

## 10. checkpoint 清单

| 文件 | 大小 | SHA-256 | 说明 |
| --- | ---: | --- | --- |
| `exp-direct-dino-v1-20261204-025625/best.pt` | 4,393,059 B | `0cea7cf67e32b0f99e632964e0e05509944c6ea08ffe947a18f04190ffa705a0` | v1 best，epoch 4 |
| `exp-direct-dino-v1-20261204-025625/last.pt` | 4,393,059 B | `d18a0d93dba26e7344f8198c7d49c93ef4b44cf800b9bb706e7e7aa33625a8ed` | v1 last，epoch 6 |
| `exp-direct-dino-v1-20261204-025625/overfit/checkpoint.pt` | 4,392,501 B | `7c25e4d61519f234ab4649c96e7a72565067cf11f4401bbd90bdcf4a115166f7` | v1 overfit gate（未通过） |
| `exp-direct-dino-sqrtinv-v2-20261204-155000/best.pt` | 4,393,123 B | `0a6629a9c8398b72ba1241bfaa9fa12ffac62297a526a6407a09994265e9abc7` | v2 best，epoch 4 |
| `exp-direct-dino-sqrtinv-v2-20261204-155000/last.pt` | 4,393,123 B | `3f01efd737f9956138c994a42893388a7d09c6966824c4e004946c2e9b57530f` | v2 last，epoch 6 |
| `exp-m3-retrain-20261202/s1_subgoal/run_dagger/ckpt_best.bin` | 549,953 B | `b08aff08f2404bba979a18829fae6f78b4f15ca96a9b0dc047e1b45592dc733e` | M3 best（C++ 线） |
| `exp-m3-retrain-20261202/s1_subgoal/run_r0/ckpt_best.bin` | — | `6d8dc9df69f6b052949f3f97e069da02594c48818c51603ef7095a8c0f001b86` | M3 r0（C++ 线） |

DirectVLN checkpoint 的 student state_dict 有 29 个张量、1,094,149 个参数；DINO 85,660,416 参数不在 state_dict 内。v1 与 v2 的 29 个张量全部数值不同（独立训练），但键名/形状/config/vocab/DINO 元信息完全一致（本轮 CPU 加载核对）。

## 11. 不可比与缺失

1. **v1/v2 不是严格单变量**：trainer SHA 不同，v1 源码未保存；只能做描述性对照。
2. **验证集参与过模型选择**：v1/v2/memory/task73 共用 839992 的 15 集；没有独立 test/holdout 闭环分母。
3. **overfit gate 未通过仍训练**：v1 的正式训练在 gate 失败后启动；v2 没有 gate。
4. **没有逐帧历史预测**：v1 `val_metrics.json` 只有汇总混淆矩阵；memory 543 vs 544 的具体帧无法从现有产物定位。
5. **task73 是 n=1 且有选择偏差**：不能推导总体 SR/SPL/安全性。
6. **M3 与 DirectVLN 不同线/不同口径**：不能横向比较模型好坏。
7. **封存 test 未读**：本文件没有任何 sealed test 数字。
