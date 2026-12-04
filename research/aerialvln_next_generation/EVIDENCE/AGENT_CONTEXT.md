# 共享事实底稿（主 Agent 核验，供并行 Agent 引用）

日期：2026-12-05。工作树：`/root/rivermind-data/scratch_audit/nextgen/repo_next`（分支 `research/aerialvln-next-generation-20261205`，基于 `origin/main` `49393fb`）。

## 0. 写作纪律

- 只写能从本地文件、官方源码、论文原文复算/复核的事实。每条关键结论后面给证据：本地绝对路径 + 行号，或 URL + 版本/commit/页码。
- 区分 **观察（Observed）** 与 **推断（Inferred）**。推断必须写明依据和反例风险。
- 不修改原始数据，不训练，不跑大规模下载，不读取封存 test 的逐样本内容用于调参。AerialVLN `test.json` 只允许记录聚合计数/大小；本任务已为版本核查读取其 episode 元数据（无 actions/goals），不得把 test 样本用于模型选择。
- 数值必须带分母、数据版本、split、评估协议。不同版本/不同成功判定/不同传感器输入的 SR 不得直接排名。
- 不编造论文页码、公式号、类名、函数名。找不到就写“未找到/未公开”。

## 1. 本地 AerialVLN 注解的版本结论（已核验）

本地路径：`/root/rivermind-data/uav_rgb/downloads/AerialVLN/`
- `train.json` 303,722,815 B
- `val_seen.json` 37,588,493 B
- `val_unseen.json` 48,982,587 B
- `test.json` 3,548,819 B
- `train_vocab.txt` 89,101 B
- `manifest.json` 记录 HF 镜像 `LeonMiao/AerialVLN` revision `07e42576f569d8e58d006ce1384734c5f34c6103`，以及官方 LFS sha256。

这四个文件的大小与 HF `LeonMiao/AerialVLN` 的 `main` 文件树逐字节一致；`val_seen.json` 的 sha256 已与 manifest 的 `183f8cea...f107d6` 对齐（前次审计）。因此本地是 **原始 AerialVLN（ICCV 2023）**，不是 AerialVLN-S，也不是任一 Verified 版本。不能用文件夹名判断，需在报告中给出大小/哈希/字段证据。

原始 AerialVLN 字段（每 episode）：
`episode_id, trajectory_id, scene_id, start_position, start_rotation, instruction, goals, reference_path, actions`。
`instruction` 是 Python dict 的字符串形式，含 `instruction_text`；`goals` 是 list 字符串；`actions` 是整数 list 字符串。
`test.json` 只有 `episode_id, trajectory_id, scene_id, start_position, start_rotation, instruction`，**没有 goals/actions/reference_path**。

### 1.1 四个版本的实测规模（本次脚本重算）

| 版本 | split | episodes | unique trajectory_id | scenes | action steps | 说明 |
|---|---|---:|---:|---:|---:|---|
| AerialVLN | train | 16,386 | 7,326 | 17 | 3,162,458 | 官方表 16,380/5,460 paths；差异待解释（trajectory_id 不等于论文 path 计数，需用 reference_path 去重复核） |
| AerialVLN | val_seen | 1,818 | 1,154 | 16 | 394,540 | 官方表 1,818/606 paths |
| AerialVLN | val_unseen | 2,310 | 942 | 8 | 515,381 | 官方表 2,310/770 paths |
| AerialVLN | test | 4,830 | 2,321 | 8 | — | 官方表 4,830/1,610 paths；无标签 |
| AerialVLN-S | train | 10,113 | 4,406 | 12 | 1,171,047 | 官方表 10,113/3,371 paths |
| AerialVLN-S | val_seen | 333 | 320 | 8（属 12 seen） | 32,699 | 官方表 333/111 paths |
| AerialVLN-S | val_unseen | 531 | 197 | 5 | 57,220 | 官方表 531/177 paths |
| AerialVLN-S | test | 770 | 336 | 5 | — | 论文表写 771，HF 文件实测 770；需在报告中标注 |
| AerialVLN-Verified | train | 16,273 | 7,310 | 17 | 3,119,347 | 相对原始少 113 集 |
| AerialVLN-Verified | val_seen | 1,802 | 1,144 | 16 | 388,086 | 少 16 集 |
| AerialVLN-Verified | val_unseen | 2,306 | 942 | 8 | 513,417 | 少 4 集 |
| AerialVLN-Verified | test | 4,807 | 2,311 | 8 | — | 少 23 集 |
| AerialVLN-S-Verified | train | 10,064 | 4,395 | 12 | 1,157,437 | 相对 S 少 49 集 |
| AerialVLN-S-Verified | val_seen | 332 | 319 | 8 | 32,460 | 少 1 集 |
| AerialVLN-S-Verified | val_unseen | 530 | 197 | 5 | 56,651 | 少 1 集 |
| AerialVLN-S-Verified | test | 766 | 333 | 5 | — | 少 4 集 |

### 1.2 版本关系（已复核）

- `AerialVLN-S` 不是原始数据的简单子集/重命名。11,747 个 S episode 中 11,745 个能按 `episode_id` 在原始四 split 中找到，2 个是 S 新增 ID。
- S 的 split 相对原始 split 做了重排：S train 9,941 ← 原 train，172 ← 原 val_seen；S val_seen 327 ← 原 train，6 ← 原 val_seen；S val_unseen 176 ← 原 val_unseen，354 ← 原 test；S test 217 ← 原 val_unseen，552 ← 原 test。
- 对共享 episode_id，S 与原始 `instruction/actions/scene_id/trajectory_id/goals` **逐字相同**（train 9,941/9,941 全同；val_seen 6/6 全同；val_unseen 176/176 全同）。所以 S 是“按小场景路径重新划分的独立 benchmark”，不是改写轨迹的版本。
- 原始 train 动作值出现 `8`（84 次）和 `9`（120 次），共 204 个非法动作；S 与 Verified 中 8/9 均为 0。原始 train 有 9 条仅含 STOP 的轨迹；S train 有 6 条；Verified 两版均为 0。
- `AerialVLN-Verified` 保留了原始 episode_id 的子集（train 16,273/16,386，val_seen 1,802/1,818，val_unseen 2,306/2,310），但大量 instruction 与 actions 被修改：train 中 13,106/16,273 条 instruction 文本不同，6,913/16,273 条动作序列不同；val_seen 1,534/1,802 instruction 不同，954/1,802 动作不同。不是只删样本。
- `AerialVLN-S-Verified` 以 S 为基底：train 10,064/10,113 保留，8,044 条 instruction 改动，4,454 条动作改动。用例：把 `youre` 改为 `you're`、补标点、改 `walk way`→`walkway`；也有动作序列长度变化。
- **重要**：S 的 val_unseen 含 354 条原始 test episode，S test 含 552 条原始 test episode + 217 条原始 val_unseen。若用原始 test 做任何选择/预训练，再评 S val_unseen，会构成跨版本泄漏。报告必须写清楚。

### 1.3 官方 AerialVLN-S 的定义（ICCV 2023 论文原文）

论文 PDF 本地：`/root/rivermind-data/scratch_audit/nextgen/AerialVLN_ICCV2023.pdf`；文本：`.../AerialVLN_ICCV2023.txt`。
原文（Table 3 附近）：
- “we also present a variant for small scenes, AerialVLN-S. It preserves the same split, but it has 17 scenes with a smaller scale and evenly-distributed path length, which results in a shorter path length (average path length reduces 51.5%) and shorter instruction length. In AerialVLN-S setting, the agent can sometimes even observe the goal at starting point.”
- Table 3：AerialVLN train 17 scenes/5,460 paths/16,380 instr；val seen 17/606/1,818；val unseen 8/770/2,310；test 8/1,610/4,830。AerialVLN-S train 12/3,371/10,113；val seen 12/111/333；val unseen 5/177/531；test 5/257/771。
- 成功判定（§6.1）：agent stops within **20 meters** of destination；OSR 为轨迹任一点距目标 <20 m；NE 为 stop 位置到目标距离；SDTW 为按归一化 DTW 加权的成功率。
- 动作空间（官方 AirVLN `airsim_plugin/airsim_settings.py:17-25`）：0 STOP，1 MOVE_FORWARD，2 TURN_LEFT，3 TURN_RIGHT，4 GO_UP，5 GO_DOWN，6 MOVE_LEFT，7 MOVE_RIGHT；步长 `FORWARD_STEP_SIZE=5`，`UP_DOWN_STEP_SIZE=2`，`LEFT_RIGHT_STEP_SIZE=5`，`TURN_ANGLE=15`（度）。
- 官方源码本地：`/root/rivermind-data/scratch_audit/nextgen/AirVLN`（shallow clone）。

### 1.4 论文与代码研究的关键线索

- AeroAct（arXiv 2512.08639，TCSVT 2026）使用 **AerialVLN-S**，输入 **单目 RGB + 语言**，不用深度/位姿；把导航建模为 next-token prediction；动作合并（连续相同动作，最大 3 步）+ keyframe 采样（K=8，保留首帧与当前帧）；辅助任务：空间感知（spatial VQA/Open3DVQA）与轨迹推理（人工标注 sub-trajectory summary），λ_sp=1.0，λ_tr=0.5。代码：`/root/rivermind-data/scratch_audit/nextgen/AeroAct`。论文文本：`.../AeroAct.txt`。
- AeroAct 报告 AerialVLN-S seen NE 79.6/SR 11.4/OSR 37.7/SDTW 6.3；unseen NE 95.8/SR 8.1/OSR 28.9/SDTW 2.2（README Table 1；需以论文 Table II 核对页码/协议）。
- 官方评估代码路径与成功条件需在 `AirVLN/src/vlnce_src/env.py`、`utils/env_utils.py`、`src/vlnce_src/eval.py` 中核对；当前项目仿真评估在 `uav_rgb/sim/3dgs/eval_3dgs.py`、`run_vln.py`、`tools/eval_*`。

## 2. GeoECPT 本地数据（待 Agent C 复核）

- 根：`/root/rivermind-data/geoecpt_vln/`
- `compact_rgbd/`：1,886 个 `.npz`，按 `env_*` 分目录；总 6.5 GiB。每个 NPZ 键：`meta_json, poses, actions, rgb_jpeg, depth_zlib`。
- `meta_json` 示例：`{"schema":"geoecpt.compact_traj.v1","trajectory_id":"...","scene_id":1,"num_frames":257,"depth_mode":"vis","depth_grid_hw":[64,64],"jpeg_quality":85}`。
- `poses` 形状 (T,7) float32；`actions` (T,) uint8；`rgb_jpeg` (T,) object（JPEG bytes）；`depth_zlib` 压缩深度。
- `collect_m1_strat20/manifest.json`：`geoecpt.aerialvln_manifest.v1`，20% 分层抽样，1,886 条轨迹 / 4,104 episodes；train 1,464 traj/3,255 ep/297,907 frames；val_seen 234/377/45,547；val_unseen 188/472/41,268。
- `collect_m1_strat20/summary.json`：该次采集 `total_collected=0, total_skipped=1886`，是 no-op；compact_rgbd 早于它。
- `frozen_benchmark_v1.json`：train_unique_bc_trajs 1464，train_bc_episodes 3255，dagger 498×2，total_train_episodes 4251；val_seen cal 111 / eval 123 unique trajs；val_unseen 188 unique trajs。
- `features_r50_bert_strat20/summary.json`：1,886 traj，1,878 extracted，382,525 frames，23.58 GB 特征。
- `dagger_m15_strat20`：2 rounds × 249 traj = 498，66,489 frames。
- 待查：NPZ 帧对应动作前还是动作后；STOP 是否真到达目标；轨迹截断/失败是否被标成 STOP；与 AerialVLN episode/instruction 的对齐；RGB 解码与 FOV/相机参数；训练/验证泄漏；能否 RGB-only 复用。

## 3. 现有项目状态（供评估/架构 Agent）

- 当前项目主线是 CFA-SITL + 3DGS + 四动作 `0=SAFE_NEUTRAL,1=FORWARD_SLOW,2=YAW_LEFT,3=YAW_RIGHT`，与 AerialVLN 八动作不同。公开 benchmark 接口与实际部署接口必须分开描述。
- 既有审计（分支 `origin/audit/2026-12-04-alvln`）：
  - `audit/2026-12-04-alvln/DATASET_COMPLETENESS_OFFICIAL_VS_LOCAL.md`
  - `DATASET_INVENTORY.md`, `DATASET_VERSION_GRAPH.md`
  - `MEMORY_ARCHITECTURE_ANALYSIS.md`：DirectVLN 只有 1 层 256 维 GRU；训练 clip 16/stride 8，每个 clip 零初态；验证按 16 帧 chunk 清零；推理整集 carry；STOP 头 sigmoid 0.5；v1 STOP TP 0/13。
  - `OPENFLY_V2_COMPARISON.md`：OpenFlyV2 代码已公开，但本地无源码/权重；论文 v3 与 ar5iv 版本漂移。
  - `ACTION_ANALYSIS.md`：四动作链路与 75 步振荡证据。
  - `INSTRUCTION_ANALYSIS.md`：SAGE 指令/STOP 语义问题。
  - `STATISTICS/stop_goal_visibility.json`：87? 见文件；13 个 val STOP 正例中部分目标不在 FOV。
- 当前仓库根：`/root/rivermind-data/claude-code-backup-20261028/code/ALVLN`（主工作树，含未提交改动，不要动）。交付工作树在 `repo_next`。

## 4. 交付文件（不要越界写别人的文件）

- Agent A → `AERIALVLN_VERSION_AUDIT.md`
- Agent B → `PAPER_BENCHMARK_COMPARISON.md` + `SOURCE_REFERENCES.md`
- Agent C → `GEOECPT_REUSE_AUDIT.md` + `EVIDENCE/scripts/geoecpt_*.py` + `EVIDENCE/json/geoecpt_*.json`
- Agent D → `MULTITASK_SUPERVISION_DESIGN.md` + `STOP_LABEL_ANALYSIS.md`
- Agent E → `ARCHITECTURE_CANDIDATES.md`
- Agent F → `EVALUATION_PROTOCOL.md`
- 主 Agent → `README.md`, `HANDOVER.md`, `UNIFIED_DATA_SCHEMA.md`, 汇总与提交。

所有路径相对于 `research/aerialvln_next_generation/`。写文件用绝对路径，避免 cwd 漂移。
