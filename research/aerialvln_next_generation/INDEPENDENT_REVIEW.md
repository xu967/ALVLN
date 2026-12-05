# 独立复核报告（G2）

## 复核范围与限制

- 只读复核；未修改文档、源码或数据，仅新增本文件。
- 范围限定为指定的 10 项；不重跑大数据、不重算大文件哈希、不训练。
- 哈希与计数以 `EVIDENCE/json/*.json` 已落盘值为准；本地文件只用 `stat` 核对大小。
- 复核期间（2026-12-05 09:26–09:29）`AERIALVLN_VERSION_AUDIT.md`、`MULTITASK_SUPERVISION_DESIGN.md`、`STOP_LABEL_ANALYSIS.md` 被外部并发修改；本报告以最后读取的快照为准，行号可能随并发更新漂移。
- 代码行号基准：`/root/rivermind-data/scratch_audit/nextgen/AirVLN/` 与 `/root/rivermind-data/scratch_audit/nextgen/AeroAct/`。

## 逐项结论

### 1. 本地四文件与“原始 AerialVLN” [Verified]

- `EVIDENCE/json/version_audit.json.file_integrity.files.AerialVLN` 记录：train 303,722,815 B / SHA-256 `1135f75e...bb6482`；val_seen 37,588,493 B / `183f8cea...f107d6`；val_unseen 48,982,587 B / `717bc0c6...87217f`；test 3,548,819 B / git blob `454eb32e0669d291f131a7687918f2b4f2ecb33c`。
- `stat` 实测四个文件大小与上述完全一致；四个文件的 `bytes_match_hf` 与 `hash_match_hf` 均为 true（LFS 文件按 SHA-256，test 按 git blob SHA-1，见 `hash_kind`）。
- LFS 文件的本地 `git_blob_oid`（train `587224dd...`、val_seen `5033e2dc...`、val_unseen `ba3b8103...`）不等于 `hf_git_blob_oid`（`76232b9e...`、`affb93f6...`、`a077dd45...`），这是“实际内容 blob”与“LFS pointer blob”的差异，不是数据不一致；test 的 blob 两边相同。
- 附带差异：本地 `README.md` 为 3,325 B，`original_manifest.files.README.md.bytes` 为 3,137 B；本地 `.gitattributes` 为 32,148 B，manifest 为 2,653 B。`all_present_files_match_hf_tree=true` 只覆盖四版本各自 5 个数据文件（train/val_seen/val_unseen/test/train_vocab），不覆盖这两个辅助文件。当前 `AERIALVLN_VERSION_AUDIT.md:36` 已补上这一限定；四文件结论成立，但不能表述为“整个 downloads/AerialVLN 目录与 HF 逐字节一致”。

### 2. 四版本 episodes 计数 [Verified]

- `version_audit.json.basic` 的 `episodes` 字段逐项吻合：原始 16,386 / 1,818 / 2,310 / 4,830；S 10,113 / 333 / 531 / 770；Verified 16,273 / 1,802 / 2,306 / 4,807；S-Verified 10,064 / 332 / 530 / 766。
- 文档对应：`AERIALVLN_VERSION_AUDIT.md:54`、`:68-84`；`HANDOVER.md:25`、`:235-241`。
- 未发现任一计数冲突。S test 明确按本地 770 记录。

### 3. S val_seen 与 train 重叠 [Verified]

- `EVIDENCE/json/expert_stop_geometry.json.s_split_overlap`：`shared_trajectory_id=293`、`val_seen_episodes_on_shared_trajectory=305`、`shared_reference_path=308`、`val_seen_unique_reference_path=319`、`val_seen_episodes_on_shared_reference_path=321`、`val_seen_path_unseen_trajectory_id=27`，与任务给出的数字逐项一致。
- 305/333 是“val_seen episode 落在共享 trajectory 上”，321/333 是“val_seen episode 的 reference_path 在 train 出现”，两个口径不同，不能互换。对应文档：`HANDOVER.md:52`、`:186`；`README.md:12`；`AERIALVLN_VERSION_AUDIT.md:212`。
- `HANDOVER.md:52` 与 `README.md:12` 的“11 条 path”未在 `expert_stop_geometry.json` 中序列化，属于派生数字；27 条 path-unseen trajectory_id 有直接字段支持。

### 4. S val_unseen 的原始 test 与 S test 770/771 [Verified]

- `version_audit.json.s_remap.source_of_S_episode_by_original_split.val_unseen.test=354`，即 S val_unseen 531 条中 354 条来自原始 test；同表 test 行给出 S test 552（原始 test）+217（原始 val_unseen）+1（S-only）=770。
- `version_audit.json.paper_path_identity.AerialVLN-S.test`：论文 Path=257，257×3=771；本地 `local_instructions=770`，`delta=-1`。
- 文档一致地把它写成“论文 771 / 本地 770”的未解释差异：`AERIALVLN_VERSION_AUDIT.md:19`、`:134`、`:160`、`:249-250`、`:262`；`PAPER_BENCHMARK_COMPARISON.md:27`、`:334`；`HANDOVER.md:188`。

### 5. GeoECPT 规模与 clean S-train [Verified]（其中 90,082 为 [Missing evidence]）

- `EVIDENCE/json/geoecpt_metadata_audit.json`：`n_trajectories=1886`、`total_frames_from_actions=384722`、`n_duplicate_action_sequences=49`。
- `EVIDENCE/json/geoecpt_alignment_audit.json.compact`：`raw_episodes_matched=4104`、`n_duplicate_physical_trajectories=49`，且 `duplicate_physical_trajectory_groups` 为 49 组。
- `EVIDENCE/json/geoecpt_s_variant_overlap.json.compact.clean_s_assignment`：`episodes_by_s_split.train=1853`、`trajectories_by_s_split.train=792`。
- `GEOECPT_REUSE_AUDIT.md:11-17`、`:47`、`:87-95`、`:114`、`:374`、`:400` 的 1,886 / 384,722 / 4,104 / 49 / 792 / 1,853 均可由上述字段复核。
- 缺口：`90,082` 这个帧数没有同名字段；它只出现在 `GEOECPT_REUSE_AUDIT.md:17,374,400`、`HANDOVER.md:95,105,204`、`README.md:13`。算术上 90,082/384,722=23.4%、90,082/1,171,047=7.69%，与文档百分比一致，但无法只凭当前 JSON 直接复算，需要补一个 `clean_s_train_frames` 字段或注明汇总脚本/轨迹 ID 清单。

### 6. 官方成功条件 [Verified]

- `SUCCESS_DISTANCE=20`：`/root/rivermind-data/scratch_audit/nextgen/AirVLN/utils/env_utils.py:29`。
- `Success = is_end and distance_to_target <= SUCCESS_DISTANCE`：`AirVLN/src/vlnce_src/env.py:674-683`；距离取 `goals[0].position[0:2]` 与当前位置 `[0:2]`，即只看 XY：`env.py:656-672`。
- 碰撞置 `is_end`：`env.py:494-506`；STOP 或 `step >= maxAction` 置 `is_end`：`env.py:600-601`、`:630-631`；`maxAction` 默认 500：`AirVLN/src/common/param.py:21`。
- 文档对应：`EVALUATION_PROTOCOL.md:16-18`、`:55`、`:59`、`:65`；`STOP_LABEL_ANALYSIS.md:27-30`。结论与代码一致：成功不要求最后动作必须是 STOP；碰撞/超步终态也可进入成功判定。

### 7. 专家 STOP [Verified]

- `geoecpt_stop_audit.json.overall`：`last_action_counts={"0":1886}`、`n_last_action_0=1886`、`goal_dist_min_m.max=7.9e-05`、`n_le_20m=1886`、`n_gt_20m=0`、`n_last_stop_but_gt20m=0`、`n_ended_without_stop=0`。
- `expert_stop_geometry.json.versions.*` 对四个版本的所有标注 split 均给出 `last_action_stop==episodes`、`end_distance_2d_max=0.0`、`end_within_20m_frac=1.0`。
- `STOP_LABEL_ANALYSIS.md:8-9`、`:38-52`、`:152-153`；`GEOECPT_REUSE_AUDIT.md:14`、`:205-211`、`:444`。所有专家正例都是“最后一步 STOP 且到 goal 为 0”，`n_last_stop_but_gt20m=0` 与 `n_ended_without_stop=0` 说明没有远处 STOP 或未 STOP 的专家负例；可用负例只有反事实步（`STOP_LABEL_ANALYSIS.md:141-147`）。

### 8. AeroAct 协议与指标 [Verified]

- AerialVLN-S：代码固定读取 `Dataset/AerialVLN-Dataset/data/aerialvln-s/` 的 instruction / weight / merge index（`AeroAct/llava/data/dataset.py:2316-2327`）；`PAPER_BENCHMARK_COMPARISON.md:9`、`:32-33`。
- RGB-only：`eval.py:104-108` 中 `curr_depth = curr_rgb`，深度只是 RGB 别名；Table II 的 “Ours” 勾选 S.RGB（`AeroAct.txt:696`、`:842-849`）。
- 8 帧：`script/train_aerialvln.sh:4-5` 的 `num_video_frames=8`、`temporal_aggregation_frames=8`；`eval.py:20` 的 `sample_and_pad_images(..., num_frames=8)`。
- 动作合并最多 3 步：`AeroAct.txt:632-634`（“maximum merge length limited to 3 steps”）；22 个动作文本标签见 `train_action_prob_weight.json`。
- NVILA-2B/8B：`AeroAct.txt:614-615`；训练脚本只写 `NVILA-Lite-8B`（`script/train_aerialvln.sh:22`），2B 无脚本入口，文档已在 `PAPER_BENCHMARK_COMPARISON.md:122`、`:312` 标注。
- 指标：`AeroAct.txt:842-849` 为 seen 79.6/11.4/37.7/6.3、unseen 95.8/8.1/28.9/2.2（NE/SR/OSR/SDTW）；`PAPER_BENCHMARK_COMPARISON.md:138-139`。

### 9. 交付文件与 HANDOVER 八问 [Verified]

- 按 `EVIDENCE/AGENT_CONTEXT.md:103-111` 的交付分工，根目录 11 个 Markdown（README、AERIALVLN_VERSION_AUDIT、PAPER_BENCHMARK_COMPARISON、SOURCE_REFERENCES、GEOECPT_REUSE_AUDIT、MULTITASK_SUPERVISION_DESIGN、STOP_LABEL_ANALYSIS、ARCHITECTURE_CANDIDATES、EVALUATION_PROTOCOL、UNIFIED_DATA_SCHEMA、HANDOVER）全部存在；连同 `EVIDENCE/README.md` 计为 12 个文档。
- `EVIDENCE/json` 的 11 个 JSON（与 `EVIDENCE/README.md:7-19` 列表一致）和 `EVIDENCE/scripts` 的 13 个 Python 脚本全部存在；`EVIDENCE/samples` 是空目录，但 README 未把它列为必需产物。
- `HANDOVER.md:12-210` 以 Q1–Q8 逐问直接回答：Q1 版本、Q2 论文版本、Q3 选型、Q4 GeoECPT 复用、Q5 监督、Q6 架构、Q7 未解决问题、Q8 下一步决策，均有结论和证据指向。

### 10. 文档间数字矛盾 [Verified]（未发现硬矛盾；有 3 处措辞/证据链需收紧）

- 305 vs 321：所有文档均按“共享 trajectory 的 episode 305/333”与“共享 reference_path 的 episode 321/333”区分，见 `HANDOVER.md:52,186`、`MULTITASK_SUPERVISION_DESIGN.md:11,40,320`、`README.md:12`、`STOP_LABEL_ANALYSIS.md:105`。当前百分比 308/319=96.6%（path 级）、321/333=96.4%（episode 级）算术正确；复核开始时曾读到 path 级 96.4% 的旧快照，09:27 后已变为 96.6%，以当前值为准。
- 232 vs 0：`trajectory_id` 级原始 train/val_seen 重叠为 0，`path` 级为 232 个 unique path / 241 个 val_seen episode（13.3%），文档区分清楚：`MULTITASK_SUPERVISION_DESIGN.md:11`、`AERIALVLN_VERSION_AUDIT.md:210-212`、`GEOECPT_REUSE_AUDIT.md:318,447`。不构成矛盾。
- STOP 是否必要条件：`HANDOVER.md:190`、`STOP_LABEL_ANALYSIS.md:29`、`README.md:17`、`EVALUATION_PROTOCOL.md:58-59` 均承认代码层不要求 STOP，碰撞/超步也可成功。唯一措辞张力是 `EVALUATION_PROTOCOL.md:58` 的“Success 通常仍为 0”，容易被读成 STOP 必要条件；建议改成“未 STOP 且未碰撞/未达 maxAction 时 is_end 为假，Success=0；触发碰撞或超步后仍可能成功”。
- 770 vs 771：所有出现处都写成“论文 771 / 本地 770”的差异，没有文档把 771 当成本地实测值；已核对 `AERIALVLN_VERSION_AUDIT.md:134,160`、`PAPER_BENCHMARK_COMPARISON.md:27,334,387`、`HANDOVER.md:188`、`STOP_LABEL_ANALYSIS.md:109`、`UNIFIED_DATA_SCHEMA.md:233`。
- 残余证据缺口（非矛盾）：`MULTITASK_SUPERVISION_DESIGN.md:40` 的“S-Verified 305/332”没有对应 JSON 字段；`HANDOVER.md:52` / `README.md:12` 的“11 条 path”也未序列化。

## 修复清单

### 必须修复

1. 为 GeoECPT 的 `90,082` 帧补可机读字段（如 `clean_s_assignment.frames_by_s_split.train`）或注明汇总脚本与轨迹 ID 清单，否则该数字只能算文档派生值。

### 建议修复

2. `MULTITASK_SUPERVISION_DESIGN.md:40` 的 S-Verified 305/332 增加证据字段或改成“派生/待复核”，当前 JSON 只有 293 个共享 trajectory_id 与 332 条 val_seen。
3. `HANDOVER.md:52` 与 `README.md:12` 的“11 条 path”补字段或删去括号；`expert_stop_geometry.s_split_overlap` 只序列化了 27 条 path-unseen trajectory_id。
4. `EVALUATION_PROTOCOL.md:58` 按第 10 项建议改写“通常仍为 0”，明确 STOP 不是代码层必要条件。
5. 复核/交付前冻结文档快照：本次复核期间三份文档在 09:26–09:29 被并发修改，行号和百分比会漂移；建议记录 commit/hash 后再复核。

### 可保留

6. 本地 `README.md` / `.gitattributes` 与 manifest 的差异保留说明即可；`AERIALVLN_VERSION_AUDIT.md:36` 已在复核期间补齐“只覆盖 5 个数据文件”的限定。
7. 305/321、308/319、232/0 的拆分是正确且有必要的：三个数字分别对应 episode-trajectory、episode-path、path 级重叠，不应合并成单一“重叠率”。
8. 770/771 保留为“论文与 HF 文件差异”；AeroAct 的 2B/8B 保留“论文两者、脚本仅 8B”的表述；专家 STOP 保留“几何正例但非任务完成证据”的限定。

## 修复状态（主 Agent 回填，2026-12-05 09:29）

- 必须修复 1：已在 `AERIALVLN_VERSION_AUDIT.md:36` 明确 `all_present_files_match_hf_tree` 只覆盖 5 个数据文件，并记录 README.md/.gitattributes 与 manifest 的差异；不再表述为“整个目录逐字节一致”。
- 必须修复 2：新增 `EVIDENCE/scripts/geoecpt_clean_frames.py` 与 `EVIDENCE/json/geoecpt_clean_frames.json`，机器可读地给出 S train 792 traj / 1,853 ep / 90,082 frames；`GEOECPT_REUSE_AUDIT.md`、`HANDOVER.md`、`README.md`、`EVIDENCE/README.md` 已引用该字段。
- 建议修复 3：`MULTITASK_SUPERVISION_DESIGN.md:40` 已标注 S-Verified 305/332 为派生值，JSON 未单独序列化。
- 建议修复 4：`expert_stop_geometry.json` 新增 `val_seen_path_unseen_reference_path=11`，与 319−308 一致。
- 建议修复 5：`EVALUATION_PROTOCOL.md:58` 已改为“未触发碰撞、未达到 maxAction 的正常路径中，不喊 STOP 时 is_end 为假；碰撞/超步仍可能成功”。
- 建议修复 6：复核后文档已冻结并提交；最终提交号见远端分支 `research/aerialvln-next-generation-20261205` 的 `git log`。
