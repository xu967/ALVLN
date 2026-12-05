# GeoECPT 数据质量与复用审计（Agent C）

审计日期：2026-12-05。工作树：`/root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation/`。
审计对象：`/root/rivermind-data/geoecpt_vln/compact_rgbd/` 下 1,886 个 NPZ，以及与其配套的 manifest、原始 AerialVLN 注解、AerialVLN-S 注解。
约束：只读数据，未修改 `/root/rivermind-data/geoecpt_vln`，未训练。本文所有数字均来自 `EVIDENCE/scripts/geoecpt_*.py` 的实际运行；`[Observed]` 为脚本/文件直接观察，`[Inferred]` 为基于观察的推断并给出依据。

---

## 0. 结论速览

- **规模复核通过** `[Observed]`：1,886 traj / 384,722 frames；train 1,464 traj / 297,907 frames；val_seen 234 / 45,547；val_unseen 188 / 41,268。manifest 与实际 NPZ 完全一致（`geoecpt_metadata_audit.json` 的 `n_trajectories`、`total_frames_from_actions`、`per_env`；`geoecpt_alignment_audit.json` 的 `per_trajectory[].T`）。
- **与原始 AerialVLN 的关联是精确的** `[Observed]`：1,886/1,886 个 trajectory_id 全部找到，对应 4,104/4,104 个 episode；`start_position` 与 `poses[0]` 最大差 0.0 m；NPZ actions 与原始 episode actions 逐元素一致率 1.0（1,886/1,886 条轨迹的所有 episode 都完全一致）。
- **帧-动作-位姿对齐为“动作前状态”** `[Observed]`：`poses[t]` 是执行 `action[t]` 之前的状态，`action[t]` 解释 `poses[t] -> poses[t+1]`；动作切换边界检验 post 假设 100%、pre 假设 0%。坐标系为 AirSim NED（z 向下），FORWARD=5 m、UP/DOWN=±2 m、TURN=±15°。
- **STOP 字面正确率 100%，但这是构造性的** `[Observed]`：1,886/1,886 条轨迹最后动作都是 0；最后 pose 到 goal 的距离均值 6e-6 m、最大 7.9e-5 m；<=20 m 为 1,886/1,886，>20 m 为 0。原因是 goal 就是 `reference_path[-1]`，而参考轨迹按定义终止于 goal；这不是“智能体成功停车”的证据。
- **compact 内部 split 泄漏** `[Observed]`：train 与 val_seen 共享 16 个 scene，但 trajectory_id / episode_id 重叠均为 0；val_unseen 的 8 个 scene 与 train/val_seen 完全不相交。另有 **2 组跨 train/val_seen 的物理重复轨迹**（不同 trajectory_id，pose+action 完全相同）。
- **GeoECPT 不是 AerialVLN-S** `[Observed]`：它按原始 AerialVLN 的 train/val_seen/val_unseen 做 20% 轨迹采样；S 是把原始 episode 重新划分后的独立 benchmark。compact 的 4,104 个 episode 中只有 2,160 个（52.6%）出现在 S，S val_seen 在 compact 中只有 63 个 episode，其中“clean”可归属的只有 4 个。
- **复用建议**：对原始 AerialVLN 子集 → 可原样复用；对 AerialVLN-S 训练 → 筛选后可复用（clean S-train 792 traj / 1,853 episode / 90,082 frames），但 S val_seen/val_unseen/test 覆盖严重不足（clean 4 / 37 / 48 episode），不能充当 S 的评测集；若需要完整 S 评测或真正的闭环/碰撞/失败 STOP 数据，必须重采或用官方 S 数据。

---

## 1. 审计脚本与输出

所有脚本用 `python3 -I` 运行，路径为绝对路径，只读数据。RGB/depth 是 object array，抽样脚本用 `allow_pickle=True` 读取本地采集产物；全量元数据脚本只读 `meta_json/poses/actions`，不触碰图像。

| 脚本 | 输出 JSON | 覆盖任务 |
|---|---|---|
| `EVIDENCE/scripts/geoecpt_metadata_audit.py` | `EVIDENCE/json/geoecpt_metadata_audit.json` | 1、9：全量元数据、动作词表、STOP、重复、帧数 |
| `EVIDENCE/scripts/geoecpt_alignment_audit.py` | `EVIDENCE/json/geoecpt_alignment_audit.json` | 2、7：原始 AerialVLN 关联、split 泄漏、原始 path 级重复 |
| `EVIDENCE/scripts/geoecpt_pose_action_audit.py` | `EVIDENCE/json/geoecpt_pose_action_audit.json` | 3：pose/action 前后对齐、坐标系、步长 |
| `EVIDENCE/scripts/geoecpt_stop_audit.py` | `EVIDENCE/json/geoecpt_stop_audit.json` | 4：STOP 与 goal 距离、截断/失败迹象 |
| `EVIDENCE/scripts/geoecpt_image_depth_audit.py` | `EVIDENCE/json/geoecpt_image_depth_audit.json` | 5、6：JPEG 解码、相邻帧重复、depth 格式 |
| `EVIDENCE/scripts/geoecpt_s_variant_overlap.py` | `EVIDENCE/json/geoecpt_s_variant_overlap.json` | 8：与 AerialVLN-S 的覆盖/泄漏/逐条身份复核 |

复现：依次运行上表六个脚本即可；每个脚本自带绝对路径与默认输出，`--out` 可覆盖输出位置。

---

## 2. 规模复核：manifest vs 实际 NPZ（任务 9）

`[Observed]` 实际 NPZ 与 manifest 在轨迹数、帧数、split 上逐项一致：

| split | NPZ traj | NPZ frames | manifest traj | manifest frames | manifest episode |
|---|---:|---:|---:|---:|---:|
| train | 1,464 | 297,907 | 1,464 | 297,907 | 3,255 |
| val_seen | 234 | 45,547 | 234 | 45,547 | 377 |
| val_unseen | 188 | 41,268 | 188 | 41,268 | 472 |
| 合计 | **1,886** | **384,722** | **1,886** | **384,722** | **4,104** |

- 证据字段：`geoecpt_metadata_audit.json` 的 `total_frames_from_actions`、`frame_count_by_env`、`per_env`；`geoecpt_alignment_audit.json` 的 `per_trajectory[].T` 与 `manifest_num_steps`。
- `[Observed]` manifest 的 `num_steps` 与 NPZ actions 长度 1,886/1,886 相等；manifest actions 与 NPZ actions 1,886/1,886 完全相等；manifest `start_position` 与 NPZ `poses[0]` 差 0（字段 `manifest_actions_equal_npz`、`manifest_start_diff_m`）。
- `[Observed]` 与原始 AerialVLN 的唯一轨迹帧数相比，采样率是稳定的 20%：train 297,907/1,494,517=19.93%，val_seen 45,547/225,703=20.18%，val_unseen 41,268/215,471=19.15%。轨迹采样率 19.98%/20.28%/19.96%，episode 采样率 19.86%/20.74%/20.43%。这说明 manifest 是“按 trajectory_id 的 20% 分层抽样”，不是按 episode 或按帧。
- `[Observed]` 数据总量 6.47 GiB（6,946,643,808 B），平均 18,056 B/帧。

**关于 `features_r50_bert_strat20/summary.json` 的 1,878 traj / 382,525 frames**：与 NPZ 的 1,886 / 384,722 相差 8 traj / 2,197 frames。`[Observed]` 差异不是数据缺失：`summary.json` 的 `extracted_trajs/extracted_frames` 只统计“本次运行新抽取”的轨迹；`extract_features.py:253-259` 先把已存在且通过校验的 `.pt` 放入 `already_cached`，`extract_features.py:341-342` 只对新抽取的轨迹累加。`[Observed]` `features_r50_bert_strat20/trajs/env_*/` 下 1,886 个 `.pt` 文件全部存在，无 0 字节文件。`[Inferred]` 因此这 8 条/2,197 帧是早先缓存，不是 GeoECPT NPZ 少帧；summary 缺少 `already_cached` 字段，无法直接列出这 8 个 ID。

---

## 3. 全量元数据统计（任务 1）

数据分母：1,886 个 NPZ，25 个 `env_*` 目录（scene 19 在原始与 compact 中都不存在），1,886 个唯一 trajectory_id，25 个唯一 scene_id。`env_N` 与 `scene_id=N` 1,886/1,886 一致。

### 3.1 长度与动作

| 指标 | 结果 | 证据字段 |
|---|---|---|
| 帧数/actions/poses 长度一致 | 1,886/1,886；`meta_len_mismatch=0` | `n_meta_len_mismatch` |
| 解码/读取错误 | 0 | `n_errors` |
| 最短/中位/最长轨迹 | 6 / 164 / 886 步 | `per_trajectory[].T_actions` |
| 空轨迹（T=0） | 0 | `n_empty_traj` |
| 极短轨迹（T<5） | 0；T<20 仅 3 条（6、14、17 步） | `n_short_traj_lt5`、`geoecpt_stop_audit.json.n_short_T_lt20` |
| 静止轨迹（路径 <1 m） | 0 | `n_static_traj_path_lt1m` |
| 重复 trajectory_id | 0 | `n_duplicate_trajectory_id` |
| 非法动作（<0 或 >7） | 0 个 token | `n_illegal_action_tokens` |

补充：T<20 的轨迹只有 3 条（6、14、17 步），都是合法短路径；不存在 0 步轨迹。`[Observed]` 全局动作词表（`actions_vocab_global`）：

| 动作 | 0 STOP | 1 FORWARD | 2 TURN_LEFT | 3 TURN_RIGHT | 4 GO_UP | 5 GO_DOWN | 6 MOVE_LEFT | 7 MOVE_RIGHT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 次数 | 1,886 | 192,765 | 35,485 | 36,077 | 52,499 | 49,675 | 8,503 | 7,832 |

- 总和 384,722。动作 0 恰好 1,886 次，即每条轨迹恰好 1 个 STOP；`stop_count_hist={"1":1886}`。
- 最后动作 `last_action_counts={"0":1886}`，即 1,886/1,886 以 STOP 结束；不存在中途 STOP（否则 stop_count>1 或 last_action≠0）。
- 没有原始 train 中出现的 8/9 非法动作，说明 compact 采样与重采集没有引入非法 token（原始 train 的 204 个非法 token 不在本 20% 样本中，或用的是清理后的动作；此处只陈述 compact 侧 0 个）。

### 3.2 重复几何轨迹

`[Observed]` `geoecpt_alignment_audit.json` 的 `duplicate_physical_trajectory_groups` 给出 49 组、每组 2 条轨迹：它们的完整 `poses` 字节哈希与 actions 哈希完全相同，但 trajectory_id 不同。因此：

- compact 的 1,886 个 trajectory_id 只对应 **1,837 条唯一物理轨迹**（1,886 − 49）。
- 49 组全部来自原始 AerialVLN 本身：`[Observed]` 原始 train 有 1,127 个重复 path+action 签名组（7,326 tid → 6,199 唯一路径），val_seen 348 组（1,154 → 760），val_unseen 26 组（942 → 916），见 `geoecpt_alignment_audit.json.raw.path_action_signature_stats`。
- `[Observed]` 49 组中只有 2 组跨 compact split（均为 train/val_seen，不同 tid，相同 pose+action）：
  - `341H3G5YG8CEE2SHR3SNC8WKNH40ZU`（val_seen, scene 10）↔ `3ICOHX7EOK9G371LVGEARYV2TBAE0B`（train, scene 10）
  - `3BC9H1KCZ2A7H2JXOOJP5WWMCWKWY8`（train, scene 8）↔ `3PCPFX4U58OWXE6G7PSVOM7KOG8FQJ`（val_seen, scene 8）
- 其余 47 组在同一个 compact split 内。重复帧检查显示这些组的 JPEG 字节不同，但解码像素接近（`geoecpt_image_depth_audit.json.duplicate_physical_trajectories.pixel_mad`：中位 6.13/255，p95 35.24/255；dHash 中位 2，p95 12.7）。所以它们是“同一参考路径、不同 instruction/不同重渲染”，不是逐字节复制。

### 3.3 暗帧记录

`[Observed]` 1,874 条轨迹的 meta 只有标准字段；12 条轨迹带 `dark_frame_steps`（采集器检测到 RGB 均值 ≤1 的黑帧但未超过 25% 阈值，见 `collect_aerialvln.py:236-245` 与 `sim_aerialvln.py:413-482`）。这 12 条共 60 个暗帧（占 384,722 帧的 0.016%），集中在 env_5；单条最多 13 帧（`35JDMRECDC7DEBC69I3DCQII2UVGEI`、`3K2CEDRADJZFV4QPAGQ3OH2G5X0TMH`，T=166，7.8%）。这些帧仍被保留，训练时需要按 `dark_frame_steps` 过滤或降权。

---

## 4. 与原始 AerialVLN 的关联（任务 2）

### 4.1 轨迹 ↔ episode

`[Observed]`（`geoecpt_alignment_audit.json.compact`）：

| 关联类型 | 轨迹数 | 占比 |
|---|---:|---:|
| 1 对 1 | 553 | 29.3% |
| 1 对多（2 或 3 个 episode） | 1,333 | 70.7% |
| 找不到 | 0 | 0% |

- 1,886 条 compact 轨迹对应 **4,104 个原始 episode**，与 manifest 的 `episode_ids` 总数完全一致；`manifest_episodes_missing_in_raw=[]`。
- episode 数分布：1 个 = 553 条，2 个 = 448 条，3 个 = 885 条；没有 4 个及以上。
- 没有一条 compact 轨迹的 episode 跨原始 train/val_seen/val_unseen；`n_traj_raw_episodes_span_multiple_raw_splits=0`。
- 没有一条 compact 轨迹出现在原始 `test.json`（`compact_traj_in_test_json=[]`，原始 test 2,321 tid / 8 scene）。

### 4.2 起点、动作、终点

| 比较项 | 结果 | 分母 |
|---|---|---|
| `poses[0]` vs 原始 `start_position` | 最大差 0.0 m；>0.01 m 的 0 条 | 4,104 episode |
| NPZ actions vs 原始 episode actions | 长度相等 1,886/1,886；逐元素一致率 1.0（min=1.0） | 4,104 episode |
| NPZ `poses[-1]` vs 原始 `reference_path[-1]` | 最大差 7.9e-5 m；>0.01 m 的 0 条 | 1,886 traj |
| manifest actions vs NPZ actions | 1,886/1,886 完全相等 | 1,886 traj |

`[Observed]` 每条 compact 轨迹的所有 episode 共享同一组 actions（`n_traj_with_multiple_action_variants=0`）。也就是说，同一 trajectory 的 2–3 条 instruction 是对同一段专家轨迹的不同语言描述，动作/帧完全相同。

### 4.3 instruction

`[Observed]` 4,104 个 instruction 文本全部唯一（无重复文本），`instruction` 字段只含 `instruction_text`。字符长度（由 `per_trajectory[].instruction_len_*` 汇总）：

- 平均 434.3 字符；最短 33；最长 4,311。
- train：3,255 条，均值 434.9，min 33，max 4,311。
- val_seen：377 条，均值 436.7，min 71，max 1,887。
- val_unseen：472 条，均值 427.8，min 90，max 2,364。

`[Inferred]` 指令较长、以航点/地标描述为主，适合做语言条件训练；但同一轨迹的多条指令语义高度重叠，不能当作独立的场景多样化来源。

### 4.4 split 归属

`[Observed]` compact 的 split 标签完全继承原始 AerialVLN：

- compact train 1,464 traj / 3,255 ep 全部来自原始 train；没有原始 val_seen/val_unseen/test 的轨迹。
- compact val_seen 234 / 377 全部来自原始 val_seen。
- compact val_unseen 188 / 472 全部来自原始 val_unseen。
- 原始 train/val_seen/val_unseen 的 scene 集合分别为 17/16/8；train 与 val_seen 共享 16 个 scene，val_unseen 与二者完全不相交。

**结论** `[Observed]`：GeoECPT 是原始 AerialVLN train/val_seen/val_unseen 的 20% trajectory_id 样本，不是 AerialVLN-S，也不是对原始轨迹的重标注。它的 instruction/actions/goals/start 与原始注解逐项相同；像素是本机 UE4 重渲染（见 §5、§7），不是原始发布图像。

---

## 5. 帧-动作-位姿对齐（任务 3）

### 5.1 方法

对每条轨迹的每个非 STOP 动作 `a_t`，比较两种假设：

- **post 假设**：`poses[t]` 是动作前状态，`a_t` 解释 `poses[t] -> poses[t+1]`。
- **pre 假设**：`poses[t]` 是动作后状态，`a_t` 解释 `poses[t-1] -> poses[t]`。

期望语义（AirSim NED）：FORWARD 水平位移 5 m 且沿 yaw 方向；TURN_LEFT/RIGHT 的 yaw 变化 ∓15°；GO_UP/GO_DOWN 的 z 变化 ∓2 m；MOVE_LEFT/RIGHT 的横向位移 5 m。

### 5.2 结果

`[Observed]`（`geoecpt_pose_action_audit.json`）：

| 检验 | post 假设 | pre 假设 |
|---|---:|---:|
| 动作 1/2/3/4/5 全样本平均匹配率 | **1.000000** | 0.611079 |
| 动作切换边界（a_t ≠ a_{t-1}）平均匹配率 | **1.000000** | **0.000000** |

边界样本分母：FORWARD 68,736；TURN_LEFT 12,991；TURN_RIGHT 12,430；GO_UP 20,999；GO_DOWN 26,543；MOVE_LEFT 8,192；MOVE_RIGHT 7,604。每个动作的 post 边界匹配率都是 1.000000，pre 都是 0.000000（字段 `boundary_test.per_action`）。

`[Observed]` 具体步长/角度（post 假设的中位数）：

| 动作 | 位移/角度 |
|---|---|
| FORWARD | 水平位移 5.000 m，dz=0 |
| TURN_LEFT / TURN_RIGHT | yaw −15.000° / +15.000° |
| GO_UP / GO_DOWN | dz −2.000 m / +2.000 m |
| MOVE_LEFT / MOVE_RIGHT | 水平位移 5.000 m，横向对齐 cos ∓1 |

`[Observed]` 四元数按 `[qx,qy,qz,qw]` 解释，模长与 1 的最大偏差 4e-8；z 坐标范围 −417.444…321.793 m；TURN_RIGHT 使 yaw 增大，说明是 NED 的顺时针正方向，z 向下。坐标系结论：**AirSim NED，z 向下**。

### 5.3 结论与采集代码互证

`[Observed]` `poses[t]` 是 **动作 t 之前** 的状态；`frames[t]`、`poses[t]`、`actions[t]` 三者同索引。最后一条动作是 STOP，STOP 不产生新 pose，因此 T 个动作 = T 个 pose = T 帧，最后一帧就是停止位置。

`[Observed-source]` 采集循环明确按此顺序执行：先 `sess.get_rgbd()`，再 `poses.append(pose)/rgbs.append(rgb)/exec_actions.append(act)`，若 `act == ACTION_STOP` 则 break，否则 `step_pose_aerialvln` 后 `set_pose`。见 `/root/rivermind-data/claude-code-backup-20261028/code/geoecpt_vln/collect_aerialvln.py:235-254`；位姿/动作定义见同目录 `geoecpt/sim_aerialvln.py:36-153`。

`[Inferred]` 像素与位姿的逐帧对应由“采集顺序 + 1:1 帧数”保证；本次没有做视觉重投影验证（无法从单目图像独立恢复 pose），但动作语义检验已足以排除“pose 滞后一帧”的常见错误。

---

## 6. STOP 正确性（任务 4）

### 6.1 数值结果

`[Observed]`（`geoecpt_stop_audit.json.overall`）：

| 指标 | 结果 |
|---|---|
| 最后动作 = 0 | 1,886 / 1,886 |
| 最后动作 ≠ 0（截断/未停） | 0 |
| 到 goal 的最小距离（该轨迹所有 episode goals 取最近） | 均值 6e-6 m；中位 3e-6 m；p95 2.6e-5 m；最大 7.9e-5 m |
| <=20 m（官方成功阈值） | 1,886 / 1,886（100%） |
| <=5 m | 1,886 / 1,886 |
| >20 m（STOP 但远离目标） | 0 |
| 每条轨迹的所有 episode goal 相同 | 1,886 / 1,886 |
| 最后 pose 与 `reference_path[-1]` 差 >0.01 m | 0 |
| 静止轨迹 / 路径 <1 m | 0 |
| `reference_path` 长度 != T | 0 |

分 split 的 `<=20 m` 也是 100%：train 1,464/1,464，val_seen 234/234，val_unseen 188/188。

### 6.2 为什么 100% 不能当任务完成率

`[Observed]` 原始 AerialVLN 的 `goals[0].position` 等于 `reference_path[-1]`；而 `reference_path[t]` 与 `poses[t]` 同为动作前状态，最后一点就是 STOP 决策位置。compact 的最后 pose 与 `reference_path[-1]` 最大差 7.9e-5 m（float32 舍入），所以“STOP 到 goal 距离 ≈0”是数据结构决定的，不是智能体行为：

- 专家/参考轨迹按定义终止在 goal，STOP 是最后一步；数据里没有“提前停”“停错地方”“到达后继续飞”的样本。
- 因此 100% 不能解释为策略的 STOP 准确率，也不能作为任务成功率；它只证明标签与原始注解一致。
- 轨迹截断/失败迹象在本数据中不存在（最后动作全 0、pose 不动 0、长度异常短仅 3 条但都是合法短路径 10–41 m）。

### 6.3 对 STOP 监督的含义

`[Inferred]`：

- 可用作“专家路径最后一步 = STOP”的终端动作分类标签（positive-only）。
- 不能用于学习“离目标多近时停”的阈值/校准：没有负样本，也没有反事实的提前停点。
- 不能评估 STOP 的假阳性/假阴性；若要评估 STOP，需要策略 rollouts（例如 `dagger_m15_strat20`）或人工/规则构造的负样本。
- 同一轨迹的多条 instruction 共享同一个 STOP 步；指令不会改变停止时机。

---

## 7. 图像与深度（任务 5、6）

### 7.1 抽样与 JPEG

`[Observed]` 抽样策略：每个 `env_*` 取首个和中间 NPZ，共 50 个 NPZ / 25 个 env；每个 NPZ 解码 5 帧（首/1/4/中/3/4/末），共 250 条帧记录；另对 50 条 NPZ 的全部帧做相邻帧哈希，共解码 9,020 帧。

| 指标 | 结果 |
|---|---|
| 解码成功 | 250 / 250 |
| 解码失败/损坏 | 0 |
| 尺寸 | 250 / 250 为 224×224 |
| 模式 | 250 / 250 为 RGB |
| JPEG 字节数 | 均值 13,425；中位 13,406；p05 7,353；p95 19,614；min 4,453；max 23,090 |
| 帧数一致性（抽样） | RGB=depth=actions=meta.num_frames，50/50 |

### 7.2 相邻帧重复

`[Observed]` 8,970 个相邻帧对：

- 字节完全相同：0 对（0.0%）。
- dHash 汉明距离 = 0：317 对（3.5%）。
- dHash 汉明距离 <=2：1,373 对（15.3%）。
- dHash 汉明距离 <=4：2,506 对（27.9%）。

`[Inferred]` 没有逐字节重复帧；dHash 是 64 位粗筛，<=4 只能说明相邻画面变化较小（缓慢转向/小幅高度变化），不能据此判定“重复采样”。真正的重复几何轨迹见 §3.2，且它们的 JPEG 也不同。

### 7.3 FOV / 相机参数

`[Observed]` NPZ 的 meta 键并集只有：`schema, trajectory_id, scene_id, num_frames, depth_mode, depth_grid_hw, jpeg_quality`（12 条额外有 `dark_frame_steps`）。**meta 中没有 FOV、相机内参、外参、分辨率字段**，因此按约定写“未记录”。

`[Observed-source]` 采集代码的默认配置是 RGB 224×224、depth 256×256、`FOV_Degrees=90.0`（`geoecpt/sim_aerialvln.py:156-186, 269-284`），并在 `get_rgbd` 中按 256×256 检查 depth（同文件 443-452）。这是采集器配置，不是逐文件记录；本次未用图像反推/验证实际 FOV，故不能把它当作每帧元数据。

### 7.4 深度格式与数值

`[Observed]` 抽样 250 帧 depth：

- `depth_zlib` 解压后固定 8,192 B = 64×64×2，推断为 `uint16`，reshape (64,64)；250/250 一致。
- 存储是 zlib level 6；编码时先把 metric depth resize 到 64×64、clip 到 [0,100] m、`round(depth_m * 65535/100)` 成 uint16（`geoecpt/storage.py:25-26, 70-85`）。
- 因此 `q16 / 655.35` = 米；65535 对应 100 m，是“>=100 m 或 NaN”的饱和值，不是独立的有效深度。
- 观测：非饱和值 80–65,532 counts，即 0.12–99.99 m；饱和值 65535 的比例均值 35.5%（中位 35.5%，p05 3.3%，p95 66.2%，max 100%）。
- `depth_mode` 分布：perspective 1,640 traj（23 个 scene），vis 246 traj（scene 1、7）；两种模式在采集时都先转成米，再按同一公式量化（`sim_aerialvln.py:426-467`）。

### 7.5 深度与 RGB 对齐、RGB-only 是否要深度

`[Observed]` depth 是独立的 256×256 深度相机在同一 pose、同一 FOV 下采集后 resize 到 64×64；RGB 是 224×224。meta 没有逐帧内参/外参，因此**不能从 NPZ 验证逐像素对齐**；只能确认采集几何上同源。`[Inferred]` 对 RGB-only 训练：不需要 depth；RGB JPEG 已自包含。depth 只能作为可选辅助监督，且受 64×64 分辨率、100 m 截断、35.5% 饱和限制，不适合作为精确 metric depth 使用。

`[Observed]` 用 depth<0.4 m 像素比例 >10% 的官方碰撞代理检查 250 帧：3/250 帧超过阈值（最大近距像素比例 41.0%，均值 0.42%）。这说明参考路径上至少有少量“贴近几何”的位姿；但采集器 `set_pose(..., ignore_collision=True)` 不做碰撞物理（`sim_aerialvln.py:393-402`），且 `near_collision_frac` 在采集时计算后**未写入 NPZ meta**。因此 compact 没有碰撞标签，不能声称无碰撞。

---

## 8. 泄漏审计（任务 7）

### 8.1 compact 内部

`[Observed]`（`geoecpt_alignment_audit.json.compact_leak`）：

| 对比 | 共享 scene | 共享 trajectory_id | 共享 episode_id |
|---|---:|---:|---:|
| train vs val_seen | 16（1,2,3,4,5,8,10,11,12,14,16,17,20,22,23,26） | 0 | 0 |
| train vs val_unseen | 0 | 0 | 0 |
| val_seen vs val_unseen | 0 | 0 | 0 |

- train 与 val_seen 共享 16 个 scene 是 AerialVLN “seen” 设置的一部分；trajectory/episode 层面没有 ID 泄漏。
- val_unseen 的 scene 为 `[6,7,9,13,15,18,21,24]`，与原始 train/val_seen 的 scene 交集为空（`compact_val_unseen_vs_raw.scene_overlap_raw_train=[]`）。
- **物理路径层面**有 2 组跨 train/val_seen 的重复（§3.2）；ID 层面检查会漏掉它们。

### 8.2 与原始 AerialVLN split 的关系

`[Observed]`（`compact_vs_raw_leak`）：

| compact split | 落在原始 train 的 traj/ep | 原始 val_seen | 原始 val_unseen |
|---|---:|---:|---:|
| train | 1,464 / 3,255 | 0 / 0 | 0 / 0 |
| val_seen | 0 / 0 | 234 / 377 | 0 / 0 |
| val_unseen | 0 / 0 | 0 / 0 | 188 / 472 |

`[Observed]` 原始侧本身存在 path 级重复（不同 trajectory_id、相同 reference_path+actions）：

- 原始 train：7,326 tid → 6,199 唯一 path+action 签名（1,127 个重复组）。
- 原始 val_seen：1,154 → 760（348 组）。
- 原始 val_unseen：942 → 916（26 组）。
- **原始 train 与 val_seen 共享 232 个 path+action 签名**；train/val_unseen 与 val_seen/val_unseen 共享 0。见 `geoecpt_alignment_audit.json.raw.path_action_signature_stats` 与 `raw.cross_split_path_action_signatures`。

`[Inferred]` 因此“trajectory_id 不跨 split”不等于“路径不跨 split”。评估 AerialVLN seen split 时，路径级泛化会被高估；compact 继承了该性质（2 组采样到的跨 split 重复）。这是原始数据集属性，不是 GeoECPT 采集新增。

---

## 9. 与 AerialVLN-S 的兼容性（任务 8 前半）

### 9.1 S 的实际划分

`[Observed]` 本地 S 文件与 `/root/rivermind-data/uav_rgb/research-next-20261205/sources/AerialVLN-S/` 的 sha256 逐文件一致；统计与 AGENT_CONTEXT 表一致：

| S split | episode | trajectory_id | scene |
|---|---:|---:|---|
| train | 10,113 | 4,406 | 12（2,3,4,5,8,10,11,12,14,17,20,22） |
| val_seen | 333 | 320 | 8（2,3,5,8,10,12,14,17） |
| val_unseen | 531 | 197 | 5（7,9,13,21,24） |
| test | 770 | 336 | 5（7,9,13,21,24） |

- S 使用 17 个 scene（12 seen + 5 unseen）。
- `[Observed]` S train 与 val_seen 共享 **293 个 trajectory_id**，且这些共享 tid 的 `reference_path/actions` 相同、episode_id/instruction 不同（`s_internal_overlap.train__val_seen`）。也就是说 S 的 val_seen 主要是“留出 instruction”，不是“留出路径”。S val_unseen 与 test 共享 5 个 scene，但 trajectory_id 交集为 0。

### 9.2 compact 覆盖 S

`[Observed]`（`geoecpt_s_variant_overlap.json`）：

- compact 的 25 个 scene 包含 S 的全部 17 个 scene；compact 多出 8 个 S 不用的 scene：`[1,6,15,16,18,23,25,26]`。
- compact 的 4,104 个 episode 中，**2,160 个（52.6%）在 S 中**，1,944 个（47.4%）不在 S。
- 按 S split 计：train 2,010；val_seen 63；val_unseen 37；test 50。
- compact split × S split 的 episode/trajectory 矩阵：

| compact split | → S train | → S val_seen | → S val_unseen | → S test | → 不在 S |
|---|---:|---:|---:|---:|---:|
| train | 1,973 ep / 860 traj | 62 / 59 | 0 | 0 | 1,220 / 631 |
| val_seen | 37 / 18 | 1 / 1 | 0 | 0 | 339 / 215 |
| val_unseen | 0 | 0 | 37 / 13 | 50 / 20 | 385 / 157 |

- S 各 split 被 compact 覆盖的比例：train 2,010/10,113=19.9%；val_seen 63/333=18.9%；val_unseen 37/531=7.0%；test 50/770=6.5%。
- 注意：S val_seen 的 63 个可覆盖 episode 中，62 个落在 compact **train**，只有 1 个在 compact val_seen；S val_unseen/test 的覆盖主要来自 compact val_unseen。

### 9.3 逐条身份复核

`[Observed]` 对 compact 中落在 S 的 2,160 个 episode 逐条比较 S 与原始 AerialVLN：

- instruction、start_position、scene_id、trajectory_id：2,160/2,160 全同。
- 其中有标签的 2,110 个 episode：actions、goals、reference_path 2,110/2,110 全同。
- 另 50 个是 S test episode（S test 无 actions/goals），标签字段不参与比较；0 个 mismatch。

`[Observed]` 因此 S 与原始/compact 在共享 episode 上是同一份标注，差异只在 split 归属；不存在“S 改写了动作或指令”的情况（这是原始 S，不是 S-Verified）。

### 9.4 能否只取 S 的 episode 子集

`[Observed]` 可以按 episode_id 关联，但 compact 是 trajectory 级 NPZ，帧/动作在同一 trajectory 的所有 instruction 间共享，无法在 NPZ 内部按 episode 再切分。按“所有 episode 都在 S 且同属一个 S split”的严格标准：

| 可无泄漏归入 | 轨迹数 | episode 数 | 帧数 |
|---|---:|---:|---:|
| S train | 792 | 1,853 | 90,082（`geoecpt_clean_frames.json`） |
| S val_seen | 4 | 4 | 396 |
| S val_unseen | 13 | 37 | 1,367 |
| S test | 18 | 48 | 1,811 |

其余轨迹：

- 56 条跨多个 S split（全部是 S train + S val_seen 混合），不能整条归入任一 split。
- 32 条部分 episode 在 S（30 条只沾 S train，2 条只沾 S test），其余 episode 不在 S。
- 971 条完全不在 S。
- S test 的 18 条 clean 轨迹本身无 actions/goals（S test 不提供标签），其动作标签来自原始 AerialVLN。

`[Inferred]` 结论：**scene 层面兼容，path/instruction 划分不兼容**。compact 不能直接套 S 的 split；必须按 episode_id 重新关联，并丢弃 56 条跨 split + 32 条部分 + 971 条非 S 的轨迹。即使这样做，S val_seen 只剩 4 个 clean episode（396 帧），S val_unseen 37 个（1,367 帧），S test 48 个（1,811 帧），不足以做有统计意义的 S 评测，只能做 smoke test。

---

## 10. 复用选项逐项结论（任务 8）

### (a) 原样复用

**对原始 AerialVLN 的 20% 子集：可以。** `[Observed]` 1,886/1,886 轨迹与原始 episode 精确关联；actions 逐元素一致率 1.0；start 差 0；终点差 ≤7.9e-5 m；split 继承原始 train/val_seen/val_unseen。用于 BC 预训练或受控小规模实验时，标签无需转换。

**对 AerialVLN-S：不可以原样复用。** `[Observed]` split 标签是原始 AerialVLN 的，不是 S 的；47.4% episode 不在 S；compact val_seen 对 S val_seen 只有 1 个 episode；S val_unseen/test 覆盖率 7.0%/6.5%。直接用 compact 的 val 评估会得到与 S 不可比的数字。

### (b) 筛选后复用

**对 S 训练：可以，但规模显著缩小。** `[Observed]` clean S-train 为 792 traj / 1,853 ep / 90,082 frames；占 S train 的 18.3% episode，占 compact train 帧的 30.2%（90,082/297,907）。必须丢弃 56 条跨 split + 32 条部分 + 971 条非 S 轨迹，否则 S train/val_seen 会共享同一批帧。

**对 S 验证/测试：不够。** clean S-val_seen 4 ep / 396 frames，S-val_unseen 37 ep / 1,367 frames，S-test 48 ep / 1,811 frames。不能作为 S 的正式 benchmark，只能用于接口/过拟合 sanity check。

### (c) 重新关联/转换后复用

**对 S：只需要重关联 split，不需要重渲染/重标注。** `[Observed]` 2,160 个共享 episode 的 instruction/start/scene/traj 全同，2,110 个有标签 episode 的 actions/goals/reference_path 全同。做法：以 episode_id 为键把 compact trajectory 关联到 S episode；按 S split 过滤；对跨 split 的 56 条轨迹二选一（建议整条丢弃，或只保留一个 split 的 instruction 并明确该轨迹不会出现在另一 split）。compact NPZ 不存 instruction，需从 S JSON 或原始 JSON 读取。

**对原始 AerialVLN：无需转换。** 若目标动作空间不是 8 动作（例如项目主线的 4 动作 0/1/2/3），需要动作映射/合并；这不是标签对齐问题，而是任务定义变化，不能声称与原 AerialVLN 同协议。

### (d) 仅作独立预训练

**可以。** `[Observed]` 1,886 条轨迹（1,837 条唯一几何）有完整的 RGB/actions/poses/instruction；动作语义已验证。作为外部预训练数据时，应：

- 去重 49 组重复几何（或至少降权），否则这些路径被重复采样。
- 若最终评 S：必须排除所有触及 S val_seen/val_unseen/test 的轨迹。安全子集为“完全不在 S 的 971 条 + clean S-train 792 条” = 1,763 traj / 370,959 frames（另可加 30 条只沾 S-train 的部分轨迹）；必须排除 50 个 S-test episode、37 个 S-val_unseen episode、以及 63 个 S-val_seen episode 所在的轨迹。
- 若 benchmark 协议只允许 S train，则不能用这 971 条非 S 数据作为 S 训练集；只能作为 external pretraining 明确报告。

### (e) 不可复用、需重采/换数据

**以下需求 compact 不能满足：**

1. **完整 S benchmark**：S val_seen 333 ep、val_unseen 531 ep、test 770 ep；compact clean 覆盖 4/37/48。S val_unseen/test 的大量 episode 来自原始 test（compact 完全没有原始 test 轨迹），无法靠筛选补齐。
2. **真实闭环策略数据**：compact 是按参考动作 `set_pose` 重放的渲染，不是策略根据观测选动作的 rollout；不能用于评估闭环鲁棒性。
3. **碰撞/安全标签**：`set_pose(..., ignore_collision=True)` 不做碰撞物理，NPZ 没有碰撞标签；采集时的 `near_collision_frac` 未持久化。
4. **目标可见性/检测标签**：没有 goal bbox/visibility/segmentation 标注；FOV 也不在 meta，无法严格判断目标是否在视场。
5. **负 STOP / 提前停 / 失败轨迹**：1,886/1,886 都是“最后一步停且停在 goal”，没有负例。`dagger_m15_strat20` 提供了另一类数据：2 轮 × 249 traj / 66,489 frames，round1 goal reach 135/249、round2 92/249；`final_ne_xy<=20` 分别为 142/249、99/249。这些 rollout 有成功/失败与 final_ne，可用于构造负 STOP/失败分析，但它不是 compact 专家样本，且策略相关，需单独审计。

### STOP 标签对 S 的可用性（专项回答）

`[Observed]` S 与 compact/原始在共享 episode 上 actions 完全相同，因此 S 的最后一步也是 0=STOP。`[Inferred]`：

- 可作为 S 的终端动作监督（positive-only），尤其是 clean S-train 的 1,853 个 episode。
- 不可作为“到达目标即停”的校准监督：所有正例都在路径终点，没有“距离目标 20 m 时应停/不应停”的对照。
- 同一路径的多条 instruction 共享同一步 STOP；不能学习 instruction 条件化的提前停止。
- 若把 compact 的 STOP 距离当作 S 的成功率，会把“参考路径终点=goal”的构造性 0 距离误读为策略成功；这是不能接受的评测口径。

---

## 11. 明确“不能声称”的结论（任务 10）

1. **不能声称真实闭环导航** `[Observed-source]`：采集器按原始 actions 逐帧 `step_pose_aerialvln` + `set_pose`，动作不由策略根据观测选择（`collect_aerialvln.py:235-254`）。这是参考轨迹的重渲染，不是闭环控制。
2. **不能声称碰撞检测/无碰撞** `[Observed-source]`：`set_pose(..., ignore_collision=True)`（`sim_aerialvln.py:393-402`）；NPZ 没有碰撞标签。抽样 depth 的 <0.4 m 代理有 3/250 帧超过 10%，说明参考路径可能贴近几何；不能据此说无碰撞。
3. **不能声称目标可见性** `[Observed]`：没有 goal bbox/visibility/segmentation；meta 没有 FOV；只有 224×224 RGB。无法判断 STOP 时目标是否在视场。
4. **不能把 STOP 当任务完成正例** `[Observed]`：1,886/1,886 最后动作 0，且最后 pose 到 goal 最大 7.9e-5 m；goal 就是 reference_path 末点。100% 是构造性的，不是策略成功率；没有失败/远处 STOP/未 STOP 样本。
5. **不能声称官方 AerialVLN 或 AerialVLN-S 的 benchmark 数字** `[Observed]`：这是原始 AerialVLN 的 20% 轨迹子集；val_seen/val_unseen 只有 377/472 episode（官方 1,818/2,310），且没有原始 test。对 S 的 clean 覆盖只有 4/37/48 episode。
6. **不能声称 depth 可直接当精确 metric depth** `[Observed]`：64×64、100 m 截断、35.5% 像素饱和；meta 无单位/内参；虽源码给出 655.35 counts/m，但逐帧标定未记录。
7. **不能声称 split 无泄漏** `[Observed]`：compact 内部 ID 级无重叠，但有 2 组跨 train/val_seen 的物理重复路径（不同 tid、相同 pose+action）；原始 train/val_seen 本身共享 232 个 path+action 签名；S train/val_seen 共享 293 个 trajectory_id。
8. **不能声称 1,886 条是 1,886 个独立场景/路径** `[Observed]`：49 组重复几何 → 1,837 条唯一路径；instruction 有 4,104 条且全唯一，但同一轨迹的 2–3 条指令高度相关。
9. **不能声称图像是原始 AerialVLN 发布帧** `[Observed-source]`：像素由本机 UE4 在参考 pose 重新渲染；标签与原始注解一致，但未与任何原始图像集做逐像素比对。
10. **不能声称连续动力学/动作噪声/真实飞行** `[Observed-source]`：动作是 8 个离散 token，步长固定（5/2/5 m、15°），pose 直接设置；没有连续控制、风扰、动力学或执行误差。

---

## 12. 未解决问题与建议

1. `[Observed]` 49 组重复几何路径的像素不同（中位 MAD 6.13/255，p95 35.24）。为什么相同 pose/action 的两次渲染不同？可能是动态场景、不同采集批次或渲染非确定性；需要查原始 LMDB/采集日志才能定论。
2. `[Observed]` scene 19 在 compact 和原始三 split 中都不存在（原始 scene 并集 25）；无法确认是原始数据就没有，还是本地下载缺失。若最终需要 26 场景完整覆盖，需核对官方文件。
3. `[Observed]` FOV/内参不在 NPZ meta；采集代码默认 90°/224×224/256×256，但没有逐文件验证。若做几何/深度监督，建议在重采时把 `fov_deg`、内外参写入 meta。
4. `[Observed]` `features_r50_bert_strat20/summary.json` 的 8 traj/2,197 帧差异已由 `extract_features.py` 的“只统计本次新抽取”逻辑解释；但 summary 没有记录 `already_cached` 的数量，无法从 summary 直接定位是哪 8 条。建议下次在 summary 里同时写 `already_cached_trajs/frames`。
5. `[Observed]` `dagger_m15_strat20` 只做了 summary/index 级检查（2×249 traj、66,489 frames、goal reach 135/249 与 92/249），没有逐帧审计。若要用它补 STOP 负例/失败分析，需要同样的帧-动作对齐与泄漏检查。
6. `[Inferred]` S 的 293 个 train/val_seen 共享 trajectory_id 是 S 的官方文件属性（与源文件 sha256 一致），但官方论文的 “paths” 计数与 trajectory_id 计数的关系仍需 Agent A/B 用论文口径解释；在写 benchmark 对比时不要把 “trajectory_id 不重叠” 当成 “路径不重叠”。

---

## 13. 证据字段索引（便于复核）

| 结论 | JSON / 字段 |
|---|---|
| 规模 1,886 / 384,722 / split | `geoecpt_metadata_audit.json.n_trajectories,total_frames_from_actions,frame_count_by_env,per_env` |
| 动作词表、STOP、非法动作 | `geoecpt_metadata_audit.json.actions_vocab_global,last_action_counts,stop_count_hist,n_illegal_action_tokens` |
| manifest vs NPZ | `geoecpt_alignment_audit.json.per_trajectory[].manifest_actions_equal_npz,manifest_start_diff_m` |
| 关联 1:1/1:many | `geoecpt_alignment_audit.json.compact.association` |
| 起点/动作/终点一致 | `geoecpt_alignment_audit.json.compact.start_diff_m,action_consistency,per_trajectory[].end_ref_diff_best_m` |
| pose 前后对齐 | `geoecpt_pose_action_audit.json.mean_match_rate_over_actions_1_2_3_4_5,boundary_test,verdict` |
| STOP 距离 | `geoecpt_stop_audit.json.overall.goal_dist_min_m,n_last_stop_but_gt20m,n_ended_without_stop` |
| JPEG/相邻帧 | `geoecpt_image_depth_audit.json.image,adjacent_frames` |
| depth | `geoecpt_image_depth_audit.json.depth.sentinel_65535_frac,non_sentinel_value_range,near_collision_proxy_frac_lt0p4m` |
| compact 泄漏 | `geoecpt_alignment_audit.json.compact_leak,compact_vs_raw_leak,raw.cross_split_path_action_signatures` |
| S 覆盖/泄漏 | `geoecpt_s_variant_overlap.json.compact_x_s_matrix_episodes,clean_s_assignment,s_vs_raw_identity_for_compact_episodes,s_internal_overlap` |

---

## 14. 一句话建议

若目标是 **AerialVLN-S**：把 GeoECPT 当作“S train 的 20% 子集 + 少量 smoke test”，按 episode_id 重关联并丢弃跨 split/非 S 轨迹；不要把它当 S 的官方评测集。若目标是 **原始 AerialVLN 的 8 动作 BC 预训练**：可原样使用，但需去重 49 组重复几何、过滤 12 条暗帧轨迹，并明确它是 20% 子集而非官方全量。
---

## 15. 更新 2026-12-05 11:26：与当前 AirSim 渲染的逐帧交叉验证

本机图形栈修好后，用官方 Unreal 场景真实渲染了 AerialVLN-S val_seen scene 3 的起点，并与 GeoECPT 同轨迹第 0 帧对比。

- episode：`39GAF6DQW0Y0YR5ICSCMUQXMTXOV1E`，trajectory `32TMVRKDHVWGTU9V1EFCBRPT1BH48R`，scene 3。
- 起点：GeoECPT `poses[0][:3] = [12.0446, 42.9085, -0.1627]`，与 S 标注 `start_position` 逐位一致。
- 渲染：`AirVLN env_3 + -RenderOffscreen -vulkan`，设置 224×224、FOV 90，`front_0`，`Scene`。
- 对比：灰度像素 Pearson 0.9855；32×32 分块均值 Pearson 0.9948；均值 31.1 vs 32.8。

结论：

- `[Observed]` GeoECPT 帧与当前官方场景的几何、相机、FOV、起点完全对齐；同一位置能复现同样的建筑、路障和构图。
- `[Observed]` 两者的颜色/曝光不同：GeoECPT 的路障偏橙、天空偏亮；当前 AirSim 渲染偏紫、整体更暗。差异来自渲染设置/后处理，不是相机位姿。
- `[Inferred]` GeoECPT 可以作为同一模拟器分布的视觉预训练数据；跨域差异主要是颜色与曝光，训练时应做颜色抖动或通道统计对齐，评测时不要用像素级阈值判断同源。
- 这条证据只覆盖 1 条轨迹的起点帧，不代表全量 384,722 帧都同源；更大范围的抽查仍未做。
