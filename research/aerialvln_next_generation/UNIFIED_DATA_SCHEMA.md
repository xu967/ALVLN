# 统一数据标准（候选稿）

- 日期：2026-12-05
- 状态：候选标准，等待本轮数据与论文核查结论确认后冻结 v1.0
- 适用：AerialVLN-S 主训练/评估体系；原始 AerialVLN 作为跨数据集对照；Verified 版本只作为可选清洗源
- 不适用：把 SAGE-3D、Wanderland、Compass、GeoECPT 等不同动作/场景体系直接混入同一训练表

## 1. 设计原则

1. **版本先行**：每条记录必须带 `source.version`、`source.revision`、`source.file_sha256`。没有版本号的记录不进入训练。
2. **公开评估与部署接口分离**：公开 benchmark 保留官方 8 动作空间与官方成功判定；部署适配层单独定义四动作接口，不在数据表里把 8 动作压成 4 动作。
3. **推理输入最小化**：模型推理只允许 RGB 与语言。位姿、目标坐标、参考路径、进度、距离、深度只可作为训练监督或评估字段，字段名统一加 `sup_` 前缀，数据加载器默认不返回。
4. **不伪造标签**：没有可靠标注的字段留空并写 `label_status: "unavailable"`，不用模型输出回填成“真值”。
5. **split 不可跨版本复用**：AerialVLN-S 的 val_unseen 含原始 AerialVLN test 的 episode。任何在原始 test 上做过的选择、预训练或阈值拟合，都必须在 S 的记录上标记 `contamination.original_test_overlap=true`。

## 2. 版本固定

| 角色 | 版本 | 本地/官方标识 | 用途 |
|---|---|---|---|
| 主训练+公开评估 | AerialVLN-S | HF `LeonMiao/AerialVLN-S`，revision `0fd2601d677b67c37e7394c134bafd557f55e0ca`；文件 sha256 见 `SOURCE_REFERENCES.md` | 主 benchmark；与 AeroAct 等近期工作可比 |
| 跨数据集对照 | AerialVLN | HF `LeonMiao/AerialVLN`，revision `07e42576f569d8e58d006ce1384734c5f34c6103`；`train.json` sha256 `1135f75e...bb6482`，`val_seen.json` `183f8cea...f107d6`，`val_unseen.json` `717bc0c6...87217f` | 长轨迹压力测试；不与 S 数值直接比较 |
| 可选清洗源 | AerialVLN-S-Verified | HF `LeonMiao/AerialVLN-S-Verified`，revision 见来源表 | 只做“清洗前后”消融；不能与 S 原始结果混报 |
| 可选全量清洗源 | AerialVLN-Verified | HF `LeonMiao/AerialVLN-Verified` | 只做全量长轨迹消融 |
| 不进入主表 | GeoECPT compact_rgbd | 本地 `/root/rivermind-data/geoecpt_vln/compact_rgbd`，`geoecpt.compact_traj.v1` | 独立预训练/复用审计，需先通过帧-动作对齐与 STOP 正确性检查 |

## 3. 记录粒度

- **scene**：官方 `scene_id`，整数。AerialVLN-S 共 17 个场景，12 个 seen（train+val_seen），5 个 unseen（val_unseen+test）。
- **path / trajectory**：一条专家参考路径。官方 JSON 用 `trajectory_id` 标识；同一路径可对应 1–3 条语言指令。
- **episode**：一条语言指令 + 一条参考路径 + 起终点。官方 `episode_id` 是主键；同一 `trajectory_id` 下的多条 episode 共享路径与动作。
- **step**：路径点/动作步。公开数据里 `actions[t]` 是从状态 `t` 执行到 `t+1` 的动作；最后一步 `actions[-1] = 0`（STOP）。

## 4. 规范记录（episode 级 JSONL）

```json
{
  "schema_version": "alvln.unified.v1",
  "source": {
    "dataset": "AerialVLN-S",
    "version": "official-kaggle-mirror",
    "split": "train",
    "revision": "0fd2601d677b67c37e7394c134bafd557f55e0ca",
    "file": "train.json",
    "file_sha256": "<实际值>",
    "license": "apache-2.0 (dataset card); original AerialVLN academic terms"
  },
  "episode_id": "31Z0PCVWUTDZWLGVWDTGUI0EQ9L7TX",
  "trajectory_id": "304QEQWK0XI2FYEAPUH6WAPGX8SO0R",
  "scene_id": 1,
  "instruction": {
    "text": "take off ...",
    "language": "en",
    "tokens": null,
    "num_words": 68,
    "source_field": "instruction.instruction_text"
  },
  "start": {
    "position_xyz": [-61.97829818725586, -447.7076721191406, -5.4343156814575195],
    "rotation_wxyz": [1.0, 0.0, 0.0, 0.0],
    "frame": "airsim_world_ned",
    "yaw_deg": null
  },
  "goals": [
    {"position_xyz": [-50.0, -440.0, -5.0], "frame": "airsim_world_ned", "radius_m": 20.0}
  ],
  "reference_path": {
    "points_xyz_rpy": [[-61.978, -447.708, -5.434, 0.0, 0.0, 0.0], "..."],
    "frame": "airsim_world_ned",
    "yaw_unit": "rad",
    "num_points": 257
  },
  "actions": {
    "space": "aerialvln8",
    "values": [4, 4, 3, 1, 0],
    "step_semantics": {
      "forward_m": 5.0,
      "up_down_m": 2.0,
      "left_right_m": 5.0,
      "turn_deg": 15.0
    }
  },
  "supervision": {
    "action_next": {"available": true, "source": "actions", "status": "exact"},
    "stop_terminal": {"available": true, "source": "actions[-1]==0", "status": "exact"},
    "success_at_stop": {"available": true, "source": "distance(goals, reference_path[-1]) <= 20", "status": "derived"},
    "progress": {"available": true, "source": "reference_path arc length", "status": "derived"},
    "subgoal_index": {"available": true, "source": "reference_path geometry", "status": "weak"},
    "instruction_span": {"available": false, "status": "unavailable"},
    "goal_visibility": {"available": false, "status": "unavailable_without_rendering"},
    "landmark_box": {"available": false, "status": "unavailable"}
  },
  "media": {
    "rgb": {"available": false, "reason": "official annotation has no rendered frames"},
    "depth": {"available": false, "reason": "not an inference input"}
  },
  "quality": {
    "illegal_action": false,
    "stop_only_trajectory": false,
    "short_trajectory": false,
    "duplicate_path": false,
    "original_test_overlap": false,
    "notes": []
  },
  "provenance": {
    "converter": "research/aerialvln_next_generation/EVIDENCE/scripts/convert_alvln.py",
    "converter_commit": null,
    "created_at": "2026-12-05T00:00:00Z"
  }
}
```

字段规则：

- 官方 `start_rotation` 是 `[w, x, y, z]` 顺序（AirSim 约定）；字段名用 `rotation_wxyz`，不要在转换时改序或重新归一化。
- `reference_path` 的每个点是 6 维 `[x, y, z, roll, pitch, yaw]`，`roll/pitch` 在官方数据中为 0，`yaw` 为弧度。转换器必须保留 6 维并显式写 `yaw_unit: "rad"`；不要把它压成 4 维或把第 4 个分量当 yaw。
- `goals[].radius_m` 默认 20.0 只用于评估，不是标注字段；训练标签如需距离，另存 `sup_goal_distance_m`。
- `actions.values` 保留官方 8 类整数，不在此表里映射成部署四动作。

## 5. 公开 8 动作空间

来源：AirVLN `airsim_plugin/airsim_settings.py:17-25,60-64`。

| id | 名称 | 物理含义 | 步长 |
|---:|---|---|---|
| 0 | STOP | 终止 episode | 无 |
| 1 | MOVE_FORWARD | 机头水平方向前进 | 5 m |
| 2 | TURN_LEFT | 偏航左转 | 15° |
| 3 | TURN_RIGHT | 偏航右转 | 15° |
| 4 | GO_UP | 世界坐标 z 减小（AirSim NED） | 2 m |
| 5 | GO_DOWN | 世界坐标 z 增大 | 2 m |
| 6 | MOVE_LEFT | 机体左侧平移 | 5 m |
| 7 | MOVE_RIGHT | 机体右侧平移 | 5 m |

注意：

- 上表是官方源码的定义。`MOVE_LEFT/MOVE_RIGHT` 是平移，不是转向；不能与 `TURN_LEFT/TURN_RIGHT` 合并。
- AerialVLN 原始 train 有 204 个动作值为 8/9 的非法样本；转换器必须把它们标成 `illegal_action=true`，训练时过滤，不得截断成 7 或 0。
- 部署四动作适配层单独定义，建议映射为 `STOP<-0`、`FORWARD<-1`、`YAW_LEFT<-2`、`YAW_RIGHT<-3`，升降/平移由飞控或上层策略另行处理。该映射只用于部署，不写回公开标签。

## 6. Split 与泄漏规则

| split | 用途 | 规则 |
|---|---|---|
| train | 训练 | 只允许 train 的 episode/path/scene |
| val_seen | 选模/早停 | 与 train 同场景但 path/episode 不相交；不得用 val_unseen 选模 |
| val_unseen | 报告 | 场景与 train 不相交；不得用于阈值/超参选择 |
| test | 最终报告 | 官方 test 标签不公开；本地只做提交前的存在性/聚合检查，不读样本调参 |

强制检查（转换器与训练入口都要跑）：

1. `episode_id` 在四个 split 内唯一；跨 split 不得重复。
2. 内部开发/测试 split 必须按 `trajectory_id` 和 `reference_path` 分组，路径不得跨 split。**官方 AerialVLN-S 的 val_seen 不满足这一条**：333 条 val_seen 中 305 条在共享 trajectory 上、321 条在 train 也有的 `reference_path` 上，319 条 val_seen path 中 308 条与 train 重叠，path-unseen 轨迹只有 27 条（11 条 path）。官方 val_seen 可以按官方协议报告，但不能当“新路径泛化”证据；内部选模应另建 path-disjoint dev。
3. `scene_id`：train+val_seen 与 val_unseen+test 场景集合不相交。
4. 若使用原始 AerialVLN 预训练再评 S，必须记录 `original_test_overlap`：S val_unseen 有 354 条 episode 来自原始 test，S test 有 552 条来自原始 test。用原始 test 做任何选择都污染 S val_unseen。
5. 若使用 Verified 版本，必须单独建表，不得把 Verified 的修改后的 actions 与原始 S 的 actions 混在同一 epoch。

## 7. 监督字段规范

### 7.1 可靠（exact）

- `action_next`：官方 `actions[t]`。8 类 CE。
- `stop_terminal`：`actions[-1] == 0`。用于 STOP 头的终态正例，但它只表示“专家选择停止”，不表示“任务成功”。
- `success_at_stop`：终点到 goal 的欧氏距离 `<= 20 m`。官方 SR 的定义；只用于评估与 STOP 正样本筛选，不是推理输入。
- `episode_length`、`path_length`、`num_instructions`：由注解直接计算。

### 7.2 派生/弱监督（derived/weak）

- `progress_t`：`1 - d(pose_t, goal)/d(start, goal)` 或沿参考路径弧长归一化。两种定义会产生不同标签，必须在字段里写 `definition`。
- `subgoal_index`：参考路径的转角/高度变化点；阈值需要实验确定，属于弱监督。
- `next_turn`：从 `actions` 的下一段首个非前进动作推导；只在动作段边界可靠。
- `stop_near_negative`：终点前 1–2 个动作、距离 goal 仍 >20 m 的帧；用于 STOP 难负样本，但要防止把“正在接近”误当负例。
- `visited_mask`：由参考路径几何推导，不是真实传感器历史。

### 7.3 不可用（unavailable）

- 指令片段与图像区域的对应（landmark grounding）：官方没有框/掩码/指代标注。
- 目标可见性：需要渲染帧 + 相机内参/外参 + 遮挡判断；官方注解不含这些。
- 碰撞/失败原因：官方注解只有动作序列，没有逐帧碰撞标志。
- 真实风扰/延迟/飞控状态：公开数据没有。

禁止：

- 把整句指令与轨迹所有帧作为 CLIP 对比学习正样本。
- 用模型预测的 goal 距离/可见性回填成训练标签后再声称是“真值”。
- 把 `stop_terminal` 直接当 `success`；两者在 AerialVLN 里不是同一个概念。

## 8. 媒体与帧引用

官方 AerialVLN 注解没有 RGB 帧。若后续渲染或复用 GeoECPT，帧记录单独建表：

```json
{
  "schema_version": "alvln.frame.v1",
  "source": "geoecpt.compact_traj.v1",
  "episode_id": "...",
  "trajectory_id": "...",
  "step_index": 12,
  "frame_path": "env_1/304Q....npz#rgb_jpeg[12]",
  "frame_sha256": "...",
  "width": 224,
  "height": 224,
  "camera": {"fov_deg": null, "intrinsics": null, "mount": null, "status": "unverified"},
  "timing": "pre_action",
  "action_at_step": 1,
  "pose_at_step": [0, 0, 0, 0, 0, 0, 0],
  "pose_frame": "airsim_world_ned"
}
```

`timing` 必须明确是动作前还是动作后。GeoECPT 的审计若不能证明，写 `unverified`，不要默认。

## 9. 存储与加载

- 规范表：`episodes.jsonl`（一行一 episode），`paths.jsonl`（一行一路径），`frames.parquet` 或 `frames.jsonl`（可选）。
- 大数组（RGB/深度）不放 JSONL；用 NPZ/WebDataset，帧表只存引用和哈希。
- 训练加载器默认只返回：`rgb`、`instruction_tokens`、`history_actions`（可选）、`action_next`、`stop_terminal`。`sup_*` 字段必须显式开关才返回。
- 归一化参数、相机参数、动作步长写入 `dataset_manifest.json`，不散落在训练脚本。

## 10. 转换与校验流程

1. 固定源文件 sha256 与 revision。
2. 读取 `instruction`、`goals`、`reference_path`、`actions`；本地镜像已是原生 JSON 对象/数组，若上游给的是字符串形式则先解析，保留原始值副本。
3. 生成 episode/path 表，跑 §6 的五项泄漏检查。
4. 生成派生标签，写 `label_status`。
5. 生成 `dataset_manifest.json`：计数、哈希、动作词表、长度分布、异常计数。
6. 训练入口启动时重跑轻量校验（主键唯一、动作范围、split 隔离），失败即停。
7. 任何过滤/重划 split 都生成新 `version`，不覆盖原始表。

## 11. 实现状态（2026-12-05）

已提供 `EVIDENCE/scripts/convert_alvln.py`，把 AerialVLN-S 转成上述记录格式：

```bash
python3 -I EVIDENCE/scripts/convert_alvln.py \
  --data-root /root/rivermind-data/scratch_audit/nextgen/variants \
  --dataset AerialVLN-S \
  --manifest EVIDENCE/json/unified_schema_manifest.json \
  --sample EVIDENCE/samples/unified_episode_sample.json
```

- 已在 S 的 train/val_seen/val_unseen/test 上跑通，`status=pass`，0 个硬错误。
- 计数：train 10,113 / val_seen 333 / val_unseen 531 / test 770；action steps 1,171,047 / 32,699 / 57,220。
- 质量标记：S train 6 条 stop-only/短轨迹；val_seen 321 条 path 与 train 重叠、305 条共享 trajectory；val_unseen 354 条原始 test 重叠；test 552 条原始 test 重叠。它们写入 `quality` 字段，不阻断转换，但训练/选模必须处理。
- `EVIDENCE/scripts/test_convert_alvln.py` 覆盖非法动作与跨 split 重复 episode_id 两个硬错误；当前通过。
- 完整 JSONL 默认不写入仓库，避免把 10k episode/1.17M 步的标注表提交进 git；需要时用 `--out-jsonl` 输出到数据盘。

## 12. 待确认

- 官方 `reference_path` 第 4 分量是 yaw 弧度还是角度；需要从 AirVLN 读取代码确认。
- 官方 test 是否提供评估服务器、是否接受 8 动作轨迹；需要 Agent F 核对。
- AerialVLN-S 的 `test.json` 实测 770 条，论文 Table 3 写 771；差异需在版本审计中解释。
- AerialVLN-S 的 path 计数：论文 3,371，JSON 的 `trajectory_id` 4,406、`reference_path` 3,840；需要统一“path”定义后再写入 manifest。
- Verified 版本的 action 修改是否仍满足官方动力学；未在模拟器验证前只能当清洗实验，不能当官方 benchmark 等价物。
