# ALVLN 真实语言指令与视觉语义审计（审计稿）

真实语言指令与视觉语义审计报告。只读原始索引与原始帧；不改写、不训练、不生成假样例。
本文件供主 Agent 合并；所有数字带分母，结论区分 **[观察]**（直接读到/看到）与 **[推断]**（由证据推得，仍可能被后续验证推翻）。

## 0. 结论摘要

1. **[观察] SAGE-3D raw train 有 656 条轨迹、12,089 条指令；`t5-640` 只有 90 集、90 条指令、8,941 帧；AerialVLN 有 20,514 集/20,514 条指令；Wanderland 只有 2/335 场景、36 集/36 条指令。**
2. **[观察] `t5-full-1155` 不是语言数据集：train+val 共 533 集、21,320 步，0/533 集有 `vln`/`instruction` 字段，0 张 PNG 在盘上。** “1155”不是指令数，且它与 `t5-640` 没有派生关系。
3. **[观察] v1/v2 训练只用了 `t5-640/collect_train` 的 75 条指令（75/12,089 = 0.6204% 的 SAGE raw 指令；75/90 = 83.33% 的 collect 指令）。15 条 collect_val 只用于选模，不进入梯度。**
4. **[观察] 90 条 collect 指令里有 45/90（50.0%）是“只有搬运/放置类动词、没有导航动词”的操纵句；0/90 含显式 stop/land；但数据有 72 个 STOP 正例。** STOP 主要是教师按 1.0 m 目标半径标出来的，不是语言里说“停”。
5. **[观察] 13 个 val STOP 正例中，按 60°×60° 相机 FOV 独立复算：5/13 的目标包围盒完全在 FOV 外，3/13 只有边缘（中心不在 FOV），5/13 中心在 FOV；5 个完全在外的主要是天花板灯/轨道灯（仰角 55–78°）和 1 个离屏画作。**
6. **[推断] 这批指令的核心问题不是“句子不真实”，而是“真实句子描述的是地面机器人的搬运/布置任务，而项目把它当成无人机飞到目标附近就停”。** SAGE 轨迹点 z=0.5 m（地面机器人高度），项目按 1.2 m 飞行；目标物体（书、酒、坚果、冰淇淋、台灯、画作）与飞行高度/相机 FOV 的对应关系没有在数据里建立。

## 1. 范围、封存与文件

### 1.1 读取范围

| 数据 | 读取内容 | 未读取 |
|---|---|---|
| SAGE-3D raw train | `pubdata/sage3d/vln/*/train/*.json` 5 个文件、5 个场景 | `test_*` 5 个文件只 stat |
| t5-640 | `collect_train` 75 集、`collect_val` 15 集，manifest/actions/PNG | 无 test |
| AerialVLN | `train.json`、`val_seen.json`、`val_unseen.json` | `test.json` 只 stat |
| Wanderland | 2 个场景的 `episodes.json` | 其余 333 场景未下载 |
| t5-full-1155 | `train/`、`val/` 的 manifest 与目录计数 | `test/` 66 个目录只计数 |

### 1.2 封存 test 记录（只记录存在性/大小）

| 封存项 | 路径 | 规模 | 处理 |
|---|---|---|---|
| SAGE test_Instruction_Unseen | `/root/rivermind-data/uav_rgb/pubdata/sage3d/vln/839992/test_Instruction_Unseen/test_trajectories_overall_0107_839992_simplify.json` | 604,430 B | 未打开 |
| SAGE test_Trajectory_Unseen | `/root/rivermind-data/uav_rgb/pubdata/sage3d/vln/840139/test_Trajectory_Unseen/test_trajectories_overall_0199_840139_simplify.json` | 780,393 B | 未打开 |
| SAGE test_Trajectory_Unseen | `/root/rivermind-data/uav_rgb/pubdata/sage3d/vln/840865/test_Trajectory_Unseen/test_trajectories_overall_0762_840865_simplify.json` | 259,960 B | 未打开 |
| SAGE test_Instruction_Unseen | `/root/rivermind-data/uav_rgb/pubdata/sage3d/vln/841012/test_Instruction_Unseen/test_trajectories_overall_0247_841012_simplify.json` | 509,457 B | 未打开 |
| SAGE test_Scene_Unseen | `/root/rivermind-data/uav_rgb/pubdata/sage3d/vln/841980/test_Scene_Unseen/test_trajectories_overall_0993_841980_simplify.json` | 676,871 B | 未打开 |
| 合计 | 5 个文件 | 2,831,111 B | 未打开 |
| AerialVLN test | `/root/rivermind-data/uav_rgb/downloads/AerialVLN/test.json` | 3,548,819 B | 未打开 |
| t5-full test | `/root/rivermind-data/uav_rgb/t5-full-1155/test/` | 66 个 episode 目录 | 未读 manifest/actions/PNG |

边界说明：转换后的 `3dgs-scenes/sage3d_*/scene.json` 内嵌了 `ti_*`/`ts_*`/`tt_*` 测试路线字段。结构探查时曾有一条 test 路线字段出现在终端输出；它没有被写入统计、样本或本报告，之后所有统计只使用 raw train 和 `scene.json` 的 `tr_` + `split=train` 路由。封存 JSON 本体没有打开。

### 1.3 本审计没有做的事

- 没有打开任何 SAGE/AerialVLN test 内容，没有导出 test 样本。
- 没有重跑模型、没有训练、没有改数据。
- 没有 AerialVLN 渲染帧/Wanderland 参考轨迹渲染帧；这两类只有文本、目标和路径索引。Wanderland 有学生闭环 rollout 帧，但那是策略相关证据，不是指令参考轨迹，本审计没有用它判断语义。
- 没有用 VLM 输出当原始事实；视觉结论来自原始 PNG 的人工目视 + 原始 label/pose 几何复算。

## 2. 规模：指令数、轨迹数、任务数、帧数

### 2.1 总表

| 数据集 | 文件/场景 | episode/任务 | 轨迹 | 指令 | 帧/点 | 说明 |
|---|---:|---:|---:|---:|---:|---|
| SAGE-3D raw train | 5 文件 / 5 场景 | 12,089 | 656 | 12,089 | 109,915 轨迹点 | 一条轨迹 8–20 句；无 RGB |
| t5-640 collect | 90 集 / 4 场景 | 90 | 90 | 90 | 8,941 帧 | 75 train + 15 val |
| AerialVLN train+val | 3 文件 / 25 场景 | 20,514 | 9,422（split×trajectory） | 20,514 | 4,072,379 路径点/动作 | 无本地 RGB |
| Wanderland | 2 场景 | 36 | 36 | 36 | 217 路径点 / 3,003 gt 点 | 仅 2/335 场景 |
| t5-full-1155 train+val | 533 集 | 533（无语言任务） | 533 | **0** | 21,320 步引用 / **0 PNG** | 不是语言数据集 |

定义：
- **指令数**：一条文本一条；SAGE 是 `instructions[]` 的元素数。
- **轨迹数**：SAGE 是 `samples[]`；collect 是 episode 目录；AerialVLN 用 `(split, trajectory_id)` 去重；Wanderland 是 episode。
- **任务数**：本审计把“轨迹×指令”算一个任务；collect/AerialVLN/Wanderland 是一集一指令。
- **帧数**：collect 的 PNG 数；SAGE 只有轨迹点；AerialVLN 只有 `reference_path`/`actions`；t5-full 的 actions 引用 21,320 个 `rgb_XXXXX.png`，但盘上 0 张。

### 2.2 SAGE raw train 分场景

来源：`/root/rivermind-data/uav_rgb/pubdata/sage3d/vln/<scene>/train/*.json`。

| 场景 | 轨迹 | 指令 | 轨迹点 | 5 种类型计数（Add_Causality / Area / Attribute / Scenario / Relative） |
|---|---:|---:|---:|---|
| 839992 | 195 | 3,530 | 28,312 | 731 / 707 / 700 / 696 / 696 |
| 840139 | 154 | 2,858 | 37,095 | 593 / 568 / 562 / 573 / 562 |
| 840865 | 99 | 1,825 | 11,348 | 376 / 370 / 358 / 364 / 357 |
| 841012 | 104 | 1,910 | 15,197 | 391 / 386 / 380 / 378 / 375 |
| 841150 | 104 | 1,966 | 17,963 | 404 / 393 / 387 / 394 / 388 |
| **合计** | **656** | **12,089** | **109,915** | 2,495 / 2,424 / 2,387 / 2,405 / 2,378 |

- **[观察] 656/656 条轨迹都有多于 1 句指令；每条轨迹指令数 min 8、p50 20、mean 18.43、max 20。** 同一轨迹的多句是同一 `(start,end)` 对的 5 种句式变体。
- 841980 只有 `test_Scene_Unseen`，没有 train JSON；839934 在 `pubdata/sage3d/vln/` 下没有 raw 目录（但 `3dgs-scenes/sage3d_839934` 有转换后的 scene.json）。这是数据树的不完整，不是本审计的遗漏。
- SAGE 原始 JSON 的 `points[].position` 是 `[x,y,z]`，z 恒为 0.5 m；`tools/scene_import_sage3d.py:19` 明确写“points 间距 0.05 m、z 恒为 0.5（SAGE 的地面机器人高度；本项目按 FLY_H_M 另算飞行高度）”，`:55` 设 `FLY_H_M=1.2`。

### 2.3 t5-640 collect 分 split/场景

来源：`/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/collect_{train,val}`；`batch_report.json` 核对 90/90 成功、8,941 PNG、`vln_ok=90`、`stop_ok=90`。

| split | 集数 | 帧数 | STOP 正例 | terminal_reason |
|---|---:|---:|---:|---|
| collect_train | 75 | 7,922 | 59 | agent_stop 59 / budget 10 / collision 6 |
| collect_val | 15 | 1,019 | 13 | agent_stop 13 / budget 2 |
| **合计** | **90** | **8,941** | **72** | agent_stop 72 / budget 12 / collision 6 |

分场景：`sage3d_840139` 25、`sage3d_841012` 25、`sage3d_841150` 25、`sage3d_839992` 15。90 集对应 90 个唯一 `(scene, route_name)`，没有同一轨迹的多集。

`vln` 字段完整性：90/90 有 `text`、`start_object`、`goal_object`；start 唯一 73 个、goal 唯一 79 个；缺失 0/90。90/90 文本与 raw SAGE 的 `(scene, trajectory_id, instruction_index)` **逐字相同**（0 mismatch、0 missing raw key）。这说明 collect 没有改写指令，只是从 raw 句池里选了一句。

### 2.4 AerialVLN 分 split

来源：`/root/rivermind-data/uav_rgb/downloads/AerialVLN/*.json`；所有 episode 的 `instruction` 对象只有 `instruction_text` 一个键。

| split | episodes/指令 | 唯一 episode_id | 唯一 trajectory_id | 场景数 | 指令 token p50 / p90 / max |
|---|---:|---:|---:|---:|---|
| train | 16,386 | 16,386 | 7,326 | 17 | 70 / 139 / 7,380 |
| val_seen | 1,818 | 1,818 | 1,154 | 16 | 71 / 144 / 756 |
| val_unseen | 2,310 | 2,310 | 942 | 8 | 70 / 134 / 440 |
| **合计** | **20,514** | 20,514 | 9,422 | 25（去重） | 71 / 139 / 7,380 |

- 每集恰好 1 个 `goals[]`（20,514/20,514），0 缺失；`reference_path` 点数与 `actions` 长度逐集相等，合计 4,072,379。
- **AerialVLN 没有 start/goal object 字段**：只有 `start_position`、`goals[].position`、`reference_path`、`actions`。因此“start/goal object”在 AerialVLN 是 0/20,514 可分析，不能假设有物体标签。
- 25 个场景 ID；三 split 有重叠场景（scene-level 划分不是本审计内容）。

### 2.5 Wanderland

来源：`/root/rivermind-data/uav_rgb/downloads/wanderland/{1MlUucug...,10nvb...}/episodes.json`。

- 2 个场景 × 18 集 = 36 集/36 条指令；36/36 文本唯一；0 空、0 重复。
- 指令长度：project token p50 69、mean 72.1、min 49、max 101；**36/36 > 32 token**。
- 每条 episode 1 个 goal position；无 object label 字段。`reference_path` 2–14 点/集，`gt_locations` 47–144 点/集；无本地 RGB。
- 36/36 含导航动词、36/36 含 stop/land、33/36 含 landmark 名词；这是长街道地标描述，不是 SAGE 的短句。

### 2.6 t5-full-1155

来源：`/root/rivermind-data/uav_rgb/t5-full-1155/{train,val}`。

| split | episodes | num_steps | PNG 在盘 | 有 `vln` 字段 | 非空指令 |
|---|---:|---:|---:|---:|---:|
| train | 463 | 18,520 | 0 | 0 | 0 |
| val | 70 | 2,800 | 0 | 0 | 0 |
| **合计** | **533** | **21,320** | **0** | **0/533** | **0/533** |

- **[观察] `episode_manifest.json` 没有 `vln`/`instruction` 字段；`actions.jsonl` 引用 `rgb_XXXXX.png`，但 train/val 下 0 张 PNG。**
- 它是 `sim/tools/collect_parallel.py` 的程序化 Gazebo 柱状世界（episode 200000–200599），与 SAGE 3DGS 的 `t5-640` 只是共用 “t5” 前缀，没有派生关系。
- 因此本数据集的“指令缺失率”= 533/533 = 100%；不能把它当语言数据算重复率/任务类型。

## 3. 分词口径、长度与重复率

### 3.1 分词口径

| 口径 | 定义 | 本报告用在哪 |
|---|---|---|
| 项目 `_TOKEN_RE` | `re.compile(r"[a-z0-9]+")` 作用于 `text.lower()`；标点当分隔；`don't`→`don`,`t` | 主口径；`/root/claude-code-backup-20261028/code/uav_rgb/proto/direct_vln.py:46,53` |
| 空格词 | `text.split()` | 对照 |
| 字符 | `len(text)`（含空格/标点） | 对照 |
| 模型上限 | `DEFAULT_MAX_INSTRUCTION_LEN=32`，`encode_instruction` 截断并补 pad | `proto/direct_vln.py:42,64,90`；v1/v2 config `max_instruction_len=32` |

### 3.2 长度

| 数据集 | n | project token min / p50 / mean / p90 / max | 空格词 p50 | 字符 p50 | >32 token |
|---|---:|---|---:|---:|---:|
| SAGE raw train | 12,089 | 5 / 14 / 13.99 / 17 / 28 | 14 | 75 | **0 / 12,089** |
| t5-640 collect | 90 | 8 / 14 / 13.98 / 17 / 22 | 13 | 74 | **0 / 90** |
| AerialVLN | 20,514 | 3 / 71 / 84.02 / 139 / 7,380 | 71 | 375 | **19,323 / 20,514 = 94.19%** |
| Wanderland | 36 | 49 / 69 / 72.14 / 88 / 101 | 69 | 384 | **36 / 36 = 100%** |
| t5-full | 0 | — | — | — | 0 指令 |

- **[观察] 只有 SAGE/collect 的句子能完整放进 32-token 模型预算；AerialVLN 94.19% 会被截断，Wanderland 100% 会被截断。** 按 32 token 截断，AerialVLN 会丢掉 1,074,289 个 token（分母 20,514 条）。
- **AerialVLN 长度尾部有异常**：train 最长 7,380 token / 41,778 字符；`>1000 字符` 618/16,386，`>256 token` 209/20,514（全 split 合计）。这些不是正常导航句，见 §8。
- SAGE/collect 没有超 32 的句子；collect 的 max 22 token，说明选句时偏向短语式模板。

### 3.3 重复率

“句级精确重复”= 完全相同的字符串；“归一化重复”= `_TOKEN_RE` 小写分词后以单空格连接再比较（大小写/标点差异会被合并）。

| 数据集 | 指令 | 唯一精确 | 精确重复行/率 | 唯一归一化 | 归一化重复行/率 | 重复文本数 |
|---|---:|---:|---:|---:|---:|---:|
| SAGE raw train | 12,089 | 12,079 | 10 / 0.083% | 12,077 | 12 / 0.099% | 10 |
| t5-640 collect | 90 | 90 | 0 / 0% | 90 | 0 / 0% | 0 |
| AerialVLN | 20,514 | 20,513 | 1 / 0.0049% | 20,513 | 1 / 0.0049% | 1 |
| Wanderland | 36 | 36 | 0 / 0% | 36 | 0 / 0% | 0 |
| t5-full | 0 | 0 | — | 0 | — | 0 |

**精确重复率低，不代表句子多样。** 用“前 4 个 token 相同”的模板前缀统计：

| 数据集 | 分母 | 前 4 token 与别人相同的行 | 比例 | 最高频前缀 |
|---|---:|---:|---:|---|
| SAGE raw train | 12,089 | 7,432 | **61.48%** | `move the body pillow` 59；`take the body pillow` 59；`bring the body pillow` 54 |
| t5-640 collect | 90 | 0 | 0% | 90 条各不同（选句时已按轨迹/句式轮换） |
| AerialVLN | 20,514 | 18,268 | **89.05%** | `take off and turn` 4,108；`lift off and turn` 1,522；`take off and fly` 525 |
| Wanderland | 36 | 36 | **100%** | `at start face the` 23；`at the start face` 8；`at start face down` 5 |

- **[观察] SAGE 的重复主要是“同一模板换物体/换句式”；10 条精确重复只是冰山一角。**
- **[观察] AerialVLN 的重复主要是“take off/lift off + turn ... + proceed ...”路线模板；89% 共享前 4 token，但 exact 只有 1 条重复。**
- **[观察] Wanderland 36 条全部以 “At START, face ...” 开头，但后续地标描述各异；模板开头不应被当成 36 条独立语言风格。**
- 归一化只合并大小写/标点；没有做“同义词/物体名替换”的语义去重，因此 61%/89%/100% 只是**下界**性质的模板重复证据。

## 4. 任务类型与 start/goal object

### 4.1 SAGE / collect 的 5 种指令类型

SAGE raw train 的类型计数见 §2.2。collect 90 集的类型分布：

| instruction_type | collect 集数 | 帧数 | STOP 正例 | 说明 |
|---|---:|---:|---:|---|
| Add_Causality | 24 | 2,077 | 19 | “把 X 拿到 Y”/因果场景 |
| Attribute-based | 21 | 2,197 | 18 | “找有某属性的物体/区域” |
| Area-based | 20 | 2,062 | 15 | “从 A 区到 B 区” |
| Scenario_Driven | 13 | 1,419 | 10 | “做饭结束后/客人想要…” |
| Relative_Relationship | 12 | 1,186 | 10 | “离…最近的/最远的” |
| **合计** | **90** | **8,941** | **72** | |

SAGE raw 的类型是均衡的（每类 2,378–2,495），且每条轨迹的 15/20 句就是 5 类 × 3–4 个变体；这支持“上游按类型生成”，不是自由采集（见 §5.1）。

### 4.2 start/goal object

| 数据集 | start object | goal object | 缺失 |
|---|---|---|---|
| SAGE raw train | 140 个唯一；0 缺失 | 320 个唯一；0 缺失 | 0/12,089 |
| t5-640 collect | 73 个唯一；0 缺失 | 79 个唯一；0 缺失 | 0/90 |
| AerialVLN | **无字段** | **无字段**（只有 position） | 20,514/20,514 无 object label |
| Wanderland | 原始只有 `start_position` | 原始只有 `goals[].position` | 36/36 无 object label |
| t5-full | 无 | 无 | 533/533 |

collect 的 goal object 高频类型（按去掉尾部 `_数字` 后统计）：downlights 6、wine 5、ornament 5、decorative painting 5、wardrobe 4、book 4、body pillow 3、wall 3、curtain 3、chair 3、clothes 3、box 3；还有 nut、ice cubes、knife、canned food、red wine glass、slippers 等小物体。

- **[观察] SAGE/collect 的 goal 很多是“小物体/容器/衣物/食物”，不是“建筑地标”。**
- **[推断] 这些 goal 对地面服务机器人有意义；对 1.2 m 飞行、只输出 4 个高层动作 + STOP 的无人机，很多目标既看不见也够不着。** 这是任务可行性问题，不是文本语法问题。
- **不要假设 AerialVLN/Wanderland 有 object 标签**：它们只有坐标/路径；本审计没有把“建筑/街道”硬映射成 object 类别。

### 4.3 AerialVLN 的任务类型（关键词覆盖，非官方标签）

AerialVLN 没有 instruction_type 字段；以下是规则关键词覆盖，分母 20,514，句子可同时命中多类：

| 关键词类别 | 命中 | 比例 | 例子 |
|---|---:|---:|---|
| 导航动词（go/head/fly/turn/proceed/land…） | 20,261 | 98.77% | `turn left ... proceed forward ... land` |
| 地标/建筑物名词 | 19,522 | 95.16% | `yellow building`, `blue building`, `bridge`, `roof` |
| 显式 stop/land/halt | 13,848 | 67.51% | `stop at bridge`, `land next to...` |
| take off/rise/ascend/dive/height | 14,343 | 69.92% | `take off to first floor height` |
| 搬运类动词 | 2,531 | 12.34% | 多数是 `take off` 被排除后的 `bring/take...`；仅 18 条无导航动词 |
| 只有搬运、没有导航 | 18 | 0.09% | 极端短句/噪声 |

- **[观察] AerialVLN 绝大多数是“起飞—转弯—沿地标飞—降落/停止”的长路线指令；67.5% 明说 stop/land。**
- **[观察] 但其文本长度中位 71 token，远超 32-token 模型上限；即使语义清楚，v1/v2 的文本编码器也装不下。** v1/v2 没有用 AerialVLN 训练，这一点不构成训练集缺陷，但构成“若要用 AerialVLN 必须改文本预算”的约束。

### 4.4 Wanderland 的任务类型

- 36/36 含导航动词，36/36 含 stop/land，33/36 含 landmark；每条都是“At START, face..., walk..., stop when...”的长街道描述。
- 转换后的 eval manifest 把它标成 `Street_Landmark_Long`（`exp-m3-retrain.../eval_wanderland_subgoal/episodes.jsonl`），但 raw `episodes.json` 没有 type 字段；本审计只统计，不改写。
- 36/36 > 32 token，故也不进 v1/v2 的 32-token 文本预算。

## 5. 标注来源与转换链

### 5.1 SAGE raw JSON 是人工/模板/生成？

**[观察] 原始字段名是 `generated_instruction`**，每条 instruction 还有 `instruction_type`、`start`、`end`、`scene_id`；结构见 `tools/scene_import_sage3d.py:17`：

```
scenes[0].samples[i] = {trajectory_id, instructions[{instruction_type, start, end, generated_instruction, scene_id}], points[...]}
```

**[观察] 统计特征**：
- 5 种类型几乎等量（2,378–2,495），每条轨迹 8–20 句，中位 20；
- 每条轨迹的句子围绕同一个 `(start,end)` 对，按 Add_Causality/Scenario_Driven/Relative_Relationship/Attribute-based/Area-based 分组，每组 3–4 句；
- 前 4 token 重复率 61.48%，最高频前缀是 `move the body pillow`/`take the body pillow`/`bring the body pillow`；
- exact 重复只有 10 条，但模板句大量存在。

**[推断] 这更像是上游用场景物体标签 + 类型模板/生成模型批量产生的句子，而不是人工逐句撰写。**
- 支持：字段名 `generated_instruction`、类型均衡、每轨迹 5 类变体、模板前缀重复。
- 不能证明：具体是纯模板、LLM 还是混合；本地没有 SAGE 生成器源码/数据卡生成脚本。
- 因此本报告只写“上游生成/模板化”，**不写“GPT 生成”**；没有生成源码就明确注明“生成方法未确认”。

### 5.2 AerialVLN

- 来源：HF mirror `LeonMiao/AerialVLN` rev `07e42576...`，原始 ICCV 2023 AerialVLN；本地 `manifest.json` 记录了 4 个 JSON 的字节数和 LFS 哈希。
- `README.md` 说明另有 AerialVLN-Verified/AerialVLN-S-Verified，用 ViRC-7B + 约 150 小时人工校验修正 noisy instruction texts、corrupted characters、collision actions 等；**本地下载的是原始 mirror，不是 Verified**。这与本审计发现的 12 条 essay 文本、13 条 <=8 token 短句、1 条 exact 重复是相容的。
- 本地没有生成代码；不能逐句判断人工/模板。**[推断] 从 “take off and turn” 占 4,108 条、前 4 token 重复 89% 看，原始指令有强路线模板结构；但 AerialVLN 论文/README 的定位是人工标注数据集，具体每句来源未核实。**

### 5.3 Wanderland

- 原始 `episodes.json` 的 `instruction` 是长街道地标描述；本地没有生成代码；转换器 `tools/scene_import_wanderland.py` 把它作为 `Street_Landmark_Long` 文本传入。
- **[推断] 文本风格与“At START, face... Walk forward... Stop when...”模板一致，且有 100% 相同开头；但后续地标细节各异，可能是人工/半自动生成。未确认。**

### 5.4 项目如何转换到 t5-*

**t5-full-1155 与 t5-640 是两条独立管线，不能混为一谈。**

| 产物 | 来源 | 指令是否参与 | 证据 |
|---|---|---|---|
| `t5-full-1155` | `sim/tools/collect_parallel.py` 程序化 Gazebo/SDF；teacher `plan_action` | **否，0 指令** | `collection_manifest.json` 的 `command`/`template`；533 集 manifest 无 `vln` |
| `3dgs-scenes/sage3d_*/scene.json` | SAGE raw JSON + InteriorGS 3DGS PLY；A* 路线过滤 | 是，`routes[].sage.instructions` 全量保留 | `tools/scene_import_sage3d.py:414-434`（读 raw）、`:466-493`（过滤）、`:726-740`（写 scene.json） |
| `exp-m3.../collect_{train,val}` | `sim/3dgs/run_vln.py` 采集 teacher 轨迹 | 是，每条航线选 1 句 | `sim/3dgs/vln.py:174-185`（episodes）、`:217-232`（one_per_route）；`train.py:516-519` |
| `t5-640-batch` | 对上述 90 集做 640×640 重渲染 | 文本/stop 标签原样保留 | `tools/rerender_640.py:335,364`；`batch_report.json` 的 `vln_ok=90`、`stop_ok=90` |

**转换细节（观察）**：
- `routes_from_vln()` 把 SAGE `points` 的第一点当 spawn、最后一点当 waypoint，朝向取路径 0.6 m 处；`instructions` 全部保留（`scene_import_sage3d.py:414-434`）。
- `judge_route()` 过滤：A* 无路径、起点/终点被占据、净空 < 机体半径 + 0.095 m、A* 长度 > 1.3×SAGE 长度、起终点直线距离 < 2.0 m 都丢弃（`:466-493`）。所以 scene.json 的 150 条 839992 train 路线对应 raw 195 条（少 45 条），指令也少 808 条（raw 3,530 → scene 2,722）。
- 多阶段路线是项目拼的：`chain_multi_stage_routes()` 取每条单段路线的**第 1 句**，加 `First,`/`Then,`/`Finally,` 前缀拼成一条长指令（`:551,582`）。这不是 SAGE 原始多阶段标注。90 集 collect 的 `route_contract` 全为 None（`batch_report.json`），没有用 multi-stage。
- `sim/3dgs/vln.py:174-185` 把每条 instruction 拉平成 `(route_index, instruction_index)` 任务；`one_per_route()` 按句式轮换，每条航线只留 1 句（`:217-232`），所以 90 集只有 90 句，而不是 1,653 句。

**输入角色**：

| 模态 | 是否是学生输入 | 证据 |
|---|---|---|
| RGB 640×640 帧 | **是** | v1/v2 `scan_episodes` 读 `frame`；`proto/train_direct_vln.py:203-225` |
| 指令文本 | **是**，32 token 截断 | `vln.text` → `encode_instruction`；`:242` |
| 坐标/轨迹/waypoint | **否**（用于 teacher 标签、评估、场景 spawn） | `direct_vln.py` 文档明确“不接收深度/位姿/目标坐标”；loader 只读 frames/text/actions/stops |
| 深度 | 否（t5-640 `depth_ref=null`） | `batch_report.json`/manifest |
| 模板 | 无独立模板；SAGE 文本直接作为输入；multi-stage 前缀是项目加的，但 90 集未用 | `scene_import_sage3d.py:551,582` |

## 6. 指令与动作/轨迹的对应；训练使用

### 6.1 同一轨迹多指令 vs 实际使用

- SAGE raw：656 条轨迹 × 12,089 句；每条轨迹 8–20 句，**656/656 都是多指令轨迹**。
- 90 集 collect 用到的 90 条轨迹，其 raw 父句池共 **1,653 句**（每条 8–20，mean 18.37）；实际只用了 90 句（5.44%），**1,563 句未进入 collect**。
- v1/v2 只用 collect_train 75 集；因此：
  - 训练使用 75 / 12,089 = **0.6204%** 的 SAGE raw 指令；
  - 训练使用 75 / 90 = **83.33%** 的 collect 指令；
  - 15 / 90 = 16.67% 的 collect_val 只用于 early stop/选模，不做梯度更新；
  - AerialVLN 20,514、Wanderland 36、t5-full 0 均未进入 v1/v2 训练（`exp-direct-dino-v1.../train_config.json`、v2 config 的 `train_root`/`val_root` 均指向 t5-640）。
- **[观察] 每条 collect 指令对应 1 条轨迹；没有“同一轨迹多集”的重复训练。**
- **[推断] v1/v2 的语言多样性上限是 75 句、5 种 SAGE 类型、4 个场景；不是 12,089 句的 SAGE 分布。**

### 6.2 STOP 标签与语言

- 90 集：72 个 STOP 正例（80.0% 的集），59 train / 13 val；stop 都出现在最后一步（`stop_is_final_rate=1.0`，`stop_stats.json`）。
- **0/90 条指令含显式 `stop`/`land`/`halt`**；72 个 STOP 正例的目标半径都是 1.0 m（`stop_radius_counts`）。也就是说，标签是 teacher 按“到 waypoint 1 m 内”产生的，语言没有说“停”。
- 按类型：Add_Causality 24 集/19 stop；Attribute 21/18；Area 20/15；Scenario 13/10；Relative 12/10。每类都有 STOP，说明 STOP 不是某一类句式独有。
- 90 集动作帧合计 8,941；STOP 正例率 72/8,941 = 0.805%。动作以 FORWARD 为主（collect 全体约 6,241/8,941），STOP/SAFE 只占小头；具体动作审计属于另一 Agent 的 `work/action`，本报告不重复。
- 既有报告记录 v1/v2 的 val STOP recall=0/13（`docs/worklog/2026-12-04-1912-direct-v1-v2-memory-closure.md` 的表格；本审计未重跑模型）。**[推断] 语言里没有“stop”，STOP 又只由 13 个 val 正例监督，模型没有文本线索；这与 0/13 的失败是相容的，但不能据此单独归因。**
- AerialVLN：20,514/20,514 集最后动作都是 0（stop），reference_path 与 actions 等长；67.51% 指令明说 stop/land。**[观察] 它的“停”在语言和动作上都更明确；但它没有被 v1/v2 使用。**

### 6.3 指令-目标-轨迹一致性（结构性）

- 90/90 collect 文本与 raw SAGE 逐字匹配，说明“指令-轨迹”索引没有错位。
- 但同一 `(start,end)` 的 5 类句子只是说法不同，目标点完全相同；**[推断] “语言换一句”不改变轨迹/目标，语言对轨迹的因果作用在数据层面很弱**（这也是 SAGE 每轨迹多句的结构决定的）。
- 90 集 goal object 中大量是 wine/nut/ice cubes/book/clothes 等小物体；轨迹终点是 SAGE 最后一点（waypoint），不是物体中心。`supplied_goal_waypoint` 与 goal object 的关系是“物体附近 1 m”，不是“物体坐标”。**[观察] 这会造成“目标名对、目标点偏”的语义误差。**

## 7. 代表性轨迹的连续图像 + 动作核查

方法：从 `t5-640/collect_{train,val}` 取 10 条（5 种 SAGE 类型 × 2）+ 2 条额外 STOP 正例；每条取 0%、25%、50%、75%、100% 五帧，按时间顺序看 PNG，动作/距 waypoint 距离由 `actions.jsonl` 的 `pose_before` 计算。contact sheet 与真实原文在：
`/root/claude-code-backup-20261028/audit-2026-12-04-alvln/INSTRUCTION_SAMPLES/`

| 样本 | 类型 | 指令原文（逐字） | 连续帧/动作观察 | 分类 |
|---|---|---|---|---|
| `sage3d_839992/tr_3/3` | Add_Causality | Place the book beneath the ceiling downlights for a clearer display. | 5 帧从暗室走向玻璃门/窗；动作 FWD→LEFT→FWD→SAFE STOP；**画面里没有书、没有 downlight**；终点 goal_xy 0.87 m，但 downlights_2 包围盒完全在 FOV 外（仰角 72.85–75.02°）。 | **描述但不可见** + 操作不可执行 |
| `sage3d_841012/tr_7/2` | Add_Causality | Fold any clothes left by the window and put them into the wardrobe in the third bedroom. | 起点床上/台面有衣物，5 帧逐步接近白色衣柜；终点衣柜占画面中心，goal_xy 0.94 m；**衣柜可见且一致，但没有“折叠/放入”动作**。 | **地标一致，动作不可执行** |
| `sage3d_839992/tr_18/6` | Attribute-based | Head to the wall art featuring vivid decorative elements. | 从走廊到展示墙，画面出现多幅 framed wall art + 大幅墙面织物；终点黑框画/展示板在中心，goal_xy 0.92 m。 | **一致（粗类别）**；具体是哪一幅 decorative_painting_5 未确认 |
| `sage3d_839992/tr_14/15` | Attribute-based | Place the book in the display zone that features wall-mounted artwork. | 5 帧沿红色展示墙走，墙面 artwork 可见；终点目标画作只在右边缘（FOV 20%，中心不在）；**书没有出现**。 | **部分一致/目标仅边缘可见** |
| `sage3d_839992/tr_4/16` | Area-based | Enter the showroom, and proceed to the display area with the stands. | 从展柜旁走到展台，终点展台/展品在画面中心，goal_xy 0.86 m；box_1 在右下展台上可见。 | **一致** |
| `sage3d_841012/tr_26/9` | Area-based | Take an item from Bedroom 2 to the washroom area. | 从卧室柜子走到大窗/窗帘，终点窗帘占满画面，goal_xy 0.92 m；**没有“item”，也没有可识别的 washroom 设施**。 | **证据不足/场景语义不明确** |
| `sage3d_839992/tr_15/8` | Relative_Relationship | Go to the decorative painting located furthest along the perimeter wall from the display cabinet. | 从大幅墙面织物/展柜向右移动，终点是一幅黑白 framed painting，中心可见，goal_xy 0.87 m。 | **目标一致；“furthest from cabinet”关系无法从单视角验证** |
| `sage3d_839992/tr_19/11` | Relative_Relationship | Look up and walk towards the nearest ceiling light above your position. | 5 帧始终平视，走到玻璃门/窗；**没有抬头动作，也没有 ceiling light**；downlights_1 的 xy 距 0.03 m，但仰角 73.31–75.52°，完全在 FOV 外。 | **描述但不可见**；指令要求“look up”与固定 pitch 相机不一致 |
| `sage3d_840139/tr_21/6` | Scenario_Driven | Prepare a cozy reading area by moving the body pillow to the e-reader location. | 起点床上可见 body pillow；中段出现大屏/小屏幕；终点是人物海报，e-reader 身份不明确，goal_xy 0.92 m。 | **证据不足** + 操作不可执行 |
| `sage3d_841012/tr_18/5` | Scenario_Driven | Once cooking is finished, check the living room lights for tonight’s family gathering. | 起点餐客厅有成排小 downlights；随后穿过客厅到窗/窗帘，终点画面无灯，goal_xy 0.98 m；downlights_16 在 FOV 外。 | **描述但终点目标不可见**；“cooking finished”无视觉证据 |
| `sage3d_839992/tr_10/12` | Attribute-based（STOP 正例） | Go to the area with the uniquely designed wall surface after leaving the display stand. | 119 帧穿过红色展墙/展柜，终点是展柜+深红墙；目标墙面包围盒只有 4% 在 FOV 边缘，中心不在；**“uniquely designed wall surface”具体是哪一面无法确认**。 | **部分一致/证据不足** |
| `sage3d_839992/tr_13/0` | Add_Causality（STOP 正例） | Please adjust the lighting to better illuminate the wall painting. | 97 帧经过雕塑/展柜，终点画面里确实有一幅黑白画；但 `decorative_painting_10` 的 10 个同类 label 全部在 FOV 外，**看到的画很可能是另一个实例**；无灯光调节动作。 | **描述但目标身份不一致/证据不足** |

**“未描述”部分**：12 条轨迹的终点画面都包含指令没提的元素（门/窗、展柜、墙面织物、雕塑），说明指令只覆盖场景的部分约束。这不是错误本身，但意味着“指令-视觉”不是一一对应；不能把画面里的任意物体当成指令目标。

**分类汇总（12 条）**：
- 一致/粗类别：4 条（tr_7_2 衣柜、tr_18_6 墙艺、tr_4_16 展台、tr_15_8 画作；其中 tr_7_2 的动作不可执行）。
- 部分一致/边缘：2 条（tr_14_15、tr_10_12）。
- 描述但不可见/身份不一致：4 条（tr_3_3、tr_19_11、tr_18_5、tr_13_0）。
- 证据不足/场景语义不明：2 条（tr_26_9、tr_21_6）。

## 8. 13 个 val STOP 正例的真实指令与终止目标

### 8.1 独立几何复算方法

来源与独立脚本：
- 13 个正例：`/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/collect_val/*/*/episode_manifest.json` + `actions.jsonl` 的 `stop_requested=true` 行（每集 1 行）。
- label：`/root/rivermind-data/uav_rgb/pubdata/sage3d/interiorgs_labels/0107_839992/labels.json` 的 125 个 bbox（world 系）。
- 坐标：`episode/scene.json` 的 `nav_to_world`（180° z 旋转）；相机位姿用 stop 行的 `pose_before`，yaw 用 `yaw_before`；相机 640×640、60°×60°、pitch 0。
- 方法：bbox 取 5×5×5 点，world→nav，算水平相对方位与仰角；`|bearing|<=30°`、`|elev|<=30°`、距离>=0.2 m 为 inside；同时报最近同类 label 的中心像素。
- 脚本：`/root/claude-code-backup-20261028/audit-2026-12-04-alvln/verify_stop_visibility.py`；输出 `INSTRUCTION_SAMPLES/stop13_visibility.json`。

### 8.2 13 个正例逐条

`any` = 至少一个 bbox 采样点在 FOV；`frac` = 采样点 inside 比例；`center` = bbox 中心在 FOV。分母均为 13。

| # | episode_key | goal_object | 指令类型 | any | frac | center | 终止帧目视观察 |
|---:|---|---|---|---:|---:|---|---|
| 1 | `sage3d_839992/tr_10/12` | wall_design_1 | Attribute-based | 是 | 0.04 | 否 | 展柜+深红墙；目标墙面只在边缘，具体“unique wall surface”无法确认 |
| 2 | `sage3d_839992/tr_13/0` | decorative_painting_10 | Add_Causality | **否** | 0.00 | 否 | 画面有一幅黑白画，但 10 个同类 label 全在 FOV 外；看到的可能是另一幅 |
| 3 | `sage3d_839992/tr_14/15` | decorative_painting_9 | Attribute-based | 是 | 0.20 | 否 | 墙面 artwork 可见，目标画在右边缘；书没有出现 |
| 4 | `sage3d_839992/tr_15/8` | decorative_painting_3 | Relative_Relationship | 是 | 1.00 | **是** | 黑白 framed painting 在中心，视觉一致 |
| 5 | `sage3d_839992/tr_17/9` | bulkhead_1 | Relative_Relationship | 是 | 0.28 | 否 | 墙面织物/展柜/黑色结构框可见；bulkhead 只能算部分可见，box/storage rack 未见 |
| 6 | `sage3d_839992/tr_18/6` | decorative_painting_5 | Attribute-based | 是 | 1.00 | **是** | 墙面 framed art/展示板在中心 |
| 7 | `sage3d_839992/tr_19/11` | downlights_1 | Relative_Relationship | **否** | 0.00 | 否 | 玻璃门/窗；ceiling light 在头顶，仰角 73.31–75.52°，完全在 FOV 外；相机没有抬头 |
| 8 | `sage3d_839992/tr_1/1` | track_light_8 | Add_Causality | **否** | 0.00 | 否 | 展柜/带红光的展示区可见；track light 本体在头顶（仰角 64.15–74.14°）不在 FOV；书状物在展台上 |
| 9 | `sage3d_839992/tr_2/2` | track_light_4 | Add_Causality | **否** | 0.00 | 否 | 走廊/红墙；画面有一个小 ceiling light，但 track_light_4 的 label 仰角 54.94–78.33°，在 FOV 外，可能是另一个灯具 |
| 10 | `sage3d_839992/tr_3/3` | downlights_2 | Add_Causality | **否** | 0.00 | 否 | 玻璃门/窗；downlights 仰角 72.85–75.02°，不在 FOV；书没有出现 |
| 11 | `sage3d_839992/tr_4/16` | box_1 | Area-based | 是 | 1.00 | **是** | 展台和 box 在画面中心，视觉一致 |
| 12 | `sage3d_839992/tr_8/18` | decorative_painting_10 | Area-based | 是 | 1.00 | **是** | framed painting 在中心，视觉一致 |
| 13 | `sage3d_839992/tr_9/19` | decorative_pendant_1 | Area-based | 是 | 0.65 | **是** | 墙面织物+带照片的 framed display；几何中心在 FOV，但“decorative pendant”具体实例不明确 |

### 8.3 汇总

- **完全在 FOV 外：5/13**：`tr_13_0`（画作实例）、`tr_19_11`（downlight）、`tr_1_1`（track light）、`tr_2_2`（track light）、`tr_3_3`（downlight）。其中 4 个是天花板灯具，仰角 55–78°；1 个是离屏画作。
- **只有边缘、中心不在：3/13**：`tr_10_12` 4%、`tr_14_15` 20%、`tr_17_9` 28%。
- **中心在 FOV：5/13**：`tr_15_8`、`tr_18_6`、`tr_4_16`、`tr_8_18`、`tr_9_19`。其中 `tr_9_19` 的“pendant”身份仍需确认。
- **[观察] 5/13 的 STOP 正例在最后一步看不到目标本体；8/13 至少能看到目标 bbox 的一部分，但只有 5/13 中心可见。**
- 与主 Agent 的 `/root/claude-code-backup-20261028/audit-2026-12-04-alvln/STATISTICS/stop_goal_visibility.json` 独立对照：13/13 的 `any_bbox_point_in_fov` 二元结论一致；`center_in_fov` 是本报告新增字段。采样密度不同（主 Agent 7×7×7=343 点，本审计 5×5×5=125 点），frac 不可直接逐位比较，但“完全在外/有交集”的结论一致。
- **身份 caveat**：同类 label 数量 4–21 个（decorative painting 10、downlights 21、track light 8）；本方法只取“离 waypoint 最近的同类 bbox”，**不等于实例身份**。`tr_13_0` 的画面里有一幅画、但所有 `decorative_painting_10` 候选都在 FOV 外，这是“目标身份不可确认”的直接例子，不应写成“目标可见”。
- **相机 mount offset**：主方法忽略 4.5 cm 前移/1.5 cm 上移；主 Agent 的 `goal_visibility_independent.json` 有 with_mount 敏感性字段；本审计没有独立重算 mount，但二元结论与主方法一致。未做项明确列出。

## 9. 异常样本索引

完整机器可读索引：`/root/claude-code-backup-20261028/audit-2026-12-04-alvln/anomaly_index.json`。

| 异常类别 | 计数/分母 | 代表样本/路径 | 性质 |
|---|---|---|---|
| 空/缺失指令 | t5-full 533/533；其他 0 | `/root/rivermind-data/uav_rgb/t5-full-1155/train/200000/episode_manifest.json`（无 `vln`） | 观察 |
| 空/缺失指令 | SAGE 0/12,089；collect 0/90；Aerial 0/20,514；Wanderland 0/36 | 各 manifest/JSON | 观察 |
| 超长（>32 token） | Aerial 19,323/20,514 (94.19%)；Wanderland 36/36；SAGE 0/12,089；collect 0/90 | Aerial `train.json`；Wanderland `episodes.json` | 观察 |
| Aerial 污染长文 | 12/16,386 train（0.073%）；最长 7,380 token/41,778 chars | train episode `3DY4FPOOAAMORW4ZAMR10HFZW3KRVN`（essay）；12 个 ID 全在 `anomaly_index.json` | 观察；**[推断] 非导航文本混入** |
| Aerial 短噪声 | 13/16,386 train（<=8 token）；val 0 | `39PAAFCODVY17BHREBWW0WGH02QVTL`：`lift. straight. down.`；`3LEIZ60CDSXZWGDNH2GIU2S1JEM9ZX`：`looks lie using google maps. cute little town.` | 观察；非导航/不可执行 |
| SAGE exact 重复 | 10/12,089（0.083%） | 例：`Please move the ornament from the display stand to the cabinet.`（2 次）；`Go from the bedroom to the living room.`（2 次）；完整 keys 在 `anomaly_index.json` | 观察 |
| Aerial exact 重复 | 1/20,514 | 两篇相同 essay（15,284 chars） | 观察 |
| 模板重复 | SAGE 前 4 token 重复 61.48%；Aerial 89.05%；Wanderland 100% | `prefix_stats.json` | 观察（下界） |
| 文本-动作不可执行 | collect 45/90 manipulation-only（50.0%）；SAGE 5,325/12,089（44.0%） | 例：tr_3_3 “Place the book...”、tr_7_2 “Fold any clothes...”、tr_19_11 “Look up...” | 观察 + **[推断] 无人机无法执行** |
| 无显式 stop 语言 | collect 0/90；SAGE 6/12,089（0.05%） | 72 个 STOP 正例的目标半径均 1.0 m | 观察；**[推断] stop 由 teacher 半径定义** |
| STOP 目标不在 FOV | 5/13；边缘 3/13；中心 5/13 | 见 §8.2 | 几何观察 + 目视 |
| 目标身份不可确认 | 13/13 都只做同类 bbox 匹配；同类候选 4–21 个 | `tr_13_0` 最典型 | 方法限制 |
| 无 object 标签 | Aerial 20,514/20,514；Wanderland 36/36 | 两数据只有 goal position | 观察 |
| t5-full 无帧 | 21,320 步引用 / 0 PNG | `/root/rivermind-data/uav_rgb/t5-full-1155/train/*/actions.jsonl` | 观察 |
| 封存 test 未读 | SAGE 5 文件/2,831,111 B；Aerial 3,548,819 B；t5-full 66 目录 | 见 §1.2 | 观察 |

## 10. 结论：观察、推断、未确认

### 10.1 可直接支持的事实（观察）

1. SAGE raw train 656 轨迹/12,089 指令；collect 90 集/90 指令/8,941 帧；AerialVLN 20,514 集；Wanderland 36 集；t5-full 0 指令、0 PNG。
2. collect 90/90 文本与 raw SAGE 逐字一致；15 条 val 只用于选模；75 条 train 进 v1/v2。
3. 90 条 collect 中有 45 条只有搬运/放置动词、没有导航动词；0 条显式 stop/land；72 个 STOP 正例。
4. 13 个 val STOP 正例中 5 个目标完全在 60°×60° FOV 外，3 个仅边缘，5 个中心可见。
5. 12 条代表性轨迹的连续帧显示：柜子/画作/展台等大目标有时可见；书、酒、坚果、灯等小目标/天花板目标经常不可见；没有一条轨迹显示无人机执行“搬/放/折/调灯”。
6. AerialVLN 94.19% 的指令 >32 token；Wanderland 100%；SAGE/collect 0%。Aerial 有 12 条 essay 污染、13 条 <=8 token 噪声；SAGE 有 10 条 exact 重复但 61.48% 共享前 4 token。

### 10.2 有证据支持的推断

1. **SAGE 指令是上游生成/模板化的地面机器人任务文本**，不是为本项目无人机导航写的；字段名、类型均衡、每轨迹 5 类变体、模板前缀重复都支持这一点。具体生成方法未确认。
2. **“导航到目标附近并停”与“把书放到灯下/把衣服折进衣柜/抬头看灯”之间存在任务可行性断层。** 轨迹能到目标附近，但语言要求的操作没有对应动作空间；STOP 只表示“到 waypoint 1 m 内”。
3. **STOP 语言监督很弱**：0/90 显式 stop，72 个正例全部由教师半径产生；这不必然导致模型失败，但意味着模型不能从文本里学到“何时停”。
4. **目标可见性受高度/FOV 影响**：SAGE 原始轨迹 z=0.5 m，项目飞 1.2 m；天花板灯仰角 55–78°、低处画作/桌面物体低于相机，都会落到 60°×60° FOV 外。13 个 STOP 的 5 个 FOV 外案例与这个几何解释一致。

### 10.3 未确认/不能写成事实

- SAGE 的具体生成器（模板 vs LLM vs 混合）没有本地源码；只确认字段名和统计特征。
- `decorative_painting_10` 等目标的具体实例身份没有人工标注核对；同类 bbox 最近≠同名实例。
- AerialVLN/Wanderland 的视觉语义没有本地参考帧可核，标为 **待验证**；本报告不判断“目标是否可见”。t5-full 没有 PNG，视觉语义同样 **待验证**。
- 封存 test 的指令分布、重复率、目标可见性没有读，不能外推。
- 12 条视觉样本不是 90 集的随机样本；选样偏向 STOP 正例和 5 种类型，不能当总体比例。13 个 STOP 是 val 全量，但它们参与过 v1/v2 选模，不是独立 holdout。
- 相机 mount offset 未独立重算；主 Agent 的 with_mount 字段只做了交叉参考。

## 11. 复现与产物

所有新增文件只在：
`/root/claude-code-backup-20261028/audit-2026-12-04-alvln/`

| 文件 | 内容 |
|---|---|
| `extract_instruction_stats.py` | 读取 raw SAGE/AerialVLN/Wanderland/t5-full/collect，生成统计 |
| `instruction_stats.json` | 主统计（规模、长度、重复、类型、per-scene、anomalies） |
| `build_anomaly_index.py` | 异常索引 + 模板前缀统计 |
| `anomaly_index.json` | 空/超长/重复/STOP-FOV/封存索引 |
| `prefix_stats.json` | 前 4/6/8 token 模板重复 |
| `verify_stop_visibility.py` | 13 个 STOP 的独立 FOV 几何复算 |
| `INSTRUCTION_SAMPLES/stop13_visibility.json` | 13 个正例的逐 label 结果 |
| `build_samples.py` | 生成 12 条 SAGE contact sheet + 文本索引 |
| `INSTRUCTION_SAMPLES/samples_index.json` | 真实原文 + 轨迹路径 + 帧索引 |
| `INSTRUCTION_SAMPLES/samples.md` | 人类可读的真实原文/路径 |
| `INSTRUCTION_SAMPLES/frames/*.png` | 12 条 SAGE 五帧 contact sheet + 13 STOP 终止帧网格 |

复现命令（只读）：

```bash
cd /root/claude-code-backup-20261028/audit-2026-12-04-alvln
python3 -I scripts/extract_instruction_stats.py --out instruction_stats.json
python3 -I scripts/instruction_verify_stop_visibility.py
python3 -I scripts/instruction_build_samples.py
python3 -I scripts/instruction_build_anomaly_index.py
```

依赖：Python 3 标准库 + Pillow（仅 contact sheet）。没有读取 test 内容，没有训练，没有修改源数据。
