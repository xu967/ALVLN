# ALVLN STOP 专项审计（审计稿）

日期：2026-12-04
范围：只读审计 `proto/`、`sim/3dgs/`、`tools/`、v1/v2 实验产物、`t5-640-batch-20261204-0205`、`t5-full-1155` 允许划分、`task73-v1-cfsitl-Yqw7XH`。
未做：训练、闭环、改阈值、改模型、飞行指令。`t5-full-1155/test` 只计数（66 集），未读取样本。
证据等级：**[已核实]** 代码/原始字段/逐行复算；**[观察]** 原始图像/日志直接可见；**[推断]** 有数据支撑但未做控制实验；**[待验证]** 证据不足。

---

## 0. 结论摘要

**[已核实]**

1. STOP 不是 4 个飞控动作之一，而是独立 bool `stop_requested`；判定条件是**动作前 xy 位姿到 episode waypoint 的欧氏距离 <= stop_radius**，z 不参与。本批 640 数据 `stop_radius=1.0 m`（不是代码默认的 0.5 m）。
2. 640 数据 72 个 STOP 正例（train 59 + val 13）逐行复算 **0 错配**：
   - val：13/13 正例、1006/1006 负例一致，共 1019 行；
   - train：59/59 正例、7863/7863 负例一致，共 7922 行。
3. 72/72 个正例行同时满足：`stop_requested=True`、`stop_expert=True`、`near_goal=1`、`action_expert=0 (SAFE_NEUTRAL)`、是该集最后一行、terminal `agent_stop`。
4. 640 重渲染与源 collect **1:1 对齐**：90/90 集、8941/8941 行的 `action_expert`、`stop_requested`、`pose_before` 完全相同；8941/8941 帧存在且 640x640。未发现“数据错位/标签错位”证据。
5. v1 在 val 0.5 阈值：STOP TP=0、FP=2、FN=13、TN=1004，precision=0、recall=0、AUC=0.7230（13 正 / 1006 负）。
6. v2 在 val 0.5 阈值：STOP TP=0、FP=5、FN=13、TN=1001，precision=0、recall=0、AUC=0.7069。
7. v1 memory ablation：reset16 与 carry_episode 都 TP=0/13；AUC 0.7229 vs 0.7300。**“记忆不足”不成立为唯一/主要原因**（至少不能解释该 checkpoint 的 13 个正例全部低于 0.5）。
8. task73 75 步复核：`YAW_LEFT=38`、`YAW_RIGHT=37`、`FORWARD=0`、`SAFE=0`、`STOP=0`；terminal `budget_exhausted`；无碰撞；路径总长 0.5485 m；到 waypoint 起点 4.5389 m、最近 4.5386 m、终点 4.5769 m。WORKLOG 的 38/37/0/0 **[已核实]**。
9. 超时不是这些产物中的终点类型：t5-640 90 集 terminal 仅有 `agent_stop` 59+13、`budget_exhausted` 10+2、`collision` 6；task73 是 `budget_exhausted`。策略 timeout 只会走 invalid/error。
10. task73 75 张保存帧的离线重放（冻结 v1，GPU bf16；`scripts/replay_task73_memory.py`）复现实际动作：carry **75/75**；reset16 **71/75**；reset_each **65/75**。三种模式都是 FORWARD=0、SAFE=0；STOP 最大概率分别 **0.0301 / 0.0591 / 0.0591**。同帧换 5 种指令（`scripts/replay_task73_language.py`）仍没有 FORWARD；`You have arrived. Stop now.` 的 STOP 最大概率只有 **0.1620**。这是离线前向，不是反事实闭环；它把 task73 的“无 STOP”从“文件里看不到分数”推进到“分数确实远低于 0.5”。

**[推断]**

10. STOP 监督只存在于 0.86-1.0 m 的薄壳：val 正例距离 0.8602-0.9909 m（中位 0.9223，距边界中位 0.0777 m）；每个正例的前一帧都在 1.002-1.135 m，即刚好在半径外。半径改成 0.8 m 时 val/train 正例变 0/0；改成 1.1 m 时变 23/115 行。标签对 10-15 cm 的位姿差极端敏感。
11. 5/13 val 正例的“最近同类目标 bbox”完全在 60°×60° 相机 FOV 外；其中 4 个是 ceiling/track light（目标 z=4.20-4.36 m，相机 z≈1.19 m，仰角 55-78°；相机 pitch=0，动作集无 pitch）。另有 1 个 painting（tr_13_0）的最近绘画框在左侧 FOV 外。
12. v1 的最高 STOP 分数出现在距目标 4.9-5.7 m 的负例（0.52-0.57），图像为近距格栅/人体模型；STOP 分数不是目标距离的单调函数。说明阈值以外还存在场景内容混杂。
13. val 是留出场景 839992（15 集），train 是 3 个其他场景（840139/841012/841150，各 25 集）。13 个 val 正例中有 10/13 的 goal_object 类别**没有作为训练 75 集的 goal 出现过**（decorative_painting 5、track_light 2、wall_design 1、bulkhead 1、decorative_pendant 1）。但其中多数并非“训练场景里没有这种物体”：decorative_painting 在 841012/841150 的 non-goal labels 中分别有 3/8 个，wall_design 在 840139/841150 有 8/2 个，bulkhead 在 841150 有 1 个，decorative_pendant 在 840139 有 1 个；只有 track_light 在 3 个训练场景 labels 中都没有。准确说法是“新 goal 类别的 STOP 监督缺失/稀少”，不是“训练场景完全没见过这些物体”。跨场景 + 新终点监督泛化是竞争解释。
14. 因此，当前最可信的机制不是“单一阈值没调好”，也不是已确认的“数据错位/记忆不足”，而是：**监督定义是特权坐标的 1 m 近距壳，而学生输入只有单帧 RGB + 指令 + hidden；边界视觉差异小，部分目标实例根本不在画面内，且 10/13 正例的 goal 类别没有训练 STOP 监督。** 这是 [推断]，尚未用控制实验证明。

**[待验证]**

- 单帧 RGB 接口能否学到 1 m 边界；
- 场景外观、语言 grounding、距离不可观测三者的相对贡献；
- task73 的原始逐步 stop_prob（trace 未记录；离线重放已给出 75 帧的分数，但不是原始日志）；
- C++ 主线的 STOP 表现（它可接收 near_goal 条件并在验证集选阈值，和 v1/v2 不是同一问题）。

---

## 1. 停止逻辑定位（源码）

完整的源码调用链、行号和片段见 `STOP_CALLCHAIN.md`。这里只列结论性位置：

| 位置 | 作用 |
|---|---|
| `proto/direct_vln.py:37,207-208,301-330` | 4 动作 softmax + 独立 STOP sigmoid；`stop_prob>=0.5` 硬编码 |
| `proto/direct_dino_adapter.py:28,73-94` | 推理只接收 RGB、instruction tokens、hidden；STOP 转 `task_stop` |
| `proto/train_direct_vln.py:214-229` | 训练读取 `stop_requested` 作为 STOP 标签 |
| `proto/train_direct_vln.py:280-285,350-360` | STOP BCE，`pos_weight=(N-P)/P` |
| `proto/train_direct_vln.py:977-1011` | checkpoint 只按 4 类动作 macro-F1 选择 |
| `sim/3dgs/planner.py:58,419-431` | 教师：xy 距 waypoint <= stop_radius → SAFE + stop_requested |
| `sim/3dgs/collect_3dgs.py:531-537,571-584,633-637` | STOP 行强制 SAFE；写 stop_requested/stop_expert/near_goal；`agent_stop` 后立即 break |
| `sim/3dgs/collect_3dgs.py:644-651` | 旧 goal-stop：连续 3 步 SAFE + 动作前在半径内；本批 0 集 |
| `sim/3dgs/run_vln.py:112-126,663-664,1028-1032` | direct_dino 显式 STOP 闭环入口 |
| `sim/3dgs/vln.py:26,425,437` | 旧 STOP_STREAK=3；success 必须 stopped；oracle_success 只看半径 |
| `tools/preprocess.py:756-763,1482-1519,1712-1719` | B 栈：优先 stop_expert，写 aux stop_target |
| `src/include/uavrgb/checkpoint.hpp:67,84`；`vln_head.hpp:66,81` | B 栈：验证集选 STOP 阈值，pos_weight 截断 20 |

**动作接口的 STOP/SAFE 区分**：显式 STOP 模式下，`SAFE_NEUTRAL` 只表示这一帧不动，不会终止；只有 `stop_requested=True` 会终止。旧 `legacy-safe` 才把连续 3 步 SAFE 当喊停。v1/v2/task73 都走显式 STOP。

仓库里还存在其他 STOP 变体，本审计只把教师坐标 STOP 与 direct-DINO sigmoid STOP 作为 640 数据/模型的主线：`reactive.ReactiveGoalPolicy` 用 near_goal + 前向深度（`reactive.py:177-180`）；`StudentAdapter` 用模型 `last_stop_requested` 或 grounder `confirmed_target`（`collect_3dgs.py:257-262`）；direct VLM 让 LLM 直接输出 `task_stop`（`run_vln.py:87-109`，底层 `direct_policy.py:138-193` + `direct_action_worker.py:8-12`，靠 stop_receipt 提交）；C++ 主线用可选 near_goal 条件 + checkpoint 阈值（`src/include/uavrgb/vln_head.hpp`）。这些都没有在本次 v1/v2 评测中启用。

**“成功”的独立定义**：`sim/3dgs/vln.py:425` 要求 `stopped and not collided and ne<=radius`；仅仅飞进半径不算 success，只算 `oracle_success`。这是“到达但未停”和“任务成功”的分界。

---

## 2. 数据与标签复算

### 2.1 数据集分母

| 数据集 | episodes | frames/rows | STOP 正例 | 负例 | 标签复算错配 | terminal |
|---|---:|---:|---:|---:|---:|---|
| `t5-640 .../collect_train` | 75 | 7922 | 59 | 7863 | 0 / 7922 | agent_stop 59, budget 10, collision 6 |
| `t5-640 .../collect_val` | 15 | 1019 | 13 | 1006 | 0 / 1019 | agent_stop 13, budget 2 |
| `t5-full-1155/train` | 463 | 18520 | 0（无字段） | — | 无法复算 | 无 terminal 字段；全部 num_steps=requested_steps=40 |
| `t5-full-1155/val` | 70 | 2800 | 0（无字段） | — | 无法复算 | 同上；全部 40 步 |
| `t5-full-1155/test` | 66（仅计数） | 未读取 | 未读取 | 未读取 | 未读取 | 封存 |

关键点：**历史“13 个 STOP 正样本”来自 `t5-640-batch-20261204-0205/collect_val`，不是 `t5-full-1155`。** `t5-full-1155` 的 train/val 既没有 `stop_requested` 字段，也没有 waypoint（463/463 train、70/70 val 的 scene.json 都是 pillar 模板，只有 spawn，无 `waypoint`/`vln` 键），因此无法复算停止条件；其 manifest 也没有 terminal_reason。`t5-full-1155/test` 只做了目录计数，未读样本。

### 2.2 标签条件

来自代码和数据：

```
stop = hypot(pose_before.x - waypoint.x,
             pose_before.y - waypoint.y) <= stop_radius
```

- `stop_radius=1.0`（15/15 val、75/75 train manifest）。
- 用 `pose_before`（动作前），不是 `pose_gt`。
- xy 平面，z 不参与。
- waypoint 来自 `manifest.waypoint` / `vln.supplied_goal_waypoint`，两者一致。
- 判定在动作选择前；该步随即执行 SAFE 并结束。

证据：
- `sim/3dgs/planner.py:425-431`；
- `sim/3dgs/collect_3dgs.py:531-537,633-637`；
- `tools/scan_stop_labels.py` 复算，输出 `STATISTICS/stop_label_scan.json` / `stop_steps.jsonl`。

### 2.3 半径敏感性（同一份轨迹，只改判定半径）

| 半径 m | val 正例行 | val 正例集 | train 正例行 | train 正例集 |
|---:|---:|---:|---:|---:|
| 0.5 | 0 | 0 | 0 | 0 |
| 0.8 | 0 | 0 | 0 | 0 |
| 0.9 | 5 | 5 | 11 | 11 |
| 0.95 | 8 | 8 | 32 | 32 |
| **1.0（记录值）** | **13** | **13** | **59** | **59** |
| 1.05 | 18 | 13 | 81 | 60 |
| 1.1 | 23 | 13 | 115 | 61 |
| 1.2 | 37 | 13 | 172 | 63 |
| 1.5 | 71 | 13 | 326 | 63 |

解读：STOP 类只存在于 0.86-1.0 m 的薄壳；半径 0.8 m 时训练/验证都没有正例。任何超过 ~1 cm 的位姿误差都可能翻转标签。这是 [已核实] 的数据事实；它对可学习性的影响是 [推断]。

### 2.4 边界与前一帧

- val 正例动作前距离：min 0.8602、median 0.9223、max 0.9909 m；距 1.0 m 边界 margin：min 0.0091、median 0.0777、max 0.1398 m。
- train 正例：min 0.8445、median 0.9438、max 0.9970 m。
- 每个正例的前一帧（同 episode，step-1）：val 1.002-1.135 m；train 1.0002-1.1786 m。**所有 72 个正例的前一帧都在半径外，且只远 0.0002-0.179 m。**
- 图像层面：13 个 val 正例的最后一对相邻帧 MAE 为 5.30-33.33，处于该 episode 抽样相邻帧 MAE 的 0.42-1.70 倍（中位比值约 1.05）。这不是严格的视觉可分性证明，但说明“进圈前一帧”和“进圈后一帧”没有明显的全局画面突变。

### 2.5 标签时序不连续（3 个 train 集）

以下 3 个 train episode 的**最后一步结束时**已进入 1.0 m，但因为判定在动作前，最后动作时距离仍 >1.0 m，所以没有 STOP 行，episode 以 budget 结束：

| episode | rows | 最后动作前距离 | 最后 pose_gt 距离 | 标签 |
|---|---:|---:|---:|---|
| `sage3d_841012/tr_19_8` | 79 | 1.0198 | 0.8363 | 0 STOP |
| `sage3d_841012/tr_27_2` | 68 | 1.0920 | 0.9365 | 0 STOP |
| `sage3d_841150/tr_4_5` | 112 | 1.1046 | 0.9446 | 0 STOP |

这 3 集按 `oracle_success` 是“到达”，按 `success` 是失败（未 STOP）。它们也是训练负例（最后一帧动作前仍在圈外，图像与标签本身不矛盾），但说明“进入半径”和“STOP 标签”相差一步。

---

## 3. 13 个 val STOP 正例

### 3.1 统计与逐样本

val：15 集 / 1019 帧；正例 13 行 / 13 集；负例 1006 行。13/13 正例都是最后一帧、`action_expert=0`、`stop_expert=True`、`near_goal=1`、terminal `agent_stop`。

| episode | goal_object | step | 动作前距离 m | SAFE 后距离 m | v1 reset16 score | v1 carry score | 最近同类 bbox 在 FOV | bbox ins_id |
|---|---|---:|---:|---:|---:|---:|---|---|
| `sage3d_839992/tr_10_12` | wall_design_1 | 118 | 0.9556 | 0.8680 | 0.0110 | 0.0141 | 边缘 4% | 139 |
| `sage3d_839992/tr_13_0` | decorative_painting_10 | 96 | 0.9307 | 0.8360 | 0.0174 | 0.0088 | 外 | 158 |
| `sage3d_839992/tr_14_15` | decorative_painting_9 | 33 | 0.8846 | 0.7932 | 0.0169 | 0.0264 | 边缘 20% | 159 |
| `sage3d_839992/tr_15_8` | decorative_painting_3 | 13 | 0.8726 | 0.7461 | 0.4111 | 0.4111 | 100% | 159 |
| `sage3d_839992/tr_17_9` | bulkhead_1 | 34 | 0.9890 | 0.8878 | 0.0110 | 0.0169 | 边缘 28% | 155 |
| `sage3d_839992/tr_18_6` | decorative_painting_5 | 38 | 0.9223 | 0.8195 | 0.3558 | 0.4378 | 100% | 158 |
| `sage3d_839992/tr_19_11` | downlights_1 | 20 | 0.8660 | 0.7744 | 0.0379 | 0.0583 | 外 | 174 |
| `sage3d_839992/tr_1_1` | track_light_8 | 74 | 0.9909 | 0.8931 | 0.0076 | 0.0086 | 外 | 202 |
| `sage3d_839992/tr_2_2` | track_light_4 | 28 | 0.9043 | 0.9166 | 0.0174 | 0.0188 | 外 | 198 |
| `sage3d_839992/tr_3_3` | downlights_2 | 21 | 0.8728 | 0.7813 | 0.0408 | 0.0592 | 外 | 175 |
| `sage3d_839992/tr_4_16` | box_1 | 23 | 0.8602 | 0.7492 | 0.1303 | 0.1510 | 100% | 106 |
| `sage3d_839992/tr_8_18` | decorative_painting_10 | 162 | 0.9766 | 0.8594 | 0.0289 | 0.0396 | 100% | 158 |
| `sage3d_839992/tr_9_19` | decorative_pendant_1 | 42 | 0.9861 | 0.8822 | 0.0280 | 0.0307 | 65% | 84 |

说明：`SAFE 后距离` 是执行 STOP 那一步 SAFE 窗口后的 pose_gt 距离；因为 STOP 行只有一步 SAFE，动作前距离才是标签判据。

### 3.2 画面观察（原始 PNG，不用 VLM 输出当事实）

图像目录：`/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/collect_val/sage3d_839992/<route>/rgb_XXXXX.png`。证据拼图：`evidence/stop/val_stop_sheet_A.png`、`evidence/stop/val_stop_sheet_B.png`、`evidence/stop/val_budget_sheet.png`。

| episode | 最后一帧文件 | [观察] 画面内容 | [推断] 与指令/终点一致性 |
|---|---|---|---|
| tr_10_12 | `tr_10_12/rgb_00118.png` | 前景红色展台 + 模糊深色墙；wall design 无可辨识边界 | 目标区域可能在画面内但实例不清晰；不能确认“wall_design_1” |
| tr_13_0 | `tr_13_0/rgb_00096.png` | 中央偏左一幅大画（拱廊图案），右侧红墙/黑框 | 画面里有画，但几何最近的 8 个 painting bbox 都在左侧 FOV 外；可见大画更可能是 3.418 m 外的另一个实例 ins85。[推断] 目标实例不可见 |
| tr_14_15 | `tr_14_15/rgb_00033.png` | 两幅植物画/挂饰，墙边展台 | 最近 painting bbox 有 20% 在 FOV 边缘；目标部分可见 |
| tr_15_8 | `tr_15_8/rgb_00013.png` | 同一组植物画，画面居中 | 目标 bbox 100% 在 FOV；STOP score 最高 0.411 |
| tr_17_9 | `tr_17_9/rgb_00034.png` | 挂饰 + 画框 + 墙 | bulkhead bbox 28% 在 FOV；目标部分可见 |
| tr_18_6 | `tr_18_6/rgb_00038.png` | 植物画/挂饰居中 | 目标 bbox 100% 在 FOV；score 0.356 |
| tr_19_11 | `tr_19_11/rgb_00020.png` | 一扇门/窗，蓝色天空；画面上方无天花板 | downlights_1 在 z=4.20 m、仰角 73-76°，FOV 外；视觉上完全看不到目标 |
| tr_1_1 | `tr_1_1/rgb_00074.png` | 左侧书架/书，中央黑色墙面，右侧发光展柜 | track_light_8 在 z=4.36 m、仰角 64-74°，FOV 外；可见“发光展柜”但看不到 track light 本体 |
| tr_2_2 | `tr_2_2/rgb_00028.png` | 左侧近距黑墙，中央远处房间/画，右侧红墙和黑白画 | track_light_4 在 0.514 m 处、仰角 55-78°，FOV 外；画面顶部有远处天花板/小灯，但不是目标 |
| tr_3_3 | `tr_3_3/rgb_00021.png` | 门/窗 + 蓝色天空，左侧黑墙 | downlights_2 仰角 73-75°，FOV 外 |
| tr_4_16 | `tr_4_16/rgb_00023.png` | 展台、书、透明展示盒、墙上街景大画 | box_1 bbox 100% 在 FOV；可见展示盒/展台，与 “display area with the stands” 大体一致 |
| tr_8_18 | `tr_8_18/rgb_00162.png` | 植物画/挂饰居中 | 目标 bbox 100% 在 FOV |
| tr_9_19 | `tr_9_19/rgb_00042.png` | 大幅编织挂饰 + 小画框 | decorative_pendant_1 bbox 65% 在 FOV；可见悬挂物，和“pendant”一致 |

**结论边界**：

- [已核实] 13/13 是最后一帧，标签与位姿复算一致；没有发现“最后一帧错位/标签写错”。
- [观察] 4 个 ceiling goal（tr_19_11、tr_1_1、tr_2_2、tr_3_3）画面里看不到目标；tr_13_0 的目标实例很可能在 FOV 外。
- [推断] 这些样本的 STOP 证据不可能来自“看见目标本体”，只能来自场景/语言/近距纹理等替代线索；但 8/13 目标 bbox 部分或全部在 FOV，仍 TP=0，说明“目标不可见”不能单独解释全部失败。
- [待验证] 可见目标样本中，模型是否只是没有学会“距离”而不是“目标识别”。

### 3.3 目标可见性独立复核（含主 Agent 线索）

主 Agent 的 `scripts/stop_goal_visibility.py` 结论是 5/13 最近同类 bbox 完全在 FOV 外。本审计用独立脚本 `scripts/stop_verify_goal_visibility.py` 从原始 `labels.json`、`scene.json nav_to_world`、`actions.jsonl` 最后位姿/yaw 复算，得到**同样的 5/13**：

| 样本 | 目标 | 最近 ins | 距 waypoint | bbox rel bearing | bbox elevation | FOV 内采样点 | 结论 |
|---|---|---|---:|---|---|---:|---|
| tr_19_11 | downlights_1 | 174 | 0.032 m | -0.78..7.68° | 73.31..75.52° | 0/125 | 外（垂直） |
| tr_1_1 | track_light_8 | 202 | 0.677 m | -64.9..8.25° | 64.15..74.25° | 0/125 | 外（垂直） |
| tr_2_2 | track_light_4 | 198 | 0.514 m | 12.11..24.39° | 54.94..78.33° | 0/125 | 外（垂直） |
| tr_3_3 | downlights_2 | 175 | 0.032 m | 2.76..10.83° | 72.85..75.02° | 0/125 | 外（垂直） |
| tr_13_0 | decorative_painting_10 | 158 | 0.409 m | -48.13..-35.81° | -22.47..-12.22° | 0/125 | 外（水平） |

独立复算的额外发现（与主 Agent 结论不矛盾，但需记录）：

- tr_2_2 的最近目标（ins198）不可见，但同一场景有 4 个更远的 track light（ins199-202，4.9-9.3 m）在 FOV 内。若“目标实例”未验证，不能把“画面里没有 track light”说死；但按最近 waypoint 的实例，目标不可见。
- tr_13_0 的最近 8 个 painting（ins156-163，0.409-0.653 m）全部在左侧 FOV 外；唯一在 FOV 内的 painting 是 ins85（3.418 m）。所以画面中央那幅大画几乎肯定不是 STOP 对应的目标实例。
- tr_14_15 的最近 painting bbox 只有 20% 在 FOV 边缘；这解释了“画面里能看到画，但几何上目标只在边缘”的差异。
- 相机安装偏移（4.5 cm 前、1.5 cm 上）作为敏感性检查：5/13 的“外”结论不变。
- 身份 caveat：这是“最近同类 bbox”，不是经验证的目标实例；只能作为可观测性筛查，不能单独证明 STOP 根因。
- 与主 Agent 方法的分歧/一致：主 Agent 用 7×7×7 采样 + 最近同类 bbox，本审计用 5×5×5 采样 + 全部同类候选 + 相机安装偏移敏感性。两者对“5/13 最近 bbox 完全在 FOV 外”的结论一致；本审计额外发现 tr_2_2/tr_13_0 有**其他同类实例**在 FOV 内，因此把结论限定为“最近/目标实例不可见”，不写成“画面里没有任何同类物体”。

按可见性分组看 v1 reset16 分数（描述性，n=13）：

| 组 | n | 分数 | 均值 |
|---|---:|---|---:|
| 最近 bbox 完全在 FOV 外 | 5 | 0.0174, 0.0379, 0.0076, 0.0174, 0.0408 | 0.0242 |
| 最近 bbox 部分/全部在 FOV | 8 | 0.0110, 0.0169, 0.4111, 0.0110, 0.3558, 0.1303, 0.0289, 0.0280 | 0.1241 |

- [观察] 可见组的均值更高，但由 2 个 painting 样本（0.4111/0.3558）拉动；其余 6/8 <0.14（其中 5/8 <0.13）。**目标可见不是 STOP 的充分条件**。
- [推断] FOV 外样本没有任何目标本体证据，STOP 只能靠场景/语言替代线索；这与它们分数低一致，但不能单独解释可见样本的失败。

---

## 4. v1/v2 统计与阈值敏感性

### 4.1 总体

val 分母：15 集 / 1019 帧；STOP 正 13 / 负 1006。

| 模型 | 阈值 | TP | FP | FN | TN | precision | recall | F1 | AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v1 (inverse, best ep4) | 0.5 | 0 | 2 | 13 | 1004 | 0 | 0 | 0 | 0.7230 |
| v2 (sqrt_inverse, best ep4) | 0.5 | 0 | 5 | 13 | 1001 | 0 | 0 | 0 | 0.7069 |

v1/v2 的动作指标（同一验证集）：
- v1 action accuracy 0.5339，macro-F1 0.3698（4 类）；
- v2 action accuracy 0.6712，macro-F1 0.3301。

### 4.2 v1 逐样本 STOP 分数

来源：`exp-memory-ablation-v1-best-20261204-182700/per_step.csv`（frozen v1 best，1019 行）。v1 reset16 正例分数（13 个，升序）：

```
0.0076, 0.0110, 0.0110, 0.0169, 0.0174, 0.0174, 0.0280,
0.0289, 0.0379, 0.0408, 0.1303, 0.3558, 0.4111
```

v1 carry_episode 正例分数：

```
0.0086, 0.0088, 0.0141, 0.0169, 0.0188, 0.0264, 0.0307,
0.0396, 0.0583, 0.0592, 0.1510, 0.4111, 0.4378
```

负例分布：reset16 负例 max 0.5675，p99 0.3540，p999 0.5209；carry 负例 max 0.7607，p99 0.4097，p999 0.6406。

阈值扫描（v1 reset16；分母 13 正 / 1006 负）：

| 阈值 | TP | FP | FN | TN | precision | recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.02 | 7 | 237 | 6 | 769 | 0.0287 | 0.5385 | 0.0545 |
| 0.05 | 3 | 88 | 10 | 918 | 0.0330 | 0.2308 | 0.0577 |
| 0.1 | 3 | 47 | 10 | 959 | 0.0600 | 0.2308 | 0.0952 |
| 0.2 | 2 | 23 | 11 | 983 | 0.0800 | 0.1538 | 0.1053 |
| 0.3 | 2 | 15 | 11 | 991 | 0.1176 | 0.1538 | 0.1333 |
| 0.4 | 1 | 5 | 12 | 1001 | 0.1667 | 0.0769 | 0.1053 |
| 0.5 | 0 | 2 | 13 | 1004 | 0.0 | 0.0 | 0.0 |

**没有任何阈值给出可用 precision/recall。** 诊断性最优 F1 只在 0.3（2 TP/15 FP）附近，仍不可用。此表仅诊断，不修改部署阈值。

### 4.3 假阳性位置

v1 reset16 的 2 个 FP 帧：

| episode | step | score | 距 waypoint | 图像 |
|---|---:|---:|---:|---|
| `tr_12_13` | 19 | 0.5675 | 5.6026 m | `rgb_00019.png`（近距黑色格栅/窗） |
| `tr_13_0` | 51 | 0.5209 | 4.8826 m | `rgb_00051.png`（人体模型躯干/红墙） |

carry_episode 的 6 个 FP 全部在 `tr_12_13` step 18-22 和 `tr_13_0` step 51，距离 4.88-5.74 m。[观察] 这些帧不是目标附近；STOP 头在场景内容上会误触发。此现象支持“分数不是距离的单调函数”，但不单独证明原因。

按 episode 汇总（离线逐帧阈值，不是闭环执行）：v1 的 0.5 阈值会在 2/15 集触发 STOP——`tr_12_13` 在 step 19（5.60 m，负例集）和 `tr_13_0` 在 step 51（4.88 m，正例集但严重提前）。**正确终止的正例 episode 是 0/13；负例 episode 过早触发 1/2。** 这是“离线阈值扫描”的诊断结果，未做闭环。

### 4.4 分数 vs 真实距离（v1 reset16）

| 距离区间 m | n | 正例 | 平均 score | 中位 score |
|---|---:|---:|---:|---:|
| [0,1) | 13 | 13 | 0.0857 | 0.0280 |
| [1,1.05) | 5 | 0 | 0.0342 | 0.0268 |
| [1.05,1.1) | 5 | 0 | 0.0733 | 0.0132 |
| [1.1,1.2) | 14 | 0 | 0.0260 | 0.0164 |
| [1.2,1.5) | 34 | 0 | 0.0427 | 0.0152 |
| [1.5,2) | 75 | 0 | 0.0413 | 0.0136 |
| [2,3) | 199 | 0 | 0.0172 | 0.0136 |
| [3,99) | 674 | 0 | 0.0270 | 0.0117 |

在 [0,1) 内平均分 0.0857，高于 1.1-2 m 的 0.03-0.04，但只有 13 个点，且中位仅 0.0280；[3,99) 的平均分反而高于 [2,3)。**距离信号很弱，不能把 0.5 阈值失败简单归因于“分数略低一点”。**

### 4.5 记忆消融

`exp-memory-ablation-v1-best-20261204-182700/results.json`，frozen v1 best，15 集 / 1019 帧：

| arm | TP | FP | FN | TN | AUC |
|---|---:|---:|---:|---:|---:|
| reset16（每 16 帧清零） | 0 | 2 | 13 | 1004 | 0.7229 |
| carry_episode（整集延续 hidden） | 0 | 6 | 13 | 1000 | 0.7300 |

**[已核实]** 整集记忆没有产生任何 STOP TP，且 FP 从 2 增到 6。**“记忆不足”不是已确认根因**；至少在这个 checkpoint/数据上，延长记忆不解决 STOP。

### 4.6 训练/验证的 goal 类别覆盖（精确口径）

`scripts/check_goal_categories.py` → `goal_category_coverage.json`；训练 labels 来自 `pubdata/sage3d/interiorgs_labels/{0199_840139,0247_841012,0590_841150}/labels.json`。

| goal 类别 | val 正例集 | 作为 train goal 的集数 | 在训练场景 labels 中作为 non-goal 物体的数量（840139/841012/841150） | 口径 |
|---|---:|---:|---|---|
| decorative_painting | 5 | 0 | 0 / 3 / 8 | 物体在训练场景存在，但没有作为 goal 训练过 |
| track_light | 2 | 0 | 0 / 0 / 0 | 训练场景 labels 中也没有该物体类别 |
| wall_design | 1 | 0 | 8 / 0 / 2 | 物体存在，未作为 goal |
| bulkhead | 1 | 0 | 0 / 0 / 1 | 物体存在，未作为 goal |
| decorative_pendant | 1 | 0 | 1 / 0 / 0 | 物体存在，未作为 goal |
| downlights | 2 | 3 | 31 / 20 / 0 | 有 goal 监督 |
| box | 1 | 2 | 1 / 0 / 20 | 有 goal 监督 |

结论精确化为：**10/13 的 val 正例 goal 类别没有作为训练 75 集的 goal 出现；其中 decorative_painting/wall_design/bulkhead/decorative_pendant 在训练场景的 non-goal labels 中存在，track_light 在 3 个训练场景 labels 中都不存在。** 这更支持“新终点监督/语言绑定缺失”，而不是“训练场景完全没见过这些物体”。

### 4.7 模型选择与阈值

- v1/v2 的 `best.pt` 只按动作 macro-F1 选：v1 best epoch=4；v2 best epoch=4。
- STOP AUC 最高的 epoch 是 epoch 2（v1 0.7441、v2 0.7212），但 epoch 2 没有被选为 best。
- 阈值 0.5 硬编码在 `proto/direct_vln.py:327` 和 `proto/train_direct_vln.py:427`；checkpoint 没有 STOP 阈值字段。
- v2 没有逐样本预测文件：只有 `val_metrics.json` 的聚合 TP/FP/FN/TN 和 AUC。**v2 的 13 个正例 stop_prob 分布/阈值敏感性未计算**（没有文件，不编造）。
- `language_check.json`（v1/v2 均 passed）：同一帧换 5 条不同指令，stop_logit 的平均 pairwise |Δ| 为 0.1168（v1）/0.1382（v2），最大 0.3631/0.3469；被检查帧的 stop_logit 约 -3.95 到 -4.60。相对 0.5 阈值所需的 logit 0，语言对 STOP 的调制量很小。**这不等同于语言通路失效**（check 判据只要求 >1e-3），但说明 STOP 不是由指令目标强烈驱动的；需要逐正例反事实实验才能定量。

---

## 5. task73 75 步复核

路径：`/root/rivermind-data/uav_rgb/task73-v1-cfsitl-Yqw7XH/episode/sage3d_839992/tr_1_0/`。

### 5.1 计数与接口

| 项 | 值 | 来源 |
|---|---|---|
| actions 行 / trace 行 | 75 / 75 | `actions.jsonl`, `direct_dino_trace.jsonl` |
| action_expert | SAFE 0, FWD 0, YAW_LEFT 38, YAW_RIGHT 37 | `actions.jsonl` |
| action_executed | SAFE 0, FWD 0, YAW_LEFT 38, YAW_RIGHT 37 | `actions.jsonl` |
| trace action_code | 38 × 2, 37 × 3（与执行一致） | `direct_dino_trace.jsonl` |
| stop_requested | 0 / 75 | 同上 |
| collision | 0 / 75 | 同上 |
| terminal_reason | `budget_exhausted` | `episode_manifest.json` |
| stopped_by_agent | false | 同上 |
| completed | true | 同上（只表示跑满预算，不是 success） |
| requested_steps / num_steps | 75 / 75 | 同上 |
| 动作切换 | 40 | 复算 |
| 路径长度 | 0.5485 m | 复算 |
| 起点到 waypoint | 4.5389 m | 复算 |
| 最近到 waypoint | 4.5386 m | 复算 |
| 终点到 waypoint | 4.5769 m | 复算 |

WORKLOG 的 38/37/0/0 **[已核实]**：action_expert、action_executed、trace 三处一致，无预测/执行改写。

### 5.2 终点与环境

- 起点 `(0.5447, 0.1923, 1.2543)`，终点 `(0.4316, 0.1772, 1.2125)`；位置几乎不动（总位移 0.55 m，平均每步 0.0073 m）。
- yaw 在 22.4-74.2° 间来回摆；40 次切换。
- 画面（`evidence/stop/task73_frames.png`）：始终面对同一面红墙/画框，没有向前飞行；第 0 帧到第 74 帧场景基本不变。
- 无碰撞；无 SAFE；无 STOP。动作接口是显式 STOP（`stop_on_request=True`），任何 `stop_requested=True` 都会执行 SAFE 并终止；没有触发。
- 无超时：runner 实际 53.1 s（WORKLOG），240 s wrapper 未触发。

### 5.3 解释边界

- 这次 75 步**没有真正测试 STOP 头**：agent 从未接近目标（4.54-4.58 m），所以“0 STOP”主要反映导航/动作策略失败，而不是“到了目标不停”。
- 同一 val 路由 `tr_1_1` 的离线 v1 动作预测也偏航：75 帧中 YAW_LEFT 52、FWD 18、YAW_RIGHT 5；task73 闭环进一步退化为 38/37/0/0。两者方向一致，但单集不能外推总体。
- `direct_dino_trace.jsonl` 只有 decision 字段（kind/action/stop_requested），**没有 raw_stop_logit/raw_stop_prob**；因此不能从原始 trace 直接读 task73 的 STOP 分数。主 Agent 用同一批保存帧做了离线重放（见 §5.4），补上了这个缺口；但重放不是原始逐步日志，也不重新闭环。
- 可确定的是：75/75 行 `stop_requested=false`，在 `stop_prob>=0.5` 的判定下意味着 75 帧的 stop_prob 全部 <0.5；离线重放给出的最大值只有 0.0301（carry）。agent 在 4.54-4.58 m 外，故这不是“到点不停”的证据。

### 5.4 主 Agent 独立离线重放（新增证据）

来源：`scripts/replay_task73_memory.py`、`scripts/replay_task73_language.py`；结果 `STATISTICS/task73_memory_replay.json`、`STATISTICS/task73_language_replay.json`。输入是 task73 的 75 张已保存帧、冻结 v1 `best.pt`（SHA `0cea7cf6…`）和原指令；只做前向，不训练、不写数据盘、不接仿真。GPU bf16 重放与 CPU float32 重放都做了，下表用 GPU bf16（闭环训练/推理的数值路径）。

| 模式 | LEFT | RIGHT | FORWARD | SAFE | 切换 | 与实际动作一致 | STOP 最大概率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| carry（闭环同款） | 38 | 37 | 0 | 0 | 40 | **75/75** | 0.0301 |
| reset16（训练/验证切片） | 34 | 41 | 0 | 0 | 34 | 71/75 | 0.0591 |
| reset_each（单帧） | 28 | 47 | 0 | 0 | 28 | 65/75 | 0.0591 |

- carry 逐帧复现实际 trace，说明重放路径可信；reset16 与 carry 只在 step 17/23/33/50 四个动作上不同，reset_each 在 10 个 step 上不同；三者的 FORWARD/SAFE 都是 0。
- CPU float32 重放（`STATISTICS/task73_cpu_replay.json`）carry 为 LEFT 36/RIGHT 39、匹配 73/75；数值与 bf16 有差异，但定性结论相同：没有 FORWARD/SAFE，STOP 最大 0.0310。
- 同帧换 5 种指令（carry）：原指令 LEFT 38/RIGHT 37、`Go forward…` LEFT 30/RIGHT 45、`Turn left…` LEFT 3/RIGHT 72、`Turn right…` RIGHT 75、`You have arrived. Stop now.` RIGHT 75；五种文本的 FORWARD 都是 0，STOP 最大分别 0.0301/0.0317/0.0514/0.0886/0.1620。
- **解释边界**：这是对“模型自己产生的 75 帧”做离线干预，不是反事实闭环；reset/语言干预没有重新仿真，不能当作闭环结果。它只能说明该 checkpoint 在这些帧上的动作/STOP 分数，不证明其它集或其它模型。
- WORKLOG 已注明：该路由来自 collect_val，是 v1 模型选择时用过的 dev 路由，smoke only，不是 held-out 评测。

---

## 6. 实际终点类型与代表轨迹

完整逐步轨迹：`STATISTICS/terminal_examples.json`（由 `scripts/extract_terminal_examples.py` 生成）。所有 t5-640 轨迹的逐步距离在 `stop_steps.jsonl`。

| 类型 | 代表 | 步数 | 终点/关键距离 | 动作 | 停止后记录 |
|---|---|---:|---|---|---|
| 正常成功（teacher） | val `tr_1_1` | 75 | STOP at 0.9909 m；SAFE 后 0.8931 m | FWD 41, LEFT 18, RIGHT 15, SAFE 1 | 无，STOP 行即最后一行 |
| 预算耗尽（远离目标） | val `tr_5_5` | 126 | 最近 1.8447 m，终点 1.9203 m | FWD 79, LEFT 17, RIGHT 30 | 无 STOP；budget |
| 预算耗尽（最后一步进圈但未标 STOP） | train `841012/tr_19_8` | 79 | 动作前 1.0198 m，最后 pose_gt 0.8363 m | FWD 44, LEFT 17, RIGHT 18 | 无 STOP；budget |
| 碰撞截断 | train `841150/tr_5_17` | 10 | 碰撞 step 9；终点 9.63 m | FWD 5, LEFT 0, RIGHT 4, SAFE 1 | 撞后截断；无 STOP |
| 闭环预算 | task73 | 75 | 4.5389 -> 4.5769 m | LEFT 38, RIGHT 37, FWD 0, SAFE 0 | 无 STOP；budget |
| 超时 | 无 | — | — | — | t5-640/task73 都没有 timeout terminal |

补充：
- 2 个 val budget 失败是 teacher 自己也没到达（`collect_val/vln_eval.json` SR/OSR 13/15，stop_rate 13/15）；不是学生特有。
- 6 个 train collision 集在 `terminal_reason=collision`、`truncated_on_collision=true`、`completed=false`；最后一行 `collision=True`。其中 `841150/tr_5_17` 只有 10 步，离目标 9.6 m，属于早期碰撞。
- 没有 `dynamics_anomaly`、`error`、`legacy_goal_stop`、`legacy_safe_streak` 出现在这 90 集里。

---

## 7. 可观测性矩阵

| 数据项 | 专家生成 | 训练输入（v1/v2） | 闭环输入（direct_dino） | 仅监督/评估 | 来源 |
|---|---|---|---|---|---|
| RGB 帧 | 渲染 | ✅ 16 帧 clip | ✅ 当前帧 + hidden（单帧 causal） | — | `train_direct_vln.py:329-347`; `direct_dino_adapter.py:57-94` |
| 指令文本 | SAGE | ✅ tokens | ✅ tokens | — | `train_direct_vln.py:202-205`; adapter `_tokens` |
| GRU hidden | — | ✅ clip 内 | ✅ episode 内 | — | `direct_vln.py:298-299`; memory ablation |
| action_expert | ✅ 教师 | ✅ CE 标签 | ❌ | ✅ | `actions.jsonl` |
| stop_requested / stop_expert | ✅ 教师（坐标） | ✅ BCE 标签（只读 stop_requested） | ❌ | ✅ | `collect_3dgs.py:571-584` |
| near_goal | ✅ pose+waypoint | ❌（A 栈） | ❌（A 栈） | ✅ | `collect_3dgs.py:583-584`; preprocess 可作 B 栈条件 |
| bearing_bin | ✅ pose+waypoint | ❌（A 栈） | ❌（A 栈） | ✅ | `collect_3dgs.py:581-582` |
| waypoint | ✅ 专家 | ❌ | ❌ | ✅ 评测 | `episode_manifest.json` |
| pose_before/pose_gt | 仿真真值 | ❌（A 栈） | ❌（A 栈） | ✅ 评测/复算 | `oracle.jsonl`; `vln.py:383-448` |
| 距离/半径判定 | ✅ 专家 | ❌ | ❌ | ✅ | `planner.py:425` |
| terminal_reason | ✅ 运行器 | ❌ | ❌ | ✅ | `collect_3dgs.py:782-789` |
| success / oracle_success | 评测 | ❌ | ❌ | ✅ | `vln.py:425-437` |
| goal object bbox | SAGE labels | ❌ | ❌ | 审计/可观测性 | `interiorgs_labels/.../labels.json` |
| 相机 pitch | 固定 0 | 图像隐含 | 图像隐含 | — | scene/manifest `camera.pitch_deg=0` |

要点：

- 专家使用坐标**不等于**视觉模型不能学停止；但本数据里，学生没有 waypoint/pose/depth/near_goal，只有单帧 RGB + 语言 + hidden。
- 对 ceiling light 目标，目标本体在 FOV 外（4/13 最近 bbox 外 + tr_13_0 painting 外）；STOP 必须依赖“目标下方/附近”的替代视觉线索。
- 对 visible goal（8/13），仍有 6/8 <0.14（5/8 <0.13），说明“看见目标”也不等于“知道 1 m 边界”。

---

## 8. 数据错位 / 记忆不足复核

### 8.1 数据错位：未发现支持证据

[已核实]

- 源 collect -> 640：90/90 集、8941/8941 行 `action_expert`、`stop_requested`、`pose_before` 完全一致。
- 每行 `frame` 对应 PNG 存在且 640x640：8941/8941。
- 72/72 STOP 行是最后一行；72/72 terminal `agent_stop`。
- 逐行复算 stop 条件：0/8941 错配。
- `rerender_640.py:334-350` 明确“标签/stop 原样保留”；replay 位姿与源 oracle 容差 1e-4 m（batch_report 90/90 faithful）。

因此，“数据错位/标签错位”在本批 STOP 监督上**没有得到支持**。可能的残余风险：
- 训练读取器不检查 `collision`/`completed`/`validity`，6 个 collision 截断集和 3 个 budget 末尾入圈集都进了训练；这是数据卫生问题，不是 stop 行错位。
- `train_direct_vln` 读 `stop_requested`，`preprocess` 优先 `stop_expert`；本批两者一致，DAgger 数据会分叉。
- 640 重渲染的 `pose_before` 是 replay 位姿，不是源位姿；但 batch_report 验证 replay 与源 oracle 一致（90/90, <=1e-4 m），且标签复算用 replay 位姿也 100% 一致。

### 8.2 记忆不足：未获支持

[已核实] 同一 v1 checkpoint、同一 1019 帧：
- reset16：TP 0/13，AUC 0.7229；
- carry_episode：TP 0/13，AUC 0.7300，FP 2 -> 6。

整集 hidden 延续没有把任何正例推过 0.5，也没有改善排序到可用水平。**“记忆不足”不是已确认根因。**

### 8.3 训练/验证口径差异

- 训练 clip 内 hidden 从零开始，clip_len=16、stride=8；验证按 16 帧不重叠 chunk 清零；闭环整集延续。memory ablation 的 carry 臂模拟闭环，仍 TP=0。
- 训练正例在 clip 访问中出现 75 次 / 15,146 次（0.495%）；59 个唯一正例 / 7922 帧（0.745%）。`pos_weight` 用唯一帧算 133.27，而按访问算是 200.95；实际加权正例 mass 约 9990 vs 负例 15071（约 2:3），不是极端不平衡。
- checkpoint 只按动作 macro-F1 选，STOP 头没有选择压力；但 epoch 2 的 STOP AUC 也只有 0.744，不能解释全部失败。

---

## 9. 异常样本索引

详见 `STOP_ANOMALY_INDEX.md`。核心项：

1. **A1 三集“进圈但未 STOP”**：`841012/tr_19_8`、`841012/tr_27_2`、`841150/tr_4_5`。
2. **A2 4 个 ceiling goal 目标在 FOV 外**：`tr_19_11`、`tr_1_1`、`tr_2_2`、`tr_3_3`。
3. **A3 painting 目标实例在 FOV 外**：`tr_13_0`（最近 ins158；可见大画是别的实例）。
4. **A4 72/72 正例都在 0.8445-0.9970 m，距边界中位 0.056-0.078 m**。
5. **A5 72/72 正例的前一帧都在 1.0002-1.1786 m，视觉差异处于正常相邻帧范围**。
6. **A6 v1 FP 在 4.88/5.60 m 的近距格栅/人体模型帧**。
7. **A7 task73 75 步 0 FORWARD / 0 STOP / budget**。
8. **A8 t5-full-1155 train/val 0 个 stop_requested 字段、0 waypoint；test 封存**。
9. **A9 10/13 val 正例的 goal_object 类别没有作为训练 75 集的 goal 出现；其中 decorative_painting/wall_design/bulkhead/decorative_pendant 在训练场景的非 goal labels 中存在，track_light 在 3 个训练场景 labels 中不存在；val 场景与 train 3 场景不同**。
10. **A10 v2 无逐样本预测文件，只有聚合指标**。

---

## 10. 最关键未确认点与下一步验证

### 10.1 未确认点（按重要性）

1. **单帧 RGB 接口能否学到 1.0 m 边界**：当前只有相关性证据（薄壳、前一帧接近、FOV 外目标），没有特征探针或控制实验。
2. **场景/新 goal 类别监督 vs 距离不可观测的相对贡献**：val 是留出场景，10/13 正例的 goal 类别未作为训练 goal 出现；但 decorative_painting/wall_design/bulkhead/decorative_pendant 在训练场景的非 goal labels 中存在，只有 track_light 在 3 个训练场景 labels 中不存在。因此这更像“新终点监督缺失/语言绑定未迁移”，而不是“物体类别完全未见过”。模型在同一场景 5 m 处也会误触发，说明也不是单纯“没见过场景所以分数低”。
3. **语言 grounding 是否作用于 STOP**：language_check 只测 5 帧，stop_logit 平均差 0.117（v1）/0.138（v2），远小于到 0.5 阈值的 logit 距离；没有逐正例的反事实指令实验。
4. **task73 的 stop_prob**：原始 trace 没有 raw logits；离线重放给出 stop_max=0.0301（carry）/0.0591（reset16），说明 STOP 头远低于阈值；但这是离线分数，不是原始逐步日志，也不重新闭环。
5. **C++ 主线 STOP**：B 栈有 near_goal 条件、验证集阈值、pos_weight 截断 20；本次未训练/未评测，不能用 v1/v2 的结果代替。

### 10.2 建议的只读/离线验证（按成本排序）

1. **DINO 特征探针**（CPU/单卡离线，不训练主模型）：对 72 个正例帧和其前一帧（1.0-1.18 m）提取冻结 DINO 特征，做 episode-grouped 线性/逻辑回归或最近邻；如果 AUC 接近 0.5，说明单帧视觉特征不含 1 m 边界信息；如果高，说明 head/训练而不是可观测性。
   - 注意：不要用同一 episode 的帧随机拆分；按 episode/scene 分组。
2. **全量目标可见性标注**：把 `verify_goal_visibility.py` 从 13 val 正例扩展到 72 正例 + 所有 1.0-1.2 m 负例；统计“目标在 FOV”与 stop 分数的关系。需要另外 3 个训练场景的 InteriorGS labels；没有就注明缺失。
3. **反事实指令**：对 13 个正例帧，用同场景其他 4 条指令各跑一次 v1（离线，不闭环），记录 stop_logit 差；判断 STOP 是否依赖语言指定的目标，还是只看画面。需要 GPU 推理，当前未跑。
4. **near_goal 条件消融（新训练，需授权）**：给 direct-DINO 增加一个 near_goal/距离辅助头或条件输入，对比 STOP TP/FP；这是改模型的实验，不属于本次只读审计。
5. **受控闭环**：从 13 个 val 正例的 pose 直接开始，暴露 stop_prob，逐步记录；只验证 STOP 头，不验证导航。需要 GPU/闭环授权。

### 10.3 不建议的解释

- 不建议把 TP=0 直接归因于“阈值 0.5 太高”：0.4 阈值只有 1 TP/5 FP，0.02 阈值 7 TP/237 FP；排序本身差（AUC 0.72）。
- 不建议把 TP=0 直接归因于“记忆不足”：carry 臂 TP 仍 0。
- 不建议把 TP=0 直接归因于“数据错位”：8941 行 0 错配。
- 不建议把 task73 的 0 STOP 当作 STOP 头失败：它从未接近目标（4.54-4.58 m），主要是动作/导航失败。

---

## 11. 复现

所有脚本只读，输出仅写本审计目录。

```bash
cd /root/claude-code-backup-20261028/audit-2026-12-04-alvln

python3 -I scripts/stop_scan_stop_labels.py \
  --dataset t5_640_val=/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/collect_val \
  --dataset t5_640_train=/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/collect_train \
  --dataset t5_full_val=/root/rivermind-data/uav_rgb/t5-full-1155/val \
  --dataset t5_full_train=/root/rivermind-data/uav_rgb/t5-full-1155/train \
  --out .

python3 -I scripts/stop_analyze_v1_stop_scores.py
python3 -I scripts/stop_verify_goal_visibility.py
python3 -I scripts/stop_check_data_integrity.py
python3 -I scripts/check_goal_categories.py
python3 -I scripts/stop_extract_terminal_examples.py
python3 -I scripts/stop_make_contact_sheets.py
python3 -I scripts/stop_assemble_stats.py

# task73 离线重放（冻结 v1；需 GPU/CUDA；只读 75 张保存帧）
/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python   /root/claude-code-backup-20261028/audit-2026-12-04-alvln/scripts/replay_task73_memory.py
/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python   /root/claude-code-backup-20261028/audit-2026-12-04-alvln/scripts/replay_task73_language.py
```

产物：

- `STOP_ANALYSIS.md`（本文件）
- `STOP_CALLCHAIN.md`
- `STATISTICS/stop_stats.json`
- `STOP_ANOMALY_INDEX.md`
- `STATISTICS/stop_label_scan.json`、`stop_episodes.jsonl`、`stop_steps.jsonl`、`stop_positive_samples.jsonl`
- `STATISTICS/v1_stop_scores.json`
- `STATISTICS/goal_visibility_independent.json`
- `goal_category_coverage.json`
- `STATISTICS/data_integrity.json`
- `STATISTICS/terminal_examples.json`
- `evidence/stop/val_stop_sheet_A.png`、`val_stop_sheet_B.png`、`val_budget_sheet.png`、`task73_frames.png`
- `scripts/*.py`

---

## 12. 审计边界

- 未训练、未闭环、未改阈值、未改模型、未发飞行指令。
- 未读取 `t5-full-1155/test` 样本；仅计数 66 个 episode 目录。
- v2 无逐样本预测，未编造分布。
- task73 原始 trace 无 raw stop logits；本轮用保存帧做了离线重放（§5.4），不是原始逐步日志，也不重新闭环。
- 所有“推断”均已标注；没有预设根因。
