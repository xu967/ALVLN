# STOP 异常样本索引

本索引只列**原始产物可定位**的异常/边界样本，不含模型推测。路径均为绝对路径。证据等级：已核实 / 观察 / 推断 / 待验证。

---

## A1. 最后一步进入 1.0 m 但未标 STOP 的训练集（3 集）

| episode | 路径 | rows | 最后动作前距离 | 最后 pose_gt 距离 | 标签 |
|---|---|---:|---:|---:|---|
| `sage3d_841012/tr_19_8` | `/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/collect_train/sage3d_841012/tr_19_8` | 79 | 1.0198 m | 0.8363 m | 0 STOP |
| `sage3d_841012/tr_27_2` | `/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/collect_train/sage3d_841012/tr_27_2` | 68 | 1.0920 m | 0.9365 m | 0 STOP |
| `sage3d_841150/tr_4_5` | `/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/collect_train/sage3d_841150/tr_4_5` | 112 | 1.1046 m | 0.9446 m | 0 STOP |

- [已核实] 三集 terminal 均为 `budget_exhausted`，`stopped_by_agent=false`。
- 原因：STOP 判定在动作前；最后一步结束时才进圈，没有下一步可触发 STOP。
- 影响：按 `oracle_success` 是到达，按 `success` 是失败；训练中最后帧仍是负例。**不是标签写错**，是判定时序 + 预算边界。

---

## A2. 4 个 ceiling goal 的最近目标 bbox 完全在相机 FOV 外

| episode | 最后帧 | 目标 | 最近 bbox ins_id | 距 waypoint | bbox elevation | 图像观察 |
|---|---|---|---:|---:|---|---|
| `sage3d_839992/tr_19_11` | `.../collect_val/sage3d_839992/tr_19_11/rgb_00020.png` | downlights_1 | 174 | 0.032 m | 73.3-75.5° | 门/窗 + 蓝天，无天花板 |
| `sage3d_839992/tr_1_1` | `.../tr_1_1/rgb_00074.png` | track_light_8 | 202 | 0.677 m | 64.2-74.3° | 书架 + 发光展柜，无 track light |
| `sage3d_839992/tr_2_2` | `.../tr_2_2/rgb_00028.png` | track_light_4 | 198 | 0.514 m | 54.9-78.3° | 近距黑墙 + 远处房间，目标灯不可见 |
| `sage3d_839992/tr_3_3` | `.../tr_3_3/rgb_00021.png` | downlights_2 | 175 | 0.032 m | 72.9-75.0° | 门/窗 + 蓝天，无天花板 |

- [已核实] 相机 `pitch_deg=0`，安装 z+0.015 m；动作集只有 SAFE/FORWARD/YAW，没有 pitch；目标 z=4.20-4.36 m，相机 z≈1.19 m。
- [观察] 4 张最后一帧都没有目标本体。
- [推断] 这些样本的 STOP 不能依赖“看见目标本体”；但 8/13 可见目标样本仍 TP=0，所以这不是全部原因。
- 复核脚本：`scripts/verify_goal_visibility.py` → `goal_visibility_independent.json`。

---

## A3. painting 目标实例在 FOV 外，但画面里有另一幅画（tr_13_0）

- episode：`/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/collect_val/sage3d_839992/tr_13_0`
- 最后帧：`rgb_00096.png`
- [已核实] 最近同类 painting（ins158）在 waypoint 0.409 m 处，bbox rel bearing -48.1..-35.8°，完全在水平 FOV（±30°）外。
- [已核实] 同场景 8 个附近 painting（ins156-163，0.409-0.653 m）全部在左侧 FOV 外；唯一在 FOV 内的 painting 是 ins85，距 waypoint 3.418 m。
- [观察] 最后一帧画面中央偏左有一幅大画（拱廊），右侧红墙/黑框。
- [推断] 可见大画很可能是 3.4 m 外的另一个 painting 实例，不是 STOP 对应的目标实例；仅凭“画面里有画”不能证明目标可见。
- 身份 caveat：这是最近同类 bbox 的几何筛查，未做实例身份验证。

---

## A4. STOP 正例只存在于 0.86-1.0 m 的薄壳

- 数据：640 train 59 正例 / 7922 帧；val 13 正例 / 1019 帧。
- [已核实] val 正例距离 0.8602-0.9909 m；train 0.8445-0.9970 m。
- [已核实] 半径敏感性：
  - 0.8 m：val 0、train 0 正例；
  - 1.0 m：val 13、train 59；
  - 1.05 m：val 18、train 81 行；
  - 1.1 m：val 23、train 115 行。
- 脚本：`scripts/scan_stop_labels.py`；数据：`stop_stats.json` 的 `radius_sensitivity`。
- [推断] 标签对 10-15 cm 位姿差极敏感；模型必须学到接近厘米级的近距判定，或者依赖场景先验。

---

## A5. 每个正例的前一帧都刚好在半径外

- [已核实] 72/72 正例的 step-1 动作前距离：
  - val：1.002-1.135 m；
  - train：1.0002-1.1786 m。
- [观察] 13 个 val 正例最后一对相邻帧的像素 MAE 为 5.30-33.33，处于该 episode 抽样相邻帧 MAE 的 0.42-1.70 倍（中位比约 1.05）。
- [推断] “进圈前一帧”和“进圈后一帧”没有全局画面突变；单帧模型要靠非常细的尺度/距离线索区分。
- 脚本：`scripts/make_contact_sheets.py`；复算数据：`stop_steps.jsonl`。

---

## A6. v1 的 STOP 假阳性在距目标 4.9-5.7 m 的近距结构帧

| episode | step | score | 距 waypoint | 帧 | 观察 |
|---|---:|---:|---:|---|---|
| `sage3d_839992/tr_12_13` | 19 | 0.5675 | 5.6026 m | `.../tr_12_13/rgb_00019.png` | 近距黑色格栅/窗 |
| `sage3d_839992/tr_13_0` | 51 | 0.5209 | 4.8826 m | `.../tr_13_0/rgb_00051.png` | 人体模型躯干/红墙 |

- carry_episode 有 6 个 FP：`tr_12_13` step 18-22 + `tr_13_0` step 51，距离 4.88-5.74 m。
- [观察] 这些帧不是目标附近；STOP head 在场景内容上会误触发。
- [推断] 分数不是目标距离的单调函数；降低阈值会显著增加此类 FP（0.02 阈值：7 TP/237 FP）。

---

## A7. task73 75 步：0 FORWARD / 0 STOP

- 路径：`/root/rivermind-data/uav_rgb/task73-v1-cfsitl-Yqw7XH/episode/sage3d_839992/tr_1_0`
- [已核实] `actions.jsonl` 75 行；YAW_LEFT 38、YAW_RIGHT 37、FORWARD 0、SAFE 0；stop 0；collision 0；terminal `budget_exhausted`。
- [已核实] 起点距 waypoint 4.5389 m，最近 4.5386 m，终点 4.5769 m；路径 0.5485 m；40 次动作切换。
- [观察] 画面 `evidence/task73_frames.png`：75 步始终面对同一红墙/画框，位置几乎不动。
- [已核实] 动作接口为显式 STOP；任何 `stop_requested` 都会终止；没有触发。
- [推断] 这次没有真正测试 STOP 头；主要失败是导航/动作策略（0 FORWARD）。
- [已核实] `direct_dino_trace.jsonl` 只有 decision 字段，没有 raw stop logits；无法分析 stop_prob。

---

## A8. t5-full-1155 无 STOP 监督

- `t5-full-1155/train`：463 集 / 18,520 行；`t5-full-1155/val`：70 集 / 2,800 行。
- [已核实] 两份划分的 actions.jsonl 中 `stop_requested` 字段 0 个、`stop_expert` 0 个；manifest 无 waypoint、无 terminal_reason；所有集 `num_steps=requested_steps=40`。
- `t5-full-1155/test`：66 集，仅目录计数，未读取样本。
- 结论：历史“13 个 STOP 正样本”不是来自 t5-full；t5-full 不能用于 STOP 监督或复算。

---

## A9. val 是留出场景 + 新目标类别

- [已核实] train 场景：`sage3d_840139`、`sage3d_841012`、`sage3d_841150` 各 25 集；val 场景：`sage3d_839992` 15 集。
- [已核实] 13 个 val 正例的目标类别：
  - decorative_painting 5、track_light 2、downlights 2、wall_design 1、bulkhead 1、box 1、decorative_pendant 1。
  - 其中 5 类、10/13 集**没有作为训练 75 集的 goal_object 出现**。
- [已核实] 但这些物体类别多数在训练场景的 InteriorGS labels 中作为 non-goal 物体存在：
  - decorative_painting：841012 有 3 个、841150 有 8 个；
  - wall_design：840139 有 8 个、841150 有 2 个；
  - bulkhead：841150 有 1 个；
  - decorative_pendant：840139 有 1 个；
  - track_light：840139/841012/841150 三个 labels 文件中均为 0。
  - 来源：`scripts/check_goal_categories.py` → `goal_category_coverage.json`。
- [推断] 准确说法是“新 goal 类别的 STOP 监督缺失/稀少”，不是“训练场景完全没见过这些物体”；STOP generalization 同时要求跨场景外观泛化和新终点监督迁移，这不是“同分布 13 个样本”的简单失败。

---

## A10. v2 无逐样本预测

- v2 产物：`/root/rivermind-data/uav_rgb/exp-direct-dino-sqrtinv-v2-20261204-155000/`
- 仅有 `val_metrics.json` / `curves.jsonl` 的聚合指标；没有 `per_step.csv` 或逐样本 stop score。
- [已核实] v2 STOP：TP 0、FP 5、FN 13、TN 1001、AUC 0.7069（13 正 / 1006 负）。
- 限制：无法计算 v2 的 13 个正例 stop_prob 分布或阈值敏感性；本报告不编造。

---

## A11. 训练读取器的数据卫生/口径差异（非 stop 行错位）

- `proto/train_direct_vln.py:214-229` 只读 `stop_requested`，不读 `stop_expert`；本批教师数据一致（72/72）。
- 不检查 `collision` / `completed` / `validity`；90 集中 6 个 collision 截断集、10 个 budget 集都进入训练。
- `tools/preprocess.py:756-763` 优先 `stop_expert`；DAgger 数据会与 A 栈分叉。
- [推断] 对本批 STOP 影响有限（collision 只有 6 行），但换 DAgger 数据前必须统一口径。

---

## A12. task73 trace 缺 raw stop logits

- `/root/rivermind-data/uav_rgb/task73-v1-cfsitl-Yqw7XH/episode/sage3d_839992/tr_1_0/direct_dino_trace.jsonl`
- 75 行，字段：`step, kind, action_name, action_code, stop_requested, latency_ms, reason`。
- 没有 `raw_stop_logit` / `raw_stop_prob`。
- [已核实] 当前仓库 `DirectDinoAdapter` 支持 `trace_enabled=True` 记录 raw logits（`proto/direct_dino_adapter.py:96-126`），但本集产物没有这些字段；无法从现有文件判断 stop head 输出。
- 建议下一次跑 `--direct-dino-trace` 并确认写入的是 adapter trace，而不是 decision-only trace。
