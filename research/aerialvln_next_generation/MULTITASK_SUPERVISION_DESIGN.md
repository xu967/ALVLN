# 统一数据体系下的多任务监督设计

日期：2026-12-05。适用数据版本：以 AerialVLN-S 为主，原始 AerialVLN 与 AerialVLN-Verified 作为对照。本文只使用公开注解（`instruction / actions / reference_path / goals / start_*`），不做渲染，不读取 AerialVLN `test.json` 的逐样本标签（该 split 没有 `actions / goals / reference_path`）。动作、指令、记忆、STOP 与跨 split overlap 的核心统计由 `EVIDENCE/scripts/supervision_stats.py` 与 `EVIDENCE/scripts/supervision_supplement.py` 复算，汇总在 `EVIDENCE/json/supervision_feasibility.json`；版本改动计数引用共享底稿，正文逐条注明。

## 0. 结论摘要

1. [Observed] 官方动作空间确为 8 动作，0 STOP、1 FORWARD、2 TURN_LEFT、3 TURN_RIGHT、4 GO_UP、5 GO_DOWN、6 MOVE_LEFT、7 MOVE_RIGHT；步长 5 / 2 / 5 m，转向 15°，见 `/root/rivermind-data/scratch_audit/nextgen/AirVLN/airsim_plugin/airsim_settings.py:17-25,60-63`。
2. [Observed] AerialVLN-S train 共 1,171,047 步，FORWARD 44.61%，左右转合计 29.67%，升降合计 21.55%，左右平移合计 3.30%，STOP 0.86%。动作类别极不均衡，但 STOP 与平移并非少到不可学习。
3. [Observed] 连续相同动作合并收益明确：S train 的 run 数仅为步数的 0.352；按每个 run 最多 3 步截断后，token 数为步数的 0.509，平均 58.9 token/episode，96.7% 的 episode 不超过 128 token。动作段建模可行，但必须能无损展开回逐步动作。
4. [Observed] 原始 AerialVLN train 只有 204 个非法动作 8/9，集中在 6 个 episode；S 与两个 Verified 版本均为 0。另有 6 条 S train 轨迹只含 STOP，原始 train 有 9 条。训练前应过滤这些退化样本。
5. [Observed] S val_seen 有 305/333（91.6%）个 episode 与 train 中某个 episode 共享同一 `trajectory_id`、完全相同的 `actions / reference_path / goals`，只是 instruction 文本不同；321/333 episode 的 `reference_path` 在 train 中出现。原始 val_seen 与 train 的 trajectory_id 重叠为 0，但 path 级仍有 232 个唯一 path、241/1,818 episode（13.3%）重叠；S 把 path 重叠推到 308/319（96.6%），对应 321/333 episode（96.4%）。S 的 val_seen 实质是“同路径换指令”split，不能当作未见路径泛化集。S val_unseen 与 train 路径重叠为 0，应作为主要选择集。
6. [Observed] 指令是过程描述而非目标短语：S train 平均 81.8 词、6.34 句，66.4% 含顺序标记，91.1%/90.3% 含 left/right，76.8% 含 stop/land，92.1% 含空间关系；按“多句 + 顺序/转向线索”判定的过程型指令占 92.97%，目标短语型代理仅 0.87%。
7. [Inferred] 因此“整句指令 + 整条轨迹所有图像”的 CLIP 正样本会强迫大量无关帧匹配从句，并且同一轨迹对应 2 至 3 条不同指令，同轨迹样本不能作为对比负例。可用的图文监督主要是 episode 级匹配与几何派生的弱监督，不能声称有帧级或词级对齐。
8. [Observed] STOP 在全部有标注 episode 中都是最后一步，`goals[0].position` 与 `reference_path[-1]` 逐样本完全相等（误差 0）。专家 STOP 误差退化，注解无法提供“停在 20 m 外”的负例，也不能提供目标可见性或语义完成标签。

## 1. 数据版本、分母与统计口径

主数据根：

- AerialVLN-S：`/root/rivermind-data/uav_rgb/research-next-20261205/sources/AerialVLN-S`；AerialVLN（原始）：`/root/rivermind-data/uav_rgb/downloads/AerialVLN`
- AerialVLN-Verified：`/root/rivermind-data/uav_rgb/research-next-20261205/sources/AerialVLN-Verified`；AerialVLN-S-Verified：`/root/rivermind-data/uav_rgb/research-next-20261205/sources/AerialVLN-S-Verified`

| 版本 | split | episodes | action steps | scenes | 平均轨迹长 | >200 步比例 |
|---|---|---:|---:|---:|---:|---:|
| AerialVLN-S | train | 10,113 | 1,171,047 | 12 | 115.8 | 8.49% |
| AerialVLN-S | val_seen | 333 | 32,699 | 8 | 98.2 | 3.90% |
| AerialVLN-S | val_unseen | 531 | 57,220 | 5 | 107.8 | 1.32% |
| AerialVLN | train | 16,386 | 3,162,458 | 17 | 193.0 | 37.22% |
| AerialVLN | val_seen | 1,818 | 394,540 | 16 | 217.0 | 45.49% |
| AerialVLN | val_unseen | 2,310 | 515,381 | 8 | 223.1 | 38.10% |
| AerialVLN-Verified | train | 16,273 | 3,119,347 | 17 | 191.7 | 36.80% |
| AerialVLN-S-Verified | train | 10,064 | 1,157,437 | 12 | 115.0 | 8.24% |

分母与协议说明：

- 表中 steps 是 `actions` 长度之和，含最后一次 STOP；轨迹长统计含 STOP。所有比例都以该 split 的 episode 数或步数为分母，正文逐处注明。
- AerialVLN 与 S 的 test 分别有 4,830 与 770 个 episode，只有 `episode_id / trajectory_id / scene_id / start_position / start_rotation / instruction`，不能用于动作或 STOP 监督。论文 Table 3 写 S test 为 771，HF 文件实测 770，差异需在版本报告中保留。
- [Observed] S 与原始共享 episode 的 actions/goals/reference_path/scene/trajectory 逐字一致；instruction 只有 1 条拼写修正（`flys`→`fly`）。S 是重新划分的 benchmark，不是改写轨迹的版本。[Observed] 本文复核了 Verified 的 train：16,273/16,273 条 `reference_path` 都与原始不同（至少 roll/pitch 被置零，部分长度变化），动作与各自 `reference_path` 仍一致；共享底稿另记录 13,106 条 instruction 与 6,913 条动作序列被改动。[Observed 本文 + 共享底稿] S-Verified 的 8,044 条 instruction 与 4,454 条动作改动来自共享底稿，本文未逐条复核。动作与 reference path 是否和原始 RGB 帧逐帧对齐未验证，不能默认可混用。
- [Observed] S val_unseen 含 354 条原始 test episode，S test 含 552 条原始 test episode。若用原始 test 做任何预训练或调参，再评 S val_unseen，会构成跨版本泄漏；本文的统计不涉及这些样本的标签使用。
- [Observed] S val_seen 的 305/333 episode 共享 trajectory、321/333 episode 共享 `reference_path`，见摘要第 5 条；S-Verified val_seen 仍有 305/332（由共享 trajectory 数派生，JSON 未单独序列化该分母）。所有“泛化”结论应优先使用 S val_unseen。val_seen 可用于指令改写鲁棒性或拟合检查，但不应作为主要模型选择依据。

## 2. 动作预测监督

### 2.1 官方动作空间、步长与坐标系

官方 AirVLN 定义见 `/root/rivermind-data/scratch_audit/nextgen/AirVLN/airsim_plugin/airsim_settings.py:17-25`，步长与转向见同文件 `:60-63`：`FORWARD_STEP_SIZE=5`，`UP_DOWN_STEP_SIZE=2`，`LEFT_RIGHT_STEP_SIZE=5`，`TURN_ANGLE=15` 度。执行函数 `/root/rivermind-data/scratch_audit/nextgen/AirVLN/utils/env_utils.py:380-500` 表明：FORWARD 沿 yaw 水平前进 5 m；TURN_LEFT 使 yaw 减 15°，TURN_RIGHT 使 yaw 加 15°；GO_UP/GO_DOWN 改变 z 正负 2 m；MOVE_LEFT/MOVE_RIGHT 沿 yaw±90° 平移 5 m；STOP 不改变位姿。

`reference_path` 的布局是 `[x, y, z, roll, pitch, yaw]`，且 `reference_path[i]` 是执行 `actions[i]` 之前的位姿。验证方式：对 4,000 个 episode 的每个非 STOP 动作，比较 `reference_path[i+1]-reference_path[i]` 与动作语义，FORWARD/UP/DOWN/TURN/LATERAL 的匹配率均为 1.0；FORWARD 的位移与 `reference_path[:,5]` 的 yaw 误差均值约 $2\times10^{-14}$ m。该结论与 Agent C 对 GeoECPT 的独立核对一致（`EVIDENCE/json/geoecpt_pose_action_audit.json` 记录 `poses[t]` 为动作前状态，匹配率 1.0）。这是后续关键帧、进度、STOP 距离全部可计算的前提。

### 2.2 动作分布

| 动作 | S train | S val_seen | S val_unseen | 原始 train | Verified train |
|---|---:|---:|---:|---:|---:|
| FORWARD | 44.61% | 41.79% | 45.39% | 50.21% | 50.44% |
| TURN_LEFT | 14.54% | 17.45% | 16.80% | 9.72% | 9.62% |
| TURN_RIGHT | 15.13% | 17.46% | 18.84% | 9.84% | 9.74% |
| GO_UP | 11.00% | 10.04% | 7.81% | 13.06% | 13.03% |
| GO_DOWN | 10.55% | 9.93% | 7.47% | 12.44% | 12.42% |
| MOVE_LEFT | 1.68% | 1.17% | 1.35% | 2.17% | 2.17% |
| MOVE_RIGHT | 1.62% | 1.14% | 1.42% | 2.04% | 2.06% |
| STOP | 0.86% | 1.02% | 0.93% | 0.52% | 0.52% |

[S] S train 的第一步有 75.3% 是 GO_UP（原始 train 82.9%，S val_seen 69.1%，S val_unseen 80.8%）。这是起飞先验，既解释了大量首步可预测性，也意味着按步平均的准确率会被起飞步抬高。S train 的 STOP 占比是 0.86%，FORWARD 是它的 52 倍；若用完整逆频率权重，STOP 会被放大 50 倍以上，容易造成早停，不建议。

[S] S 的转向比例高于原始（29.7% 对 19.6%），升降比例更低（21.6% 对 25.5%），说明小场景更依赖转向而非长距离爬升/下降。S val_unseen 的 GO_UP/GO_DOWN 合计仅 15.3%，与 train 的 21.6% 有明显分布差，动作先验在 unseen 上会漂移。

### 2.3 轨迹长度、动作段与合并可行性

S train 轨迹长中位数 106，p90 193，p95 224，最大 514；S val_seen 中位数 87，p90 163；S val_unseen 中位数 102，p90 157。原始 train 中位数 158，p90 382，最大 935。S 的上下文压力显著小于原始数据。

动作段统计（S train）：

- run 总数 411,597，平均每 episode 40.7 个 run；run/step = 0.352，平均 run 长 2.85 步，p90 为 7 步，最长 57 步。
- 74.6% 的 run 长度不超过 3，但只有 36.3% 的步落在长度不超过 3 的 run 内，说明长 run 虽然数量少，却贡献了大部分步数。
- 按每个 run 最多 3 步截断（超出部分拆成同动作的新 token）：token 总数 595,908，为步数的 0.509；平均 58.9 token/episode；64.2% 的 episode 不超过 64 token，96.7% 不超过 128 token。K=2 时为 0.627，K=5 时为 0.420。
- 原始 train 的 K=3 比例为 0.553，Verified 为 0.553；S val_seen 为 0.488，S val_unseen 为 0.512。

[Inferred] 合并到最多 3 步是合理的工程折中：它把序列缩短约一半，同时保留段边界；但必须保留 run 展开规则，否则评测时无法还原为 15° / 5 m 的逐步动作。K 越大，长 FORWARD 段的 token 越少，但同动作重复 token 的时长信息丢失越多。建议把“动作 token + 该 token 的重复次数”作为内部表示，评测时展开。

### 2.4 逐步动作监督与损失

公开 benchmark 必需的是逐步 8 类预测：给定语言 $I$、历史观测 $o_{\le t}$ 和历史动作 $a_{<t}$，预测 $a_t$，直到 STOP 或 500 步。基础损失为：

$$
\mathcal{L}_{\text{act}}
= \frac{1}{\sum_t w_t}\sum_{t=1}^{T} w_t\,
  \mathrm{CE}\big(f_\theta(I,o_{\le t},a_{<t}),a_t\big),
\qquad
w_t = c_{a_t}\,\bigl(1+\lambda_{\text{inflect}}\mathbf{1}[a_t\neq a_{t-1}]\bigr).
$$

官方 AirVLN 的实现就是这一形式：逐帧交叉熵，并在动作发生变化的边界把权重乘以 `inflection_weight_coef`，默认 1.9，见 `/root/rivermind-data/scratch_audit/nextgen/AirVLN/src/vlnce_src/train.py:150-161`、`/root/rivermind-data/scratch_audit/nextgen/AirVLN/src/common/param.py:34`、`/root/rivermind-data/scratch_audit/nextgen/AirVLN/Model/il_trainer.py:182-190`。这说明“动作段起点加权”不是新发明，而是官方基线已有的归纳偏置。

建议范围：

- $\lambda_{\text{inflect}}$ 取 1.5 至 2.5；官方 1.9 可作为默认。
- 类别权重 $c_a = \mathrm{clip}\bigl((\hat\pi_a)^{-\alpha},0.5,5\bigr)$，$\alpha$ 取 0.3 至 0.5。不要用 $\alpha=1$ 的完整逆频率；STOP 与左右平移会被放大到 20 至 50 倍。
- label smoothing 取 0.02 至 0.05；STOP 单独取 0 至 0.02，避免破坏 STOP 概率校准。
- 段/时长辅助损失可选：对每个 run 预测动作与长度，长度用 Poisson 或负二项 NLL，权重 0.1 至 0.3。它不是 benchmark 必需，但能减少“段内抖动”。
- 边界辅助损失：$\mathcal{L}_{\text{bd}}=-\sum_t \mathrm{BCE}(\hat b_t,\mathbf{1}[a_t\neq a_{t-1}])$，权重 0.1 至 0.3。边界样本占比低，权重不宜大。
- 关键帧加权：动作变化点、转向段起点、升降段起点、最终 STOP 前一步，权重可取 1.5 至 2.5；其余步权重 1。不要只训练关键帧，否则长 FORWARD 段的持续时间学不到。

### 2.5 动作段、关键帧与解码

[Inferred] 动作段表示适合自回归语言模型，但公开评测只认逐步动作。推荐两层接口：

1. 内部层：把 run 编码为 `(action, repeat_count)`，或用每 token 最多 K=3 步的 chunk 表示。动作变化点作为关键帧，观测只在这些点进入视觉编码器。
2. 评测层：按固定规则展开为逐步动作，保证 15° 转向和 5/2/5 m 步长与环境一致。STOP 视为终止 token，不参与后续展开。
3. 若用 K 帧采样，优先保留首帧、当前帧、动作变化帧、转向/升降段起点；run 平均 40.7 个/episode，K=8 必须做重要性采样，不能均匀取帧。

### 2.6 DAgger 与 teacher 数据

官方 DAgger teacher 在 `/root/rivermind-data/scratch_audit/nextgen/AirVLN/utils/env_utils.py:130-262`：

- 若当前位姿与 `reference_path[step]` 对齐，直接回放 `actions[step]`；否则在导航图上找最近节点，用最短路径选择下一 waypoint。
- 先判断朝向误差，超过 90° 时只输出 TURN_LEFT/TURN_RIGHT；否则在候选动作中选择离下一 waypoint 最近的动作。
- 明确禁止立即反向：GO_UP 后不选 GO_DOWN，MOVE_LEFT 后不选 MOVE_RIGHT，TURN_LEFT 后不选 TURN_RIGHT（`:241-261`）。这等于数据生成器内置了反振荡约束。
- waypoint 使用 10 倍步长的前视距离，即水平 50 m、垂直 20 m（`:290,321-322`）。

[Inferred] DAgger 数据的使用建议：

- 只作为补充纠正数据，保留 `label_source` 字段（expert / teacher / student / human），不要与原始专家动作等权混合。teacher 动作在偏离 reference path 后是“导航图最短路径”标签，不是原始指令的语义标签。
- $\beta$ 混合从 0.1 至 0.3 起步，逐步升高学生动作比例；不要一开始全用学生，否则 STOP 与碰撞样本会污染。
- teacher 的 STOP 是“导航图走到尽头”或“到达终点节点”触发，不等价于语言任务完成；必须再用 20 m 距离与 reference path 终点核对，否则会制造错误 STOP 正例。
- 若没有仿真器/导航图，只能做离线行为克隆；不要伪造 DAgger 标签。

### 2.7 左右振荡

统计口径：相邻两步为 {TURN_LEFT, TURN_RIGHT} 即记一次 L/R 切换；这不是“振荡”的充分条件，因为掉头或修正航向也可能出现一次反向。

| 指标 | S train | S val_seen | S val_unseen | 原始 train | Verified train | S-Verified train |
|---|---:|---:|---:|---:|---:|---:|
| 至少有 1 次 L/R 切换的 episode | 26.2% | 28.5% | 32.6% | 24.6% | 6.5% | 7.7% |
| 至少 5 次的 episode | 0.50% | 0.60% | 0.56% | 0.40% | 0% | 0% |
| 切换次数/转向动作 | 1.13% | 1.09% | 1.27% | 0.93% | 0.20% | 0.26% |
| 最长 L/R 交替长度 | 4 | 3 | 3 | 4 | 2 | 2 |

[Observed] 严重交替很少（>=5 次仅约 0.5%），但“至少一次反向”覆盖四分之一到三分之一的 episode。Verified 把“至少一次反向”的 episode 从 24.6% 降到 6.5%，S-Verified 从 26.2% 降到 7.7%，说明原始注解中确实存在一批可被清理的立即反向；同时也说明这些反向不全是必要动作。

[Inferred] 可验证但未解决的约束：

- 训练侧排序损失：对出现反向的转移构造三元组，专家动作 $a_t^\*$ 为正，立即反向动作 $a_t^{\text{rev}}=\mathrm{opp}(a_{t-1})$ 为负，要求
  $$
  \mathcal{L}_{\text{rev}}=\max\bigl(0,m-\log p_\theta(a_t^\*|s_t)+\log p_\theta(a_t^{\text{rev}}|s_t)\bigr),
  $$
  权重 0.05 至 0.2。该负例是构造的，在狭窄空间或必须掉头时可能是错的，必须用“专家本身没有立即反向”筛选，并在验证集报告加入前后的 SR 变化。
- 推理侧滞回：若上一步是 TURN_LEFT，则至少 1 至 2 步内抑制 TURN_RIGHT；或要求连续两次同向提议才执行。当前四动作部署代码已有类似机制（`/root/rivermind-data/scratch_audit/nextgen/repo_next/uav_rgb/sim/3dgs/collect_3dgs.py:232-236` 的 `STUDENT_YAW_HYSTERESIS_MARGIN`），公开 8 动作 benchmark 若要加约束，必须单独报告“约束前/后”两组数字。
- 数据侧清洗：Verified 的动作更平滑，但它的 `reference_path` 也与原始不同。除非确认 Verified 的 RGB 与原始帧逐帧对齐，否则不要用 Verified 动作配原始 RGB。
- 评价侧：报告反向率、转向段的净 yaw、以及反向是否缩短到目标的距离。仅凭“反向次数下降”不能证明导航更好，因为必要的掉头也会被误伤。

### 2.8 公开 benchmark 与部署接口的分离

公开 benchmark 接口是 8 动作、15° 转向、5/2/5 m 步长、STOP 终止、500 步上限、20 m 成功阈值。项目实际无人机接口是四动作：

- `/root/rivermind-data/scratch_audit/nextgen/repo_next/uav_rgb/tools/preprocess.py:118`：`["SAFE_NEUTRAL", "FORWARD_SLOW", "YAW_LEFT", "YAW_RIGHT"]`。
- `/root/rivermind-data/scratch_audit/nextgen/repo_next/uav_rgb/sim/3dgs/planner.py:20`：`SAFE_NEUTRAL, FORWARD_SLOW, YAW_LEFT, YAW_RIGHT = 0,1,2,3`。
- `SAFE_NEUTRAL` 不是任务 STOP；显式 STOP 由 `task_stop` 或 `stop_requested` 表示，见 `/root/rivermind-data/scratch_audit/nextgen/repo_next/uav_rgb/sim/3dgs/run_vln.py:89-125,831` 与 `direct_action_worker.py:10-13`。

[Inferred] 两者必须分两条链路：

| 公开 8 动作 | 部署 4 动作适配 | 说明 |
|---|---|---|
| STOP | `task_stop` | 独立停止意图，不能映射成 SAFE_NEUTRAL |
| FORWARD | FORWARD_SLOW | 速度与步长不同，需在仿真/实机重新标定 |
| TURN_LEFT / TURN_RIGHT | YAW_LEFT / YAW_RIGHT | 15°/步对连续 yaw，需要控制器积分 |
| GO_UP / GO_DOWN | 无对应通道 | 保持高度，或由上层航线控制器处理 |
| MOVE_LEFT / MOVE_RIGHT | 无对应通道 | 转 yaw 后前进，或安全回退为 neutral |

公开 benchmark 的 SR/NE 不能当作部署指标；部署的 STOP 需要视觉证据与安全约束，公开数据只提供最后一步 STOP 的弱监督。

## 3. 视觉语言理解监督

### 3.1 指令统计与模式

| 指标 | S train | S val_unseen | 原始 train |
|---|---:|---:|---:|
| 平均词数 | 81.8 | 81.4 | 84.4 |
| 平均句数 | 6.34 | 6.48 | 6.48 |
| 多句比例 | 99.1% | 98.9% | 98.8% |
| 含 then/after/until 等顺序词 | 66.4% | 63.7% | 62.6% |
| 含 left / right / 同时含 | 91.1% / 90.3% / 83.4% | 90.6% / 91.7% / 84.0% | 90.9% / 89.4% / 82.9% |
| 含 up / down / 同时含 | 58.7% / 51.8% / 36.5% | 60.5% / 40.7% / 31.3% | 62.4% / 54.3% / 40.1% |
| 含 stop/land/hover/arrive | 76.8% | 86.6% | 71.7% |
| 含空间关系词 | 92.1% | 96.8% | 91.9% |
| turn 提及次数/episode | 3.79 | 3.59 | 3.86 |
| 过程型指令代理 | 93.0% | 92.5% | 91.6% |
| 目标短语型代理 | 0.87% | 0.56% | 0.88% |
| 最后一句含 stop/land | 66.2% | 76.7% | 60.3% |

[S] 指令主要描述地标、方向、空间关系与完整过程，而不是单一目标。`turn` 提及与转向动作数的相关系数在 S train 为 0.361，S val_seen 为 0.490，S val_unseen 为 0.206；词数与轨迹长的相关系数仅 0.124 / 0.432 / 0.270。方向词与转向次数有中等相关，但远不足以做词级对齐。句子切分可用（99% 多句），但最大句数有 369 的异常值，需截断。

### 3.2 禁止的图文监督

禁止把“整句指令 + 轨迹所有图像”直接做 CLIP 对比正样本。理由：

- 一条 S 指令平均 6.3 句、81.8 词，包含起飞、若干转向、地标通过、下降/停止。轨迹平均 116 步、40.7 个动作段；绝大多数帧只对应“向前飞”这一无信息片段。
- 同一 `trajectory_id` 在 S train 有 4,406 组，其中 3,395 组包含 2 至 3 条不同指令；5,707 个同组 episode 的 `actions / reference_path / goals` 完全相同，只是 instruction 不同。若用 in-batch 负例，同轨迹不同指令会被当成负例，这是系统性假负例。
- 同场景、同地标的其他 episode 也很多，城市建筑和街道词汇重复，随机负例可能语义上同样正确。
- 数据没有帧级 caption、没有词级时间戳、没有目标框。整句对整条轨迹的对比只能学到场景/任务类型，不能支撑“语言理解”的强结论。

### 3.3 可获得的监督清单

| 信号 | 类型 | 来源 | 可用性 |
|---|---|---|---|
| 指令文本、动作、reference_path、goals、start pose、scene_id、trajectory_id | 真标签 | 官方注解 | 直接可用 |
| 动作段、转向段、升降段、动作变化关键帧 | 确定性派生 | actions + reference_path | 可用，非语义标签 |
| 相对进度、剩余路径长度、到目标距离/方位、环带进入时刻 | 确定性派生 | reference_path + goals | 仅训练期标签，推理不得输入 |
| 起飞/爬升/巡航/下降/接近/停止阶段 | 几何伪标签 | 动作与高度序列 | 弱监督，需人工抽检 |
| 方向词与转向段的顺序对齐 | 弱对齐 | 指令词 + 转向 run | 只在数量/顺序一致时可用，需 mask |
| episode 级指令-轨迹匹配 | 弱监督 | 同 episode 正例，排除同 trajectory_id | 可用，信号粗 |
| 帧级 caption、目标框/分割、地标身份、词级时间戳 | 无标注 | 不存在 | 不可获得 |
| 目标可见性、语义完成、专家成功/失败 | 无标注 | 不存在 | 不可获得 |
| 子轨迹自然语言摘要 | 无标注 | AerialVLN 未提供 | 若用 LLM 生成，只能标为合成数据 |

### 3.4 可实现的辅助任务与标签生成

以下任务都只用现有注解，不伪造新标注。除 episode 匹配外，其余几何标签只在训练期作为辅助目标，部署输入仍只有 RGB + 语言。

1. Episode 级指令-轨迹匹配。用轨迹采样帧与动作的池化表示 $y$，指令表示 $e_I$，做 InfoNCE：
   $$
   \mathcal{L}_{\text{retr}}=-\log\frac{\exp(s(e_I,y^+)/\tau)}{\sum_{j}\exp(s(e_I,y_j)/\tau)},
   $$
   其中 $y^+$ 来自同一 episode；负例必须排除同一 `trajectory_id`，并建议排除同 scene 的样本或降低其权重。$\tau$ 取 0.05 至 0.1，损失权重 0.05 至 0.2。该任务只证明“整段轨迹与整句指令相关”，不能证明细粒度理解。
2. 方向一致性。对每个转向 run 计算累计 yaw 变化符号，得到 left/right；按顺序提取指令中的 left/right 词。仅当词数与 run 数相差不超过 2、且顺序单调时，对前 $\min(n,m)$ 个 run 做二分类：
   $$
   \mathcal{L}_{\text{dir}}=\sum_{j}\mathrm{CE}\bigl(h_{\text{dir}}(s_{t_j}),\,\mathbf{1}[\text{slot}_j=\text{left}]\bigr).
   $$
   不满足条件时整条样本 mask。权重 0.05 至 0.1。这是弱对齐，不能宣称学会了词级 grounding。
3. 进度回归。用 reference path 的累计弧长定义
   $$
   p_t=\frac{\sum_{k=1}^{t}\|x_k-x_{k-1}\|}{\sum_{k=1}^{T}\|x_k-x_{k-1}\|},\qquad
   \mathcal{L}_{\text{prog}}=\mathrm{MSE}(\hat p_t,p_t),
   $$
   或用序数回归。权重 0.1 至 0.3。推理时 $\hat p_t$ 由 RGB 历史估计，不能读 pose。
4. 子目标/关键点预测。关键点定义为动作变化点、转向段起点、升降段起点、最终接近点。对当前时刻之后的第一个关键点 $x^\*$，预测相对方位 bin 与高度变化符号：
   $$
   \mathcal{L}_{\text{sub}}=\mathrm{CE}(\hat b_t,\mathrm{bin}(\angle(x^\*-x_t)-\psi_t))
   +\mathrm{CE}(\hat u_t,\mathrm{sign}(z^\*-z_t)).
   $$
   权重 0.1 至 0.3。这是 privileged supervision，训练时可用坐标，推理时不可输入坐标。
5. 阶段分类。用动作与高度序列生成 6 类伪标签：起飞（首个 GO_UP run）、爬升、巡航、下降、接近（进入 20 m 环）、停止。用 CE 训练，权重 0.05 至 0.15，并抽检 100 条确认阶段边界合理。伪标签不是人类标注。
6. 视觉时序自监督。对相邻帧与随机帧做对比，或从历史帧预测下一帧的视觉嵌入：
   $$
   \mathcal{L}_{\text{vis}}=-\log\frac{\exp(q_t\cdot k_{t+1}/\tau)}{\sum_{j}\exp(q_t\cdot k_j/\tau)}.
   $$
   权重 0.05 至 0.1。未来帧只作为目标，不作为输入；训练采样必须遵守第 4 节的因果约束。
7. STOP 证据辅助。仅有最后一步正例，需配合 STOP 文档中的构造负例；不要把它当成独立的语义完成标签。

[Inferred] 不建议做“指令填空后让模型从轨迹里找对应帧”的任务，因为不存在词级时间戳；也不建议用现成检测器生成的地标框当作真值。若使用开放词表检测或分割，必须标记为伪标签，并在报告中说明噪声。

### 3.5 辅助损失权重与调度

建议总损失：

$$
\mathcal{L}=\mathcal{L}_{\text{act}}
+\lambda_{\text{stop}}\mathcal{L}_{\text{stop}}
+\lambda_{\text{seg}}\mathcal{L}_{\text{seg}}
+\lambda_{\text{prog}}\mathcal{L}_{\text{prog}}
+\lambda_{\text{sub}}\mathcal{L}_{\text{sub}}
+\lambda_{\text{dir}}\mathcal{L}_{\text{dir}}
+\lambda_{\text{retr}}\mathcal{L}_{\text{retr}}
+\lambda_{\text{vis}}\mathcal{L}_{\text{vis}}.
$$

起步范围：$\lambda_{\text{stop}}=0.5$ 至 1.0，$\lambda_{\text{seg}}=0.1$ 至 0.3，$\lambda_{\text{prog}}=0.1$ 至 0.3，$\lambda_{\text{sub}}=0.1$ 至 0.3，$\lambda_{\text{dir}}=0.05$ 至 0.1，$\lambda_{\text{retr}}=0.05$ 至 0.2，$\lambda_{\text{vis}}=0.05$ 至 0.1。辅助任务先各自单独验证，确认不会通过 privileged label 泄漏位姿信息，再联合训练。所有模型选择只看 S val_unseen，不看 val_seen 与 test。

## 4. 历史记忆与任务状态

### 4.1 统计

| 指标 | S train | S val_unseen | 原始 train |
|---|---:|---:|---:|
| 轨迹长中位数 / 均值 | 106 / 115.8 | 102 / 107.8 | 158 / 193.0 |
| >200 步比例 | 8.49% | 1.32% | 37.22% |
| 路径长中位数 | 287 m | 302 m | 477 m |
| 直线度（净位移/路径长）均值 | 0.509 | 0.517 | 0.500 |
| 转向动作/episode | 34.35 | 38.40 | 37.74 |
| >=90° 转向 run/episode | 1.72 | 1.75 | 1.83 |
| 至少一次 >=90° 转向的 episode | 89.0% | 89.6% | 89.5% |
| >=90° 转向后 20 步内回到原航向 | 28.1% | 34.8% | 21.6% |
| 5 m 内重访旧路径的 episode 代理 | 32.7% | 23.0% | 42.8% |
| 垂直活动范围中位数 | 16 m | 14 m | 24 m |

[Observed] S 的轨迹明显短于原始，但仍有 8.5% 超过 200 步，转向与升降事件密集。5 m 重访代理和“转向后回到原航向”都只能说明路径几何上存在回看/绕行，不能证明模型真的记住了地标。

### 4.2 任务状态表示

推荐把历史压缩为因果状态：

$$
h_t=f_\theta\bigl(h_{t-1},\phi(o_t),e_I,a_{t-1}\bigr),
\qquad
z_t=[\hat p_t,\hat v_t,\hat g_t,\hat \phi_t],
$$

其中 $\hat p_t$ 是进度，$\hat v_t$ 是已访问区域/路径的视觉记忆，$\hat g_t$ 是当前子目标，$\hat \phi_t$ 是阶段。部署时 $z_t$ 只能由 RGB 历史与语言估计，不能读取坐标、位姿、深度或专家规划。

### 4.3 哪些状态有监督

| 状态 | 标签来源 | 监督方式 | 推理可用性 |
|---|---|---|---|
| 进度 | reference path 弧长 | 回归/序数，训练期 | 只能由视觉估计 |
| 已访问路径 | reference path 与位姿 | 视觉位置识别/回环，训练期标签 | 视觉记忆，不用位姿 |
| 当前子目标 | 下一个动作变化点/转向点 | 方位与高度分类，训练期 | 视觉估计 |
| 阶段 | 动作/高度几何 | 伪标签分类 | 视觉估计 |
| STOP 证据 | 最后一步 + 构造负例 | BCE/focal | 视觉 + 历史 |
| 地标离开视野后继续导航 | 无帧级标签 | 不可直接监督 | 仅路径几何代理 |
| 语义任务完成 | 无标注 | 不可获得 | 不可获得 |

[S] 只有前四类有可复算的几何来源；它们都是 privileged label，不是部署输入。第五类只有最后一步正例与构造负例。最后两类没有可靠标注。

### 4.4 防未来帧泄漏协议

1. 因果 mask：Transformer 中第 $t$ 个视觉 token 只能 attend 到 $\le t$ 的帧与动作；RNN 只按时间前向更新。禁止双向注意力、禁止在 clip 内对完整序列做 pooling 后再回填到早期步。
2. Clip 采样：训练 clip 取连续窗口（如 16 或 32 步），标签为窗口内每一步的动作/进度；输入不含窗口之后的帧。若用 K 帧关键帧，采样池只包含当前及更早的关键帧，首帧与当前帧必留。
3. 状态延续：若采用跨 clip 记忆，按 episode 顺序送入，clip 之间 carry hidden state 并对旧状态 stop-gradient；episode 结束必须 reset。若采用零初态 clip（官方 DirectVLN 的 16/stride 8 做法），要把它标为“截断记忆”基线，不能与整集 carry 的结果直接比较。
4. 归一化：数据均值/方差只在 train 上计算；禁止使用包含未来帧的 episode 级统计，禁止在 clip 内对时间维做全局归一化后再泄漏到早期步。
5. Episode 隔离：一个 batch 不混入同一 episode 的未来窗口作为负例；对比学习的负例也不能来自同一轨迹的不同时间窗而被当成“不同样本”。
6. 版本隔离：S val_seen 与 train 有 305/333 episode 共享 trajectory、321/333 episode 共享 `reference_path`，不能用于记忆泛化结论；S val_unseen 与 train 路径重叠为 0，可作为主验证。原始 test 不得用于预训练或调参，因为 S val_unseen 含 354 条原始 test episode。
7. 评测：至少报告 zero-init clip、carried state、不同 clip 长度三组；同时报告在 episode 边界 reset 与不 reset 的差异。记忆收益必须在 S val_unseen 上成立。

## 5. 统一损失与训练课程建议

| 任务 | 标签 | 公开 benchmark 必需 | 建议权重 | 备注 |
|---|---|---|---|---|
| 逐步动作 CE | actions | 是 | 1.0 | 8 类，含 STOP |
| 动作段/时长 | run | 否 | 0.1 至 0.3 | 解码需可展开 |
| 动作边界 | 动作变化 | 否 | 0.1 至 0.3 | 官方 inflection 1.9 |
| STOP | 最后一步 + 负例 | 是（终止） | 0.5 至 1.0 | 见 STOP 文档 |
| 进度 | reference path | 否 | 0.1 至 0.3 | 训练期 privileged |
| 子目标 | 关键点 | 否 | 0.1 至 0.3 | 训练期 privileged |
| 阶段 | 几何伪标签 | 否 | 0.05 至 0.15 | 需抽检 |
| 方向对齐 | 指令词 + 转向 run | 否 | 0.05 至 0.1 | 弱对齐，需 mask |
| episode 匹配 | 同 episode | 否 | 0.05 至 0.2 | 排除同 trajectory_id |
| 视觉时序 | 相邻帧 | 否 | 0.05 至 0.1 | 未来帧只作目标 |
| 反振荡排序 | 构造负例 | 否 | 0.05 至 0.2 | 可能误伤必要掉头 |

课程建议：

1. 先过滤非法动作 8/9、只有 STOP 的轨迹、长度小于 3 的退化样本；S train 中这四类都很少，但不能让它们主导 STOP 或首步统计。
2. 第一阶段只做动作 CE + 边界/段损失，确认 8 类预测与展开解码正确；用 S val_unseen 检查动作准确率与 STOP 终止。
3. 第二阶段加入进度、子目标、阶段等 privileged 辅助任务；每个辅助头单独消融，确认提升来自表示学习而非标签泄漏。
4. 第三阶段加入 episode 匹配、方向对齐、视觉时序自监督；这些任务权重低，主要用于预训练或正则。
5. 最后加入 STOP 硬负例与反振荡约束；在 S val_unseen 上报告加入前后的 SR、NE、STOP 早停率与反向率。任何在 val_seen 上的提升都要标注“同路径”，不能当作泛化。

## 6. 未解决问题

- S val_seen 的路径泄漏是否是官方有意设计，公开材料未说明；本文只报告观测事实。若团队把它当作 seen-path 指标，需要在 README 与实验表中明确。
- Verified 的 `reference_path` 与原始不同，但本地没有逐帧 RGB 对齐证据。能否用 Verified 动作训练原始 RGB，需要渲染或特征对齐验证后才能决定。
- 左右反转移除多少是“去振荡”、多少是“删掉必要掉头”，没有人工判断标签；排序损失只能作为弱约束。
- 目标可见性、语义完成、地标身份没有标注。任何可见性结论都必须标为几何投影，不能写成“目标可见”。
- S 的 20 m 阈值相对小场景是否过宽，没有官方消融；本文只建议同时报告距离分层指标，不改变官方主指标。
- 现有注解没有失败轨迹、没有人类偏好、没有 STOP 负例。真正的困难负例需要仿真器渲染或人工标注，不在本数据版本内。
