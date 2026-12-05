# STOP 标签与任务完成分析

日期：2026-12-05。数据以 AerialVLN-S 为主，原始 AerialVLN 与 Verified 对照。本文只从公开注解计算，不渲染图像，不把 `test.json` 的样本用于调参。数字来源：`EVIDENCE/scripts/supervision_stats.py`、`EVIDENCE/scripts/supervision_supplement.py`、`EVIDENCE/json/supervision_feasibility.json`。关键几何量用 `reference_path` 与 `goals` 复算，`reference_path` 的布局与动作对齐已在 `MULTITASK_SUPERVISION_DESIGN.md` 第 2.1 节验证。

## 0. 结论摘要

1. [Observed] 官方成功标准是：agent 停止时到 destination 的距离不超过 20 m（论文 §6.1），代码中 `SUCCESS_DISTANCE=20`，见 `/root/rivermind-data/scratch_audit/nextgen/AirVLN/utils/env_utils.py:29` 与 `/root/rivermind-data/scratch_audit/nextgen/AirVLN/src/vlnce_src/env.py:674-683`。距离只取 x/y 两维，z 被忽略（`env.py:656-672`）。
2. [Observed] 所有有标注 split 的专家轨迹最后一步都是 STOP，且 `reference_path[-1]` 与 `goals[0].position` 逐样本完全相等，2D 与 3D 误差都是 0。专家 STOP 误差退化，注解不能给出“停在 20 m 外”的真实负例。
3. [Observed] 没有 STOP 的轨迹为 0；STOP 出现在中间步的轨迹为 0；只有 STOP 的退化轨迹在 S train 有 6 条，原始 train 有 9 条。原始 train 另有 204 个非法动作 8/9，集中在 6 个 episode。
4. [Observed] S train 中 20.5% 的 episode 在首次进入 20 m 环带时还剩至少 20 个非 STOP 专家动作，4.0% 还剩至少 50 个；S val_seen 为 27.3% / 6.9%，S val_unseen 为 24.5% / 5.7%。在这些位置停下会被官方代码判成功，但专家选择继续，这是最有价值的语义 STOP 硬负例来源。
5. [Observed] S train 有 6.4% 的 episode 曾进入 20 m 环带、离开到 20 m 外、再回到环带；S val_seen 为 9.6%，S val_unseen 为 6.2%。这提供了“几何到达过一次但任务未结束”的可检测迹象。
6. [Observed] 20 m 环带在专家路径上平均占 15.3% 的步（S train），首次进入的相对时间平均 84.2%、中位 90.1%，提前进入很常见。专家最后常以下降动作结束：S train 有 58.1% 的 episode 最后一个非 STOP 动作是 GO_DOWN，25.2% 是 FORWARD。
7. [Observed] 61.0% 的 S train episode 在倒数第二步的 2D 距离已经是 0，但 3D 距离仍大于 0.1 m（中位 2 m）；S val_unseen 为 75.0%。原因是成功判定忽略 z，而专家常在最后 2 m 做纯高度下降。官方 2D 距离对高度完全不敏感。
8. [Inferred] 注解能可靠生成的真负例只有“专家继续走”的反事实负例：远离目标的非终止步、接近但大于 20 m 的非终止步、提前进入环带的步、进入后离开的步。目标可见但任务未完成、视觉误认地标、真正的远距离 STOP、语义完成等负例，注解无法提供，必须依赖仿真器渲染或人工标注。

## 1. 官方成功与 STOP 协议

论文 §6.1（`/root/rivermind-data/scratch_audit/nextgen/AerialVLN_ICCV2023.txt:675-680`）定义四个指标：

- SR：agent stops within 20 meters of the destination。
- OSR：轨迹任一点到 destination 小于 20 m。
- NE：stop location 到 destination 的距离。
- SDTW：成功率乘以归一化 DTW 相似度。

代码实现与论文有两处需要区分：

- `env_utils.py:29` 设置 `SUCCESS_DISTANCE = 20`；`env.py:674-683` 判定 `is_end and distance_to_target <= 20` 为成功；`env.py:741-745` 用同一阈值更新 OSR。
- `env.py:596-631` 把 `action == STOP` 或 `step >= maxAction` 都设为 `is_end`。`maxAction` 默认 500，见 `/root/rivermind-data/scratch_audit/nextgen/AirVLN/src/common/param.py:21`。因此达到 500 步超时也会被当作结束，若此时距目标不超过 20 m，同样计成功。论文文字强调“agent stops”，代码实际把超时也纳入成功路径。[Observed 代码；Inferred 与论文措辞的差异]
- 碰撞也会在 `env.py:494-506` 把 `is_end` 置真。官方 success 只要求 `is_end` 且 2D 距离 <=20，不要求最后动作是 STOP，也不因碰撞直接否决；专家数据恰好最后一步都是 STOP，但评测协议不能把“STOP”写成必要条件。[Observed]
- `env.py:656-672` 的 `DistanceToGoal` 只计算 `goals[0].position[0:2]`，即水平 2D 距离；z 不参与成功、NE、OSR、SDTW 的阈值判断。论文写“20 units/20 metres”，没有明确写 2D，但代码是 2D。[Observed]

STOP 的定义是动作 0，终止 episode。STOP 不产生位移；`makeActions` 在 STOP 时直接把 `is_end` 置真。模拟器动作空间与步长见 `/root/rivermind-data/scratch_audit/nextgen/AirVLN/airsim_plugin/airsim_settings.py:17-25,60-63`。

专家轨迹生成机制：注解没有记录生成器来源，不能断言离线 `actions` 由官方 DAgger teacher 生成。可验证的是每个非 STOP 动作与 `reference_path` 的下一步位移严格一致（FORWARD 5 m、UP/DOWN 2 m、TURN 15°、LATERAL 5 m），匹配率 1.0（4,000 episode 抽样）。官方在线 teacher 见 `env_utils.py:130-262`，它只是 DAgger 的纠正策略，带有禁止立即反向与 50 m/20 m 前视，不等价于语言任务完成判定。

## 2. 注解层面的 STOP 事实

| 版本 | split | episodes | 最后一步为 STOP | 无 STOP | 仅 STOP | STOP 在中间 | goal = ref 末点 | 非法 8/9 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| AerialVLN-S | train | 10,113 | 100% | 0 | 6 | 0 | 100% | 0 |
| AerialVLN-S | val_seen | 333 | 100% | 0 | 0 | 0 | 100% | 0 |
| AerialVLN-S | val_unseen | 531 | 100% | 0 | 0 | 0 | 100% | 0 |
| AerialVLN | train | 16,386 | 100% | 0 | 9 | 0 | 100% | 204 个 / 6 集 |
| AerialVLN-Verified | train | 16,273 | 100% | 0 | 0 | 0 | 100% | 0 |
| AerialVLN-S-Verified | train | 10,064 | 100% | 0 | 0 | 0 | 100% | 0 |

补充观测：

- 每个 episode 只有 1 个 goal（`goals` 长度为 1，全部 split 一致）。`goals[0].position` 就是 `reference_path[-1]` 的 xyz；2D 与 3D 误差最大值都是 0。
- `len(reference_path) == len(actions)`，且 `reference_path[i]` 是执行 `actions[i]` 之前的位姿。最后一个 STOP 之前没有额外的参考点；最后一个 `reference_path` 就是 STOP 位姿。这解释了为什么专家 STOP 距离恒为 0。
- 最后动作前的运动类型：S train 的最后一个非 STOP 动作，GO_DOWN 占 58.1%，FORWARD 占 25.2%，TURN_LEFT/RIGHT 合计 12.9%，GO_UP 2.8%，MOVE_* 0.9%。原始 train 类似（GO_DOWN 57.4%，FORWARD 26.1%）。大量 episode 以纯高度下降结束，goal 是三维空间点，不是地面着陆点。
- 只有 STOP 的 episode 是退化样本：S train 6 条，原始 train 9 条。它们会让 STOP 先验偏高，也会让“首步 STOP”成为可能。训练时应删除或单独分组。
- 原始 train 的 8/9 非法动作值共 204 个，分布在 6 个 episode；S、Verified、S-Verified 均为 0。非法动作不能进入动作 CE，也不能用它们推断步长。

## 3. 距离分布与 20 m 环带

以下距离均为 2D，与官方 `DistanceToGoal` 一致；3D 值单独注明。

| 指标 | S train | S val_seen | S val_unseen | 原始 train |
|---|---:|---:|---:|---:|
| 最终 STOP 距离 | 0 | 0 | 0 | 0 |
| 倒数第二步 2D 距离均值 / p90 | 1.30 / 5.0 m | 1.22 / 5.0 m | 0.80 / 5.0 m | 1.37 / 5.0 m |
| 倒数第二步 2D <=20 m | 100% | 100% | 100% | 100% |
| 倒数第二步 3D 中位数 | 2.0 m | 2.0 m | 2.0 m | 2.0 m |
| 2D=0 但 3D>0.1 m 的 episode | 61.0% | 60.7% | 75.0% | 60.0% |
| 路径 50% 处到 goal 距离中位数 | 74.9 m | 55.8 m | 86.3 m | 115.6 m |
| 路径 90% 处到 goal 距离中位数 | 21.1 m | 18.0 m | 24.1 m | 35.0 m |
| 首次进入 20 m 环带的中位相对时间 | 90.1% | 85.7% | 90.6% | 93.5% |
| 首次进入时剩余非 STOP 专家动作中位数 | 9 | 9 | 9 | 10 |
| 剩余非 STOP 动作 >=20 的 episode | 20.5% | 27.3% | 24.5% | 19.5% |
| 剩余非 STOP 动作 >=50 的 episode | 4.0% | 6.9% | 5.7% | 3.4% |
| 进入后才离开、再回来的 episode | 6.4% | 9.6% | 6.2% | 5.0% |
| 在路径 80% 之前进入环带的 episode | 26.0% | 36.3% | 24.1% | 17.1% |
| 路径位于环带内的步比例均值 | 15.3% | 18.3% | 15.5% | 11.4% |

解释：

- [Observed] 专家不是“到 20 m 就停”。S train 中位首次进入环带时还剩 9 个非 STOP 动作，约五分之一 episode 还剩至少 20 个非 STOP 动作，最多有超过 200 个。20 m 环带在 S train 平均覆盖 15.3% 的路径步，在 S val_seen 覆盖 18.3%。
- [Inferred] 如果在首次进入环带时输出 STOP，官方代码会判成功（2D 距离 <=20），但专家的语言任务往往还没完成。这既说明官方 SR 对小场景偏宽松，也提供了可复算的“语义 STOP 硬负例”。
- [Observed] 6.4% 的 S train episode 存在“进入 20 m、离开、再回来”的轨迹。它们是“目标在路径中途经过”的直接证据，但注解不能说明当时视野里是否看见目标，也不能说明语言任务是否还剩后续动作。
- [Observed] 倒数第二步 2D 距离为 0 的比例很高，3D 中位仍为 2 m，说明专家最后常做纯高度下降；官方 2D 成功判定对此完全不敏感。若 agent 在下降前停住，2D 距离已经是 0，SR 仍为 1。3D 距离阈值同样无法区分“正确高度”和“差 2 m”，因为 20 m 远大于 2 m；真正的问题是 20 m 半径相对于步长过大。
- [Observed] 所有专家 STOP 的距离都是 0，因此由注解直接统计“STOP 在 20 m 内/外”只能得到 100% 内、0% 外。这个分布没有信息量，不能用来训练或评估 STOP 校准。

## 4. 目标可见性

没有渲染帧时不能直接判断目标是否可见。可以做几何投影，但必须写明限制。

已知条件：

- 前置 RGB 相机 224×224，`FOV_Degrees=90`，见 `/root/rivermind-data/scratch_audit/nextgen/AirVLN/airsim_plugin/AirVLNSimulatorServerTool.py:24-48`。水平与垂直半视场约 45°。
- `reference_path[:,5]` 是位姿的 yaw；`reference_path[:,3:5]` 是 roll/pitch。原始数据存在非零 roll/pitch，Verified 把多数 roll/pitch 置零。用 yaw 做水平投影是近似。
- goal 是一个坐标点，不是有尺寸的物体；没有相机内参矩阵、没有目标包围盒、没有遮挡信息、没有分割掩码。相机安装位置还有 X=0.5 的偏移（同文件 `:91-114`），本文未计入。
- 在最终 STOP 位姿处 goal 与相机位置重合，方位角没有定义；只能看更早的位姿。

几何统计（仅方位，不含遮挡）：

- S train 在“最后一个仍在 20 m 环带外的位姿”处，goal 的水平方位角绝对值 <=45° 的比例为 94.8%（n=10,100），<=60° 为 97.7%。S val_seen 为 93.1% / 97.3%，S val_unseen 为 94.0% / 97.4%。
- 在倒数第二步且水平距离非零的样本中，S train 有 96.8% 的方位角绝对值 <=30°（n=2,631）；S val_unseen 为 96.5%（n=85）。垂直仰角在这些样本中接近 0，绝大多数在 ±30° 内。
- 这些数字只说明专家大体朝目标飞。它们不能证明目标在图像中可见：城市建筑遮挡、目标在楼后、目标点位于建筑内部、相机 pitch/roll、FOV 边界都未建模。因此不得生成“visible / not visible”标签。
- 若需要可见性标签，必须用仿真器渲染 RGB 或深度，结合分割/检测/射线遮挡，或者人工标注。AerialVLN 注解本身不提供。

## 5. 版本差异对 STOP 的影响

- [Observed] S 的路径更短：S train 路径长中位数 287 m，原始 train 477 m；S 的 20 m 环带占路径比例更高（15.3% 对 11.4%），首次进入更晚但剩余动作数并不更少。S val_seen 的环带占比最高（18.3%），且 27.3% 的 episode 在环带内还剩 >=20 个动作。
- [Observed] S val_seen 有 305/333 个 episode 与 train 共享同一 `trajectory_id`（因而是同一路径与动作），321/333 个 episode 的 `reference_path` 在 train 中出现，只是指令不同。它的 STOP 统计与动作统计不能当作未见路径泛化。S val_unseen 与 train 路径重叠为 0，应作为主验证集。
- [Observed] S val_unseen 含 354 条原始 test episode；S test 含 552 条原始 test episode。若用原始 test 预训练，再评 S val_unseen，会泄漏。S test 本身没有 `actions / goals / reference_path`，不能计算 STOP 标签。
- [Observed] Verified 把原始 train 的 16,386 集减到 16,273，删除了仅 STOP 轨迹与非法动作；动作分布几乎不变，但左右立即反向的 episode 从 24.6% 降到 6.5%，上下反向从 3,214 次降到 1,649 次。`reference_path` 全部与原始不同，至少 roll/pitch 被置零，部分轨迹长度变化；动作仍与各自 reference path 一致。
- [Inferred] Verified 的 STOP 几何仍然退化（最终距离 0），但动作更平滑，适合做动作监督的对照。由于 reference path 改变，不能默认可与原始 RGB 帧逐帧对齐；在确认渲染对齐前，不要把 Verified 动作和原始观测混训。
- [Observed] 论文 Table 3 写 S test 771，HF 文件实测 770。差异不影响 STOP 标签设计，但版本报告要保留。

## 6. STOP 正负样本构造

### 6.1 标签定义

设 episode 的目标为 $g$，位姿序列为 $x_1,\dots,x_T$，动作为 $a_1,\dots,a_T$，其中 $a_T=0$。定义：

$$
y_t^{\text{bench}}=\mathbf{1}\left[t=T\ \land\ \|x_t^{xy}-g^{xy}\|_2\le 20\right],
\qquad
r_t=T-1-t,
$$

其中 $r_t$ 是从位姿 $x_t$ 起（含动作 $a_t$）到终止前还要执行的专家动作数，不含最后的 STOP。

$y_t^{\text{bench}}$ 只表达官方指标，不表达语言任务是否完成。语义完成没有直接标注，只能用“专家是否继续执行”做代理：

$$
y_t^{\text{sem-proxy}}=\mathbf{1}[t=T],
\qquad
\text{negative proxy}=\mathbf{1}[a_t\ne0\ \land\ r_t>0].
$$

两者必须分开报告。对 $d_t\le20$ 且 $t<T$ 的中间步，官方指标会判成功，语义代理会判“未完成”，这是本数据最重要的标签歧义。

### 6.2 负例类别与可生成性

| 负例类别 | 生成规则 | 可靠性 | 用途与风险 |
|---|---|---|---|
| 远距离非终止步 | $d_t>50,\ a_t\ne0$ | 高 | 容易，和正例差异大，不能单独训练 |
| 接近但环外 | $20<d_t\le50,\ a_t\ne0$ | 高 | 训练边界附近判别，需按距离分层 |
| 提前进入环带 | $d_t\le20,\ r_t\ge20$ | 高（反事实） | 语义 STOP 核心硬负例；官方指标会判成功 |
| 进入后离开再回来 | $d_t\le20,\ \exists t'>t:d_{t'}>20,\ d_T\le20$ | 高 | “中途路过目标”硬负例，数量约 6.4% |
| 倒数第二步 | $t=T-1,\ d_t\le20$ | 中 | 官方指标已成功，不能当 benchmark 负例；只可用于最后一步精度或标 ignore |
| 同场景其他目标 | $d_t^{\text{own}}>20,\ \min_{g'\ne g}d_t^{g'}\le20$ | 中 | 可检测“停错目标”；但视觉上两个目标可能相似，不能保证是错误 |
| 目标可见但任务未完成 | 需要渲染与遮挡 | 低/无 | 注解无法生成 |
| 视觉误认地标 | 需要检测/分割/人工 | 无 | 注解无法生成 |
| 真正的远距离 STOP | 需要策略 rollout 或人工执行 | 无 | 专家从不这样做，注解没有 |
| 语义完成（landed vs hover） | 需要人工或仿真器状态 | 无 | 注解没有完成度标签 |

### 6.3 正样本

- 唯一可靠的正样本是最终转移 $(o_{T-1},I,a_T=0)$，且 $d_T\le20$（本数据全部为 0）。数量等于 episode 数：S train 10,113，S val_seen 333，S val_unseen 531。
- 正样本过于单一：专家从不在中间停，也没有“接近但停在 20 m 外”的正例。若只用这些正例，STOP 头会学到“最后一步”或“离目标 0 m”的捷径，而不是语义完成。
- 若要扩充正例，必须在仿真器里执行 STOP 于不同距离/位姿，或用人工标注。不能用几何阈值伪造“可停”正例。

### 6.4 采样与损失

推荐每个 episode 取 1 个正例，按距离分层抽 3 至 8 个负例：

- 1 个远距离（$d>50$）；
- 1 至 2 个环外接近（$20<d\le50$）；
- 1 至 2 个提前进入环带（$d\le20,\ r\ge20$），优先取 $r\ge50$；
- 若有“进入后离开再回来”，取 1 个；
- 若有同场景其他目标，取 1 个跨目标负例；
- 不用倒数第二步做 benchmark 负例，标为 ignore。

损失可用带 focal 的 BCE：

$$
\mathcal{L}_{\text{stop}}
=-\frac{1}{N}\sum_{i=1}^{N}
\left[
w_+ y_i\log\sigma(s_i)
+w_-(1-y_i)\log(1-\sigma(s_i))
\right](1-p_i)^{\gamma},
$$

其中 $p_i=\sigma(s_i)$ 是预测 STOP 概率，$w_+$ 取 2 至 5，$w_-$ 取 1，$\gamma$ 取 1 至 2。对 $20<d\le30$ 的边界负例可对标签做 0.05 至 0.1 的平滑，避免过拟合到几何阈值。

序列级用法：

- 逐步 STOP logit，推理时要求连续 2 步高置信，或“证据稳定”后再停。当前部署的 VLM STOP 已经要求连续两次新鲜的同一近景目标证据（`/root/rivermind-data/scratch_audit/nextgen/repo_next/uav_rgb/sim/3dgs/run_vln.py:139`），可作为部署适配层，但不能据此改写公开 benchmark 的逐步评测。
- 报告 STOP precision/recall、AUC、Brier、按距离分层的准确率、首次 STOP 概率超过 0.5 时的距离分布。不要只报 overall accuracy，因为正例只占约 0.5% 至 1%。
- 早停率：首次 STOP 概率超过阈值时 $d_t>20$ 的 episode 比例。过早成功率：在 $d_t\le20$ 但 $r_t\ge20$ 处停止的 episode 比例。后者在官方指标下仍是 SR=1，必须单独报告，否则会把指标漏洞当成模型进步。

### 6.5 为什么绝对距离预测不作为核心任务

- 公开成功判定只用 20 m 阈值，且是 2D；模型不需要输出米制距离，只需要判断“是否该停”。
- 部署输入只有 RGB + 语言，没有深度、真实坐标、位姿。单目 RGB 的绝对尺度不可观测；用 3DGS 训练还会引入渲染尺度与真实米制之间的偏差。
- 指令使用“near / at the building / land near”等定性表达，不提供米制监督；绝对距离回归会把语言任务变成场景尺度回归，容易学到场景偏置。
- 在注解上，专家 STOP 距离恒为 0，绝对距离标签退化；中间步距离是反事实标签，不是人类停靠意图。
- 可行替代：相对/序数信号（近/远、目标方位、目标在画面中的位置与尺度、进度、剩余路径长度）作为训练期辅助，最终用 STOP 分类器与安全约束决策。NE 仍可作为官方评测指标由仿真器计算，但不应成为模型直接回归的核心目标。

## 7. 建议的 STOP 评测协议

1. 主验证集用 S val_unseen，路径与 train 重叠为 0；S val_seen 只作为同路径指令泛化，不作为泛化主指标。测试集没有标签，不参与任何选择。
2. 同时报告官方指标（SR、OSR、NE、SDTW，2D 20 m）与诊断指标：3D 距离、环带进入时的剩余专家动作、早停率、过早成功率、环带外 STOP 率、进入后离开再回来的比例。
3. 按首次进入环带时的剩余动作数分层（0 至 9、10 至 19、20 至 49、>=50），报告各层的 STOP 准确率与 SR。若模型只在“剩余 0 至 9 步”层表现好，说明它学的是最后一步而不是任务完成。
4. 按指令是否含显式 stop/land 词分层（S train 76.8% 含，23.2% 不含；S val_unseen 86.6% 含）。显式指令可用词面线索，隐式指令只能靠到达目标，二者难度不同。
5. 分开报告 8 动作 benchmark STOP 与四动作部署 `task_stop`。部署 STOP 需要视觉证据、连续确认和安全回退；`SAFE_NEUTRAL` 不能当作 STOP（`uav_rgb/sim/3dgs/direct_action_worker.py:13`）。
6. 任何使用构造负例的训练都要报告负例比例与距离分布，并与只用正例的基线对比。构造负例可能引入“专家路径即唯一正确”的偏置，尤其是同场景其他目标负例。

## 8. 未解决问题

- 没有真实的失败轨迹与远距离 STOP 样本。要得到真正的 STOP 负例，必须在仿真器中让策略在任意位姿执行 STOP 并渲染观测，或进行人工标注。
- 没有目标可见性、遮挡、地标身份、语义完成标签。FOV 投影只能给出方位上界，不能代替可见性。
- 20 m 阈值对 AerialVLN-S 是否合适没有官方消融。S 的环带占路径比例更高，建议把距离分层指标作为补充，但不改变官方主指标。
- S val_seen 的路径泄漏是否为官方有意设计未说明；在版本报告中应保留观测事实与使用限制。
- 专家最后常以纯高度下降结束，而官方指标忽略 z。是否要在部署中要求 3D 或语义完成，是产品决策，不是本数据能回答的问题。
- Verified 的 reference path 与原始不同，STOP 几何仍然退化；它能改善动作平滑度，但不能提供更丰富的 STOP 标签。
