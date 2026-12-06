# 综合交接：AerialVLN 下一阶段的数据、监督、架构与评估

- 日期：2026-12-05
- 面向：网页端 AI 与下一轮研究决策
- 分支：`research/aerialvln-next-generation-20261205`
- 基线：`origin/main` `49393fb78de32d1b64affd49be2df74724d09a57`
- 研究内容提交：`1c1ca4c`（本文件随复核更新，最终提交号见 `git log`）
- 远端目录：`https://github.com/xu967/ALVLN/tree/research/aerialvln-next-generation-20261205/research/aerialvln_next_generation`

本文只回答结论与决策，不重复各专项文档的全部推导。每条结论后面给专项文档与证据文件。

## 更新 2026-12-05 11:36（实验进展）

以下四条优先于下文静态调研结论：

1. **GPU 计算可用**：RTX 4080 SUPER，conda torch 2.5.1+cu124 与 airvln venv torch 2.1.2+cu118 都通过 CUDA 矩阵乘。
2. **官方 AirSim 闭环已跑通**：用精确版 `libnvidia-gl-595_595.99.02`（Aliyun 镜像）+ `Xvfb :99` 启动 env；`env_N` 与 `scene_id` 一一对应。val_seen 8 个场景 333 条 episode 的专家动作回放 SR 1.0、NE 0、nDTW 1.0。这是动作/坐标/评分契约验证，不是模型结果。细节见 `tools/AIRVLN_ADAPTER.md`。
3. **第一条真实数据 GPU 基线**：GeoECPT 真帧 + 冻结 CLIP + 因果 Transformer，轨迹互斥 train 822 条/1,905 样本；val_seen acc 0.4893、macro F1 0.3000；val_unseen acc 0.4151、macro F1 0.2171。指令错配几乎不掉点，说明基线没有使用语言。接进真实 AirSim 闭环后，scene 3 的 29 集 SR 0.0345（1/29）、NE 65.1 m；动作由 UP/DOWN/RIGHT 主导，FORWARD 只占 7.7%。见 `tools/OFFLINE_BASELINE.md`。
4. **GeoECPT 与当前渲染同源**：同起点帧灰度 Pearson 0.9855，32×32 分块 0.9948；几何/相机/FOV 对齐，颜色与曝光不同。见 `GEOECPT_REUSE_AUDIT.md` 第 15 节。

仍未完成：val_unseen/test 闭环、物理碰撞与真实飞控、depth 输入、训练模型的视觉闭环、官方 benchmark 服务器评分。

## 更新 2026-12-05 12:30（指令反事实与闭环噪声）

1. **固定帧配对指令检验是确定性的**：scene 3 的 16 条 val_seen episode 有同起点（0 m）、不同目标（11.2–88.7 m）的配对。把同一段 GeoECPT 帧分别配本集指令与配对指令，280 帧里只有 3 帧 argmax 改变（1.07%），动作准确率 0.5250 → 0.5214。现有模型基本不读指令。见 `tools/OFFLINE_BASELINE.md` 第 9 节。
2. **真实 AirSim 闭环存在渲染噪声**：同一条 episode、同一条指令在 12:04 与 12:25 两次运行，29 集只有 5 集动作完全一致，24 集不同；同一起点姿态的首帧 PNG 平均绝对差 0.575/255、最大 33。单次闭环的动作差异不能归因于指令或模型变化。
3. **配对指令闭环（16 集）不能当语言证据**：动作全部发生分歧，但到配对目标更近只有 6/16（p=0.4545），且同指令重跑也会分歧。以后条件对比必须重复多次或固定帧/固定动作序列。见 `tools/AIRVLN_ADAPTER.md` 第 6 节。
4. 下一步按原计划做语言/阶段监督，但闭环评测协议要先改成可复现的配对形式。

## 更新 2026-12-05 14:00（指令监督 v2/v3）

1. **辅助头不够，必须监督动作头**：v2 的方位/距离/进度辅助头把方位误差降到 58°，但固定帧上换指令的动作改变率仍是 1.07%。trunk 对指令的相对响应约 5.1%，但动作头只读 8 个方向，可以在正交子空间满足辅助损失。
2. **反事实动作监督有剂量响应**：真实渲染帧 1,209 帧上，基线改变率 7.44%（另一个 seed 4.30%），CF 0.5 到 17.12%，v3 oracle 0.25 到 19.35%，oracle 1.0 到 23.57%。代价是动作准确率从 0.3631 降到 0.3027–0.3433，v3-w100 的 GeoECPT 验证准确率跌到 0.2825。
3. **标签偏斜是主要嫌疑**：反事实控制器在 181,919 步里 88.4% 输出转向，FORWARD 只占 1.2%。下一版应限制在前 8–10 步或只在对准目标的帧上计算。
4. **模型选择有问题**：所有 `best.pt` 都在第 5–6 epoch（验证损失最低），后段准确率更高但损失更大；跨 run 比较的是早期低损失模型。详见 `tools/OFFLINE_BASELINE.md` 第 10 节与 `docs/worklog/2026-12-05-1400-aerialvln-instruction-supervision.md`。

仍未完成：闭环重复评测、token 级文本、CLIP 域适配、val_unseen 固定帧配对。

## 更新 2026-12-05 15:20（随机指令对照）

1. **改变率不是目标条件化。** 同一批 1,209 帧里，同场景随机指令与同起点不同目标的配对指令造成的动作改变率相当：v1 8.44% 对 7.44%，token-nocf 19.69% 对 21.84%，v3-w025 19.44% 对 19.35%，v4-aligned 33.75% 对 30.02%。之前“指令敏感性”的数字应改读为“文本扰动敏感性”。
2. **仍然成立的改进**：token 级文本把 val_seen 0.4893 → 0.5048、val_unseen 0.4151 → 0.4374，渲染帧准确率持平 0.3631 → 0.3615。这是表示层带来的真实动作预测提升。
3. **闭环**：v4-aligned-w05 三次重复 SR 0.000/0.0345/0.000，NE 53.0 m，转向占比升到 0.48–0.50；逐集配对比 v1 更近 18/28（p=0.185），不显著。指令改变率、闭环 SR、NE 三者不共变。
4. **方向**：继续在 8 动作头上加反事实权重只会得到更敏感的文本扰动。下一阶段要么做跨 episode 的指令-目标对比监督，要么直接上预训练 VLM 的空间语义，要么补真实“同起点、不同指令、不同目标”数据。

详见 `docs/worklog/2026-12-05-1400-aerialvln-instruction-supervision.md` 与 `tools/OFFLINE_BASELINE.md` 第 11 节。

## 更新 2026-12-05 15:40（文本-目标适配）

1. **CLIP 文本的目标信号很弱**：4,049 对同起点不同轨迹指令，文本余弦与目标距离的 Pearson -0.0216；同起点多目标单元上的最近邻检索，随机 28.8%、原始 CLIP 32.3%、小投影适配 36.9%。
2. **微调文本编码器有效但有限**：只解冻 CLIP 文本最后一层与投影，30 epoch 留出检索峰值 46.8%（epoch 25），仍有一半以上配对检索错误。
3. **已生成适配特征** `feats/text_ft.npy`（2,005×512），并启动 v6 策略（`-ft-nocf`、`-ft-cf`、`-ft-aligned`）。关键检验是配对指令是否比同场景随机指令造成更多改变，而不是改变率本身。
4. token 注意力适配器没有学起来（30.4%），池化投影比它好；说明瓶颈不在池化方式，而在文本编码器本身。
5. **适配特征接策略（v6）是负迁移**：随机指令改变率仍高于配对指令（27.96% 对 31.10%、22.00% 对 35.15%、27.05% 对 46.07%），渲染帧准确率 0.2548–0.3135，低于池化 v1 的 0.3631。检索提升没有转化为目标条件化。

详见 `docs/worklog/2026-12-05-1540-aerialvln-text-goal-adaptation.md` 与 `tools/OFFLINE_BASELINE.md` 第 12 节。

## 0. 直接回答

### Q1. 服务器实际拥有哪个 AerialVLN 版本？

**原始 AerialVLN（ICCV 2023），不是 AerialVLN-S，也不是 AerialVLN-Verified 或 AerialVLN-S-Verified。**

判据：

| 判据 | 本地实测 | 结论 |
|---|---|---|
| 文件大小 | `train.json` 303,722,815 B；`val_seen.json` 37,588,493 B；`val_unseen.json` 48,982,587 B；`test.json` 3,548,819 B | 与 HF `LeonMiao/AerialVLN` 文件树逐项一致 |
| sha256 | train `1135f75e...bb6482`；val_seen `183f8cea...f107d6`；val_unseen `717bc0c6...87217f` | 与镜像 manifest 的 LFS 哈希一致 |
| git blob | test `454eb32e0669d291f131a7687918f2b4f2ecb33c` | 与 manifest `git_blob_oid` 一致 |
| split 计数 | train 16,386 / val_seen 1,818 / val_unseen 2,310 / test 4,830 | 原始 AerialVLN；S 是 10,113/333/531/770，Verified 是 16,273/1,802/2,306/4,807 |
| 动作词表 | 0–7，另有 8（84 次）和 9（120 次）非法值 | 原始数据未清洗；S 与 Verified 均无 8/9 |
| 异常样本 | train 6 个 episode 含非法动作，9 个仅 STOP 轨迹 | 原始数据；Verified 修复为 0 |
| test 字段 | 只有 `episode_id/trajectory_id/scene_id/start_*/instruction`，无 goals/actions/reference_path | 原始 AerialVLN test；S test 也只有 instruction，但计数不同 |

专项：`AERIALVLN_VERSION_AUDIT.md`；证据：`EVIDENCE/json/version_audit.json`。

### Q2. 近期代表性论文使用哪个版本？

**AerialVLN-S。** 不是原始全量，也不是 Verified。

- AeroAct（TCSVT 2026，arXiv 2512.08639）代码读取 `aerialvln-s`，其 `train_episode2instruction.json` 的 10,113 个 key 与官方 S train 的 10,113 个 episode 按 `episode_id` 完全对齐，空白归一后的 instruction 10,113/10,113 逐条一致。这是版本判定的硬证据，不是 README 文字。
- AeroAct 报告 S 的 val_seen NE 79.6/SR 11.4/OSR 37.7/SDTW 6.3，val_unseen NE 95.8/SR 8.1/OSR 28.9/SDTW 2.2；论文 Table II 与 README Table 1 数值一致，但 README 把数据集写成 “AerialVLN benchmark”，论文写的是 “AERIALVLN-S DATASET”。
- AirForesight（ACM MM 2026）、LightVLN、LookasideVLN（CVPR 2026）、FaB-Fly 的公开结果也报告 S 的 val_seen 或 val_unseen：LightVLN 只有 val_seen，AirForesight 只报 NE/SR，LookasideVLN 与 FaB-Fly 报双 split。只有 AirForesight 有官方代码，但其配置面向 TravelUAV，没有可核的 S 配置；其余 3 篇未找到官方代码。
- 没有发现 2026 年主结果使用 AerialVLN-Verified 或 S-Verified 的论文。

专项：`PAPER_BENCHMARK_COMPARISON.md`；证据：`EVIDENCE/json/papers.json`。

### Q3. 最值得采用哪个版本，为什么？

**公开 benchmark 与主训练采用 AerialVLN-S；原始 AerialVLN 做长轨迹压力测试/跨数据集对照；若部署训练更看重标签清洁，可评估 Verified/S-Verified，但它不能与公开数字混表。**

理由：

1. **可比性**：近期论文的主表在 S 上；用原始全量训练再报 S 会引入长轨迹分布差，用 S 训练再报原始全量是 AeroAct 的跨数据集实验，不是同一张表。
2. **规模与成本**：S 有 10,113 训练指令、1,171,047 动作步、中位 106 步；原始有 16,386 指令、3,162,458 步、中位 158 步。S 的 17 个小场景更适合先跑通闭环和消融。
3. **标签质量**：S 没有原始 train 的 8/9 非法动作；但 S 仍有 6 条仅 STOP 轨迹和 12 条离题指令，需要过滤。Verified 修了更多噪声（清除非法动作、STOP-only、离题指令），却在 6,913 条 train 上改写了 `reference_path`，368 条 goal 位移超过 1 m，且没有已发表基线；它适合做部署训练的清洗候选，但必须先 simulator 抽查，且不能与官方 S 数值混报。
4. **风险已知**：S 不是原始数据的简单子集，而是按小场景路径重新划分的独立 benchmark。S val_seen 与 S train 有 293 个相同 `trajectory_id`；333 条 val_seen episode 中有 305 条落在共享 trajectory 上，321 条落在 train 也有的 `reference_path` 上；319 条 val_seen path 中有 308 条与 train 重叠，真正 path-unseen 的 val_seen 轨迹只有 27 条（11 条 path）。它是“同路径不同指令”的划分，不是 path-disjoint 验证。S val_unseen 含 354 条原始 test episode；S test 实测 770 条，论文 Table 3 写 771。使用 S 必须固定这些口径，不能把原始 test 做过的事情带进来。

取舍：

- 若目标是“和 AeroAct 等论文同表比较”，用 S，并接受其 val_seen 的轨迹重叠；报告时必须写明重叠。
- 若目标是“严格无泄漏的内部开发”，从 S train 里按 `trajectory_id` 切一个内部 dev，S val_seen/val_unseen 只做最终报告；不要用 val_unseen 调参。
- 若目标是“长时程动作学习”，原始 AerialVLN 更合适，但不要把它和 S 的 SR 放在同一列排名。

专项：`AERIALVLN_VERSION_AUDIT.md` §选型；`PAPER_BENCHMARK_COMPARISON.md` §6。

### Q4. 现有 38 万多帧 GeoECPT 数据是否能够复用？

**不能原样复用；可以筛选后用于 S 的小规模预训练/辅助，主要用于原始 AerialVLN 的独立预训练；要完整训练 S，必须重新渲染大部分帧。**

实测：

| 项 | 数值 | 证据 |
|---|---:|---|
| NPZ 轨迹 | 1,886 | `geoecpt_metadata_audit.json` |
| 帧/动作步 | 384,722 | 同上 |
| 关联到的原始 episode | 4,104，全部命中，0 缺失 | `geoecpt_alignment_audit.json` |
| 动作一致性 | 1,886/1,886 轨迹与原始 episode 逐元素一致 | 同上 |
| 起点一致性 | 4,104/4,104，最大差 0.0 m | 同上 |
| 位姿-动作对齐 | `poses[t]` 是动作前状态；前进 5 m、升降 2 m、转向 15°，匹配率 1.0 | `geoecpt_pose_action_audit.json` |
| 图像 | 抽样 250 帧全部 224×224 RGB，解码 0 错误；FOV/内参未记录 | `geoecpt_image_depth_audit.json` |
| 最后动作 | 1,886/1,886 为 STOP | `geoecpt_metadata_audit.json` |
| 最后 STOP 到 goal | 1,886/1,886 距离 0.0 m | `geoecpt_stop_audit.json` |
| 重复物理轨迹 | 49 组（其中 2 组跨 train/val_seen） | `geoecpt_alignment_audit.json` |
| 暗帧 | 12 条轨迹 / 60 帧（0.016%），meta 有 `dark_frame_steps` | `geoecpt_metadata_audit.json` |

对 S 的覆盖：

| S split | S episode 总数 | GeoECPT 覆盖 | 覆盖率 | S trajectory 总数 | 覆盖 | 覆盖率 |
|---|---:|---:|---:|---:|---:|---:|
| train | 10,113 | 2,010 | 19.9% | 4,406 | 878 | 19.9% |
| val_seen | 333 | 63 | 18.9% | 320 | 60 | 18.8% |
| val_unseen | 531 | 37 | 7.0% | 197 | 13 | 6.6% |
| test | 770 | 50 | 6.5% | 336 | 20 | 6.0% |

更严格的“所有 episode 都在同一个 S split”的干净子集：

| 归属 | 轨迹数 | 帧数 | 说明 |
|---|---:|---:|---|
| S train | 792 | 90,082 | 可直接用于 S train，占 GeoECPT 帧 23.4%；字段见 `geoecpt_clean_frames.json` |
| S val_seen | 4 | 396 | 太少 |
| S val_unseen | 13 | 1,367 | 太少 |
| S test | 18 | 1,811 | 太少 |
| 不在 S | 971 | 280,877 | 原 S 之外的原始 AerialVLN 轨迹 |
| 跨 S split/部分在 S | 88 | 10,189 | 直接使用会泄漏 |

结论：

1. **原样复用：不可以。** 它是原始 AerialVLN 的 20% 分层样本，不是 S；S 只覆盖约 20% 的 train episode 和 6–7% 的 val_unseen。
2. **筛选后复用：可以，但规模小。** 792 条轨迹/90,082 帧可无泄漏地进 S train，约占 S train 动作步的 7.7%。适合做预训练/表征学习，不足以单独训练 S。
3. **重新关联/转换后复用：可以。** 若目标是原始 AerialVLN，1,886 条/384,722 帧全部可用；动作、起点、位姿、帧序都对得上。
4. **仅作独立预训练：推荐。** 用原始 AerialVLN 的 split 做自监督/动作预训练，再迁移到 S；必须排除 S val_unseen 对应的原始 test episode，不能把预训练后的模型在相同轨迹上报告为“未见”。
5. **不可复用需重采：对 S 的全量训练成立。** S 的 1.17M 动作步中，GeoECPT 只提供约 90k 干净帧；其余需要官方 simulator 重新渲染。
6. **STOP 不能直接当任务完成标签。** 专家轨迹终点与 goal 精确重合（距离 0），所以“末帧 STOP”与“到达”在几何上恒真；它不能提供“停在 20 m 外”的难负样本，也没有目标可见性/遮挡证据。详见 Q5 与 `STOP_LABEL_ANALYSIS.md`。
7. **泄漏风险**：S 自身有 293 个 `trajectory_id` 同时出现在 train 和 val_seen；GeoECPT 里 56 条轨迹跨多个 S split，88 条部分在 S。若按 episode 随机取帧而不按 `trajectory_id` 分组，会把同一路径的帧分到训练和验证。另有 49 组重复几何（2 组跨 split）和 12 条暗帧轨迹，预训练前应去重/过滤。
8. **失败 STOP 负例的替代来源**：`dagger_m15_strat20` 有 2 轮 ×249 条 rollout，round1 goal reach 135/249、round2 92/249，可提供失败/未到达样本；但它不是专家 compact 数据，策略相关，必须先做帧-动作对齐与泄漏审计，不能直接混入 S 训练。

专项：`GEOECPT_REUSE_AUDIT.md`；证据：`geoecpt_*.json`。

### Q5. 哪些监督能够在统一数据体系中可靠获得？

**可靠（exact）：**

| 监督 | 标签来源 | 规模/说明 |
|---|---|---|
| 8 类动作 `a_t` | 官方 `actions[t]` | S train 1,171,047 步；FORWARD 44.6%、左转 14.5%、右转 15.1%、上升 11.0%、下降 10.6%、左移 1.7%、右移 1.6% |
| 终止 STOP | `actions[-1]==0` | 每集恰好 1 个，且是最后一步；S train 10,113 个 |
| 历史动作 | 同一 `actions` 前缀 | 可直接构造 `a_{t-1}, a_{t-2}, ...` |
| 路径几何 | `reference_path` | 可算弧长、剩余距离、转向点、高度变化 |
| 20 m 成功标签 | `goals` + `reference_path[-1]` | 专家终点到 goal 恒为 0 m，因此专家 episode 的 SR 恒为 1；它只用于评估/筛选，不是推理输入 |
| episode 级指令-轨迹配对 | `instruction` + `reference_path` | 一条指令对应一条专家路径；不能细化到帧级地标 |

**派生/弱监督（derived/weak）：**

| 监督 | 定义 | 风险 |
|---|---|---|
| 进度 `progress_t` | `1 - d(pose_t, goal)/d(start, goal)` 或沿路径弧长归一化 | 两种定义不等价；目标可能中途经过，进度会非单调 |
| 子目标/下一转向 | 参考路径的转角/高度变化点，或动作段边界 | 阈值需要实验；不是人类标注 |
| 近目标难负样本 | 路径进入 20 m 环但尚未终止的帧 | S train 有 97,283 个这样的前缀步；其中 26% 的 episode 在路径 80% 之前就进入 20 m，6.4% 进环后离开再回来 |
| 终止前负样本 | 最后 1–2 步、距离仍 >20 m | 专家终点距离恒 0，真正的“停在 20 m 外”负样本不存在 |
| 目标方位/仰角 | 由 goal 与当前 pose 几何计算 | 只能用于训练/诊断，不能作为推理输入；没有遮挡/目标尺寸 |
| 地标共现 | 指令名词与场景类别词典 | 没有框/掩码，不能当 grounded label |

**不可用（unavailable）：**

- 指令片段与图像区域的对应（landmark grounding/指代）。
- 目标可见性、遮挡、目标在画面中的位置；需要渲染帧 + 相机内外参 + 场景几何。
- 碰撞/失败原因；官方注解只有动作序列。
- 真实任务完成判断；20 m 是几何阈值，不是语言任务完成。
- 真实风扰、延迟、飞控状态。

**多任务设计结论：**

- 先做同数据、可验证的辅助任务：动作 CE、STOP BCE、进度回归/排序、下一转向/子目标分类、历史动作预测。
- 语言对比学习只在“episode 级指令-轨迹”上做弱监督，不能把整句指令与轨迹所有帧当正样本；没有区域标注前，不做细粒度 grounding 头。
- 跨域 VQA（AeroAct 的 Open3D-VQA/GQA）可以作为第二阶段辅助，但它与 AerialVLN-S 不同场景，不能声称“同一数据体系内的多任务”；AeroAct 自己的消融也只显示有限提升。

专项：`MULTITASK_SUPERVISION_DESIGN.md`、`STOP_LABEL_ANALYSIS.md`；证据：`supervision_feasibility.json`。

### Q6. 哪些架构设计有明确训练依据？

补充事实：AerialVLN-S train 的专家左右转向切换率约 11.1%（37,327/337,321 个相邻转向对），同向连续转向段中位 6 步；既有 task73 的 75 步模型 run 有 40 次左右反转、0 次前进。振荡是策略/状态问题，不是专家数据常态。

**方案 A：CLIP + 视觉语言融合 + 因果时序 Transformer。第一实现。**

- 输入当前 RGB、历史关键帧、历史动作；文本 token 与视觉 token 融合；因果 mask 防未来帧。
- 依据：S 中位 106 步、90 分位 193 步，现有 DirectVLN 训练 clip 16/stride 8、每 clip 零初态，训练与推理状态长度不一致；AeroAct 用 8 帧历史 + 动作合并/关键帧在 S 上取得公开结果；OpenFlyV2 也采用事件/动作段记忆。
- 训练监督：动作 CE + 独立 STOP BCE + 进度/子目标辅助；不做无标签的细粒度 CLIP 对比。
- 资源：冻结 CLIP、224 分辨率、batch 4–8×64，32 GB 卡约 10–18 GB；1 epoch 30–90 min 量级。

**方案 B：CLIP + 长短期记忆 + 分层导航。第二实现。**

- 短期记忆建模最近画面/动作变化；长期记忆保存事件/子目标；上层每 U 步输出任务状态/子目标/终止，下层每步输出动作。
- 依据：S 轨迹长、转向多（平均 34 次/集）、32.7% 有 5 m 内回访代理；长时程需要压缩记忆。
- 关键约束：上层任务状态必须有监督，不能只画模块。用未来动作预测/子目标到达/进度作为约束；若 `g_t` 不能预测未来动作，B 退化为 A 的复杂版本。
- 资源比 A 多 20%–50%；训练难度和失败模式更高。

**方案 C：AeroAct 式 VLM next-token。参照臂，不作为第一交付。**

- NVILA-lite-2B/8B + SigLIP + Qwen2，全参数微调，8 帧关键帧，文本动作解析；AeroAct 用 4×A100、global batch 128、1 epoch。
- 本机 RTX 4080 SUPER 只能做 2B LoRA 或更小模型；发布数据只有 demo 规模，完整训练不可复现。
- 用途：判断“大模型 next-token”路线的上限，不抢 A/B 的优先级。

**共同约束：** 推理只输入 RGB + 语言 + 内部状态/历史动作；深度、位姿、目标坐标、参考路径、专家规划只在训练/评估侧。8 动作公开接口与 4 动作部署接口分开。

专项：`ARCHITECTURE_CANDIDATES.md`。

### Q7. 哪些技术问题仍然没有解决？

1. **AerialVLN-S 的官方 RGB 渲染协议未固定。** 官方注解没有帧；AeroAct 期望 `Raw_data/aerialvln-s/<episode>/rgb/frame_%03d.jpg`，但没有发布完整帧。分辨率、FOV、帧时序（动作前/后）、相机安装角需要和官方 simulator 对齐。GeoECPT 是 224×224，但 FOV/内参未记录。
2. **S val_seen 的轨迹重叠。** S train 与 val_seen 共享 293 个 `trajectory_id`；333 条 val_seen episode 中 305 条在共享 trajectory 上，321 条在 train 也有的 `reference_path` 上；319 条 val_seen path 中 308 条与 train 重叠，path-unseen 轨迹只有 27 条（11 条 path）。按 episode 它是 disjoint，按路径/视觉不是。需要决定是否另建 trajectory-disjoint dev。
3. **S val_unseen 含原始 test。** 354 条 S val_unseen episode 来自原始 test，552 条 S test episode 也来自原始 test。原始 test 不发布 actions/goals/reference_path，但 S 为这 354 条提供了标签；这批标签只能按 S 官方发布信任，无法用原始 test 独立复核。任何在原始 test 上的预训练/选择都会污染 S 的“unseen”结论。
4. **S test 计数 770 vs 论文 771。** 官方 HF 文件实测 770；论文 Table 3 写 771。差异未解释。
5. **官方 test server 不可用。** 论文说上传轨迹评分；仓库没有客户端，test.json 没有 goals/actions/reference_path，本地无法评 test。
6. **官方成功条件与“任务完成”不是一回事。** 代码是 `is_end` 且 XY 距离 ≤20 m；`is_end` 可由 STOP、碰撞或超步触发，success 不因碰撞否决。因此 STOP 不是代码层面的必要条件；论文措辞说 “agent stops”，代码却把碰撞/超步终态也纳入成功路径。20 m 内到达不等于语言任务完成。
7. **STOP 标签没有独立证据。** 专家终点与 goal 精确重合，末帧 STOP 恒为“成功”；没有“停在 20 m 外”的专家负样本，也没有目标可见性/遮挡标注。现有 13 个 SAGE STOP 正例中 5 个目标 bbox 完全在 FOV 外（既有审计），说明“看见目标再停”的假设不成立。
8. **语言 grounding 无标注。** 97% 指令有地标词、99.8% 有方向词，但没有框/掩码/指代；不能可靠生成 frame-level 正样本。
9. **GeoECPT 的像素-位姿对齐只验证了位姿-动作，没有逐帧验证像素。** 抽样 250 帧解码正常、相邻帧非字节重复，但 FOV/相机参数缺失；49 组重复物理轨迹需要去重。
10. **AeroAct 复现有缺口。** 论文权重 1.0/0.5 与代码 sample_weight=0.3 不一致；collator 把 sample_weight 拼接注释掉，权重实际不进入 loss；发布数据只有 7 条 merged triple、1 个 segment；`idx_merge` 只有 10,016 个 episode，比 10,113 少 97 个（其中 6 个 all-STOP，91 个原因未公开）；`eval.py` 需要的 `args.dataset`/`args.inference_sample_temperature` 在捆绑 AirVLN 的 `param.py` 中不存在，脚本不能开箱复现。
11. **部署四动作映射损失。** 8 动作中升降 21.6%、平移 3.3% 在当前四动作固件没有对应；严格映射会丢掉约 24.9% 专家动作，部署成功率与公开 SR 的转换关系未知。
12. **官方/项目评估口径不统一。** 项目 `eval_3dgs` 是“到达即成功、不要求 STOP”，`run_vln` 是“停且到达”；两套 SR 不能同表。官方代码还有 NE 只算 XY、OSR 离散端点、EVAL_NUM 静默截断、碰撞 batch 依赖等风险。
13. **Verified/S-Verified 的改写未在 simulator 验证。** Verified 的 train/val_seen/val_unseen 分别有 368/66/54 条 goal 位移超过 1 m，6,913 条 train 动作序列与 reference_path 被改写；它们在官方环境里是否可执行、是否更接近任务完成，尚未验证。不能把 Verified 当成“官方 S 的清洗等价版”。

### Q8. 网页端 AI 下一步需要作出哪些研究决策？

按优先级：

1. **冻结主版本与主协议。** 建议公开 benchmark 与主训练用 AerialVLN-S；部署训练若选 Verified/S-Verified，必须先抽查 368 条 goal 位移超过 1 m 的 episode 和改写后的路径，且不能与公开数字混表。公开评估用官方 8 动作、20 m、`is_end` 终止；内部开发用从 S train 按 `trajectory_id` 切出的 dev，S val_seen/val_unseen 只做最终报告。是否接受 S val_seen 的路径重叠，需要明确写进实验协议。
2. **决定 GeoECPT 的用途。** 建议只做原始 AerialVLN 的独立预训练/表征学习，或取 792 条干净轨迹/90,082 帧做 S 的小规模预训练；不全量混入 S。是否为 S 重新渲染 1.17M 步，需要预算与时间评估。
3. **决定 STOP 标签定义。** 是继续用“专家末帧 STOP + 20 m 成功”，还是增加“目标可见/进入目标区域/语言任务完成”的更强定义。若不加，必须承认 STOP 头学到的是末帧/到达先验，不能声称任务完成判断。
4. **批准最小可行架构。** 建议先做方案 A（冻结 CLIP + 因果时序 Transformer + 独立 STOP + 进度/子目标辅助），B 作为第二臂；AeroAct 式 VLM 只在 A/B 稳定后做参照。
5. **先建评估再训练。** 用官方 simulator 渲染 S val_seen/val_unseen，核对 224×224、FOV、动作步长、20 m、STOP；用随机/动作采样策略跑通 SR/OSR/NE/SDTW，再谈模型提升。没有闭环 harness 之前，离线动作准确率不能当进展。
6. **决定多任务范围。** 第一阶段只做同数据可验证任务（动作、STOP、进度、下一转向、历史动作）；跨域 VQA 和语言对比放到第二阶段，并单独做消融。
7. **决定部署接口。** 8 动作到 4 动作的映射层、升降/平移缺失时的安全策略、STOP 的执行语义（一个 SAFE 窗口不等于停稳），需要和飞控/固件一起定。
8. **决定数据与许可边界。** AerialVLN 原始条款与 HF 镜像 Apache-2.0 的冲突、S/Verified 的再分发、GeoECPT 的派生许可，需要在正式训练前确认。

## 1. 本轮完成与未完成

### 完成

- 四个 AerialVLN 版本的下载、哈希、split、动作、异常、继承关系核查。
- AeroAct 与 4 篇 2026 论文的官方论文/代码/配置调研。
- GeoECPT 1,886 NPZ/384,722 帧的全量元数据、对齐、位姿-动作、STOP、图像/深度抽样、与 S 的覆盖/泄漏审计。
- 统一数据 schema、监督可行性、STOP 标签、两套候选架构、评估协议。
- 可运行的 S 转换器 `EVIDENCE/scripts/convert_alvln.py`，已生成 `unified_schema_manifest.json` 与一条 schema 示例；合成测试覆盖非法动作与跨 split 重复 ID。
- 官方指标评分器 `tools/eval_metrics.py` 与 mock 闭环 `tools/rollout_harness.py`，合成测试覆盖完美轨迹、远停、碰撞、超时、缺失预测与 oracle/forward/random 策略。
- AirVLN/AirSim 适配器 `tools/airvln_adapter.py`：dry-run 回放 S val_seen 333 集与 val_unseen 531 集均为 SR 1.0/NE 0，证明动作-路径-评分链路对齐；真实 AirSim 后端因本机无可用 NVIDIA GL/Vulkan 用户态库而阻塞，证据见 `tools/AIRVLN_ADAPTER.md`。
- 已补齐运行时 25 个 env 软链；机器可读证据与复现脚本。

### 未完成

- 没有训练/微调/闭环仿真；没有验证新架构的实际 SR。
- 没有渲染 AerialVLN-S 的 RGB 帧；没有复现 AeroAct 指标。
- 没有解决 S val_seen 轨迹重叠、test server、S test 770/771 差异。
- 没有验证 8→4 动作映射后的部署成功率。
- 没有对 GeoECPT 的像素-位姿逐帧对齐做全量验证；只做了位姿-动作与抽样图像。
- 没有确认 AerialVLN 原始许可与镜像许可的最终合规结论。

## 2. 关键数字速查

| 项 | AerialVLN | AerialVLN-S |
|---|---:|---:|
| train episodes | 16,386 | 10,113 |
| train unique trajectory_id | 7,326 | 4,406 |
| train unique reference_path | 6,199 | 3,840 |
| train action steps | 3,162,458 | 1,171,047 |
| val_seen episodes | 1,818 | 333 |
| val_unseen episodes | 2,310 | 531 |
| test episodes | 4,830 | 770 |
| 场景数 | 25（17 seen + 8 unseen） | 17（12 seen + 5 unseen） |
| 中位动作长度 | 158 | 106 |
| 90 分位动作长度 | 382 | 193 |
| 非法动作 8/9 | 204 次 / 6 集 | 0 |
| 仅 STOP 轨迹 | 9 | 6 |
| 每条指令 STOP 数 | 1（末帧） | 1（末帧） |
| 专家终点到 goal | 0.0 m | 0.0 m |

## 3. 交接边界

- 本目录不包含原始数据、图像、视频、模型权重、凭据。
- 所有统计是聚合值；episode_id 只用于定位，不附带逐帧位姿明细。
- 论文引用给 URL、页码/章节、代码文件:行号；不复制大段原文。
- 任何 [Inferred] 结论都需要下一轮实验验证，不能直接写成“已解决”。

## 更新 2026-12-06 09:15（第二轮：全量数据与三线结论）

第二轮按全量 AerialVLN-S 重做，数据、训练、诊断与 DAgger 的完整记录在 `experiments/alvln-next-gen-20261206-{A,B,C}` 与 `ROUND2_PLAN_20261206.md`。

1. **数据**：官方 train 10,113 条指令全部有帧，3,735 条新渲染轨迹结构校验全过，official index 10,101 / 333 / 531。12 条无人机随笔排除并单列，6 条仅 STOP 保留。
2. **数据规模**：固定 40 epoch 下 val_seen 离线准确率 0.464（10%）→0.590（100%），val_unseen 0.438→0.399；固定 9,560 optimizer step 下 0.456→0.532，unseen 持平。数据量改善已见分布，不改善未见场景。
3. **官方口径**：3 seed 的 val_seen 0.966 是 293/320 条共享轨迹的记忆；disjoint 28 条 0.727；val_unseen 0.411。
4. **语言**：全量数据下文本置零的 val_seen F1 是 0.4516，完整输入 0.4501；分叉帧换指令配对双对 2.1%，低于旧模型的 6.1%。数据量没有带来语言条件化。
5. **视觉**：图像置零让 val_seen 掉 17.4 个百分点，却让 val_unseen 升 7.6 个百分点，视觉特征在未见场景负迁移。
6. **闭环**：官方模型 scene 13 SR 5.7%、OSR 32.4%、NE 55.9 m，STOP precision 7.2%；配对 bootstrap 下 SR/OSR 与旧 V5 的差异不显著，NE 显著差 8.9 m。scene 10 SR 4.3%，旧 V5/C3 是 1.2%/2.5%。
7. **DAgger**：两轮。第一轮官方教师把 SR 从 2.3% 提到 5.75%、NE 59.7→49.6 m；第二轮 SR 3.45%、NE 49.7、振荡翻倍。两轮都保留 92%–95% 提前停止。

结论：当前瓶颈是语言条件化与 STOP 决策。全量数据解决的是训练分布内的拟合，不是未见场景或正确停止。下一步应改文本表示与融合，并把 STOP 作为独立决策问题，而不是继续加数据。
