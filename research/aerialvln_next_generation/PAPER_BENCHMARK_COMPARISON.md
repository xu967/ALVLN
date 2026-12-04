# 近期公开研究真实实验标准：AeroAct 与 2026 年 AerialVLN 系论文

- 日期：2026-12-05
- 范围：AeroAct（arXiv 2512.08639，TCSVT 2026）与 4 篇 2026 年使用 AerialVLN/AerialVLN-S 的论文
- 原则：只写能从官方论文 PDF、官方 GitHub 源码、官方数据文件复核的事实；论文页码按 PDF 物理页，代码行号按本地 commit；不同数据版本、不同传感器、不同成功判定的数值不直接排名

## 0. 结论速览

1. AeroAct 使用 **AerialVLN-S**，不是原始 AerialVLN，也不是 AerialVLN-S-Verified。判据不是 README 文字，而是代码中的 `train_episode2instruction.json` 与官方 S train 的 10,113 条 instruction 在空白归一后逐条完全一致（10,113/10,113）。
2. AeroAct 是 **单目前视 RGB + 语言** 的端到端 VLM，训练为单阶段 SFT，无 DAgger，无重渲染，无额外导航轨迹生成。视觉输入只有 RGB；`eval.py` 中的 `curr_depth` 是 `curr_rgb` 的别名，未送入模型。
3. AeroAct 的“多任务”是同一模型、同一 next-token 目标下的三种 prompt：导航动作、空间 VQA、轨迹摘要。空间 VQA 来自 Open3D-VQA 与 GQA/ShareGPT4V，和 AerialVLN-S **不同场景、跨域**；轨迹摘要来自 AerialVLN-S 训练轨迹的人工标注，**同数据集、域内**。
4. AeroAct 论文 Table II 与 README Table 1 的 8 个主结果数值逐项一致，但 README 把数据集写成 “AerialVLN benchmark”，论文 Table II 写的是 “AERIALVLN-S DATASET”。
5. AeroAct 最大的版本漂移不在指标，而在训练机制：论文写 λ_sp=1.0、λ_tr=0.5，代码把两个辅助任务都设为 `sample_weight=0.3`；更关键的是 `DataCollatorForSupervisedDataset` 把 `sample_weight` 的拼接代码注释掉了，发布代码里任务权重和动作频率重加权实际上不会进入 loss。
6. AeroAct 发布的数据只够跑通 demo：`train_merged_triple.json` 只有 7 条，`labeled_segments.json` 只有 1 个 episode，`subgoal_pointer_list.json` 只有 2 条；完整训练不可复现。`idx_merge` 覆盖 10,016 个 episode，比 10,113 少 97 个，原因未公开。
7. 2026 年另外 4 篇可核论文全部使用 AerialVLN-S 的 val-seen/val-unseen：AirForesight（ACM MM 2026）、LightVLN、LookasideVLN（CVPR 2026）、FaB-Fly。只有 AirForesight 有官方代码，但其代码配置面向 TravelUAV，没有 AerialVLN-S 配置；其余 3 篇未找到官方代码。
8. 这些论文的 SR 不能直接横向排名：LookasideVLN 用全景 RGB+深度，FaB-Fly 用环境先验 landmark memory 与视频世界模型，LightVLN 是 0.5B RGB 单任务，AirForesight 的 AerialVLN-S 训练/观测协议没有写清。AeroAct 的 11.4/8.1 SR 只是“单目 RGB、无外部记忆、单阶段 SFT”这一格里的数。

## 1. AeroAct 事实卡

### 1.1 数据版本、split 与规模

| split | episodes | scenes | action steps | AeroAct keyframes | 用途 | 证据 |
|---|---:|---:|---:|---:|---|---|
| train | 10,113 | 12 | 1,171,047 | 587,717（10,016 episodes） | 训练 | `AeroAct.txt` p7；官方 S train；`train_episode2instruction.json` |
| val_seen | 333 | 8（属 12 seen） | 32,699 | 未发布 | 评估 | `AeroAct.txt` p7；官方 S val_seen |
| val_unseen | 531 | 5 | 57,220 | 未发布 | 评估 | `AeroAct.txt` p7；官方 S val_unseen |
| test | 770（论文表写 771） | 5 | 无标签 | 未发布 | 未使用 | 官方 S test；Agent A 版本审计 |

关键核验：

- 论文第 7 页写 “10,113 language instructions for training, with 333 and 531 instructions assigned to the validation-seen and validation-unseen splits”。这与官方 AerialVLN-S 的 10,113/333/531 一致。
- 代码 `llava/data/dataset.py:2316-2327` 固定读取 `Dataset/AerialVLN-Dataset/data/aerialvln-s/` 下的 instruction、action weight、merge index。
- 本地比对：AeroAct `train_episode2instruction.json` 有 10,113 个 key，官方 `AerialVLN-S_train.json` 有 10,113 个 episode；两者按 `episode_id` 取交集 10,113，空白归一后的 instruction 文本 10,113/10,113 完全相同。因此 AeroAct 的导航数据版本是 **原始 AerialVLN-S**，不是 S-Verified。
- `train_episodes2idx_merge.json` 只有 10,016 个 key，缺 97 个 episode。缺失的 97 个里 6 个是只有 STOP 的单动作轨迹，另外 91 个动作长度中位数 167 步，最长 514 步。没有发布脚本解释为什么排除，不能写成“过滤异常”。
- `idx_merge` 中所有 10,016 个 episode 的最后一个 keyframe index 都等于 `len(actions)-1`，说明 keyframe 链覆盖整条轨迹。
- 论文 p7 说 12 个场景分配给 train 和 val-seen；官方 S val_seen 实测只覆盖 8 个 scene。12 是 seen 场景池，val_seen 不是每个场景都采样，两者不矛盾，但论文表述容易被读成 val_seen 覆盖 12 个场景。
- AeroAct 没有评估 test。论文只报告 val_seen/val_unseen；`eval.py` 的 `--split` 默认 `val_seen`，没有 test 结果表。

### 1.2 预处理：合并、keyframe、过滤、重渲染、额外监督、DAgger

| 项目 | 实际情况 | 证据 |
|---|---|---|
| 动作合并 | 连续相同动作按最多 3 步合并；合并后 22 个动作文本标签 | 论文 p4 “maximum merge length limited to 3”，p7 再次确认；`train_action_prob_weight.json` 22 个 key |
| keyframe 选择 | 每个合并动作段的起点作为 keyframe；训练时从历史 keyframe 中均匀采样 K=8，保留首帧与当前帧 | 论文 p4、p7；`script/train_aerialvln.sh:4-7`；`llava/mm_utils.py:31-54` |
| 合并规则复核 | 对 10,016 个 episode，按“相同动作连续段、每段最多 3 步、取每段起点”重算，10,016/10,016 与 `idx_merge` 完全一致；keyframe 间隔最大 3 | 本地脚本复算，基于官方 S train actions 与 AeroAct `train_episodes2idx_merge.json` |
| 异常过滤 | 导航数据没有发布过滤脚本；97 个 episode 未进入 merge index，原因未知；轨迹摘要标注时排除“严重歧义”指令 | 论文 p7、p13；数据文件计数 |
| 重渲染 | 没有。代码直接读取 `Raw_data/aerialvln-s/<episode>/rgb/frame_%03d.jpg` | `llava/data/dataset.py:2404-2407` |
| 额外监督 | 有。空间 VQA（Open3D-VQA + GQA/ShareGPT4V）与轨迹摘要（AerialVLN-S 人工标注） | 论文 p7 Table I；`llava/data/datasets_mixture.py:59-113` |
| DAgger | 没有。AeroAct 训练入口只做 SFT；仓库里的 `AirVLN/src/vlnce_src/dagger_train.py` 是上游 AirVLN 遗留，不被 AeroAct 训练脚本调用 | `script/train_aerialvln.sh`；`llava/train/train.py` |

轨迹摘要的规模与来源：

- 论文 p7：人工把训练轨迹切成有序 sub-trajectory，每个段配一个 sub-instruction；段长约束约 4 到 16 个 keyframe；sub-instruction 直接从原 instruction 抽取，不改写；排除严重歧义后标注约 3k 条训练轨迹，再通过拼接 2 到 3 个连续段扩到约 10k 个训练实例。
- 论文 p13 到 p14 附录 A-B 给出四条标注规则和一个示例（Table XI）。
- 发布数据只有 `labeled_segments.json` 1 个 episode、`subgoal_pointer_list.json` 2 条记录。论文的 3k/10k 规模无法从发布数据复核。

### 1.3 模型输入

| 维度 | AeroAct | 证据 |
|---|---|---|
| RGB | 单目前视 RGB，每步 1 张当前帧，另取 7 张历史 keyframe，共 8 帧 | `eval.py:101-108`、`eval.py:320`；`script/train_aerialvln.sh:4` |
| 分辨率 | 论文未写具体分辨率；代码用 `image_aspect_ratio=dynamic`，交给 SigLIP processor 处理；代码注释出现 384 与 484 两个输入示例，未标明型号对应关系；仅加载失败时用 448×448 黑图占位 | `script/train_aerialvln.sh:30`；`llava/mm_utils.py:338-383`；`llava/model/llava_arch.py:228-232` |
| 单目/多视角 | 单目。评估只取 `observations[0]["rgb"]` | `eval.py:101-108` |
| 深度 | 不用。`curr_depth = curr_rgb`，后续没有把 depth 送入 prompt 或模型 | `eval.py:107` |
| GPS/位姿/里程计/地图 | 模型输入不用；仿真器内部用位姿推进，但不作为观测 token | `eval.py:155-160`；`preprocess_obs` |
| 历史帧 | 8 帧，长历史均匀采样；`history_queue_len=0` 表示保留全部历史帧再采样 | `script/train_aerialvln.sh:4-7`；`eval.py:143-147` |
| 历史动作 | 不输入。prompt 只有历史图像、当前图像、instruction | `llava/data/dataset.py:2420-2427` |
| 语言处理 | 原始 instruction，做换行清理、首字母大写、标点空格清理；Qwen2 tokenizer；无改写、无指令增强 | `llava/data/dataset.py:2415-2418`；论文 p7 |

### 1.4 架构

| 模块 | 实现 | 证据 |
|---|---|---|
| 视觉编码器 | SigLIP，NVILA-lite 预训练权重 | 论文 p7；`llava/model/llava_arch.py:226-234` |
| 视觉 token 压缩 | STC，把 g×g 邻域 token 拼到通道维；代码中 2B 用 3×3，8B 用 2×2 | 论文 p5 公式 (2)、Fig. 4；`llava/model/llava_arch.py:232`；`llava/model/multimodal_projector/base_projector.py:136-152` |
| 投影 | 两层 MLP，把视觉特征对齐到 LLM 维度 | 论文 p5 公式 (3)、p7；`base_projector.py:136-143` |
| 文本编码 | Qwen2 tokenizer，与视觉 token 同一序列 | 论文 p5 公式 (4)(5)；`script/train_aerialvln.sh:22` |
| 融合 | 直接把视觉 token 与文本 token 拼成一条序列，送进 LLM；没有单独的跨模态 attention 模块 | 论文 p5；代码 prompt 构造 |
| 记忆/时序 | 无循环记忆。用 8 帧长历史均匀采样，加动作合并与 keyframe 选择 | 论文 p12 Table VII；`eval.py:143-147` |
| 动作输出 | 自回归生成文本动作，正则解析成 8 类原子动作；复合动作按数值参数拆成重复原子动作。训练标签由 max-3 合并产生，解析器本身不设 3 步上限 | 论文 p6 Fig. 6；`eval.py:54-98` |
| STOP | 文本输出 “stop”，没有独立 STOP 头；训练标签把 “stop” 替换成 “I think I should stop because I have finished the instruction.” | `eval.py:55`；`llava/data/dataset.py:2401-2402` |
| 冻结/微调 | 全参数微调。脚本把 vision tower、projector、language model 的 `tune_*` 都设为 True | `script/train_aerialvln.sh:58-60`；论文 p7 |

动作解析的实际行为：

- 正则要求 “is move forward / is turn left / ...”，训练标签也按这个模板生成。
- 解析失败时返回 `[3]`，即右转 15 度，作为保守 fallback（`eval.py:96-98`）。论文附录 A-A 也承认有 conservative fallback。
- 论文说解析模块 “100% success rate in extracting valid actions”。这句话只说明输出总能落到一个合法动作，不等于语义解析正确；fallback 会把解析失败记成一次右转。

### 1.5 多任务：标签来源、同源性、共享方式、损失、分阶段、消融

| 任务 | 数据来源 | 是否与 AerialVLN-S 同源 | 标签形式 | 论文权重 | 代码权重 | 证据 |
|---|---|---|---|---|---|---|
| 导航 Embodied Navigation | AerialVLN-S train | 是，同数据集 | 合并后的动作文本 | 按动作频率 w(a)，公式 (6) | `action_prob_weight[answer]["norm_weight"] ** 0.5`，但被 collator 丢弃 | 论文 p6 公式 (6)(7)；`llava/data/dataset.py:2396-2399`、`2758-2761` |
| 空间感知 Spatial Perception | Open3D-VQA（EmbodiedCity/Wuhan、UrbanScene/Campus、UrbanScene/Residence）+ GQA/ShareGPT4V spatial subset | 否，跨场景、跨域；Open3D-VQA 来自 UrbanScene3D、EmbodiedCity、WildUAV，不含 AerialVLN | 图像问答文本 | λ_sp=1.0 | `sample_weight=0.3`，且被丢弃 | 论文 p6-7 Table I；`llava/data/dataset.py:2664-2666`；Open3D-VQA 论文 p4 |
| 轨迹推理 Trajectory Reasoning | AerialVLN-S train 的人工 sub-trajectory 标注 | 是，同数据集、同训练 split | sub-instruction 文本 | λ_tr=0.5 | `sample_weight=0.3`，且被丢弃 | 论文 p7、p13-14；`llava/data/dataset.py:2583-2585` |

共享方式：

- 一个 NVILA-lite 模型，三种 task-specific prompt，没有任务专属头，也没有任务专属 adapter。论文 p5-6 Fig. 3/Fig. 5 写得很明确：所有任务都在同一个 next-token 目标下，架构不变。
- 训练是一个混合数据集 `B = D_nav ∪ D_sp ∪ D_tr`，用一个 CE loss 加权求和（论文 p6 公式 (7)）。
- 没有分阶段训练。论文 p7 说 “jointly optimized”，代码只有一个 `train_aerialvln.sh`，`num_train_epochs=1`。

损失权重的代码事实：

- 论文 p7：λ_sp=1.0，λ_tr=0.5。
- 代码：`LazyUpdateTripleMergeAirVLNSubTrajectorySummaryDataset` 和 `LazyOpen3DVQADataset` 都把 `sample_weight` 设成 0.3（`dataset.py:2584`、`2665`）。GQA/ShareGPT4V 走通用 `LazySupervisedDataset`，根本没有设置 `sample_weight`；若 collator 正常拼接，它会落到默认 1.0，而不是论文的 λ_sp。
- `DataCollatorForSupervisedDataset` 中把 `sample_weight` 拼进 batch 的代码被注释掉（`dataset.py:2758-2761`），模型 forward 的 `sample_weight` 参数因此为 `None`，`reweight_cross_entropy` 不会被调用（`llava/model/language_model/llava_llama.py:187-192`）。
- 结论：发布代码中，论文公式 (6)(7) 的动作频率重加权、λ_sp、λ_tr 都没有生效。Table VIII 的 “LR” 消融和 Table VI 的多任务权重无法用这份代码复现。

消融与闭环效果：

- Table VI（p11）：无辅助任务 seen SR 9.6、SDTW 4.5；只加 SP seen 10.8/5.4；SP+TR seen 11.4/6.3。unseen 分别 5.8/1.6、7.0/1.7、8.1/2.2。没有 TR-only 行，因此不能单独判断 TR 的贡献。
- Table VI 没有注明 backbone。其 SP+TR 数值与 Table II 主结果相同，可推断与主表同一模型（很可能是 8B），但论文没有明写。
- Table X（p13）：加辅助任务后 perception-related failures 204→194，long-horizon drift 135→124，collision 150→142，但 stop failure 90→107。也就是说，辅助任务主要改善感知与长程漂移，代价是终止判断更差。
- Table IV（p9）跨数据集 AerialVLN val-unseen：Ours†（无辅助）NE 311.9、SR 1.8、OSR 12.1、SDTW 0.5；Ours（有辅助）NE 331.5、SR 2.8、OSR 13.3、SDTW 0.8。辅助任务让 SR/OSR/SDTW 变好，但 NE 从 311.9 变差到 331.5。论文原文的 “remains superior ... on all reported metrics” 是对 Seq2Seq/CMA 说的，不是对无辅助变体说的；引用时不能写成辅助任务全面提升所有指标。

### 1.6 训练配置

| 项目 | 论文 | 代码/脚本 | 证据 |
|---|---|---|---|
| backbone | NVILA-lite-2B 与 NVILA-lite-8B | 脚本只写 `Efficient-Large-Model/NVILA-Lite-8B`，没有 2B 入口 | 论文 p7；`script/train_aerialvln.sh:22` |
| epoch | 1 | 1 | 论文 p7；`script/train_aerialvln.sh:9` |
| lr | 2×10^-5 | 2e-5 | 论文 p7；`script/train_aerialvln.sh:41` |
| schedule | cosine，warmup 0.03 | cosine，warmup 0.03 | 论文 p7；`script/train_aerialvln.sh:43-44` |
| batch | 4×A100，per-GPU 8，grad accum 4，global 128 | 默认 8 GPU，per-device 4，grad accum 8；默认 global 256；若改成 4 GPU 则 global 128 | 论文 p7；`script/train_aerialvln.sh:14,34-35` |
| 精度 | 未写 | bf16 | `script/train_aerialvln.sh:31` |
| 最大长度 | 未写 | 4096 | `script/train_aerialvln.sh:47` |
| DeepSpeed | ZeRO-3 | 传 `./scripts/zero3.json`，但仓库没有 `scripts/` 目录 | `script/train_aerialvln.sh:21` |
| 微调范围 | 全参数 | vision/projector/LLM 三个 `tune_*` 全 True | 论文 p7；`script/train_aerialvln.sh:58-60` |

### 1.7 公开指标

AeroAct 主结果（论文 Table II，p8；README Table 1，第 150-184 行）：

| split | NE↓ | SR↑ | OSR↑ | SDTW↑ | SPL |
|---|---:|---:|---:|---:|---|
| val_seen | 79.6 | 11.4 | 37.7 | 6.3 | 未报告 |
| val_unseen | 95.8 | 8.1 | 28.9 | 2.2 | 未报告 |

- OpenFly-S test-seen（Table III，p9）：NE 38、SR 54.5、OSR 72.1、SPL 49.9。这是不同 benchmark、不同动作空间，不能和 AerialVLN-S 数值混合。
- Table II 的 “Ours” 没有注明是 2B 还是 8B。论文 p7 说同时微调 2B 与 8B，Table VI 的 SP+TR 数值与 Table II 相同，Table XIII 的多 seed 也接近主表，按数值推断主表是 8B，但论文没有明写。
- 论文 p7 定义了 SPL，但 Table II 没有 SPL 列；AeroAct 在 AerialVLN-S 上不报告 SPL。
- Table XIII（p14）多 seed，val_seen：完整模型 NE 76.8±2.5、SR 12.3±1.1、OSR 38.9±1.0、SDTW 6.5±1.0；无辅助任务 NE 84.6±1.7、SR 9.9±1.1、OSR 34.6±5.2、SDTW 5.1±0.7。
- 主表没有标 multi-seed；Table XIII 是另外的三 seed 统计。两者数值不完全相同（例如 SR 11.4 对 12.3），论文没有解释这两个口径的差异。
- Table VII（p12，val_unseen）历史策略：Current-Only 2B SR 4.1/SDTW 1.1；Short-Term Memory 2B 4.3/1.2；Long-Horizon Uniform 2B 5.5/1.6；Long-Horizon Uniform 8B 5.9/1.6。
- Table VIII（p12，2B，val_seen，无辅助）AM/KS/LR 消融：none 90.2/1.8/20.5/0.7；+AM 91.5/3.0/26.8/1.4；+AM+KS 87.1/5.7/28.9/1.9；+AM+KS+LR 82.1/8.1/32.2/3.8（NE/SR/OSR/SDTW）。
- Table IX（p12-13，2B，val_seen）merge step：1 步 90.2/1.8/20.5/0.7；3 步 87.1/5.7/28.9/1.9；6 步 89.5/5.1/25.3/1.4。
- 官方评估代码的成功判定：`AirVLN/src/vlnce_src/env.py:457-466` 要求 `is_end` 且距离 ≤20；`env.py:450-453` 的距离只用 `[0:2]` 的 x/y，海拔 z 不参与 NE 和成功判定。论文 p4 写 “final position lies within 20 meters”，没有说明是水平距离。
- OSR 在任意时刻距离 ≤20 时置 1（`env.py:524-528`）。SDTW = success × nDTW（`env.py:501-505`），nDTW 的分母是 GT 路径长度乘 20（`env.py:496-498`）。
- 评估还有论文未写的安全干预：连续 40 次相同动作或连续 30 次转向会强制 STOP（`eval.py:315-316, 363-372`）。这会改变 episode 终止位置，论文没有报告该规则。

## 2. 其他 2026 年论文

筛选口径：2026 年发表或 arXiv 上线，明确在 AerialVLN/AerialVLN-S 上做实验，能拿到官方论文；有官方代码的单独标注，没有代码的写“未找到官方代码”，不把第三方介绍当事实。

### 2.1 AirForesight（ACM MM 2026，arXiv 2608.12835v1）

| 字段 | 内容 | 证据 |
|---|---|---|
| 论文 | Yutong Liu, Xiaojie Li, Mingzhu Xu, Jianlong Wu，ACM MM 2026 | arXiv 元数据；PDF p1 |
| 代码 | `https://github.com/iLearn-Lab/MM26-AirForesight`，commit `883dd1439ccbb22bfa623278c9cc246010d92200` | GitHub API；本地 clone 检查 |
| 数据 | 主实验 OpenUAV；AerialVLN-S 作为补充，Table 2 报 val seen/unseen | 论文 p5-6 |
| AerialVLN-S 规模 | 论文没有重述 333/531，只引用 AerialVLN-S [30] | 论文 p5-6 |
| 输入 | OpenUAV 为五视角 RGB（front/rear/left/right/down）；AerialVLN-S 的观测配置没有写 | 论文 p5 |
| 架构 | Vicuna-7B + EVA-CLIP/Q-Former；current-map token、future-map token、waypoint token；MAE 式地图解码器；LoRA/投影器/解码头可训练 | 论文 p5-6、p14 |
| 训练 | 两阶段：先只优化导航，再联合地图重建、未来轨迹、未来地图、CPCL；4×H100，2 epochs，per-device 32 | 论文 p5、公式 (14)(15) |
| 多任务 | 是多目标空间监督，但全部来自同一导航数据与离线伪标签，不是 AeroAct 那种外部 VQA 多任务 | 论文 p3-5 |
| AerialVLN-S 指标 | seen NE 77.8、SR 14.4；unseen NE 86.5、SR 12.4；只报 NE/SR | 论文 Table 2，p6 |
| 是否可直接比较 | 否。AerialVLN-S 训练/观测/成功判定没有写清，输入可能是多视角，只有 NE/SR，表格没有 OSR/SDTW | 见 §4 |
| 代码与论文一致性 | 官方代码的数据配置面向 TravelUAV，仓库没有 AerialVLN-S 配置；Table 2 不可由发布代码复现 | 仓库文件树；README Data Preparation |

AirForesight 的 Table 2 基线数值与 AeroAct Table II 的 LAG/STMR/CityNavAgent/OpenFly 数值逐项相同，但把第一行标成 “AerialVLN [30]”。这强烈提示 Table 2 引用了既有表格，不是在同一协议下重跑全部基线。

### 2.2 LightVLN（arXiv 2610.05024v1）

| 字段 | 内容 | 证据 |
|---|---|---|
| 论文 | Yiming Zhao, Tianshun Li, Jingle He, Ruonan Chai, Xinhu Zheng，8 页 | arXiv 元数据 |
| 代码 | 未找到官方代码；OMEGA Lab 项目页没有代码链接 | WebSearch；`omega-hkustgz.github.io/projects/lightvln/` |
| 数据 | AerialVLN-S 原版训练/仿真/标注，333-instruction Val-Seen；只报 seen | 论文 p5 |
| 训练样本 | 1,157,437 个 supervised step samples | 论文 p5 |
| 输入 | 单目 RGB，SigLIP ViT-SO400M/14-224，224×224；16 帧历史，每帧 1 token；当前帧 256→32 token；无深度/位姿 | 论文 p3-5 |
| 架构 | Qwen2.5-0.5B + DINOv2 ViT-L/14 + SigLIP；MLP 8 类动作头；LoRA r=64 | 论文 p5 |
| 训练 | 两阶段 memory 训练，全部动作 CE；不是多任务 | 论文 p4-5 |
| AerialVLN-S 指标 | Val-Seen NE 65.61、SR 25.83、OSR 41.74、SDTW 22.76 | 论文 Table II，p5 |
| 是否可直接比较 | 有条件。它声称用同一 S val-seen、同一 20m 成功判定、RGB-only；但没有代码，评测实现无法核对 | 见 §4 |
| 版本疑点 | 论文说 “AerialVLN-S uses the original release”，但 1,157,437 正好等于 AerialVLN-S-Verified train 的动作步数（Agent A 表）；可能是巧合，也可能是实际用了 Verified。需要作者澄清 | 论文 p5；Agent A 版本审计 |

LightVLN 的 Table II 直接引用 AeroAct 的 79.6/11.4/37.7/6.3，并写 “Compared with AeroAct, LightVLN improves SR and SDTW by 14.43 and 16.46 percentage points”。11.4+14.43=25.83，6.3+16.46=22.76，算术一致。它把 LAG/STMR/CityNavAgent/LookasideVLN 标为使用额外深度、全景或里程计，把自己和 NaVid/OpenFly-Agent/AeroAct 归为单目 RGB。

### 2.3 LookasideVLN（CVPR 2026，arXiv 2604.17190v1）

| 字段 | 内容 | 证据 |
|---|---|---|
| 论文 | Yuwei Ning, Ganlong Zhao, Yipeng Qin, Si Liu, Yang Liu, Liang Lin, Guanbin Li；CVPR 2026 | arXiv 元数据；论文 p1 |
| 代码 | 未找到官方代码 | GitHub 搜索；论文无代码链接 |
| 数据 | AerialVLN（8,446 trajectories，25 scenes）与 AerialVLN-S（17 compact scenes） | 论文 p6 |
| 输入 | 全景 RGB + 深度；Qwen2.5-VL-72B API；Egocentric Lookaside Graph + Spatial Landmark Knowledge Base | 论文 p4-7 |
| 架构 | 零样本 MLLM 规划器；landmark recognizer 用 Qwen-VL-Max；6 个离散动作 | 论文 p6 |
| 训练 | 不训练。每个 seen scene 从训练集抽 50 条轨迹建 SLKB；unseen 用预渲染场景图 | 论文 p6 |
| AerialVLN-S 指标 | seen SR 14.7、OSR 31.2、SDTW 5.4、NE 77.1；unseen SR 12.6、OSR 36.0、SDTW 3.6、NE 100.9 | 论文 Table 2，p7 |
| 是否可直接比较 | 否。全景+深度，且使用环境先验记忆，不是单目 RGB 在线策略 | 见 §4 |

LookasideVLN 是训练-free，但“training-free”不等于“无环境先验”：它用训练集轨迹建 landmark memory。把它和 AeroAct 的 SR 直接比，会把“传感器 + 先验记忆”的收益算成方法收益。

### 2.4 FaB-Fly（arXiv 2612.01211v1）

| 字段 | 内容 | 证据 |
|---|---|---|
| 论文 | Masanari Oi, Taiki Miyanishi, Nakamasa Inoue, Daisuke Oba, Naoaki Okazaki；11 页 | arXiv 元数据 |
| 代码 | 未找到官方代码 | 论文无代码链接 |
| 数据 | AerialVLN-S val seen/unseen；AerialVLN-Fine | 论文 p5 |
| 输入 | 当前观测 + candidate-specific movement instruction；视频世界模型生成候选飞行视频；MLLM 判断 | 论文 p4-6 |
| 架构 | Gemini 3.1 Pro（view narrowing + judge）、Wan-3.0-Prime（video world model）、Qwen 3.8 27B（landmark/instruction/control） | 论文 p6 |
| 训练 | 零样本；landmark memory 由训练 split 轨迹（val-seen）或每场景预渲染图（val-unseen）构建 | 论文 p6 |
| AerialVLN-S 指标 | seen SR 19.2、OSR 32.1、sDTW 7.2、NE 91.7；unseen SR 13.2、OSR 24.3、sDTW 4.2、NE 85.4 | 论文 Table 1，p6 |
| 是否可直接比较 | 否。使用环境先验 landmark memory、视频世界模型和多个大模型，不是单目在线策略 | 见 §4 |

FaB-Fly 的 sDTW 只统计成功 episode（论文 p5 脚注），与 AeroAct 的 SDTW=success×nDTW 在失败样本上的处理不同，数值不可直接对齐。

### 2.5 查过但不纳入的 2026 论文

| 论文 | 原因 |
|---|---|
| HETT（AAAI 2026，arXiv 2512.14222） | 使用 refined CityNav，不是 AerialVLN/AerialVLN-S |
| AeroVLA（ECCV 2026，arXiv 2603.14363） | 使用 TravelUAV，不是 AerialVLN-S |
| AirNav（arXiv 2601.03707） | 自建 AirNav 数据集 |
| AutoFly（ICLR 2026，arXiv 2602.09657） | 自建自主导航数据集 |
| OpenFly（ICLR 2026，arXiv 2502.18041） | 使用 OpenFly/OpenFly-S，不是 AerialVLN-S |
| WorldVLN（arXiv 2605.15964） | 摘要只说 public outdoor/indoor benchmarks，未确认 AerialVLN-S |
| DreamFly（arXiv 2608.12308） | 只在 OpenFly 上评估 |

## 3. 多任务联合训练机制对比

| 论文 | 任务数 | 辅助任务标签来源 | 是否与导航数据同源 | 网络共享 | 损失/权重 | 分阶段 | 消融 | 对闭环的影响 |
|---|---|---|---|---|---|---|---|---|
| AeroAct | 3 | 空间 VQA（Open3D-VQA/GQA）+ 轨迹摘要（人工） | VQA 跨域；摘要在域内 | 同一 VLM，三种 prompt，无任务头 | 论文 λ_sp=1.0、λ_tr=0.5；代码 0.3/0.3 且被丢弃 | 否 | Table VI/VII/VIII/IX | SP 与 TR 提升 SR/SDTW；stop failure 变差；跨数据集 NE 变差 |
| AirForesight | 4 个目标 | 当前地图、未来轨迹、未来地图、CPCL，全部由 GT 轨迹/地图离线生成 | 是，同导航数据 | 同一 Vicuna-7B，多个 token/头 | λ_spatial、λ_cons，论文给公式但未在 AerialVLN-S 上消融 | 是，两阶段 | 只在 OpenUAV 上做组件消融 | OpenUAV 上 SR/SPL 提升；AerialVLN-S 未做消融 |
| LightVLN | 1 | 无辅助任务，只有动作 CE | 是 | Qwen2.5-0.5B + 两个视觉编码器 | 单任务 CE | 是，两阶段 memory 训练 | 历史压缩/当前压缩/历史容量 | 单任务；AerialVLN-S 只报 seen |
| LookasideVLN | 0（零样本） | 无训练标签；landmark memory 来自训练轨迹 | 使用训练数据做检索，不是监督 | 单个 MLLM 规划器 | 无训练损失 | 否 | lookahead horizon、ELG、MLLM | 训练-free；依赖全景+深度+记忆 |
| FaB-Fly | 0（零样本） | 无训练标签；landmark memory 来自训练轨迹/预渲染图 | 使用训练数据做检索 | 多个大模型级联 | 无训练损失 | 否 | Foresight/Backtracking/judge 输入 | 训练-free；依赖视频世界模型+记忆 |

要点：

1. AeroAct 是这 5 篇里唯一把“外部 VQA”和“同数据集轨迹摘要”同时并入同一个 SFT 模型的。AirForesight 的多目标监督虽然也是多任务形式，但四个目标都来自导航数据本身，属于“多目标辅助损失”，不是“跨数据集多任务”。
2. AeroAct 的空间 VQA 与 AerialVLN-S 不同源。Open3D-VQA 论文明确写数据来自 UrbanScene3D（深圳）、EmbodiedCity（北京/武汉）、WildUAV，未提 AerialVLN。AeroAct 只取 EmbodiedCity/Wuhan、UrbanScene/Campus、UrbanScene/Residence 三个子集。GQA/ShareGPT4V 是真实图像。把它们和 AerialVLN-S 的 AirSim 城市场景混训，是跨域辅助监督。
3. AeroAct 的轨迹摘要与 AerialVLN-S 同源。sub-instruction 直接从原 instruction 抽取，没有改写；只从 train split 构造。这个任务不会引入外部域，但会增加标注成本，且发布数据只有 1 个 episode。
4. 只有 AeroAct 报告了“辅助任务对闭环 SR/OSR 的影响”。Table VI 显示 SP 和 TR 都提升 SR，Table X 显示辅助任务减少 perception/drift/collision failure，但增加 stop failure。AirForesight 的消融只在 OpenUAV 上做，LightVLN 没有辅助任务，两篇零样本论文没有训练消融。
5. 权重不可信。AeroAct 论文的 λ 与代码不一致，且代码把 sample_weight 丢弃；因此“λ_sp=1.0、λ_tr=0.5 的效果”目前只有论文数字，没有可执行实现。

## 4. 公开结果表

说明：

- 所有行都标数据版本、split、输入、协议。不同传感器、不同成功判定、不同训练数据不能直接排名。
- “可直接与 AeroAct 比较”只判断“是否同一 AerialVLN-S val split、同一 20m 成功判定、同一 RGB-only 在线闭环”。即使写“是”，也只代表协议层面可比，不代表数值已经复核。
- “未报告”表示论文没有给该指标，不表示 0。

| 论文/模型 | 输入 | 数据版本 | split | 评估协议 | NE↓ | SR↑ | OSR↑ | SDTW↑ | 可直接与 AeroAct 比较 |
|---|---|---|---|---|---:|---:|---:|---:|---|
| AeroAct 主表（backbone 未明写，推断 8B） | 单目 RGB，8 帧 | AerialVLN-S | val_seen | AirSim 闭环，20m，水平距离 | 79.6 | 11.4 | 37.7 | 6.3 | 基准行 |
| AeroAct 主表（backbone 未明写，推断 8B） | 单目 RGB，8 帧 | AerialVLN-S | val_unseen | 同上 | 95.8 | 8.1 | 28.9 | 2.2 | 基准行 |
| AeroAct 无辅助（Table VI，backbone 未注明） | 单目 RGB，8 帧 | AerialVLN-S | val_seen | 同上 | 未报告 | 9.6 | 未报告 | 4.5 | 是，同协议消融 |
| AeroAct 无辅助（Table VI，backbone 未注明） | 单目 RGB，8 帧 | AerialVLN-S | val_unseen | 同上 | 未报告 | 5.8 | 未报告 | 1.6 | 是，同协议消融 |
| AeroAct 多 seed（backbone 未注明） | 单目 RGB，8 帧 | AerialVLN-S | val_seen | 同上，3 seeds | 76.8±2.5 | 12.3±1.1 | 38.9±1.0 | 6.5±1.0 | 是，但与主表单次运行口径不同 |
| AeroAct 2B + AM+KS+LR | 单目 RGB，8 帧 | AerialVLN-S | val_seen | 同上，2B，无辅助 | 82.1 | 8.1 | 32.2 | 3.8 | 是，但模型规模与主表不同 |
| LightVLN | 单目 RGB 224，16 帧历史 | AerialVLN-S | val_seen | 论文称官方 S 评估，20m | 65.61 | 25.83 | 41.74 | 22.76 | 有条件；无代码，数据版本待澄清 |
| LookasideVLN | 全景 RGB+深度 | AerialVLN-S | val_seen | 零样本，20m，6 动作 | 77.1 | 14.7 | 31.2 | 5.4 | 否，传感器与先验记忆不同 |
| LookasideVLN | 全景 RGB+深度 | AerialVLN-S | val_unseen | 同上 | 100.9 | 12.6 | 36.0 | 3.6 | 否 |
| FaB-Fly | 当前观测+视频世界模型+landmark memory | AerialVLN-S | val_seen | 零样本，20m | 91.7 | 19.2 | 32.1 | 7.2 | 否，先验记忆与 sDTW 口径不同 |
| FaB-Fly | 当前观测+视频世界模型+landmark memory | AerialVLN-S | val_unseen | 同上 | 85.4 | 13.2 | 24.3 | 4.2 | 否 |
| AirForesight | 输入未说明（OpenUAV 为五视角 RGB） | AerialVLN-S | val_seen | 论文未说明训练/观测协议 | 77.8 | 14.4 | 未报告 | 未报告 | 否，只有 NE/SR，协议不清 |
| AirForesight | 输入未说明（OpenUAV 为五视角 RGB） | AerialVLN-S | val_unseen | 同上 | 86.5 | 12.4 | 未报告 | 未报告 | 否 |
| STMR（AeroAct 表引用） | RGB+深度 | AerialVLN-S | val_seen | 数值与原文一致，未见重跑说明 | 96.3 | 12.6 | 31.6 | 2.7 | 否，深度输入 |
| STMR（AeroAct 表引用） | RGB+深度 | AerialVLN-S | val_unseen | 同上 | 119.5 | 10.8 | 23.0 | 1.9 | 否 |
| CityNavAgent（AeroAct 表引用） | 深度+全景+里程计 | AerialVLN-S | val_seen | 数值与原文一致，未见重跑说明 | 80.8 | 13.9 | 30.2 | 5.1 | 否，多传感器 |
| CityNavAgent（AeroAct 表引用） | 深度+全景+里程计 | AerialVLN-S | val_unseen | 数值与原文一致，未见重跑说明 | 60.2 | 11.7 | 35.2 | 5.0 | 否 |
| LAG（AeroAct 表引用） | RGB+深度 | AerialVLN-S | val_seen | 数值与原文一致，未见重跑说明 | 90.2 | 7.2 | 15.7 | 2.4 | 否，深度输入 |
| LAG（AeroAct 表引用） | RGB+深度 | AerialVLN-S | val_unseen | 数值与原文一致，未见重跑说明 | 127.9 | 5.1 | 10.5 | 1.4 | 否 |
| OpenFly（AeroAct 表引用） | 单目 RGB | AerialVLN-S | val_seen | 数值与原文一致，未见重跑说明 | 127.2 | 8.1 | 21.8 | 1.6 | 否，仅数值引用，未同协议重跑 |
| OpenFly（AeroAct 表引用） | 单目 RGB | AerialVLN-S | val_unseen | 数值与原文一致，未见重跑说明 | 113.8 | 7.6 | 18.2 | 1.5 | 否 |

补充：

- AeroAct 没有说明是否重跑基线。Table II 的 LAG/STMR/CityNavAgent/OpenFly 数值与各自原论文一致，按“引用数值”处理更稳妥；即使输入同为 RGB，也不能把 OpenFly 的 8.1 和 AeroAct 的 11.4 当成严格同协议对比。
- LightVLN 的 25.83 SR 比 AeroAct 高很多，但它是 0.5B 单任务、16 帧单 token 历史、224 分辨率，且没有代码与 unseen 结果。它可以作为“同 split 的强 RGB-only 参照”，但不能单独证明 AeroAct 的方法无效。
- LookasideVLN 和 FaB-Fly 的 SR 更高，但一个用全景+深度+记忆，一个用视频世界模型+记忆；它们回答的是“加上这些资源能到多少”，不是“单目在线 RGB 能到多少”。
- AirForesight 的 14.4/12.4 SR 只报 NE/SR，且没有说明 AerialVLN-S 的训练与观测配置。它不能进入严格排名。

## 5. 版本漂移与可复现性

### 5.1 AeroAct README 与论文

| 项目 | 论文 | README | 判定 |
|---|---|---|---|
| 主表数据集名 | Table II: AERIALVLN-S DATASET | “Main comparison results on AerialVLN benchmark” | 名称不一致，数值一致 |
| seen NE/SR/OSR/SDTW | 79.6/11.4/37.7/6.3 | 79.6/11.4/37.7/6.3 | 一致 |
| unseen NE/SR/OSR/SDTW | 95.8/8.1/28.9/2.2 | 95.8/8.1/28.9/2.2 | 一致 |
| SPL | 论文 p7 定义，Table II 不报 | README 不报 | 一致，但指标定义与结果表不完整 |
| 评估协议脚注 | 20m，AirSim | 无协议说明 | README 信息不足 |

### 5.2 AeroAct 论文与代码

| 项目 | 论文 | 代码/发布 | 证据 | 影响 |
|---|---|---|---|---|
| 辅助任务权重 | λ_sp=1.0，λ_tr=0.5 | 两个辅助数据集都设 `sample_weight=0.3` | `dataset.py:2584,2665` | 数值不一致 |
| 权重是否生效 | 公式 (6)(7) 加权 CE | collator 把 `sample_weight` 拼接注释掉，模型收到 `None` | `dataset.py:2758-2761`；`llava_llama.py:187-192` | 任务权重和动作重加权在发布代码中不生效 |
| 训练数据 | 10,113 条训练 instruction | instruction 映射 10,113，merge index 10,016，merged triple 只有 7 条 demo | `train_episode2instruction.json`；`train_episodes2idx_merge.json`；`train_merged_triple.json` | 完整训练不可复现 |
| 轨迹摘要 | 约 3k 轨迹、约 10k 实例 | `labeled_segments.json` 1 个 episode；`subgoal_pointer_list.json` 2 条 | 数据文件计数 | 轨迹摘要训练不可复现 |
| 97 个 episode | 论文未提 | merge index 缺 97 个，其中 6 个 all-STOP | 本地比对 | 训练集覆盖不完整，原因未知 |
| 2B 模型 | 报告 2B 与 8B | 训练脚本只写 8B | `train_aerialvln.sh:22` | 2B 结果不可由脚本复现 |
| STC 网格 | Fig. 4 画 g=2 | 2B 用 3×3，8B 用 2×2 | `llava_arch.py:232`；`base_projector.py:136-152` | 示意图不能当实现参数 |
| 分辨率 | 未写 | `image_aspect_ratio=dynamic`，SigLIP 处理器决定；注释示例 384/484 | `train_aerialvln.sh:30`；`mm_utils.py:338-383` | 论文缺少可复现的分辨率 |
| DeepSpeed 配置 | ZeRO-3 | 传 `./scripts/zero3.json`，仓库无 `scripts/` | `train_aerialvln.sh:21` | 训练脚本开箱即失败 |
| 评估参数 | 未写温度/最大步数 | `eval.py` 用 `args.inference_sample_temperature` 和 `args.dataset`，但 `AirVLN/src/common/param.py` 没有定义这两个参数 | `eval.py:232,260`；`param.py` | 评估脚本与捆绑 AirVLN 不匹配 |
| 包名/路径 | 未写 | `eval.py` import `AirVLN.src...`，env 内部 import `AirVLN_src...`/`AirVLN_utils...`；还有作者本地路径 `/attached/remote-home2/xhl/9_UAV_VLN/NaVILA` | `eval.py:227`；`env.py:18,21`；`env_utils.py:9-12` | 需要改包名/路径才能跑 |
| 评估数据版本 | AerialVLN-S | `env.py:42` 读取用户放的 `AirVLN-Dataset/data/aerialvln-s/{split}.json`，仓库不 pin 版本 | `env.py:42` | 用户可能用 S 或 S-Verified，结果不可复现 |
| 动作解析 | 100% 有效动作 | 解析失败 fallback 到 `[3]` 右转 | `eval.py:96-98` | “100%”只表示输出合法，不表示语义正确 |
| 强制 STOP | 未提 | 连续 40 次相同动作或 30 次转向强制 STOP | `eval.py:315-316,363-372` | 改变终止位置和 SR |
| 成功距离 | 20m | 只用 x/y 水平距离，z 不参与 | `env.py:450-453` | 与 3D 20m 协议不同 |
| conv_mode | 未提 | 只有模型路径含 “nvila” 才用 `llama_3`，否则用 `auto`；README 示例 `checkpoints/exp1` 不含 nvila | `eval.py:244-247` | 8B 可能用错 prompt 模板 |
| 评估目录 | 未提 | `args.name` 被追加 `debug`；已有 intermediate result 会跳过 episode | `eval.py:263-264,302-304` | 重跑可能得到部分 episode 的均值 |

### 5.3 其他论文的版本/复现问题

| 论文 | 问题 | 证据 |
|---|---|---|
| LightVLN | 论文称原始 AerialVLN-S，但 1,157,437 步与 AerialVLN-S-Verified train 的动作步数完全相同；没有代码，无法核对 | 论文 p5；Agent A 版本表 |
| LightVLN | 只报 val-seen，没有 val-unseen/test；不能支撑“在 unseen 上也优于 AeroAct” | 论文 Table II |
| AirForesight | AerialVLN-S 的训练数据、观测视角、成功判定没有写；官方代码没有 S 配置 | 论文 p5-6；仓库 |
| LookasideVLN | 没有代码；“training-free”仍使用训练集轨迹建 landmark memory | 论文 p6 |
| FaB-Fly | 没有代码；sDTW 只统计成功 episode，和 SDTW 口径不同 | 论文 p5-6 |
| 全部 | 没有一篇评估 AerialVLN-S test；test 无公开标签；论文表的 771 与 HF 文件 770 不一致 | Agent A 版本审计 |

## 6. 结论与选型含义

### 6.1 近期代表性论文实际使用哪个版本

- 5 篇可核论文的主实验或补充实验都落在 **AerialVLN-S** 的 val_seen 或 val_unseen，没有一篇把原始 AerialVLN 作为主 benchmark。
- 原始 AerialVLN 只出现在 AeroAct 的跨数据集 Table IV：训练在 S，直接在原始 AerialVLN val-unseen 上测，不微调。
- 没有一篇使用 test。AerialVLN-S test 无 goals/actions，无法在线算 SR；论文表的 test 数字是数据集统计，不是模型结果。
- AerialVLN-S-Verified 没有被这 5 篇明确采用。LightVLN 的步数疑点需要澄清；AeroAct 的 instruction 已确认是原始 S。

### 6.2 为什么用 S

- S 的场景更小、路径更短。ICCV 2023 原文说平均路径长度减少 51.5%，短场景里目标有时在起点可见；AeroAct 只重述了 17 个 compact scenes，没有重复 51.5% 这个数。
- 对单目 RGB、8 帧历史、2B/8B VLM 来说，S 还能在 1 个 epoch、2 到 8 张 A100/H100 上训练和闭环评估；原始 AerialVLN 的 661.8m 平均路径对 RGB-only 智能体更难。
- S 的 val_seen 只有 333 集，评估成本低，适合频繁消融。代价是方差大，单次运行的 SR 小数点后一位不应被过度解读。
- 2026 年论文需要与 2023 到 2025 的 LAG/STMR/CityNavAgent/OpenFly 数字对齐，这些数字都在 S 上，形成了路径依赖。

### 6.3 对我们选型的含义

- 如果目标是“和 2026 年论文同表比较”，AerialVLN-S val_seen/val_unseen 是唯一有足够多公开数字的协议。原始 AerialVLN 只适合做跨数据集泛化，不适合做主表。
- 如果目标是“真实部署”，S 的短路径和目标可见性会高估能力。需要另外报告原始 AerialVLN 或自采数据，并把 20m 判定、海拔、STOP 语义写清。
- 如果目标是“多任务”，AeroAct 是唯一同时给出外部 VQA 与域内轨迹摘要的公开设计，但它的权重实现在发布代码中失效，数据也只 released demo。复现应先修 collator 和权重，再谈消融。
- 如果目标是“RGB-only SOTA 对比”，在我们核对的论文里，LightVLN 是同 split 最强的单目 RGB 参照（25.83 SR），但它没有代码和 unseen；LookasideVLN/FaB-Fly 的更高 SR 不能算作单目在线 RGB 的能力。
- 如果目标是“公平比较”，至少要把输入列写全：单目/多视角、RGB/深度/全景、是否有里程计、是否有环境先验记忆、是否 zero-shot、成功判定是 2D 还是 3D、SDTW 是否只统计成功样本。

### 6.4 版本选择的取舍

| 选项 | 优点 | 风险 |
|---|---|---|
| AerialVLN-S 原始版 | 2026 论文最常用；AeroAct instruction 已核对；333/531 规模小，评估快 | val_seen 只有 333 集，方差大；S val_unseen 含 354 条原始 test episode，S test 含 552 条原始 test + 217 条原始 val_unseen，跨版本使用会泄漏 |
| AerialVLN-S-Verified | 修了指令噪声和异常动作；适合训练质量研究 | 指令/动作被大量修改，和 2026 论文数字不可比；AeroAct 没用它 |
| 原始 AerialVLN | 路径长、场景大，更接近真实；有跨数据集价值 | 2026 论文主表不用；RGB-only 难度高；成功判定仍是 20m |
| 自采/GeoECPT | 可控、可部署、可加深度/位姿 | 不能和公开论文直接比；需要另建协议 |

泄漏提醒（来自 Agent A 的版本审计）：

- AerialVLN-S val_unseen 含 354 条原始 test episode。
- AerialVLN-S test 含 552 条原始 test episode + 217 条原始 val_unseen。
- 若用原始 test 做任何预训练、模型选择或超参选择，再评 S val_unseen，会构成跨版本泄漏。当前 5 篇论文都没有说明是否碰过原始 test。

## 7. 未解决问题

1. AeroAct 的完整 `train_merged_triple.json` 未发布，只有 7 条 demo；完整轨迹摘要只有 1 个 episode。无法复现 10,113 条训练数据的真实采样分布。
2. `train_episodes2idx_merge.json` 缺 97 个 episode，其中 6 个 all-STOP；缺失原因、是否影响训练分布，论文和代码都没有说明。
3. AeroAct 的 `sample_weight` 在 collator 中被丢弃，λ_sp/λ_tr 和动作频率重加权实际不生效。需要作者确认主表是否用了另一版代码。
4. `scripts/zero3.json` 缺失，`eval.py` 依赖的 `args.dataset`/`args.inference_sample_temperature` 在捆绑 `param.py` 中不存在，包名 `AirVLN.src` 与 `AirVLN_src` 不一致。发布代码不是开箱可跑状态。
5. 评估数据版本没有 pin。`env.py` 读取用户放置的 `AirVLN-Dataset/data/aerialvln-s/{split}.json`，无法知道跑的是 S 还是 S-Verified。
6. 成功判定只用 x/y 水平距离，论文写 20m，未说明海拔。若换成 3D 20m，NE/SR 会变。
7. `eval.py` 有连续 40 次相同动作/30 次转向强制 STOP 的干预，论文未报告。该规则可能改变 SR 和终止位置。
8. LightVLN 的 1,157,437 训练步数与 AerialVLN-S-Verified 完全一致，但论文自称 original release；没有代码，无法核对。
9. AirForesight 的 AerialVLN-S 训练/观测协议缺失，官方代码没有 S 配置，Table 2 不可复现。
10. LookasideVLN 与 FaB-Fly 没有官方代码；两者的环境先验记忆使“在线 RGB-only”比较失真。
11. 所有论文都不评估 test；AerialVLN-S test 无标签，论文表 771 与 HF 文件 770 不一致。公开结果全部是 val，不能称为 test 泛化。
12. 没有一篇论文报告真实飞行中的传感器频率、控制延迟、STOP 误触发率。AeroAct 只报单步 0.7s/A100；LightVLN 有 HIL 的 11.13 Hz 端到端更新，但不是真实飞行。两者和真实无人机部署都还有距离。

## 附录 A：AeroAct 证据索引

| 内容 | 位置 |
|---|---|
| 20m 成功判定、8 动作、步长 | 论文 p4，Sec. III-A |
| 动作合并、keyframe 选择 | 论文 p4，Sec. III-B |
| STC、公式 (1)(2)(3)、prompt 接口 | 论文 p5-6，Sec. III-C，Fig. 4/5 |
| 损失公式 (6)(7) | 论文 p6，Sec. III-D |
| 数据 curation、Table I | 论文 p6-7，Sec. III-E |
| 训练细节、λ_sp=1.0、λ_tr=0.5 | 论文 p7 |
| AerialVLN-S 10,113/333/531 | 论文 p7，Sec. IV-A |
| Table II 主结果 | 论文 p8 |
| Table III OpenFly-S | 论文 p9 |
| Table IV 跨数据集 | 论文 p9 |
| Table V 效率 | 论文 p11 |
| Table VI 辅助任务消融 | 论文 p11 |
| Table VII 历史策略 | 论文 p12 |
| Table VIII AM/KS/LR | 论文 p12 |
| Table IX merge step | 论文 p12-13 |
| Table X failure case | 论文 p13 |
| 附录 A-A 动作解析 | 论文 p13 |
| 附录 A-B 轨迹标注 | 论文 p13-14，Table XI |
| Table XIII 多 seed | 论文 p14 |

## 附录 B：AeroAct 代码索引

| 内容 | 文件:行号 |
|---|---|
| 训练超参、8 帧、merge、history=0 | `script/train_aerialvln.sh:4-11` |
| 8B 模型、zero3、batch、lr | `script/train_aerialvln.sh:21-47` |
| 全参数微调 | `script/train_aerialvln.sh:58-60` |
| instruction/weight/merge 路径 | `llava/data/dataset.py:2316-2327` |
| stop 标签替换 | `llava/data/dataset.py:2401-2402` |
| 帧路径与 keyframe | `llava/data/dataset.py:2404-2410` |
| prompt 构造 | `llava/data/dataset.py:2420-2427` |
| 动作频率权重 | `llava/data/dataset.py:2396-2399` |
| 辅助任务 0.3 权重 | `llava/data/dataset.py:2584,2665` |
| collator 丢弃 sample_weight | `llava/data/dataset.py:2758-2761` |
| 加权 CE 实现 | `llava/model/loss.py:11-38` |
| 模型调用加权 CE | `llava/model/language_model/llava_llama.py:187-192` |
| 数据集注册 | `llava/data/datasets_mixture.py:59-113` |
| STC 2B/8B 注释 | `llava/model/llava_arch.py:232` |
| 投影器实现 | `llava/model/multimodal_projector/base_projector.py:136-152` |
| 帧采样 | `llava/mm_utils.py:31-54` |
| 图像预处理 | `llava/mm_utils.py:338-383` |
| 动作解析 | `eval.py:54-98` |
| depth 别名 | `eval.py:107` |
| 历史采样 | `eval.py:143-147` |
| conv_mode 选择 | `eval.py:244-247` |
| 强制 STOP | `eval.py:315-316,363-372` |
| 数据路径 | `AirVLN/src/vlnce_src/env.py:42` |
| 成功判定、2D 距离 | `AirVLN/src/vlnce_src/env.py:450-466` |
| OSR、SDTW | `AirVLN/src/vlnce_src/env.py:501-528` |
| 20m 常量 | `AirVLN/utils/env_utils.py:29` |
| 本地路径/包名问题 | `AirVLN/src/vlnce_src/env.py:18,21`；`AirVLN/utils/env_utils.py:9-12` |
