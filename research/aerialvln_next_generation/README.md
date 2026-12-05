# AerialVLN 下一阶段研究：数据选型、统一标准与新架构准备

- 日期：2026-12-05
- 分支：`research/aerialvln-next-generation-20261205`（基于 `origin/main` `49393fb`）
- 性质：只读数据核查、官方论文/源码调研、技术可行性分析、候选架构设计
- 边界：没有训练模型、没有覆盖既有实验、没有大规模下载、没有用封存 test 调参、没有修改原始数据

## 0. 一页结论

1. **服务器现有的是原始 AerialVLN（ICCV 2023），不是 AerialVLN-S，也不是 Verified。** 四个注解文件的大小、sha256、git blob 与 HF `LeonMiao/AerialVLN` revision `07e42576...` 逐项一致。详见 `AERIALVLN_VERSION_AUDIT.md`。
2. **近期代表性论文使用 AerialVLN-S。** AeroAct（TCSVT 2026）代码中的 `train_episode2instruction.json` 与官方 S train 的 10,113 条 instruction 逐条一致；AirForesight、LightVLN、LookasideVLN、FaB-Fly 也报告 S 的 val_seen 或 val_unseen 结果，指标完整度不同。详见 `PAPER_BENCHMARK_COMPARISON.md`。
3. **最值得作为主训练/评估版本的是 AerialVLN-S。** 17 个小场景、10,113 训练指令、中位 106 步、与近期论文可比；代价是它把原始 episode 重新划分，S val_seen 与 S train 有 293 个相同 `trajectory_id`，333 条 val_seen 中 305 条在共享 trajectory 上、321 条在 train 也有的 path 上，只有 27 条 path-unseen 轨迹；S val_unseen 含 354 条原始 test episode。使用前必须固定 split 与污染规则。
4. **GeoECPT 的 384,722 帧与 AerialVLN 对齐良好，但不能原样当 S 的训练集。** 1,886 条轨迹全部能按 `trajectory_id` 关联到原始 episode；动作逐元素一致率 1.0；`poses[t]` 是动作前状态。只有 883 条轨迹的全部 episode 落在 S 内，971 条完全不在 S；可无泄漏用于 S train 的 clean 子集是 792 条轨迹/90,082 帧，S val_seen 与 train 的轨迹重叠会带进泄漏。详见 `GEOECPT_REUSE_AUDIT.md`。
5. **统一数据体系下可靠可得的监督是动作、终止 STOP、几何进度/子目标；不可靠的是地标框、指令片段、目标可见性。** 不能用整句指令配轨迹所有帧做 CLIP 正样本。详见 `MULTITASK_SUPERVISION_DESIGN.md`。
6. **STOP 在官方注解里是“专家末帧动作”，不是“任务完成”标签。** 所有专家轨迹终点到 goal 的几何距离都是 0，因此末帧 STOP 必然满足 20 m；它不能提供“停在 20 m 外”的难负样本，也没有目标可见性证据。详见 `STOP_LABEL_ANALYSIS.md`。
7. **架构首选方案 A（CLIP + 因果时序 Transformer），方案 B（长短期记忆 + 分层）作为第二臂，AeroAct 式 VLM 作为参照臂。** 现有 DirectVLN 的 16 帧零初态训练与整集推理不一致；S 的中位 106 步、90 分位 193 步要求更长的因果上下文。详见 `ARCHITECTURE_CANDIDATES.md`。
8. **公开 benchmark 与真机部署必须两套协议。** 公开用 8 动作、20 m、官方 split；部署用四动作/STOP 意图、物理安全、延迟与风扰。官方成功要求 `is_end` 且 XY 距离 ≤20 m，碰撞也会置 `is_end`，不能把离线准确率或回放成功率当闭环 SR。详见 `EVALUATION_PROTOCOL.md`。
9. **现有模型不读指令，闭环单次运行不可复现。** 固定帧配对指令下只有 1.07% 的逐帧动作改变；真实 AirSim 同指令重跑 24/29 集动作不同，首帧像素在同一位姿下也不一致。单次闭环 SR 不能用于比较条件。详见 `tools/OFFLINE_BASELINE.md` 第 9 节与 `tools/AIRVLN_ADAPTER.md` 第 6 节。
10. **动作改变率衡量的是文本敏感性，不是目标条件化。** 同场景随机指令造成的改变率与配对指令相当：v1 8.44% 对 7.44%，token-nocf 19.69% 对 21.84%，v4-aligned 33.75% 对 30.02%。反事实动作监督把改变率推到 20%–30%，但随机指令一样能推高，说明模型响应的是“文本变了”，不是“目标变了”。token 文本把 val_seen 从 0.4893 提到 0.5048、val_unseen 从 0.4151 提到 0.4374，这个准确率提升成立。详见 `tools/OFFLINE_BASELINE.md` 第 10、11 节。
11. **文本编码器是主要瓶颈。** 4,049 对同起点不同轨迹指令，文本余弦与目标距离的 Pearson -0.0216；同起点多目标单元的最近邻检索，随机 28.8%、原始 CLIP 32.3%、微调文本最后一层后 46.8%。用适配特征训练策略（v6）后，同场景随机指令造成的改变仍高于配对指令，渲染帧准确率 0.25–0.31，低于池化 v1 的 0.36；文本侧的检索提升不迁移到 8 动作策略。详见 `tools/OFFLINE_BASELINE.md` 第 12 节。
12. **四线对照确认问题在目标条件化与 STOP，不在离线单步准确率。** A 线固定帧五条件、B 线 STOP 阈值扫描与闭环、C 线四臂多任务消融、D 线一轮 DAgger 的完整结果在仓库 `experiments/alvln-next-gen-20261205-{A,B,C,D}/`。要点：V1 true/empty/random 朝向率 0.277/0.258/0.256，partner/opposite 更低；STOP 头离线 AUC 0.81–0.86，阈值 0.01 在闭环里让 V1 全部提前停止、SR 0；C3（动作 + 进度）SR 11.5%，但只比 C1 多 2 条 episode；D 线把 NE 从 61.1 m 降到 50.0 m，却把 SR 从 4.6% 降到 0，正确 STOP 降到 0。

## 1. 文档索引

| 文件 | 内容 | 主要证据 |
|---|---|---|
| `HANDOVER.md` | 面向网页端 AI 的综合交接，直接回答八个问题 | 全部文档与 EVIDENCE |
| `AERIALVLN_VERSION_AUDIT.md` | 四个版本的规模、哈希、split、异常、继承关系、选型建议 | 本地 JSON、HF manifest、ICCV 论文 |
| `PAPER_BENCHMARK_COMPARISON.md` | AeroAct 与 4 篇 2026 论文的数据、输入、架构、多任务、指标 | 官方 PDF、代码 commit、配置文件 |
| `GEOECPT_REUSE_AUDIT.md` | 1,886 条轨迹/384,722 帧的质量、对齐、STOP、泄漏、复用结论 | NPZ 全量元数据、抽样图像/深度、原始 episode |
| `UNIFIED_DATA_SCHEMA.md` | 候选统一数据标准（episode/path/frame、8 动作、监督字段、泄漏规则） | 官方字段与动作定义 |
| `MULTITASK_SUPERVISION_DESIGN.md` | 同一数据体系下的动作、语言、记忆、STOP 监督与损失设计 | AerialVLN-S 统计、论文对照 |
| `STOP_LABEL_ANALYSIS.md` | 官方 STOP/成功定义、正负样本构造、可见性与难负样本 | 注解几何、官方评估代码 |
| `ARCHITECTURE_CANDIDATES.md` | 方案 A/B/C 的张量流、记忆、损失、资源、消融 | 现有 DirectVLN、AeroAct、S 长度统计 |
| `EVALUATION_PROTOCOL.md` | 官方/项目/真机三套环境与指标协议 | AirVLN 评估代码、项目 3DGS/CF-SITL |
| `SOURCE_REFERENCES.md` | 论文、数据、代码、哈希、commit、行号 | 原始来源 |
| `INDEPENDENT_REVIEW.md` | 独立复核的 10 项结论、冲突/缺口与修复状态 | 本轮证据与文档快照 |
| `tools/` | 官方指标评分器、mock 闭环 harness、AirVLN/AirSim 适配器、GeoECPT 真帧离线基线；`tools/README.md`、`tools/AIRVLN_ADAPTER.md`、`tools/OFFLINE_BASELINE.md` 说明口径、结果与阻塞 | 合成测试、dry-run 回放、CLIP 特征训练 |
| `EVIDENCE/` | 机器可读统计、检查脚本、字段说明；`EVIDENCE/README.md` 给复现顺序 | 本轮脚本输出 |

## 2. 建议阅读顺序

1. `HANDOVER.md`：先看结论与待决策项。
2. `AERIALVLN_VERSION_AUDIT.md` + `GEOECPT_REUSE_AUDIT.md`：确认手里有什么。
3. `PAPER_BENCHMARK_COMPARISON.md`：确认别人用什么、怎么评。
4. `UNIFIED_DATA_SCHEMA.md` + `MULTITASK_SUPERVISION_DESIGN.md` + `STOP_LABEL_ANALYSIS.md`：确认标签怎么建。
5. `ARCHITECTURE_CANDIDATES.md` + `EVALUATION_PROTOCOL.md`：确认模型怎么搭、怎么验。
6. `SOURCE_REFERENCES.md`：逐条追溯。

## 3. 证据与复现

机器可读结果在 `EVIDENCE/json/`：

| 文件 | 内容 |
|---|---|
| `version_audit.json` | 四版本每 split 计数、场景/轨迹/路径重叠、异常、S 重排矩阵、文件哈希 |
| `verified_deep_checks.json` | Verified 的 goal/路径/instruction/动作改写分类与示例 |
| `geoecpt_metadata_audit.json` | 1,886 NPZ 的帧数、动作词表、最后动作、重复 |
| `geoecpt_alignment_audit.json` | 与原始 episode 的关联、start diff、动作一致率、泄漏 |
| `geoecpt_pose_action_audit.json` | poses 动作前后假设检验、步长/转角复算 |
| `geoecpt_stop_audit.json` | 最后 STOP 与 goal 距离、短轨迹、异常终止 |
| `geoecpt_image_depth_audit.json` | 抽样 JPEG 解码、尺寸、相邻帧哈希、深度形状 |
| `geoecpt_s_variant_overlap.json` | GeoECPT 与 S 的 episode/trajectory/split 覆盖 |
| `geoecpt_clean_frames.json` | clean 归属到单一 S split 的轨迹/episode/帧数（S train 792 traj / 90,082 frames） |
| `expert_stop_geometry.json` | 专家终点距离、20 m 环带、S train/val_seen 的 trajectory/path 重叠 |
| `supervision_feasibility.json` | 动作/指令/STOP/记忆标签的可得性与统计 |
| `papers.json` | 论文清单、代码 commit、数据版本、未验证项 |
| `unified_schema_manifest.json` | S 转换后的计数、动作/长度分布、质量标记、split 重叠 |
| `samples/unified_episode_sample.json` | 一条 val_seen episode 的统一 schema 示例 |

脚本在 `EVIDENCE/scripts/`。所有脚本只读原始数据，输出写到 `EVIDENCE/`。复现时用绝对路径与 `python3 -I`，避免工作目录漂移。

## 4. 本轮没有做的事

- 没有微调 CLIP 或训练完整导航模型；只用冻结 CLIP 跑了离线动作基线（`tools/OFFLINE_BASELINE.md`）。
- 没有下载 35 GB 模拟器或全量 S 渲染帧；本地已有 25 个场景，已用真实 AirSim 跑专家回放与随机基线（`tools/AIRVLN_ADAPTER.md` 第 6 节）。
- 模型闭环只跑了 val_seen scene 3 的 29 集（首次 SR 0.0345，同指令重跑 0.0，差距来自渲染噪声），没有跑 val_unseen/test，也没有官方评测服务器分数；专家回放的 SR 1.0 是契约验证。
- 没有做重复采样来估计闭环噪声分布；指令反事实已在 scene 3 的 1,209 帧真实渲染帧上完成确定性配对，但没有跑这些 checkpoint 的闭环。
- 没有做 token 级文本、CLIP 微调或域适配；指令仍是 512 维池化向量。
- v2/v3 的 8 个配置全部按验证损失选模，`best.pt` 落在第 5–6 epoch；没有按验证准确率重新选模。
- 没有修改 `/root/rivermind-data/uav_rgb/downloads/AerialVLN`、`/root/rivermind-data/geoecpt_vln` 或现有 checkpoint。
- 没有把 `test.json` 的逐样本内容用于模型选择；只做聚合与字段存在性检查。
- 没有验证 AeroAct 的公开指标能否在本机复现；其发布数据只有 demo 规模，完整训练不可复现。
- 没有解决“AerialVLN-S 的官方 RGB 帧从哪里来、与 AeroAct 是否同渲染”的问题；这需要下一步用官方 simulator 渲染并核对 FOV/分辨率。
- 没有把八动作映射到四动作后的部署成功率做成实验；只给出映射层设计与风险。

## 5. 交付边界

- 本目录不包含原始数据、图像、视频、模型权重、凭据。
- 论文引用只放链接、页码/章节与必要短引文；不复制大段原文。
- 数据统计只放聚合值与匿名 episode_id；不放逐帧位姿明细。
- 所有结论区分 [Observed] 与 [Inferred]；推断不能当已验证事实使用。

## 6. 分支与提交

- 分支：`research/aerialvln-next-generation-20261205`
- 基线：`origin/main` `49393fb78de32d1b64affd49be2df74724d09a57`
- 研究内容提交：`1c1ca4c`；复核与提交号回填提交见 `git log`。远端链接在 `HANDOVER.md` 顶部。
