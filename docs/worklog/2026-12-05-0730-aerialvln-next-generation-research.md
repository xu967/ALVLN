# AerialVLN 下一阶段：数据选型、监督设计与架构预研

- 时间：2026-12-05 07:30
- 范围：`research/aerialvln_next_generation/`；AerialVLN/AerialVLN-S/Verified 注解、GeoECPT compact、AeroAct 与 2026 论文、现有 CF-SITL/3DGS 评估代码
- 结论：完成研究交付与机器可读证据；未训练、未闭环、未改原始数据

## 做了什么

- 建立独立 worktree，分支 `research/aerialvln-next-generation-20261205`，避免动主工作树中未提交的 `direct_*` 残片。
- 下载 AerialVLN-S、AerialVLN-Verified、AerialVLN-S-Verified 的 12 个 JSON 到研究缓存，逐个计算 sha256，与 HF 文件树/manifest 对齐。
- 复核本地原始 AerialVLN 四文件的大小、sha256、git blob，确认是 ICCV 2023 原版，不是 S 或 Verified。
- 编写并运行版本统计、path 去重、S 重排、异常动作、STOP 几何、GeoECPT 元数据/对齐/位姿动作/STOP/图像深度/S 覆盖等只读脚本，输出到 `EVIDENCE/json/`。
- 独立复核 AeroAct 的 `train_episode2instruction.json` 与官方 S train：10,113/10,113 instruction 一致；核对动作合并/keyframe 规则、97 个 merge index 缺失、sample_weight 不生效等复现问题。
- 调研 AirForesight、LightVLN、LookasideVLN、FaB-Fly 的论文与可获得的代码，逐篇标数据版本、输入、架构、多任务、指标与可复现性。
- 撰写 `AERIALVLN_VERSION_AUDIT.md`、`PAPER_BENCHMARK_COMPARISON.md`、`GEOECPT_REUSE_AUDIT.md`、`UNIFIED_DATA_SCHEMA.md`、`MULTITASK_SUPERVISION_DESIGN.md`、`STOP_LABEL_ANALYSIS.md`、`ARCHITECTURE_CANDIDATES.md`、`EVALUATION_PROTOCOL.md`、`SOURCE_REFERENCES.md`、`README.md`、`HANDOVER.md`。
- 对交付文档做交叉核对，修正 S val_seen 的 305/333 与 321/333 口径、reference_path 的 6 维布局、STOP 是否必要条件的表述、AeroAct arXiv 版本等。

## 没做什么

- 没有训练、微调、推理或闭环仿真；没有验证新架构的实际 SR。
- 没有渲染 AerialVLN-S 的 RGB 帧，也没有复现 AeroAct 的公开指标。
  - 原因：AeroAct 不发布完整帧，官方 simulator 需要 25 个 Unreal 环境；本轮边界是数据/论文/架构预研。
- 没有解决 AerialVLN-S test 770 与论文 771 的差异。
  - 原因：官方 test 无 goals/actions/reference_path，本地只能做聚合计数；需要作者或评测服务器确认。
- 没有解决 S val_seen 与 train 的路径重叠。
  - 原因：这是官方 S split 的属性；本轮只量化并给出内部 dev 方案，不擅自改 benchmark。
- 没有验证 Verified/S-Verified 改写后的 goal/path 在 simulator 中可执行。
  - 原因：需要启动官方 Unreal/AirSim，超出本轮只读边界。
- 没有逐帧审计 `dagger_m15_strat20`；只做 summary/index 级检查。
  - 原因：本轮 GeoECPT 主体是 compact；DAgger 只作为失败 STOP 负例的候选来源，需下一轮单独审计。
- 没有验证 AerialVLN 原始许可与 HF 镜像 Apache-2.0 的最终合规结论。
  - 原因：需要法务/作者确认，不能在研究文档里替代许可判断。
- 没有运行 8→4 动作映射的部署实验。
  - 原因：需要 CF-SITL/3DGS 闭环与固件在环，本轮只给映射设计与风险。

## 待确认

- 主版本是否冻结为 AerialVLN-S；部署训练是否改用 Verified/S-Verified。
- 是否接受 S val_seen 的 96.4% 路径重叠，还是另建 path-disjoint dev。
- GeoECPT 是只做原始 AerialVLN 预训练，还是取 792 条/90,082 帧做 S 小规模预训练；是否为 S 重渲染 1.17M 步。
- STOP 是否维持“专家末帧 + 20 m”主标签，还是增加目标可见/进入目标区域/语义完成条件。
- 是否批准方案 A 作为第一实现，B 作为第二臂，AeroAct 式 VLM 只作参照。
- 是否为 AerialVLN-S 建立官方 simulator 渲染与闭环 harness，预算与时间。

## 验证到哪一步

| 项 | 结果 |
| --- | --- |
| 本地原始 AerialVLN 哈希 | 通过：train/val_seen/val_unseen 的 sha256 与 HF LFS 一致；test/train_vocab 的 git blob 与 HF 文件树一致 |
| 四版本 JSON 下载与哈希 | 通过：12 个文件逐个匹配 HF 文件树/manifest |
| 版本计数/动作/异常 | 通过：脚本输出 `EVIDENCE/json/version_audit.json` |
| S episode 重排/泄漏 | 通过：`EVIDENCE/json/version_audit.json`、`expert_stop_geometry.json` |
| GeoECPT 元数据/对齐 | 通过：1,886 traj、384,722 frames、4,104 episodes、0 缺失、动作一致率 1.0 |
| GeoECPT 位姿-动作 | 通过：post 假设 100%，前进 5 m、升降 2 m、转向 15° |
| GeoECPT 图像/深度抽样 | 通过：250 帧 224×224 RGB 解码 0 错误；深度 64×64 uint16，饱和 35.5% |
| GeoECPT STOP | 通过：1,886/1,886 末动作 0、终点距 goal ≤7.9e-5 m；但这是构造性的 |
| AeroAct 版本 | 通过：10,113/10,113 instruction 与官方 S train 一致；merge index 10,016/10,113 |
| 2026 论文 arXiv 标题 | 通过：4 个 arXiv ID 的标题与文档一致 |
| 官方评估代码 | 静态核对：20 m、8 动作、maxAction 500、SR/OSR/NE/SDTW；未启动仿真 |
| 新架构训练/闭环 | 未跑：本轮不做训练；无 SR 结果 |
| AeroAct 指标复现 | 未跑：无完整发布数据/权重，脚本也不完整 |

## 风险与遗留

- AerialVLN-S 的 RGB 渲染协议未固定，分辨率/FOV/帧时序不一致会让所有 SR 不可比。
- S val_seen 与 train 路径高度重叠，不能当未见路径泛化；S val_unseen 含原始 test 标签，存在跨版本泄漏风险。
- 官方成功条件代码是 `is_end` + XY ≤20 m，碰撞/超步也可终止；与论文“agent stops”不完全一致。
- STOP 正例只有末帧，且终点与 goal 构造性重合；没有远处 STOP、目标可见性、语义完成标签。
- GeoECPT 是 20% 原始 AerialVLN 样本，不是 S；clean S-train 只有 90,082 帧，不能支撑 S 全量训练。
- AeroAct 发布数据只有 demo；sample_weight 被 collator 丢弃，论文 λ 与代码不一致。
- 8→4 动作映射会丢掉约 24.9% 专家动作，部署成功率与公开 SR 的转换关系未知。
