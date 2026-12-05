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

## 更新 2026-12-05 09:30

### 做了什么

- 独立复核 Agent G2 完成 10 项复核，输出 `INDEPENDENT_REVIEW.md`（99 行，9 项 Verified，1 项 Missing evidence）。
- 按复核清单修复：
  - `AERIALVLN_VERSION_AUDIT.md` 限定 `all_present_files_match_hf_tree` 只覆盖 5 个数据文件，记录 README.md/.gitattributes 与 manifest 的差异。
  - 新增 `EVIDENCE/scripts/geoecpt_clean_frames.py` 与 `EVIDENCE/json/geoecpt_clean_frames.json`，机器可读给出 S train 792 traj / 1,853 ep / 90,082 frames。
  - `expert_stop_geometry.json` 增加 `val_seen_path_unseen_reference_path=11`。
  - `MULTITASK_SUPERVISION_DESIGN.md` 标注 S-Verified 305/332 为派生值。
  - `EVALUATION_PROTOCOL.md` 改写“不喊 STOP 通常仍为 0”的措辞，明确碰撞/超步例外。
- 推送分支并核验远端：`git ls-remote` 返回 `fe7dd26`；GitHub contents API 能读到 `HANDOVER.md`、`INDEPENDENT_REVIEW.md`、`EVIDENCE/json/geoecpt_clean_frames.json`。

### 没做什么

- 没有重跑 90,082 帧的逐帧渲染验证；该数字来自 NPZ 的 `T_actions` 与 clean 轨迹清单求和。
- 没有修复复核建议中的“补 requirements.txt/run_all.sh”；本轮脚本可单独运行，依赖说明写在 `EVIDENCE/README.md`。
- 没有在提交前重新跑全部 13 个脚本；只重跑了 `expert_stop_geometry.py` 与新增的 `geoecpt_clean_frames.py`，其余脚本输出沿用本轮已落盘 JSON。
- 没有把 `INDEPENDENT_REVIEW.md` 的 10 项结论再人工逐条复核一遍；主 Agent 只按复核清单修复了明确项。

### 验证到哪一步

| 项 | 结果 |
| --- | --- |
| 独立复核 | 完成：10 项，9 Verified，1 Missing evidence（90,082 帧缺字段） |
| 90,082 帧字段 | 已补：`geoecpt_clean_frames.json.by_split.train.frames=90082` |
| 11 条 path-unseen | 已补：`expert_stop_geometry.json.s_split_overlap.val_seen_path_unseen_reference_path=11` |
| 推送 | 通过：`fe4fa44..fe7dd26` 到 `origin/research/aerialvln-next-generation-20261205` |
| 远端 HANDOVER | 通过：GitHub contents API 返回 23,155 B |
| 远端 INDEPENDENT_REVIEW | 通过：GitHub contents API 返回 13,108 B |
| 远端 geoecpt_clean_frames.json | 通过：GitHub contents API 返回 76,575 B |

### 风险与遗留

- 复核时文档被并发修改，复核报告的行号以 09:27 快照为准；修复后的行号可能偏移。
- 90,082 帧是 `T_actions` 求和，不是实际 JPEG 文件字节计数；若 NPZ 帧与 action 长度不一致，需以 `geoecpt_metadata_audit.json.n_meta_len_mismatch=0` 为前提。
- 复核建议的 `requirements.txt`/`run_all.sh` 未补；下一轮若要外部一键复现，需要补依赖清单。

## 更新 2026-12-05 09:43

### 做了什么

- 新增 `EVIDENCE/scripts/convert_alvln.py`，按 `UNIFIED_DATA_SCHEMA.md` 把 AerialVLN-S 转成统一 episode 记录；支持 `--manifest`、`--sample`、可选 `--out-jsonl` 与 `--max-episodes`。
- 在 S 全量上跑通：train 10,113 / val_seen 333 / val_unseen 531 / test 770，`status=pass`，0 个硬错误。
- 输出 `EVIDENCE/json/unified_schema_manifest.json` 与 `EVIDENCE/samples/unified_episode_sample.json`；manifest 含动作分布、长度分位、质量标记与 split 重叠。
- 新增 `EVIDENCE/scripts/test_convert_alvln.py`，用合成数据覆盖非法动作与跨 split 重复 episode_id；测试通过。
- 更新 `UNIFIED_DATA_SCHEMA.md` 的实现状态、`EVIDENCE/README.md` 的复现命令、`README.md` 的证据索引与 `HANDOVER.md` 的完成清单。

### 没做什么

- 没有把完整 JSONL 提交进仓库；10k episode/1.17M 步的标注表只用于本地转换，避免仓库膨胀。
- 没有对 test 逐样本生成训练记录；test 只做计数与标签不可用标记。
- 没有渲染 RGB，也没有把转换结果接入训练；本轮只到格式与校验。
- 没有对原始 AerialVLN 做全量转换；只做了 50 episode 的 smoke，验证 fallback 路径。

### 验证到哪一步

| 项 | 结果 |
| --- | --- |
| S 全量转换 | 通过：status=pass，hard_errors=[] |
| S 计数 | train 10,113 / val_seen 333 / val_unseen 531 / test 770 |
| 质量标记 | train 6 stop-only/短轨迹；val_seen 321 path overlap、305 trajectory overlap；val_unseen 354 original test overlap |
| JSONL smoke | 通过：max-episodes 5 时 20 行（4 split × 5） |
| 合成测试 | 通过：`test_convert_alvln: OK` |
| 原始 AerialVLN smoke | 通过：50 episode/split，status=pass（这批前 50 条无非法动作） |

### 风险与遗留

- 转换器把 `short_trajectory` 定义为 `<3` 步；S train 的 6 条与 stop-only 重合，是否与 stop-only 重复计数需要下一轮统一。
- `quality.original_test_overlap` 对 S test 也标 552 条；test 不做训练，只作审计字段。
- `source.revision` 对 S 硬编码；换 S-Verified 时需要改参数或扩展数据源表。

## 更新 2026-12-05 09:50

### 做了什么

- 新增 `tools/eval_metrics.py`：官方风格 SR/OSR/NE/nDTW/SDTW 评分器，另列 paper-stop 与 deployment 两种诊断口径；缺失预测按失败计入分母，并单独给 `sr_scored`。
- 新增 `tools/rollout_harness.py`：mock 三维点世界 + random/forward/oracle 策略，验证 reset→8 动作 step→终止→预测记录→指标评分链路。
- 新增 `tools/test_eval_metrics.py`、`tools/test_rollout_harness.py`：覆盖完美轨迹、远停、碰撞、超时、缺失预测、oracle 成功与 forward 不主动 STOP。
- 新增 `tools/README.md`：明确 mock 不是 AerialVLN benchmark，oracle 使用目标坐标、只是诊断上界。
- 更新 `README.md` 文档索引与 `HANDOVER.md` 完成清单。

### 没做什么

- 没有接 Unreal/AirSim、3DGS 或 CF-SITL；mock 只验证接口与指标，不含 RGB、深度、碰撞网格、风扰。
- 没有训练任何策略；oracle 是诊断上界，不是模型结果。
- 没有把 mock SR 写成 AerialVLN 或 AeroAct 对比数字。
- 没有对真实预测文件跑评分；S val 的预测还不存在。

### 验证到哪一步

| 项 | 结果 |
| --- | --- |
| `test_eval_metrics.py` | 通过：完美/远停/碰撞/超时/缺失预测 |
| `test_rollout_harness.py` | 通过：oracle 成功、forward 不 STOP、random 形状一致 |
| `test_convert_alvln.py` | 通过：非法动作与重复 ID |
| mock oracle 5 集 | SR 1.0、OSR 1.0、NE 1.32 m（仅诊断，不是 benchmark） |
| mock forward 3 集 | SR 0.333、OSR 0.667（超时/碰撞口径演示，不是模型结果） |

### 风险与遗留

- 官方 eval 的 maxAction 时序有边界歧义：本 mock 把达到 max_steps 视为 ended；接真实 AirVLN 时要按 `env.py` 的实际循环确认 `is_end` 是否被置真。
- 评分器把 `positions` 视为动作后位姿；若未来适配器给的是动作前状态，需要显式转换，不能用同一份预测直接评分。
- nDTW 是精确 DTW，长轨迹会慢；S val_unseen 531 集可接受，全量 test 不建议在纯 Python 里跑。

## 更新 2026-12-05 10:05

### 做了什么

- 检查 25 个 AirVLN Unreal 场景；运行时 `airvln-runtime-ubuntu/ENVs` 原本缺 `[6,7,9,13,15,18,21,24]` 8 个软链，已补齐到 25 个。
- 新建 AirSim venv `/root/rivermind-data/uav_rgb/envs/airvln-adapter`，安装 `airsim==1.7.0`、`msgpack-rpc-python`、`msgpack==0.6.2`；未 pin msgpack 0.6.2 时 `confirmConnection` 会因 `encoding` 参数失败。
- 新增 `tools/airvln_adapter.py` 与 `tools/test_airvln_adapter.py`：dry-run/AirSim 双后端，replay/random/oracle 三种策略。
- 修正 MOVE_LEFT/MOVE_RIGHT 的横向符号；修正后 S val_seen 333 集与 val_unseen 531 集 expert replay 均为 SR 1.0、OSR 1.0、NE 0、nDTW 1.0、SDTW 1.0。
- 新增 `tools/AIRVLN_ADAPTER.md`，记录启动命令、环境依赖与本机阻塞证据。
- 更新 `tools/README.md`、`README.md`、`HANDOVER.md`。

### 没做什么

- 没有产出真实 AirSim RGB 或官方闭环结果。本机 UE4 无法启动：root 被拒绝；ubuntu + Xvfb + Vulkan 段错误；ubuntu + Xvfb + OpenGL 挂起；无 Xvfb + Vulkan 段错误。
- 没有修改 AirVLN 原始代码或数据；只新增运行时软链和 AirSim venv。
- 没有把 dry-run replay SR 1.0 当成模型成功率；它只证明标注、动作步长与评分器对齐。
- 没有接 depth 或官方碰撞阈值；AirSim 后端的 collision 用 `simGetCollisionInfo`，与官方深度阈值不同。
- 没有在 test 上运行；test 无 goals/actions。

### 验证到哪一步

| 项 | 结果 |
| --- | --- |
| 运行时 env 软链 | 25/25 存在 |
| `test_airvln_adapter.py` | 通过：符号、yaw、replay 到 goal、oracle 停止 |
| dry-run replay val_seen 333 | SR 1.0 / OSR 1.0 / NE 0 / nDTW 1.0 / SDTW 1.0 |
| dry-run replay val_unseen 531 | SR 1.0 / OSR 1.0 / NE 0 / nDTW 1.0 / SDTW 1.0 |
| AirSim 真实启动 | 失败：本机无可用 NVIDIA GL/Vulkan 用户态库；日志见 `/home/ubuntu/airvln-smoke/*.log` |
| AirSim 客户端 | 可 import/confirm 路径走到连接拒绝；场景未监听 41451 |

### 风险与遗留

- 在可用 GPU/GL 主机上仍需确认 UE4 版本、Vulkan/OpenGL 后端、场景加载时间与 `ApiServerPort`；本机只验证了失败模式。
- AirSim 适配器直接 set pose，不经过官方 `AirVLNENV` 的 batch/场景管理；正式 benchmark 应与官方代码对齐。
- `simGetCollisionInfo` 与官方 depth threshold 不是同一碰撞口径，正式结果必须注明。
- 需要下一步在可用主机上跑 random/oracle 的真实 RGB 闭环，确认 224×224/FOV 90/时间戳，再把模型接进来。

## 更新 2026-12-05 10:15

### 做了什么

- 按用户要求实际启动 env_1 三次，均未到 AirSim 端口：
  - Xvfb + llvmpipe + OpenGL 4.5/GLSL 450 + `-windowed -ResX=1024 -ResY=768`：3 分 25 秒不监听 41451。
  - 同上加 `-nocrashreporter -noexceptionhandler -nosplash -ForceRes`：120 秒不监听 41451。
  - 检查线程：主进程 26 线程、等待子进程；子进程单线程 poll，CPU <1%，RSS 约 40 MB。
- 用 `glxinfo -B` 确认 Xvfb 下 llvmpipe 支持 OpenGL core 4.5；说明不是 GL 版本过低。
- 结束后按 PGID 杀掉所有 AirVLN 进程，确认无残留；没有产生 AirSim RGB 或分数。

### 没做什么

- 没有继续等待更长时间；两次 2–3 分钟无端口、CPU 近 0，判断为启动挂起而不是慢加载。
- 没有修改 UE4 二进制或安装新的 GL 驱动；本机 NVIDIA GL/Vulkan 用户态库是 0 字节，安装驱动超出本轮范围。
- 没有用 mock 结果冒充真实 AirSim 结果。

### 验证到哪一步

| 项 | 结果 |
| --- | --- |
| llvmpipe OpenGL | glxinfo 报 core 4.5，满足 UE4 4.27 的版本要求 |
| env_1 启动 | 到 `Drone_1`/`Resizing viewport` 后挂起或段错误，未监听 41451 |
| AirSim 连接 | 未发生，因为端口未开 |
| 进程清理 | 完成，`pgrep AirVLN` 为空 |

### 风险与遗留

- 本机无法完成真实 AirVLN 闭环；需要换到有可用 NVIDIA GL/Vulkan 用户态库的宿主，或由平台方修复 `/usr/lib/.../libGLX_nvidia.so.*` 与 `/etc/vulkan/icd.d/nvidia_icd.json`。
- 在有 GL 的宿主上，先跑 `tools/airvln_adapter.py --backend airsim --policy random --episodes 1`，确认 224×224/FOV 90/时间戳，再接模型。
