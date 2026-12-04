# 来源与版本依据

- 日期：2026-12-05
- 用途：本目录所有版本判断、论文引用、代码行号的来源清单
- 原则：优先官方论文 PDF、官方 GitHub 源码、官方数据发布页；第三方介绍只作线索，不作事实依据

## 1. 本地数据与哈希

### 1.1 原始 AerialVLN 注解

根：`/root/rivermind-data/uav_rgb/downloads/AerialVLN/`

| 文件 | 字节 | sha256 | 与官方对照 |
|---|---:|---|---|
| `train.json` | 303,722,815 | `1135f75e632a0b01da4de7baf3836cf6bf382887d223cfec92fbf6b164bb6482` | 与 HF manifest `lfs_sha256` 一致 |
| `val_seen.json` | 37,588,493 | `183f8ceadb0dc90188a95d2ddf1f4701e55e1b496be91a4539d8562582f107d6` | 与 HF manifest `lfs_sha256` 一致 |
| `val_unseen.json` | 48,982,587 | `717bc0c6f3ebef3086d95cb8ecd1c27102823b02ba889112c3bff7dd5887217f` | 与 HF manifest `lfs_sha256` 一致 |
| `test.json` | 3,548,819 | `703916b1b75225fafcc1cae7a81f386e4f6e1b21c410df1b60bed46185c4f02a` | git blob `454eb32e0669d291f131a7687918f2b4f2ecb33c` 与 manifest 一致 |
| `train_vocab.txt` | 89,101 | 未本轮复算 | 与 HF 文件树大小一致 |
| `manifest.json` | 2,055 | 未复算 | 记录镜像 revision 与 LFS 哈希 |

哈希命令：`sha256sum <file>`；git blob：`git hash-object <file>`。`test.json` 只记录大小/哈希/聚合字段，未导出样本。

### 1.2 变体注解下载

根：`/root/rivermind-data/scratch_audit/nextgen/variants/`

| 文件 | sha256 |
|---|---|
| `AerialVLN-S_train.json` | `64a06ef2228579e6e19f688d1eaa3fd3a407d8913fad38ce74e133e0b9336dee` |
| `AerialVLN-S_val_seen.json` | `29b52c9b7a5554376410f5d1d0631f563b29df730c20fb1b7adc23f36c004ac3` |
| `AerialVLN-S_val_unseen.json` | `e364ca423fa27422857e101ad3705f6b14dbdac5c7e49bbeafee3d5ab2ed7504` |
| `AerialVLN-S_test.json` | `a0658d366b67cebcf49b1e5a02cb6009491861edb3064fa721ce7e392994c3ca` |
| `AerialVLN-Verified_train.json` | `cde8ff42513dbd29ec94b6ad5524e94e189e969e8fd8f3c38708dc825091986d` |
| `AerialVLN-Verified_val_seen.json` | `2aa463b30256674a7d54135702c57bfab09e9e152d48bed20da420c887441266` |
| `AerialVLN-Verified_val_unseen.json` | `de1ac29d079ab5aba30c1b5056a82d259582c86bfa7f86d6b37b269900ae3db5` |
| `AerialVLN-Verified_test.json` | `86ef98996e7bc0d8098b9631bbefec951e00b881b6fad8275cd00b3ee7c0e9c0` |
| `AerialVLN-S-Verified_train.json` | `7cf45d186a03e8c9d56b6a8b89da29dc3514140cdad4f45e159015f3b35729fb` |
| `AerialVLN-S-Verified_val_seen.json` | `d32d567c4ae650270e7afb7e842c8bc0a3a0d86da4750e17dcc775950d0181ef` |
| `AerialVLN-S-Verified_val_unseen.json` | `4417e552bf764359a37b02dffdbadd38856326ff64ef8a6c6c5cbacd20d34b57` |
| `AerialVLN-S-Verified_test.json` | `30c3dd7f402d665f78b060e237a79bd4d1df3d5080e57bc2e42059b7c03aa9a8` |

## 2. 官方数据发布

| ID | 来源 | revision / 版本 | 访问日期 | 备注 |
|---|---|---|---|---|
| D1 | Hugging Face `LeonMiao/AerialVLN`：https://huggingface.co/datasets/LeonMiao/AerialVLN | `07e42576f569d8e58d006ce1384734c5f34c6103` | 2026-12-05 | 原始 AerialVLN 镜像；本地文件哈希与 manifest 一致 |
| D2 | Hugging Face `LeonMiao/AerialVLN-S`：https://huggingface.co/datasets/LeonMiao/AerialVLN-S | `0fd2601d677b67c37e7394c134bafd557f55e0ca` | 2026-12-05 | 主候选；文件树 7 个文件 |
| D3 | Hugging Face `LeonMiao/AerialVLN-Verified`：https://huggingface.co/datasets/LeonMiao/AerialVLN-Verified | `08bf296e5a70fba520ae305e802de69d1363a4c7` | 2026-12-05 | 全量清洗版 |
| D4 | Hugging Face `LeonMiao/AerialVLN-S-Verified`：https://huggingface.co/datasets/LeonMiao/AerialVLN-S-Verified | `027dce9f06484b5208bf2ebabb34b0fc253ad81f` | 2026-12-05 | S 清洗版 |
| D5 | 官方 Kaggle：`shuboliu/aerialvln`、`shuboliu/aerialvln-s`、`shuboliu/aerialvln-simulators` | 页面 | 2026-12-05 | README 指向的官方下载；本次以 HF 镜像做哈希对照 |
| D6 | 官方 AirVLN 仓库：https://github.com/AirVLN/AirVLN | commit `1c2fb6f17af3098d083edf31f13dec83dd65d1d3` | 2026-12-05 | shallow clone；动作枚举、环境、评估代码 |

变体 README 均声明：Verified 版本由 ViRC-7B 辅助、约 150 小时人工校验，修复指令噪声与异常动作（碰撞动作、语义不一致、起飞失败轨迹）；只替换中间动作子序列，起点/终点动作与位姿保持一致。引用：ViRC CVPR 2026（Wang et al.），AerialVLN ICCV 2023（Liu et al.）。

## 3. 官方论文

| ID | 论文 | 链接/本地 | 版本 | 用途 |
|---|---|---|---|---|
| P1 | Liu et al., *AerialVLN: Vision-and-Language Navigation for UAVs*, ICCV 2023 | https://openaccess.thecvf.com/content/ICCV2023/papers/Liu_AerialVLN_Vision-and-Language_Navigation_for_UAVs_ICCV_2023_paper.pdf；本地 `/root/rivermind-data/scratch_audit/nextgen/AerialVLN_ICCV2023.pdf`，文本 `.../AerialVLN_ICCV2023.txt` | 会议版，11 页 | 数据集定义、AerialVLN-S 定义、Table 3、成功判定 20 m、基线结果 |
| P2 | Xu et al., *AeroAct: Aerial Vision-Language Navigation with a Unified Framework for Spatial, Temporal and Embodied Reasoning*, arXiv 2512.08639；TCSVT 2026, vol.36 no.10 pp.14942-14957, DOI 10.1109/TCSVT.2026.3701286 | https://arxiv.org/abs/2512.08639；本地 PDF `AeroAct_2512.08639.pdf`，文本 `AeroAct.txt`（16 页） | arXiv v3（2025-12-09 首次提交，2026-04-15 修订） | 主对比论文；AerialVLN-S 使用方式、RGB-only、多任务、结果 |
| P3 | Zhang et al., *AeroAct: Action-Centered World-Action Models for Language-Conditioned Quadrotor Flight*, arXiv 2607.14997 | https://arxiv.org/abs/2607.14997 | 2026-07 | 同名不同论文；不用于 AerialVLN benchmark 对比，避免混淆 |
| P4 | OpenFlyV2, arXiv 2610.39287 | https://arxiv.org/abs/2610.39287 | v3（2026-12-01 修订） | 仅作相关架构/协议参考；本地无源码/权重；详见既有审计 `OPENFLY_V2_COMPARISON.md` |
| P5 | 其他 2026 AerialVLN 论文：AirForesight（2608.12835）、LightVLN（2610.05024）、LookasideVLN（2604.17190）、FaB-Fly（2612.01211） | 见本文 §7 与 `PAPER_BENCHMARK_COMPARISON.md` | arXiv v1 | 只纳入有官方论文/代码的条目；其中 3 篇无代码 |

## 4. 官方代码与关键行号

### 4.1 AirVLN

本地：`/root/rivermind-data/scratch_audit/nextgen/AirVLN`，commit `1c2fb6f17af3098d083edf31f13dec83dd65d1d3`。

| 文件:行号 | 内容 |
|---|---|
| `airsim_plugin/airsim_settings.py:17-25` | 8 动作枚举：0 STOP、1 MOVE_FORWARD、2 TURN_LEFT、3 TURN_RIGHT、4 GO_UP、5 GO_DOWN、6 MOVE_LEFT、7 MOVE_RIGHT |
| `airsim_plugin/airsim_settings.py:60-64` | 步长：FORWARD 5 m、UP_DOWN 2 m、LEFT_RIGHT 5 m、TURN 15°、TILT 15° |
| `utils/env_utils.py:397-520` | `getPoseAfterMakeAction` 的坐标/姿态更新；GO_UP 使用 z 减小，说明 AirSim NED |
| `utils/env_utils.py:188-260` | 教师动作选择、STOP 条件、左右/升降互斥 |
| `src/vlnce_src/env.py:146-148` | 动作空间 `Discrete(len(AirsimActions))` |
| `src/common/param.py:21` | `--maxAction` 默认 500 |
| `scripts/download_dataset_aerialvln-s.sh:1-4` | 官方 S3 数据路径 |

### 4.2 AeroAct

本地：`/root/rivermind-data/scratch_audit/nextgen/AeroAct`，commit `0417d39d4a739ed985ef33b9cb9be4327543640e`。

| 文件:行号 | 内容 |
|---|---|
| `README.md` Data Preparation | 使用 `aerialvln-s`；`train_merged_triple.json`、`train_episode2instruction.json`、`train_action_prob_weight.json`、`train_episodes2idx_merge.json`；keyframe/动作合并后的逐帧三元组 |
| `README.md` Training | `script/train_aerialvln.sh airvln_merge_triple_updated`；多数据集训练通过 `llava/data/datasets_mixture.py` |
| `README.md` Performance | AerialVLN-S seen NE 79.6/SR 11.4/OSR 37.7/SDTW 6.3；unseen NE 95.8/SR 8.1/OSR 28.9/SDTW 2.2 |
| `script/train_aerialvln.sh` | 实际训练入口与超参 |
| `llava/data/dataset.py` | 数据读取、instruction 映射、merged frame index |
| `llava/model/*` | 视觉编码、投影、语言模型与动作头 |
| `eval.py`、`script/eval_aeriavln.sh` | 官方仿真器闭环评估入口 |

AeroAct 论文关键段落（`AeroAct.txt`）：
- 第 630-655 行附近：AerialVLN-S 17 scenes，12 train/val-seen，5 val-unseen，10,113/333/531 instructions。
- 第 1054-1065 行附近：AerialVLN-S → AerialVLN 跨数据集评估。
- 第 574 行附近：action merging 最大 3 步；keyframe K=8；λ_sp=1.0，λ_tr=0.5（第 640 行附近）。
- README 表 1 与论文 Table II 的对应需 Agent B 逐项核对。

### 4.3 既有审计

仓库：`https://github.com/xu967/ALVLN`，分支 `audit/2026-12-04-alvln`，最新 commit `957b103`（以远端为准）。

| 文件 | 用途 |
|---|---|
| `audit/2026-12-04-alvln/DATASET_COMPLETENESS_OFFICIAL_VS_LOCAL.md` | 官方 vs 本地完整性矩阵 |
| `audit/2026-12-04-alvln/DATASET_INVENTORY.md` | 14 家族/27 条记录，202.1 GB |
| `audit/2026-12-04-alvln/DATASET_VERSION_GRAPH.md` | 版本关系 |
| `audit/2026-12-04-alvln/MEMORY_ARCHITECTURE_ANALYSIS.md` | DirectVLN GRU 记忆、训练/验证/推理不一致 |
| `audit/2026-12-04-alvln/ACTION_ANALYSIS.md` | 四动作链路、75 步振荡 |
| `audit/2026-12-04-alvln/STOP_ANALYSIS.md` | STOP 专项 |
| `audit/2026-12-04-alvln/INSTRUCTION_ANALYSIS.md` | 指令语义与 SAGE 问题 |
| `audit/2026-12-04-alvln/OPENFLY_V2_COMPARISON.md` | OpenFlyV2 论文/代码版本漂移 |
| `audit/2026-12-04-alvln/D1_D2_CODE_HANDOFF.md` | STOP 诊断/选模改动与限制 |

## 5. 本地环境与工具版本

| 项 | 值 |
|---|---|
| 主机 | Linux 5.15，容器 overlay；数据盘 `/root/rivermind-data` 约 45 GB 可用 |
| GPU | NVIDIA GeForce RTX 4080 SUPER（`nvidia-smi -L`） |
| Python | 3.11（`/opt/conda`） |
| PDF 提取 | PyMuPDF（`pymupdf`） |
| 网络 | GitHub/arXiv 可直连；Hugging Face 直连超时，使用 `hf-mirror.com` |
| 数据只读 | `/root/rivermind-data/geoecpt_vln`、`/root/rivermind-data/uav_rgb/downloads/AerialVLN` 未修改 |

## 6. 补充说明

- 2026 论文清单、官方代码 commit、指标表见本文 §7 与 `PAPER_BENCHMARK_COMPARISON.md`。
- 官方评估代码行号、最大步数、成功条件见 `EVALUATION_PROTOCOL.md`。
- GeoECPT 脚本输出与图像哈希见 `GEOECPT_REUSE_AUDIT.md` 与 `EVIDENCE/json/geoecpt_*.json`。
- 所有引用在 `PAPER_BENCHMARK_COMPARISON.md` 中逐条落到页码/章节/文件行号。

## 7. Agent B 补充：2026 论文与代码来源

访问日期均为 2026-12-05。编号接续上文，避免与 P1-P5 冲突。表中的 `/tmp/agentb_pdfs/...` 是本轮临时提取路径，不入库；复现请用官方 arXiv 链接。其他 `/root/rivermind-data/...` 路径指本轮工作机，读者应替换为自己的数据根。

### 7.1 论文来源

| ID | 论文 | 作者 | venue / 版本 | 官方链接 | 本地文本 | 用途 |
|---|---|---|---|---|---|---|
| P2 | AeroAct: Aerial Vision-Language Navigation with a Unified Framework for Spatial, Temporal and Embodied Reasoning | Huilin Xu, Zhuoyang Liu, Yixiang Luomei, Feng Xu | IEEE TCSVT vol.36 no.10 pp.14942-14957, 2026-10；DOI 10.1109/TCSVT.2026.3701286；arXiv 2512.08639v3, 2026-04-15 | https://arxiv.org/abs/2512.08639；https://doi.org/10.1109/TCSVT.2026.3701286 | `AeroAct_2512.08639.pdf`，16 页；`AeroAct.txt` | 主对比论文 |
| P6 | AirForesight: Current-to-Future Spatial Map Imagination with Cross-Space Planning Consistency for UAV-VLN | Yutong Liu, Xiaojie Li, Mingzhu Xu, Jianlong Wu | ACM MM 2026；arXiv 2608.12835v1, 2026-08-13 | https://arxiv.org/abs/2608.12835 | `/tmp/agentb_pdfs/2608.12835.pdf`，15 页 | 2026 AerialVLN-S 对比 |
| P7 | LightVLN: Efficient Aerial Vision-and-Language Navigation with Compact Memory and History-Guided Local Aggregation | Yiming Zhao, Tianshun Li, Jingle He, Ruonan Chai, Xinhu Zheng | arXiv 2610.05024v1, 2026-10-04，8 页 | https://arxiv.org/abs/2610.05024 | `/tmp/agentb_pdfs/2610.05024.pdf`，8 页 | 2026 AerialVLN-S Val-Seen 对比 |
| P8 | LookasideVLN: Direction-Aware Aerial Vision-and-Language Navigation | Yuwei Ning, Ganlong Zhao, Yipeng Qin, Si Liu, Yang Liu, Liang Lin, Guanbin Li | CVPR 2026（arXiv comment）；arXiv 2604.17190v1, 2026-04-19，17 页 | https://arxiv.org/abs/2604.17190 | `/tmp/agentb_pdfs/2604.17190.pdf`，17 页 | 2026 AerialVLN-S 零样本对比 |
| P9 | FaB-Fly: Foresight and Backtracking for Aerial Vision-and-Language Navigation | Masanari Oi, Taiki Miyanishi, Nakamasa Inoue, Daisuke Oba, Naoaki Okazaki | arXiv 2612.01211v1, 2026-12-01，11 页 | https://arxiv.org/abs/2612.01211 | `/tmp/agentb_pdfs/2612.01211.pdf`，11 页 | 2026 AerialVLN-S 零样本对比 |
| P10 | Open3D-VQA: A Benchmark for Comprehensive Spatial Reasoning with Multimodal Large Language Model in Open Space | W. Zhang et al. | arXiv 2503.11094v4 | https://arxiv.org/abs/2503.11094 | `/tmp/agentb_pdfs/open3dvqa.pdf`，15 页 | 证明 AeroAct 空间 VQA 与 AerialVLN-S 不同源 |
| P11 | GQA: A New Dataset for Real-World Visual Reasoning and Compositional Question Answering | D. A. Hudson, C. D. Manning | CVPR 2019 | https://cs.stanford.edu/people/dorarad/gqa/ | 未下载 | AeroAct GQA/ShareGPT4V 子集的真实图像来源 |
| P12 | ShareGPT4V | Lin Chen et al. | arXiv 2311.12793 | https://arxiv.org/abs/2311.12793 | 未下载 | AeroAct 的 ShareGPT4V-SFT 子集来源 |

### 7.2 官方代码、配置与 commit

| ID | 仓库 | commit | 核查内容 | 限制 |
|---|---|---|---|---|
| C2 | https://github.com/return-sleep/AeroAct | `0417d39d4a739ed985ef33b9cb9be4327543640e`（2026-04-08） | 训练脚本、dataset、loss、eval、AirVLN 环境；README 表与论文 Table II 逐项核对 | 完整训练数据未发布；`scripts/zero3.json`、`args.dataset`、`args.inference_sample_temperature` 缺失；包名不一致 |
| C6 | https://github.com/iLearn-Lab/MM26-AirForesight | `883dd1439ccbb22bfa623278c9cc246010d92200`（2026-09-10） | README、数据/评估脚本、模型目录；确认代码面向 TravelUAV | 没有 AerialVLN-S 配置，Table 2 不可复现 |
| C1 | https://github.com/AirVLN/AirVLN | `1c2fb6f17af3098d083edf31f13dec83dd65d1d3` | 官方 AerialVLN/AerialVLN-S 环境、动作枚举、成功判定 | 无本地数据 |
| C3 | https://github.com/OpenBMB/SimpleNav | `4919550d29f564f631fe5b2a4fdeea633a1e91bc`（2026-10-09） | 只作工具链参照：`docs/guides/AERIAL_TRAINING_AND_EVALUATION.md` 有 AerialVLN-S 训练/评估配置 | 不是论文，不进入论文清单 |
| C7 | LightVLN | 未找到 | OMEGA Lab 项目页 https://omega-hkustgz.github.io/projects/lightvln/ 没有代码链接 | 无代码，评测实现不可核 |
| C8 | LookasideVLN | 未找到 | 论文无代码链接；GitHub repo search `LookasideVLN` 返回 0 | 无代码 |
| C9 | FaB-Fly | 未找到 | 论文无代码链接 | 无代码 |

AeroAct 关键文件与用途：

| 文件 | 用途 |
|---|---|
| `script/train_aerialvln.sh` | 训练入口；8 帧、merge、history=0、8B、batch、lr、全参数微调 |
| `script/eval_aeriavln.sh` | 评估入口，调用 `eval.py` |
| `llava/data/dataset.py` | AerialVLN-S、轨迹摘要、Open3DVQA 三个 Dataset 类；sample_weight；collator |
| `llava/data/datasets_mixture.py` | 数据混合注册；数据路径 |
| `llava/model/loss.py` | `reweight_cross_entropy` |
| `llava/model/language_model/llava_llama.py` | forward 中调用 sample_weight 加权 |
| `llava/model/llava_arch.py` | SigLIP 编码、STC 注释 |
| `llava/model/multimodal_projector/base_projector.py` | 2B 3×3、8B 2×2 投影器 |
| `eval.py` | AirSim 闭环评估、动作解析、强制 STOP |
| `AirVLN/src/vlnce_src/env.py` | 数据加载、成功判定、OSR、SDTW |
| `AirVLN/utils/env_utils.py` | 20m 常量、SimState |

### 7.3 数据来源

| ID | 数据 | 版本/路径 | 用途 | 证据 |
|---|---|---|---|---|
| D2 | AerialVLN-S | HF `LeonMiao/AerialVLN-S` revision `0fd2601d677b67c37e7394c134bafd557f55e0ca`；本地 `/root/rivermind-data/scratch_audit/nextgen/variants/AerialVLN-S_*.json` | AeroAct 导航数据；4 篇对比论文 | 本地 instruction 与 AeroAct 逐条比对 |
| D4 | AerialVLN-S-Verified | HF `LeonMiao/AerialVLN-S-Verified` revision `027dce9f06484b5208bf2ebabb34b0fc253ad81f` | 版本对照，不是 AeroAct 训练数据 | Agent A 版本审计；instruction 改动 |
| D7 | Open3D-VQA | HF `EmbodiedCity/Open3DVQA-v2`；README 路径 `Dataset/VQA-Dataset/Open3DVQA/O3DVQA/{EmbodiedCity/Wuhan,UrbanScene/Campus,UrbanScene/Residence}` | AeroAct 空间 VQA | 论文 P10 p4；AeroAct README |
| D8 | GQA / ShareGPT4V-SFT | `Dataset/VQA-Dataset/ShareGPT4V-SFT/sharegpt4v_gqa_spatial_outdoor.json` + GQA images | AeroAct 空间 VQA | AeroAct README；论文 Table I |

Open3D-VQA 场景来源（P10 p4）：

- UrbanScene3D：深圳，UE4 重建。
- EmbodiedCity：北京、武汉数字孪生。
- WildUAV：真实航拍。
- 论文没有提 AerialVLN/AerialVLN-S。因此 AeroAct 的空间 VQA 与导航数据跨场景、跨域。

### 7.4 论文页码索引

| 论文 | 内容 | 页码 |
|---|---|---|
| AeroAct | 20m 成功判定、8 动作、步长 | p4, Sec. III-A |
| AeroAct | 动作合并、keyframe | p4, Sec. III-B |
| AeroAct | STC、公式 (1)-(3)、prompt | p5-6, Sec. III-C |
| AeroAct | 损失公式 (6)(7) | p6, Sec. III-D |
| AeroAct | 数据 curation、Table I | p6-7, Sec. III-E |
| AeroAct | 训练细节、λ | p7 |
| AeroAct | AerialVLN-S 10,113/333/531 | p7, Sec. IV-A |
| AeroAct | Table II 主结果 | p8 |
| AeroAct | Table III OpenFly-S | p9 |
| AeroAct | Table IV 跨数据集 | p9 |
| AeroAct | Table V 效率 | p11 |
| AeroAct | Table VI 辅助任务 | p11 |
| AeroAct | Table VII 历史策略 | p12 |
| AeroAct | Table VIII AM/KS/LR | p12 |
| AeroAct | Table IX merge step | p12-13 |
| AeroAct | Table X failure case | p13 |
| AeroAct | 附录 A-A 动作解析 | p13 |
| AeroAct | 附录 A-B 轨迹标注、Table XI | p13-14 |
| AeroAct | Table XIII 多 seed | p14 |
| AirForesight | 数据集、指标 | p5 |
| AirForesight | Table 2 AerialVLN-S | p6 |
| AirForesight | 训练细节、两阶段 | p5, 公式 (14)(15) |
| LightVLN | 训练输入、1,157,437 步 | p5 |
| LightVLN | Table II AerialVLN-S Val-Seen | p5-6 |
| LightVLN | 实现细节、8 类动作头 | p5 |
| LookasideVLN | 数据集、指标、实现 | p6 |
| LookasideVLN | Table 2 AerialVLN-S | p7 |
| FaB-Fly | 评估设置 | p5 |
| FaB-Fly | Table 1 AerialVLN-S | p6 |
| FaB-Fly | 实现细节 | p6 |

### 7.5 核查命令

```bash
# 1) arXiv 元数据
curl -sS -L "https://export.arxiv.org/api/query?id_list=2512.08639,2608.12835,2610.05024,2604.17190,2612.01211"

# 2) PDF 页码定位（PyMuPDF）
python3 -I -c "import pymupdf; d=pymupdf.open('AeroAct_2512.08639.pdf'); print([i+1 for i,p in enumerate(d) if p.search_for('TABLE II')])"

# 3) 代码 commit
git -C /root/rivermind-data/scratch_audit/nextgen/AeroAct log -1 --format='%H %ad %s'
git -C /root/rivermind-data/scratch_audit/nextgen/AirVLN log -1 --format='%H %ad %s'

# 4) AeroAct instruction 与官方 S 逐条比对
python3 -I - <<'PY'
import json
S=json.load(open('/root/rivermind-data/scratch_audit/nextgen/variants/AerialVLN-S_train.json'))['episodes']
sid={e['episode_id']:e['instruction']['instruction_text'] for e in S}
A=json.load(open('/root/rivermind-data/scratch_audit/nextgen/AeroAct/Dataset/AerialVLN-Dataset/data/aerialvln-s/train_episode2instruction.json'))
same=sum(' '.join(sid[k].split())==' '.join(A[k].split()) for k in A)
print(len(A), len(sid), same)
PY

# 5) merge/keyframe 规则复算
python3 -I - <<'PY'
import json
S=json.load(open('/root/rivermind-data/scratch_audit/nextgen/variants/AerialVLN-S_train.json'))['episodes']
sid={e['episode_id']:e['actions'] for e in S}
M=json.load(open('/root/rivermind-data/scratch_audit/nextgen/AeroAct/Dataset/AerialVLN-Dataset/data/aerialvln-s/train_episodes2idx_merge.json'))
ok=bad=0
for k,idx in M.items():
    acts=sid[k]; starts=[]; i=0
    while i<len(acts):
        j=i
        while j<len(acts) and acts[j]==acts[i]: j+=1
        t=i
        while t<j: starts.append(t); t=min(t+3,j)
        i=j
    ok+=starts==idx; bad+=starts!=idx
print(ok,bad)
PY
```

### 7.6 未验证项

- LightVLN、LookasideVLN、FaB-Fly 没有官方代码，训练/评估实现无法复核。
- AirForesight 官方代码没有 AerialVLN-S 配置，AerialVLN-S 实验只来自论文 Table 2。
- LookasideVLN 的 CVPR 2026 页码来自 LightVLN 参考文献（pp. 32441-32450），未从 CVF 页面复核；arXiv comment 只写 “Accepted by CVPR 2026”。
- FaB-Fly 的观测传感器细节（单目/全景）论文没有完全写清，只写候选 landmark、视频世界模型、MLLM judge。
- LightVLN 的 1,157,437 训练步数与 AerialVLN-S-Verified 完全一致，但论文自称 original release；无法判断是巧合还是版本混用。
- AeroAct 主表 backbone（2B/8B）论文未明写，只能按 Table VI/Table XIII 的数值推断为 8B。
- 所有论文的 test 结果都没有；AerialVLN-S test 无标签，不能算 SR。
