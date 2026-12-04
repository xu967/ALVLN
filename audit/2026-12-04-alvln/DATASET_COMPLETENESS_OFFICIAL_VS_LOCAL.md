# 无人机 VLN 数据集：官方清单 vs 本地实际文件（完整性、可用量、标注覆盖）

- 日期：2026-12-05
- 性质：只读核对。未修改原始数据、未训练、未改权重、未重生成。
- 对照方式：公开数据集拉取官方 HF 仓库文件树/README/清单，与本地 `stat`/目录计数/抽样解析逐项比对；派生/自建数据集对照其生成清单（`collection_manifest.json`、`batch_report.json`、`meta.json`、`collect_*/manifest.json`）。
- 封存边界：AerialVLN `test.json`、SAGE-3D 官方 test、t5-full `test` 只记录存在性/大小/聚合，不读取样本、不导出、不用于调参。
- 机器可读底稿：本目录 `DATASET_INVENTORY.json`；本次新增计数脚本在 `scripts/`。

> **一句话结论**
> 本地真正“能直接用于视觉 VLN 训练”的完整小集只有 `t5-640`（90 集 / 8,941 帧 / 72 STOP）和 `geoecpt compact`（1,886 条 RGB-D 轨迹 / 384,722 帧 / 1,886 STOP）。公开大集里，AerialVLN 注解+25 个模拟器是 100% 完整；SAGE-3D 官方是 1,000 场景 / 2M 指令对，本地只落地了 6 个场景（约 0.6%）；Wanderland 只落地 2/335 场景；SAGE-3D InteriorGS 只落地 7/1,000 场景；AirVLN、AirSim10K、MatrixCity、OpenFly 数据均为 0。`t5-full` 有 599 集动作/位姿标签，但 23,960 张 RGB 全部缺失，**不能当视觉训练集**。

---

## 1. 口径与证据来源

### 1.1 官方清单来源

| 数据集 | 官方清单/来源 | 本次读取到的官方规模 |
|---|---|---|
| AerialVLN 注解 | `https://hf-mirror.com/datasets/LeonMiao/AerialVLN`，revision `07e42576f569d8e58d006ce1384734c5f34c6103`；本地 `manifest.json` + `simulator_tree.json` | 7 个文件；simulator tree 277 个文件 / 25 个 env |
| AerialVLN 模拟器 | 官方 Kaggle `shuboliu/aerialvln-simulators`；镜像 README | 25 个 Unreal env；277/277 文件 |
| SAGE-3D VLN | `https://hf-mirror.com/datasets/spatialverse/SAGE-3D_VLN_Data` 官方 README + 递归 tree | **1,994,510 条轨迹-指令对；929 个训练场景；45 个测试场景；1,000 个室内场景；1,071 个数据文件；9.82 GB** |
| SAGE-3D InteriorGS | `https://hf-mirror.com/datasets/spatialverse/SAGE-3D_InteriorGS_usdz` 官方 README + 递归 tree | **1,000 个 USDZ 场景；110.9 GB** |
| Wanderland | `ai4ce/wanderland` 官方 `wanderland_public_manifest.csv` v1.3（2026-07-07） | **335 个场景**（v1 293 / v2 42；showcase 91 / training_ready 131 / evaluation_ready 113） |
| Drone-PUR | 官方 HF 包 `README.md` + `metadata/image_manifest.json` | **22,248 图 / 20,051 题 / 11 任务**（14 个配置） |
| Mip-NeRF 360 | 官方 9 场景（bicycle/garden/stump/room/counter/kitchen/bonsai/flowers/treehill） | 9 场景 |
| LUH Callinstrasse | 官方 1 场景 | 1 场景 |
| AirVLN / AirSim10K / MatrixCity / OpenFly | 官方仓库/数据页 | 本地未下载；见 §8 |

### 1.2 本地核验方法

- 目录/文件计数：`find`、`os.walk`、`os.listdir`，限深，不跟随符号链接。
- JSON：小文件整体解析；AerialVLN `train.json`（303.7 MB）单次整体解析；SAGE 5 个训练文件逐个解析；封存 test 不解析。
- NPZ：`numpy.load(..., allow_pickle=True)`，只读 `meta_json`/`poses`/`actions`/`rgb_jpeg`/`depth_zlib` 的形状和计数，不解码图像。
- 哈希/字节：本地文件大小与官方 tree 的 `size` 字段逐项比对；AerialVLN 数据文件与官方 LFS 大小一致；SAGE 本地 10 个文件与官方同名文件字节完全一致。
- 语言判定：正则 `[一-鿿]` 检测 CJK；非 ASCII 单独抽样（多为弯引号、度数符号、`›` 等）。
- “可用”定义：文件存在且能被声明的读取器解析；不以“目录存在”冒充“数据可用”。

### 1.3 重要修正（相对旧审计）

旧版 `DATASET_INVENTORY.md` 只按本地目录描述 SAGE-3D “6 个场景 / 671 条路线”，没有拉官方完整清单。本次拉取官方树后确认：

- SAGE-3D VLN 官方是 **1,000 场景 / 929 训练场景 / 45 测试场景 / 1,994,510 条轨迹-指令对**，不是 6 个场景；
- SAGE-3D InteriorGS 官方是 **1,000 个 USDZ 场景**，本地只有 7 个转换 PLY + 1 个 sample USDZ；
- 因此“SAGE-3D 本地完整”这一说法不成立，正确表述是“本地只落地了 0.6% 的场景级子集”。

---

## 2. 总表：下载完整度与官方差距

### 2.1 公开 VLN / 导航数据集

| 数据集 | 官方规模 | 本地实际 | 完整度（按官方口径） | 缺失内容 | 本地字节 |
|---|---|---:|---:|---|---:|
| **AerialVLN 注解** | 4 个 split JSON + vocab | train/val_seen/val_unseen/test/vocab 全在；字节与官方一致 | **100%**（数据文件） | test 封存未解析；无预渲染图像（官方本就不带） | 393.9 MB |
| **AerialVLN 模拟器** | 25 env / 277 文件 | 25 env / 277 文件，0 缺失、0 大小不符 | **100%** | 无 | 40.54 GB |
| **SAGE-3D VLN** | 1,000 场景；929 train + 45 test；1,994,510 对；1,071 文件；9.82 GB | 6 场景；5 train + 5 test；656 轨迹 / 12,089 指令；10 文件；68.9 MB | **0.6% 场景；0.54% train 场景；11.1% test 场景；0.61% 指令对；0.93% 文件；0.70% 字节** | 924/929 train 场景、40/45 test 场景、全部 low-level/no-goal、839934 原始 train、840818 test | 68.9 MB |
| **Wanderland** | 335 场景 | 2 场景（均 evaluation_ready）；每场景 18 集 = 36 集 | **0.6% 场景** | 333/335 场景；两个本地场景都缺 `images.tar.gz` / `fisheye.tar.gz` 原始图像 | 3.53 GB raw + 2.86 GB converted |
| **Drone-PUR benchmark** | 22,248 图 / 20,051 题 / 11 任务 | 22,248 图 / 20,051 题 / 11 任务（14 配置） | **100%** | 无（test-only benchmark） | 40.46 GB |
| **Drone-PUR training-source** | 官方训练集多源多分片 | 只有 `Dronemillion/DM_002`：2,638 完整 jpg + 28 `.partial` | **不完整（仅 1 个分片）** | 其余 Dronemillion 分片与其他训练源 | 22.06 GB |
| **AirVLN** | 官方 VLN benchmark | 0 数据；只有 237 B 下载日志 | **0%** | 全部 | 237 B |
| **AirSim10K** | 官方场景/数据 | 0 数据；只有 398 B `.done` marker | **0%** | 全部 | 398 B |
| **MatrixCity** | 官方城市场景 | `aerial_street_fusion/` 空目录 | **0%** | 全部 | 0 |
| **OpenFly** | 官方平台/数据 | 只有 24.5 MB 代码快照 | **0%（数据）** | 全部数据 | 24.5 MB 代码 |

### 2.2 场景 / 模拟器资产

| 资产 | 官方规模 | 本地实际 | 完整度 | 缺失 |
|---|---|---:|---:|---|
| **SAGE-3D InteriorGS USDZ** | 1,000 USDZ / 110.9 GB | 1 个 sample USDZ（841150，46.5 MB）；7 个转换 INRIA PLY（1.221 GB）；`pubdata/sage3d/usdz/` 为空 | **0.1% 原始 USDZ；0.7% 转换场景** | 999/1,000 USDZ；993/1,000 转换场景 |
| **Mip-NeRF 360 3DGS** | 9 场景 | bicycle / garden / stump 三个预训练 PLY；各 6 路线 | **3/9 场景（33%）** | 6 场景；无源图像；只有 PLY |
| **LUH Callinstrasse** | 1 场景 | 1 场景 / 6 路线；PLY 511,469,292 B；`assemble.rc=OK` | **场景可用；源下载不完整** | `download_full.rc=18`；2.4 MB `.partial` 残留 |
| **dylanebert luigi** | 1 个公开 pilot PLY | 1 场景 / 0 路线；14,526 gaussians / 988 KB | pilot only | license UNKNOWN；无 COLMAP 位姿/路线 |
| **synthetic corridor** | 自建 | 1 场景 / 0 路线 / 11.3 MB | 自建 | 非真实采集；无路线 |

### 2.3 派生 / 自建训练集（对照生成清单）

| 数据集 | 生成清单口径 | 本地实际 | 完整度 | 备注 |
|---|---|---:|---:|---|
| **t5-full-1155** | `collection_manifest.json`：600 集 / 24,000 步 | 599 集 / 23,960 步；1,200 json + 1,198 jsonl + 1,200 log；**0 PNG/JPG/深度** | **99.8% 集/步；0% 图像** | train 463/463、val 70/70 完整；test 66/67，缺 `200207`；test 封存 |
| **t5-640** | 源 `exp-m3 collect_train/val` 90 集 / 8,941 帧 | 90 集 / 8,941 帧 / 8,941 PNG；1:1 | **100%** | 640×640；无深度；72 STOP |
| **compass-v4** | `meta.json`：7 场景 / 241,000 位姿 / 460 goals / 12,036 instructions | 7 场景 / 241,000 图 / 460 goals / 12,036 instructions | **100%（其 7 场景设计内）** | 相对 SAGE 官方 1,000 场景仅 0.7%；v1–v4 物理 353,000 图 / 34.33 GB |
| **same-start-pairs-v2** | 4 场景 × 20 路线 | 4 场景 / 80 路线 / 80 指令 | **100%** | 40 对同起点不同目标；无图像/动作 |
| **geoecpt compact_rgbd** | `collect_m1_strat20/manifest.json`：1,886 轨迹 / 4,104 集 / 384,722 帧 | 1,886 NPZ / 384,722 帧 / 25 env | **100%（compact）** | 20% 分层采样，不是完整 AerialVLN |
| **geoecpt features** | 1,886 轨迹应有 | 1,878 成功 / 382,525 帧 | **99.6%** | 8 条缺失原因未确认 |
| **geoecpt DAgger** | 每轮 255 选中 | 每轮 249：498 轨迹 / 66,489 帧 | **97.6%** | 每轮 6 条未采到 |
| **exp-m3 teacher** | 90 集（75+15） | 90 集 / 8,941 帧 | **100%** | t5-640 的直接源；72 STOP |
| **exp-m3 DAgger** | — | 45 集 / 4,935 帧 | 已落地 | 25 STOP |
| **exp-full s1_direct** | 90 集（75+15） | 90 集 / 7,818 帧 | **100%** | 81 STOP（67+14） |
| **exp-full DAgger** | — | 45 集 / 3,942 帧 | 已落地 | 19 STOP |

### 2.4 相关但非 VLN

| 数据集 | 官方规模 | 本地实际 | 完整度 | 说明 |
|---|---|---:|---:|---|
| **Drone-PUR benchmark** | 22,248 图 / 20,051 题 / 11 任务 | 同左 | 100% | 英文 UAV 感知/理解/推理 QA；无轨迹/动作/STOP |
| **UAV-PUR-4B** | 3 个最终 safetensors 分片 | 3/3，8.89 GB | 100% | 模型，不是数据 |
| **UAV-PUR-8B** | 5 个分片 | 2/5，且均为 `.partial`，3.94 GB | **40% 分片数，0 个完整分片** | 不可直接加载 |

---

## 3. 标注覆盖矩阵

图例：`✓` = 有明确标注；`△` = 有几何/派生量但非显式标注；`✗` = 无；`—` = 不适用。

| 数据集 | 语言 | 图像 | 轨迹 | 动作 | 子任务 | 导航进度 | STOP |
|---|---|---|---|---|---|---|---|
| AerialVLN | ✓ en | △ 需模拟器渲染 | ✓ 20,514 集 / 9,422 轨迹 | ✓ 8 动作每步 | ✗ 单 goal | △ reference_path | ✓ 动作 0，每集末尾 |
| SAGE-3D VLN（本地 6 场景） | ✓ en | ✗ 原始无图；`camera_images` 空 | ✓ 656 轨迹 / 109,915 点 | ✗ `points.action` 全空 | ✓ 147 multi-stage / 514 stages（转换场景） | △ stage `path_m` / `total_path_m` | ✗ 只有 `reach_radius_m=1.0` |
| Wanderland（本地 2 场景） | ✓ en | ✗ 原始 images tar 缺失；有 3DGS | ✓ 36 集 | ✗ | ✗ | △ `geodesic_distance` / `gt_steps` | ✗ goal radius 3 m |
| t5-full | ✗ 无语言 | ✗ 0/23,960 | ✓ 599 集 / 23,960 步 | ✓ 4 类每步 | ✗ | ✗ | ✗（0=SAFE_NEUTRAL，不是 STOP） |
| t5-640 | ✓ en | ✓ 8,941 张 640×640 | ✓ 90 集 / 8,941 步 | ✓ 4 类每步 | △ start/goal object | ✓ `near_goal` / `bearing_bin` / `clearance_m` | ✓ `stop_requested` 72 |
| compass-v4 | ✓ en | ✓ 241,000 张 320×240 | △ 241,000 位姿 | ✗ | △ 460 goals | ✓ `path_m` + `near` + `bearing_bin` | ✗ `near` 只是 1 m 邻近 |
| same-start-v2 | ✓ en | ✗ | ✓ 80 路线 | ✗ | ✓ 40 对同起点/不同目标 | △ `ref_path` / `max_steps` | ✗ |
| geoecpt compact | ✓ en（经 AerialVLN join） | ✓ 384,722 帧 RGB JPEG + 64×64 depth | ✓ 1,886 轨迹 / 4,104 集 | ✓ 8 动作每步 | ✗ | △ poses/actions | ✓ 动作 0，每条末尾 |
| exp-m3 teacher | ✓ en | ✓ 8,941 张 320×240 | ✓ 90 集 / 8,941 步 | ✓ 4 类每步 | △ start/goal object | ✓ `near_goal` / `bearing_bin` | ✓ 72 |
| exp-full s1_direct | ✓ en | ✓ 7,818 张 320×240 | ✓ 90 集 / 7,818 步 | ✓ 4 类每步 | △ start/goal object | ✓ `near_goal` / `bearing_bin` | ✓ 81 |
| Drone-PUR | ✓ en | ✓ 22,248 JPEG | ✗ | ✗ | ✓ 11 任务 / 14 配置 | ✗ | ✗ |

---

## 4. 逐数据集详情

### 4.1 AerialVLN（注解 + 模拟器）

**官方清单对照**

- 官方 HF 镜像 7 个文件：`.gitattributes`、`README.md`、`test.json`、`train.json`、`train_vocab.txt`、`val_seen.json`、`val_unseen.json`。
- 本地 7/7 存在；5 个数据/词表文件字节与官方完全一致：
  - `train.json` 303,722,815 B
  - `val_seen.json` 37,588,493 B
  - `val_unseen.json` 48,982,587 B
  - `test.json` 3,548,819 B
  - `train_vocab.txt` 89,101 B
- `README.md` / `.gitattributes` 是镜像/本地补丁版本，字节与官方不同，但不是数据文件。
- 模拟器 `simulator_tree.json`：277 个期望文件，本地 **277/277 存在，0 大小不符**；25 个 env（`env_1..18, env_20..26`；`env_19` 不在官方树内）；40,541,074,951 B（40.54 GB）。

**实际可用量**

| split | 集数 | 唯一轨迹 | 场景 | 动作步数 | 指令语言 |
|---|---:|---:|---:|---:|---|
| train | 16,386 | 7,326 | 17 | 3,162,458 | en |
| val_seen | 1,818 | 1,154 | 16 | 394,540 | en |
| val_unseen | 2,310 | 942 | 8 | 515,381 | en |
| **train+val** | **20,514** | **9,422** | **25（并集）** | **4,072,379** | **en** |
| test | 文件 3,548,819 B；封存未解析 | — | — | — | — |

**语言**：全部英文。`train+val` 20,514 条指令，CJK=0；非 ASCII 只出现在 11 条指令中（弯引号、度数符号、`›` 等），不是中文。

**图像**：AerialVLN 官方不带预渲染图像；每个 episode 有 `start_position/start_rotation`、`reference_path`（6 维位姿序列）、`goals`、`actions`。图像由 25 个 Unreal 模拟器按需渲染。

**动作**：官方 8 动作，逐步标注：

| action | 含义 | 步长/角度 | train+val 次数 |
|---:|---|---:|---:|
| 0 | STOP | 0 | 20,514（每集末尾 1 次） |
| 1 | MOVE_FORWARD | 5 m | 2,034,644 |
| 2 | TURN_LEFT | 15° | 386,184 |
| 3 | TURN_RIGHT | 15° | 391,168 |
| 4 | GO_UP | 2 m | 546,139 |
| 5 | GO_DOWN | 2 m | 525,150 |
| 6 | MOVE_LEFT | 5 m | 85,881 |
| 7 | MOVE_RIGHT | 5 m | 82,495 |
| 8/9 | **非法值** | — | 84 + 120（仅 train，6 集） |

**STOP**：每个 train/val episode 恰好 1 个动作 0，位于末尾；无中途 STOP、无重复 STOP。test 未读。

**子任务 / 进度**：每个 episode 只有 1 个 goal，没有显式子任务或连续进度标签；`reference_path` 可用于计算路径进度。

**数据质量注意**：

- train 有 6 个 episode 含动作 8/9（共 204 步），超出官方 8 动作空间；
- train 有 9 个 episode 动作长度 = 1（仅有 STOP），疑似起飞失败；
- 镜像 README 提到官方另有 AerialVLN-Verified / AerialVLN-S-Verified，专门修复 corrupt characters、collision actions、takeoff failures；本地是原始镜像，不是 verified 版本。

### 4.2 SAGE-3D VLN（官方 2M 对，本地 0.6%）

**官方清单对照**

官方 README 明示：

- 1,994,510 条轨迹-指令对；
- 929 个训练场景；
- 45 个测试场景（Instruction-Unseen / Trajectory-Unseen / Scene-Unseen 各 15）；
- 1,000 个室内场景；
- 指令层级：5 类 high-level（Add_Object、Scenario_Driven、Relative_Relationship、Attribute-based、Area-based）+ low-level + no-goal；
- 官方明确“Ready for action and image generation”，即官方不直接提供动作/图像，需要下游生成。

官方递归 tree：1,071 个文件 / 9.82 GB：

| 官方类别 | 文件数 |
|---|---:|
| train/Trajectory_train | 929 |
| test/Trajectory_test（3 个 split 合计） | 44（官方 README 称 45 个测试场景；tree 里 high-level 文件为 44，1 个差异未确认） |
| test/Trajectory_test_low-level | 45 |
| test/Trajectory_test_no-goal | 50 |
| README/.gitattributes/src 图 | 3 |
| **合计** | **1,071** |

**本地实际**

- 6 个场景目录：`839992`、`840139`、`840865`、`841012`、`841150`、`841980`。
- 10 个文件：5 个 train + 5 个 test；与官方同名文件字节完全一致。
- 5 个 train：656 条轨迹 / 12,089 条指令 / 109,915 个点。
- 5 个 test：2,831,111 B（封存未解析）。
- 语言：英文；12,089 条指令 CJK=0；非 ASCII 为弯引号等。
- `points` 里 `action` 全空、`camera_images` 全空；官方原始数据不含逐帧动作/图像。

**完整度**

| 口径 | 官方 | 本地 | 完整度 |
|---|---:|---:|---:|
| 场景 | 1,000 | 6 | 0.60% |
| 训练场景 | 929 | 5 | 0.54% |
| 测试场景 | 45 | 5 | 11.1% |
| 轨迹-指令对 | 1,994,510 | 12,089 | 0.61% |
| 文件 | 1,071 | 10 | 0.93% |
| 字节 | 9,818,974,368 | 68,944,765 | 0.70% |

**缺失内容**

- 924/929 个训练场景的原始 JSON；
- 40/45 个测试场景；全部 low-level 与 no-goal test；
- `839934` 的原始 train 文件（官方 `train/Trajectory_train/839934/train_trajectories_overall_0427_839934.json`，13,320,767 B）本地缺失；但本地转换场景 `sage3d_839934/scene.json` 仍有 93 条路线 / 1,665 条指令，来源未确认；
- `840818` 的官方 test 文件（Scene_Unseen 518,680 B + low-level 540,903 B）本地缺失；
- 本地 `841150` 只有 train，没有 test（需确认官方是否提供）。

**子任务 / 进度**

- 本地 7 个转换场景（含 839934）的 `scene.json`：671 条 routes、147 条 multi-stage routes、514 个 stages、12,036 条 route instructions。
- multi-stage 每个 stage 含 `stage` 序号、`waypoint`、`reach_radius_m=1.0`、`goal_object`、`instruction`、`path_m`；route 含 `total_path_m`。这是本地最明确的“子任务 + 导航进度”标注。
- 但原始 SAGE VLN JSON 不含多阶段结构；这些字段来自 SAGE-3D 场景转换/路线装配，属于派生标注。

**STOP**

- 原始 SAGE VLN 没有动作/STOP 标签；只有 `reach_radius_m=1.0` 的几何到达判定。
- 下游采集器（`sim/3dgs`）会在距 waypoint ≤ 1.0 m 时输出 `SAFE_NEUTRAL` 并置 `stop_requested`，但这不是数据集自带标签。

### 4.3 SAGE-3D InteriorGS（场景资产）

- 官方：1,000 个 USDZ 场景，110,895,845,771 B（110.9 GB），license `CC-BY-NC-4.0`，明确“非商业科研教学、不得再分发”。
- 本地：
  - 7 个 `sage3d_*/scene.ply`（INRIA 3DGS），合计 1,221,219,014 B（1.221 GB）；
  - 6 个 collision USD（234,480,124 B）；
  - 6 个 InteriorGS labels（1,465,584 B）；
  - 1 个 sample USDZ（841150，46,488,397 B）+ converted PLY（97,687,491 B）+ 轨迹 JSON（13,054,819 B）；
  - `pubdata/sage3d/usdz/` 为空。
- 完整度：原始 USDZ 1/1,000（0.1%）；转换场景 7/1,000（0.7%）。
- 7 个本地场景均在官方 1,000 场景列表内。
- 缺失：999/1,000 USDZ；993/1,000 转换 PLY；完整 USDZ 集合未保留。

### 4.4 Wanderland（2/335 场景）

**官方清单**

- `wanderland_public_manifest.csv` v1.3，335 个场景：
  - release：v1 293 / v2 42；
  - tier：showcase 91 / training_ready 131 / evaluation_ready 113。

**本地实际**

- 2 个场景，均为 `evaluation_ready`：
  - `10nvbQnL3fUaY8zb5Orh_t3mk7wnal26i`
  - `1MlUucugRAnrx86cpUuQt8fUtxFMddxju`
- 每场景 `episodes.json` 18 集，共 36 集。
- 指令：英文；36/36 条；每集 1 个 goal（radius 3 m）、`reference_path`、`gt_locations`、`gt_steps`。
- 原始字节：3,526,201,839 B（3.53 GB）；转换 3DGS 场景：2,859,827,015 B（2.86 GB）。

**缺失内容**

两个本地场景都没有 `images.tar.gz` / `fisheye.tar.gz` 原始图像：

| 场景 | 缺失 | 官方大小 |
|---|---|---:|
| 10nvb | `fisheye.tar.gz` | 2,327,689,531 B |
| 10nvb | `images.tar.gz` | 843,481,016 B |
| 10nvb | `fisheye_mask.tar.gz` / `images_mask.tar.gz` | 369,817 / 92,632 B |
| 1MlUu | `fisheye.tar.gz` | 113,581,152 B |
| 1MlUu | `images.tar.gz` | 457,635,844 B |

- 两个场景的 `3dgs.ply`、`scene.usdz`、`episodes.json`、`transforms.json`、`raw_pcd.ply`、`sparse/` 均在，可用于 3DGS 渲染。
- 但“原始图像”不完整，不能声称拥有 Wanderland 的完整 RGB 序列。

**动作 / STOP / 子任务 / 进度**

- 无逐帧动作；无显式 STOP；goal radius 3 m。
- `geodesic_distance` 与 `gt_steps` 可作粗粒度进度；`reference_path`/`gt_locations` 是轨迹。
- 无子任务层级。

### 4.5 t5-full-1155（动作/位姿标签语料，0 图像）

**生成清单对照**

- `collection_manifest.json`：600 集 / 24,000 步；`episodes_ok=600`、`episodes_failed=0`。
- 本地：599 集 / 23,960 步；每个 episode 目录固定 4 个文件（actions.jsonl、oracle.jsonl、scene.json、episode_manifest.json）。
- 文件构成：1,200 `.json` + 1,198 `.jsonl` + 1,200 `.log` = 3,598；**0 PNG/JPG/EXR/NPY/NPZ/深度**。

**完整度**

| split | 生成清单 | 本地 | 缺失 |
|---|---:|---:|---|
| train | 463 | 463 | 0 |
| val | 70 | 70 | 0 |
| test | 67 | 66 | `200207` |
| **合计** | **600** | **599** | **1 集（test）** |

- 步数：train 18,520 + val 2,800 + test 2,640 = 23,960；官方 24,000；缺 40 步。
- `actions.jsonl` 的 `frame` 指向 `rgb_*.png`；train+val 21,320 条引用**全部不存在**（`frames_exist=0`）。`rgb_ok=true` 只是采集时元数据，不代表文件还在。
- 结论：**23,960 是动作步数，不是图像数；该语料不能作为视觉训练集**。

**语言**：无。`episode_manifest.json`、`scene.json`、`actions.jsonl`、`oracle.jsonl` 中没有自然语言指令字段。

**动作**：4 类逐步动作（不是 AerialVLN 8 动作）：

| action | 含义 | train+val 次数 |
|---:|---|---:|
| 0 | SAFE_NEUTRAL | 4,360 |
| 1 | FORWARD_SLOW | 13,161 |
| 2 | YAW_LEFT | 1,840 |
| 3 | YAW_RIGHT | 1,959 |
| **合计** | | **21,320** |

**STOP**：无。`action 0` 是 SAFE_NEUTRAL，不是 STOP；没有 `stop_requested`/`stop_expert` 字段。

**子任务 / 进度**：无显式子任务；`oracle.jsonl` 提供逐步 `pose_gt`，可计算几何进度，但没有进度标签。

### 4.6 t5-640-batch（可用的 640×640 视觉 VLN 小集）

**生成清单对照**

- 源：`exp-m3-retrain-20261202/s1_subgoal/collect_train`（75 集 / 7,922 帧）+ `collect_val`（15 集 / 1,019 帧）。
- 输出：90 集 / 8,941 帧；1:1；0 失败/跳过；8,941 PNG 640×640；3,202,754,826 B（3.20 GB）。
- 源与输出逐集帧数一致；manifest 的 `vln.text`、stop 标签逐行一致。

**语言**：英文；90/90 条指令；5 类：Attribute-based 21、Add_Causality 24、Relative_Relationship 12、Scenario_Driven 13、Area-based 20。

**图像**：8,941 张 640×640 PNG；无深度（`SAVE_DEPTH=0`，`depth_file=null`）。

**动作**：4 类逐步动作 + 独立 STOP 标志：

| 字段 | 值 |
|---|---|
| action 0 SAFE_NEUTRAL | 169（train 156 + val 13） |
| action 1 FORWARD_SLOW | 6,241（5,541 + 700） |
| action 2 YAW_LEFT | 1,224（1,065 + 159） |
| action 3 YAW_RIGHT | 1,307（1,160 + 147） |
| **总步数** | **8,941** |
| `stop_requested` / `stop_expert` | **72**（train 59 + val 13） |
| `near_goal` | 72 |

**关键口径**：`action 0 = SAFE_NEUTRAL` 共 169 步，不等于 72 个 STOP；其中 72 步 `stop_requested=true`，另外 97 步是其他安全中性等待。不要把 action 0 直接当 STOP 正例。

**子任务 / 进度**：`vln` 只有单一 `text`、`start_object`、`goal_object`、`step_budget`；没有显式 stage 标签。进度字段有 `bearing_bin`（0–8）、`near_goal`（0/1）、`clearance_m`。

### 4.7 compass-v4（241k 图像 / 12k 指令 / 460 goals）

- 设计：`tools/make_compass_data.py` 从 7 个 SAGE-3D 3DGS 场景渲染；`uavrgb.compass_data.v1`。
- v4：7 场景 / **241,000 位姿图像** / **460 goals** / **12,036 instructions**；14,004,891,066 B（14.0 GB）。
- v1–v4 是增量超集 + 符号链接：物理 40k+96k+72k+145k = **353,000 图**；v4 逻辑 241k 位姿。拷贝 v4 时必须保留符号链接，否则丢 4 个场景。
- 图像：320×240 JPEG（fov 60°，quality 95）。
- 标签（`labels.npz`）：
  - `pose` (N, 5)
  - `bearing_bin` (N, 460) uint8，8 个 bin
  - `near` (N, 460) uint8，1 m 半径
  - `path_m` (N, 460) float32，到目标路径长度
- 语言：英文；12,036 条指令；CJK=0。
- 动作：无逐帧动作；`bearing_bin` 是方向监督，不是动作标签。
- 子任务：460 个 goal；`goals.json` 每条 goal 带多条指令（5 类；12,036/460 平均 26.2 条/目标）。
- 进度：`path_m` + `near` + `bearing_bin`，是本地最完整的导航进度/方向监督。
- STOP：无显式 STOP；`near=1` 只是 1 m 邻近。
- 相对 SAGE 官方：只覆盖 7/1,000 场景（0.7%）；是派生小集，不是完整 SAGE 下载。

### 4.8 same-start-pairs-v2（80 路线 / 40 对）

- 4 个 SAGE 场景 × 20 路线 = **80 路线 / 80 指令**；每场景 10 对，共 **40 对**同起点、不同目标。
- v2 用 `--skip 25` 避开前 25 条 train 航线；v1 已退役（v1 552,324 B；v2 201,037 B）。
- 语言：英文；80/80。
- 无图像、无动作、无 STOP、无连续进度；`ref_path`/`max_steps` 可作路线与预算。
- 用途：同起点对比评测协议；不是训练集。

### 4.9 geoecpt_vln（AerialVLN 派生 RGB-D）

**compact_rgbd**

- 1,886 个 NPZ / 1,886 条轨迹 / 4,104 个 episode / 25 个 env；6,946,643,808 B（6.95 GB）。
- 每个 NPZ：`meta_json`、`poses` (T,7)、`actions` (T,)、`rgb_jpeg` (T,)、`depth_zlib` (T,)；depth 64×64。
- 帧数：384,722（manifest 分 split 合计一致）。
- 动作：AerialVLN 8 动作；每条轨迹末尾 action 0（STOP），共 1,886 STOP。
- 语言：NPZ 本身**不含指令文本**；通过 `episode_ids` join AerialVLN JSON 获得英文指令。
- 子任务/进度：无显式标签；poses/actions 可计算。

**split（manifest）**

| split | 场景 | 轨迹 | episode | 帧 |
|---|---:|---:|---:|---:|
| train | 17 | 1,464 | 3,255 | 297,907 |
| val_seen | 16 | 234 | 377 | 45,547 |
| val_unseen | 8 | 188 | 472 | 41,268 |
| **合计** | — | **1,886** | **4,104** | **384,722** |

**features_r50_bert_strat20**

- 1,878/1,886 轨迹成功；382,525 帧；26,043,239,582 B（26.04 GB）；8 条缺失。
- BERT 指令特征 564,826,798 B。

**dagger_m15_strat20**

- round1 beta=0.50：249/255，31,007 帧；round2 beta=0.25：249/255，35,482 帧；合计 **498 轨迹 / 66,489 帧**；4,404,233,518 B（4.40 GB）。
- 每轮 6 条未采到。

**注意**：`collect_m1_strat20/summary.json` 记录 `total_collected=0, skipped=1886`，说明该采集 pass 实际是 no-op；compact 数据早于该 pass，manifest 与 NPZ 仍一致。

### 4.10 exp-m3 / exp-full teacher + DAgger

| 集合 | 集数 | 帧 | STOP | 语言 | 图像 | 大小 |
|---|---:|---:|---:|---|---|---:|
| exp-m3 collect_train | 75 | 7,922 | 59 | en | 320×240 PNG | — |
| exp-m3 collect_val | 15 | 1,019 | 13 | en | 320×240 PNG | — |
| **exp-m3 teacher 合计** | **90** | **8,941** | **72** | en | 8,941 PNG | 3.69 GB |
| exp-m3 collect_dagger | 45 | 4,935 | 25 | en | 4,935 PNG | 2.01 GB |
| exp-full collect_train | 75 | 6,903 | 67 | en | 320×240 PNG | — |
| exp-full collect_val | 15 | 915 | 14 | en | 320×240 PNG | — |
| **exp-full teacher 合计** | **90** | **7,818** | **81** | en | 7,818 PNG | 4.86 GB |
| exp-full collect_dagger | 45 | 3,942 | 19 | en | 3,942 PNG | — |

- 动作：4 类（0 SAFE_NEUTRAL / 1 FORWARD_SLOW / 2 YAW_LEFT / 3 YAW_RIGHT）；STOP 由 `stop_requested` 单独给出。
- 子任务/进度：`vln.start_object`/`goal_object`、`bearing_bin`、`near_goal`、`clearance_m`。
- 注意：exp-m3 与 exp-full 是不同 rollout 集（8,941 vs 7,818 帧），不是副本。

### 4.11 Drone-PUR（相关但非 VLN）

- benchmark：22,248 图 / 20,051 题 / 11 任务（14 配置）；40,464,211,985 B（40.46 GB）。
- 每源图数：AnimalDrone 403、DroneBird 434、DroneCrowd 641、Dronemillion 8,046、DroneRGBT 1,234、DroneVehicle 5,311、MDMT 4,851、MDOT 531、VisDrone 797；合计 22,248。
- 语言：英文 QA；选择题 18,431 题；OD 为开放多框。
- 无轨迹/动作/子任务/导航进度/STOP；不是 VLN 数据。
- training-source：只有 `Dronemillion/DM_002`，2,638 完整 jpg + 28 `.partial`；22.06 GB；不能声称覆盖完整训练集。
- 模型：UAV-PUR-4B 3/3 分片完整（8.89 GB）；UAV-PUR-8B 2/5 分片且均 `.partial`（3.94 GB），不可直接加载。

---

## 5. 语言汇总

| 数据集 | 语言 | 指令/文本量 | CJK | 备注 |
|---|---|---|---:|---|
| AerialVLN | en | 20,514 | 0 | 非 ASCII 仅弯引号/度数符号 |
| SAGE-3D VLN（本地） | en | 12,089 | 0 | 非 ASCII 为弯引号等 |
| Wanderland（本地） | en | 36 | 0 | 每集 1 条 |
| t5-full | **无** | 0 | 0 | 纯动作/位姿语料 |
| t5-640 | en | 90 | 0 | 继承 SAGE 指令 |
| compass-v4 | en | 12,036 | 0 | 继承 SAGE 指令 |
| same-start-v2 | en | 80 | 0 | 继承 SAGE 指令 |
| geoecpt | en | 经 AerialVLN join | 0 | NPZ 不内嵌文本 |
| exp-m3 / exp-full | en | 90 / 90 | 0 | 继承 SAGE 指令 |
| Drone-PUR | en | 20,051 题 | 0 | UAV QA，不是 VLN |
| AirVLN | （未下载） | 0 | — | 官方预期英文 |

**结论：本地没有任何中文 VLN 指令数据。** 若用户需要中文，当前 0 条；只能从英文翻译或另找中文 UAV VLN 数据。

---

## 6. 动作空间与 STOP 口径（易混淆点）

### 6.1 两套完全不同的动作空间

| 体系 | 动作数 | 定义 | 出现数据 |
|---|---:|---|---|
| **AerialVLN 8 动作** | 8 | 0 STOP；1 forward 5 m；2 left 15°；3 right 15°；4 up 2 m；5 down 2 m；6 left 5 m；7 right 5 m | AerialVLN、geoecpt compact、geoecpt DAgger |
| **uav_rgb 4 动作** | 4 | 0 SAFE_NEUTRAL；1 FORWARD_SLOW；2 YAW_LEFT；3 YAW_RIGHT | t5-full、t5-640、exp-m3、exp-full |

**不要把两套动作的 `0` 混为一谈：**

- AerialVLN `0` = STOP，且每集末尾必有 1 个；
- t5-full/t5-640 `0` = SAFE_NEUTRAL，**不是 STOP**。

### 6.2 STOP 标注的真实定义

| 数据 | STOP 字段/动作 | 正例数 | 说明 |
|---|---|---:|---|
| AerialVLN | action 0 | 20,514（train+val） | 每集末尾；test 未读 |
| geoecpt compact | action 0 | 1,886 | 每条轨迹末尾 |
| t5-640 | `stop_requested` / `stop_expert` | **72** | train 59 + val 13；action 0 另有 97 个非 STOP 的 SAFE_NEUTRAL |
| exp-m3 teacher | `stop_requested` | **72** | t5-640 源 |
| exp-full teacher | `stop_requested` | **81** | 67 + 14 |
| exp-m3 DAgger | `stop_requested` | 25 | 45 集 |
| exp-full DAgger | `stop_requested` | 19 | 45 集 |
| t5-full | 无 | 0 | 只有 SAFE_NEUTRAL |
| SAGE-3D VLN | 无 | 0 | 只有 `reach_radius_m=1.0` |
| Wanderland | 无 | 0 | goal radius 3 m |
| compass | 无 | 0 | `near` 1 m 邻近 |
| same-start | 无 | 0 | — |
| Drone-PUR | 无 | 0 | 非导航 |

### 6.3 为什么 72 不是 169

`t5-640` 的 `action 0` 共 169 步，但 `stop_requested=true` 只有 72 步：

- 72 步：到达目标附近，`near_goal=1`，输出 SAFE_NEUTRAL 并请求 STOP；
- 97 步：避障/等待/规划失败等安全中性动作，不请求 STOP。

因此：

- **动作分类**用 4 类（0 是 SAFE_NEUTRAL）；
- **STOP 检测**必须用 `stop_requested`/`stop_expert`，不能用 `action == 0`；
- 若把 action 0 当 STOP 正例，正例会从 72 膨胀到 169，指标会失真。

---

## 7. 实际可用数据量（按“能拿来做甚么”排序）

### 7.1 可直接用于视觉训练/微调（VLN 或相关 VLM）

| 数据 | 可用量 | 语言 | 图像 | 动作 | STOP | 备注 |
|---|---:|---|---|---|---|---|
| **t5-640** | 90 集 / 8,941 帧 | en | 640×640 | 4 类 | 72 | 小，但语言+图像+动作+STOP 齐全 |
| **geoecpt compact** | 1,886 轨迹 / 384,722 帧 | en（join） | RGB JPEG + 64×64 depth | 8 类 | 1,886 | 需 AerialVLN 指令 join |
| **exp-m3 teacher** | 90 集 / 8,941 帧 | en | 320×240 | 4 类 | 72 | t5-640 源 |
| **exp-full teacher** | 90 集 / 7,818 帧 | en | 320×240 | 4 类 | 81 | 另一组 rollout |
| **AerialVLN** | 20,514 集 / 4.07M 动作 | en | 25 模拟器按需渲染 | 8 类 | 20,514 | 最大语言+动作资源；需模拟器 |
| **Drone-PUR** | 22,248 图 / 20,051 题 | en | JPEG | 无 | 无 | 不是 VLN，可做 VLM 感知/推理 |

### 7.2 可做渲染 / teacher 生成 / 表征学习，但不是完整 VLN 训练集

| 数据 | 可用量 | 缺什么 |
|---|---|---|
| **SAGE-3D 本地 6 场景** | 656 轨迹 / 109,915 点 / 12,089 指令 / 7 个 3DGS | 无动作、无图像、无 STOP；官方 1,000 场景中本地只有 6 个 VLN 场景 / 7 个 3DGS |
| **compass-v4** | 241,000 图 / 460 goals / 12,036 指令 | 无动作、无 STOP；只有 7 个 SAGE 场景 |
| **Wanderland 2 场景** | 36 集 / 2 个 3DGS | 无原始图像（images/fisheye tar 缺失）、无动作、无 STOP |
| **same-start-v2** | 80 路线 / 40 对 | 无图像、无动作、无 STOP；评测协议 |
| **t5-full** | 599 集 / 23,960 动作步 / 位姿 | 0 图像、无语言、无 STOP；不能做视觉训练 |
| **Mip-NeRF 3 场景** | 3 个预训练 PLY / 18 路线 | 无源图像；6/9 场景缺失 |
| **Callinstrasse** | 1 场景 / 6 路线 / 511 MB PLY | 源下载 rc=18；2.4 MB partial |

### 7.3 完全不可用 / 未下载

AirVLN（0）、AirSim10K（0）、MatrixCity（0）、OpenFly 数据（0）、SAGE-3D 993/1,000 场景（未下载）、Wanderland 333/335 场景（未下载）。

---

## 8. 缺失与风险清单（按影响排序）

### 8.1 高影响

1. **SAGE-3D 官方 1,994,510 对，本地只有 12,089 对（0.61%）**：
   - 929 个训练场景只下载 5 个；
   - 45 个测试场景只下载 5 个；
   - low-level/no-goal 全部缺失；
   - `839934` 原始 train、`840818` test 缺失。
   - 影响：任何“在 SAGE-3D 上训练/评测”的结论都必须注明是 6 场景子集，不能外推到官方 1,000 场景。

2. **SAGE-3D InteriorGS 1,000 场景只落地 7 个（0.7%）**：
   - 官方 USDZ 110.9 GB，本地 1 个 sample USDZ；
   - `pubdata/sage3d/usdz/` 为空。
   - 影响：不能声称拥有完整 SAGE-3D 场景库；compass/t5-640/teacher 集都只是这 7 个场景的派生。

3. **t5-full 已核实的 21,320 条 RGB 引用全部缺失（test 未读，不能断言 test）**：
   - `actions.jsonl` 的 `frame` 指向 `rgb_*.png`，train+val 21,320 条引用全部不存在；
   - 全树 0 个 PNG/JPG/EXR/NPY/NPZ/深度文件；
   - `rgb_ok=true` 是采集时元数据，不是文件存在证明；
   - 影响：t5-full 不能作为视觉训练集；只能做动作/位姿/标签侧分析。

4. **Wanderland 两个本地场景都缺原始图像**：
   - 10nvb 缺 `fisheye.tar.gz` 2.33 GB + `images.tar.gz` 843 MB + masks；
   - 1MlUu 缺 `fisheye.tar.gz` 113.6 MB + `images.tar.gz` 457.6 MB；
   - 影响：只能从 3DGS PLY/USDZ 渲染，不能复现原始 fisheye RGB 序列。

5. **AirVLN / AirSim10K / MatrixCity / OpenFly 数据为 0**：
   - AirVLN 只有 237 B 日志；AirSim10K 只有 398 B marker；MatrixCity 空目录；OpenFly 只有 24.5 MB 代码快照；
   - 影响：不能做这些 benchmark 的对比。

### 8.2 中影响

6. **AerialVLN 原始镜像含 204 个非法动作（8/9）和 9 个长度 1 的 episode**：
   - 6 个 train episode 含 8/9；9 个 train episode 只有 STOP；
   - 官方 AerialVLN-Verified 专门修复这类问题；本地不是 verified 版本。
   - 影响：训练前应过滤/重映射非法动作与空轨迹。

7. **geoecpt features 少 8/1,886 条轨迹；DAgger 每轮少 6/255**：
   - 影响：feature-based 训练/评测的覆盖率不是 100%。

8. **Drone-PUR training-source 只有 DM_002 分片**：
   - 2,638 完整 jpg + 28 `.partial`；不能代表完整训练集。
   - UAV-PUR-8B 2/5 分片且均 `.partial`，不可直接加载。

9. **Callinstrasse 源下载 rc=18**：
   - PLY 511 MB 已组装可用，但源文件不完整（2.4 MB `.partial`）；不能声称源下载完整。

10. **SAGE-3D `840818` 本地不存在**：
    - 官方有 Scene_Unseen 518,680 B + low-level 540,903 B；本地缺失。
    - 旧文档称其为“封存场景”，但实际是未下载，不是“已封存”。

### 8.3 低影响 / 许可风险

11. **SAGE-3D / InteriorGS 是 CC-BY-NC-4.0，明确“不得再分发”**：
    - compass、same-start、t5-640、teacher/DAgger 全部继承该限制；
    - 不能随代码包/公开仓库上传原始数据、图像、PLY。
12. **AerialVLN 原始 license 是学术使用条款，镜像卡写 Apache-2.0**：
    - 再分发前必须人工确认。
13. **luigi license UNKNOWN；synthetic 是自建**：
    - 不能作为公开数据来源宣传。
14. **Mip-NeRF 360 只有预训练 PLY，无源图像；Inria PLY 条款未核实**：
    - 不能声称拥有完整 Mip-NeRF 360 数据集。

---

## 9. 证据与复现

### 9.1 本次新增脚本（本目录 `scripts/`）

| 脚本 | 用途 |
|---|---|
| `inspect_vln_schema.py` | 打印 AerialVLN/SAGE/Wanderland JSON 顶层结构与样本字段 |
| `inspect_episode_details.py` | 统计 AerialVLN 动作/语言/路径，SAGE 指令/点，Wanderland gt_steps |
| `count_aerialvln.py` | 统计 AerialVLN 各 split 集数/轨迹/场景/动作/语言/STOP |
| `anomaly_aerialvln.py` | 检查中途 STOP、重复 STOP、动作 8/9、长度 ≤5 |
| `count_sage_vln.py` | 统计 SAGE 各 train 文件轨迹/指令/点/动作/相机/CJK |
| `count_t5full.py` | 统计 t5-full 各 split 动作/STOP/帧引用/帧存在 |
| `count_t5640.py` | 统计 t5-640 各 split 动作/STOP/PNG/语言/指令类型 |
| `count_geoecpt.py` | 统计 compact NPZ 轨迹/帧/动作/末尾 STOP |
| `count_stop_flags.py` | 统计 exp-m3/exp-full 的 stop_requested/stop_expert/语言 |
| 官方清单快照 | `work/official_lists/`（本地工作区；不随 GitHub 上传） |

### 9.2 关键命令

```bash
# AerialVLN 三个 split 的集数/轨迹/动作/语言
python3 -I scripts/count_aerialvln.py \
  /root/rivermind-data/uav_rgb/downloads/AerialVLN/train.json \
  /root/rivermind-data/uav_rgb/downloads/AerialVLN/val_seen.json \
  /root/rivermind-data/uav_rgb/downloads/AerialVLN/val_unseen.json

# AerialVLN 动作异常
python3 -I scripts/anomaly_aerialvln.py \
  /root/rivermind-data/uav_rgb/downloads/AerialVLN/train.json

# SAGE-3D 5 个 train 文件
python3 -I scripts/count_sage_vln.py \
  /root/rivermind-data/uav_rgb/pubdata/sage3d/vln/839992/train/train_trajectories_overall_0107_839992.json \
  /root/rivermind-data/uav_rgb/pubdata/sage3d/vln/840139/train/train_trajectories_overall_0199_840139.json \
  /root/rivermind-data/uav_rgb/pubdata/sage3d/vln/840865/train/train_trajectories_overall_0762_840865.json \
  /root/rivermind-data/uav_rgb/pubdata/sage3d/vln/841012/train/train_trajectories_overall_0247_841012.json \
  /root/rivermind-data/uav_rgb/pubdata/sage3d/vln/841150/train/train_trajectories_overall_0590_841150.json

# t5-full / t5-640 / geoecpt / exp sets
python3 -I scripts/count_t5full.py /root/rivermind-data/uav_rgb/t5-full-1155
python3 -I scripts/count_t5640.py /root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205
python3 -I scripts/count_geoecpt.py /root/rivermind-data/geoecpt_vln/compact_rgbd
python3 -I scripts/count_stop_flags.py /root/rivermind-data/uav_rgb/exp-m3-retrain-20261202/s1_subgoal
python3 -I scripts/count_stop_flags.py /root/rivermind-data/uav_rgb/exp-full_1019-1117-0828/s1_direct
```

### 9.3 官方清单快照

本次从 hf-mirror API 拉取的官方树/README 保存在本地工作区：

```
audit-2026-12-04-alvln/work/official_lists/
  sage3d_vln_README.md
  sage3d_vln_all.jsonl          # 1,071 files, 946 scene ids
  sage3d_interiorgs_tree.json   # 第一页
  igs_all.jsonl                 # 1,000 USDZ
  aerialvln_tree.json           # 7 files
  wanderland_public_manifest.csv
```

这些快照不随 GitHub 上传；MD 中的官方数字来自上述文件。

---

## 10. 边界与未确认项

### 10.1 已核实

- AerialVLN 注解 5 个数据/词表文件字节与官方一致；模拟器 277/277 文件、0 大小不符；
- AerialVLN train/val 20,514 集、9,422 轨迹、4,072,379 动作、20,514 STOP；
- SAGE 本地 10 个文件与官方同名文件字节一致；12,089 条指令、656 轨迹、109,915 点；
- SAGE 官方 README 的 1,994,510 对 / 929 train / 45 test / 1,000 scenes；
- InteriorGS 官方 1,000 USDZ；本地 7 转换场景；
- Wanderland 官方 manifest 335 场景；本地 2；
- t5-full 599/600、train+val 21,320 条帧引用 0 存在；t5-640 90/8,941、72 STOP；
- compass 241k/460/12,036；same-start 80 路线；geoecpt 1,886/384,722；
- Drone-PUR 22,248/20,051/11。

### 10.2 未确认

- AerialVLN test 的集数/轨迹数（封存未解析）；
- SAGE test 5 个本地文件的样本内容（封存未解析）；
- SAGE 官方 README 称 45 个 test scenes，但递归 tree 的 high-level test 文件为 44 个；这 1 个差异是镜像缺文件、场景合并还是 split 计数口径，未确认；
- SAGE `839934` 转换场景 93 条路线/1,665 条指令的具体来源（原始 train 文件本地缺失）；
- t5-full 的 RGB 帧是被删除、从未落盘，还是在别处；
- geoecpt features 8 条缺失的具体原因；
- Drone-PUR training-source 官方完整分片数/总规模（本地只有一个分片，无法反推百分比）；
- Mip-NeRF 360 的 Inria PLY 再分发条款；
- luigi 的原始 license/尺度/位姿。

### 10.3 本次没有做

- 没有训练、没有重渲染、没有改数据/标签/阈值/权重；
- 没有下载缺失的 SAGE VLN 场景、333 个 Wanderland 场景、999 个 USDZ、AirVLN/AirSim10K/MatrixCity/OpenFly 数据；
- 没有解析封存 test 的样本；
- 没有把原始数据/图像/PLY/权重上传到 GitHub；本 MD 只含统计与路径。

---

## 11. 发布建议

1. **对外表述统一用“本地子集”**：
   - “SAGE-3D 本地 6 场景 / 12,089 指令”；
   - “Wanderland 本地 2/335 场景”；
   - “AerialVLN 注解+25 模拟器完整”；
   - “t5-full 0 图像，不能做视觉训练”。
2. **不要写“SAGE-3D 已下载完整”**：官方 2M 对，本地 0.61%。
3. **不要写“t5-full 23,960 张图”**：23,960 是动作步数，图像为 0。
4. **STOP 指标统一用 `stop_requested`/`stop_expert`**，不要用 `action==0`；t5-640 的 72 不是 169。
5. **许可**：SAGE/InteriorGS 派生数据（compass、same-start、t5-640、teacher/DAgger）不得随公开仓库再分发原始数据/图像/PLY；只发布统计、脚本、文档。
