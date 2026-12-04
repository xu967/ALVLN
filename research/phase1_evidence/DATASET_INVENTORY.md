# ALVLN 全量数据集盘点（审计稿）

- 日期：2026-12-04
- 性质：只读盘点。未修改、未训练、未重生成、未复制任何大数据；所有产物只写在本目录。
- 机器可读版本：`DATASET_INVENTORY.json`（本文件的事实源；字段更全）
- 扫描器：`inventory_scan.py`（标准库、限深、默认不跟随符号链接、`(dev,ino)` 防循环）
- 抽样哈希：`hash_sample.py`（sha256，全文件或前 N 字节，逐项记录算法与字节数）
- 版本关系图：`dataset_version_graph.md`

## 0. 结论摘要

| 口径 | 字节（逻辑大小） | 说明 |
|---|---:|---|
| 14 个数据集家族 / 27 条物化记录 | **202.1 GB** | 含 teacher/DAgger 训练集；不含模型权重 |
| 扫描根内的数据集载荷（不含 teacher sets） | **191.6 GB** | 含 geoecpt_vln 37.4 GB、Drone-PUR 数据 62.5 GB |
| 核心 ALVLN/uav_rgb 数据（不含 geoecpt、Drone-PUR、teacher sets） | **91.6 GB** | compass 34.3 GB + AerialVLN 40.9 GB + 其他场景/重渲染 |
| 模型权重（单列，不计入数据） | **22.4 GB** | UAV-PUR-4B 8.89 GB 完整；8B 3.94 GB 部分；DINOv3 约 9.6 GB；学生 ckpt 538 KB |

关键判断：

1. `t5-full-1155` 与 `t5-640-batch-20261204-0205` **没有派生关系**。前者是程序化 Gazebo 柱状世界（`uavrgb.geom.v3`，episode id 200000–200599），后者是 SAGE-3D 3DGS 场景（`3dgs.v1`）的 640 重渲染子集。共用 “t5” 前缀只是任务编号巧合。
2. **异常项（high）**：`t5-full-1155` 有 599 个 manifest / 23,960 步，但全树只有 **1,200 个 .json + 1,198 个 .jsonl + 1,200 个 .log = 3,598 个文件，0 个 RGB/深度文件**；`actions.jsonl` 的 `frame` 指向 `rgb_*.png`，文件不存在。**23,960 是动作步数，不是图像数**；不能直接当视觉训练集，也不是 SAGE 指令数据。`test` 仍只记录存在性。
3. `compass-v1 → v2 → v3 → v4` 是**增量超集**，不是四次独立重渲染：后一版通过符号链接复用前一版场景目录；抽样 JPEG 逐字节相同。物理上共 353,000 张图，v4 逻辑上覆盖 241,000 个位姿。
4. `AerialVLN` 的 JSON 与 25 个模拟器环境均已完整下载；`val_seen.json` 的 sha256 与 manifest 的 LFS 哈希一致。`test.json` 按封存要求只 stat，未读取。
5. `Drone-PUR` benchmark test 完整（22,248 图 / 20,051 题 / 11 任务）；training-source 只有 `Dronemillion/DM_002` 一个分片（2,638 张完整 jpg + 28 个 `.partial`）；UAV-PUR-8B 只有 2/5 个分片且均为 `.partial`。

## 1. 盘点范围与方法

扫描根（按任务给定顺序）：

```
/root/rivermind-data/uav_rgb/datasets
/root/rivermind-data/uav_rgb/downloads
/root/rivermind-data/uav_rgb/pubdata
/root/rivermind-data/uav_rgb/t5-full-1155
/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205
/root/rivermind-data/uav_rgb/3dgs-scenes
/root/rivermind-data/uav_rgb/archive
/root/rivermind-data/uav_rgb/release-v1-20261204-task54
/root/rivermind-data/uav_datasets
/root/rivermind-data/datasets
/root/rivermind-data/geoecpt_vln
/root/rivermind-fs/data
/root/claude-code-backup-20261028/code/ALVLN/references
```

反查配置：`/root/claude-code-backup-20261028/code/uav_rgb` 内的 `train.py`、`proto/*`、`tools/*`、`sim/*`、`config/*`、`docs/*`。

方法要点：

- 先读小索引/manifest/NOTES/audit.json/`meta.json`/`batch_report.json`，再用 `find`/目录计数；没有遍历百万文件，没有全量哈希。
- 深度：`downloads` 到 10 层（Unreal `Content/Paks` 与 `Engine/Binaries`）；`rivermind-fs/data`、`pubdata` 到 6 层；其余 3–4 层。各根最佳扫描口径合计约 **397,013 次文件 stat**（含少量重复扫描），0 个权限错误，0 个目录循环。
- 抽样哈希 8 个文件：`AerialVLN/val_seen.json`（37,588,493 B，全文件）、6 张 compass JPEG、1 张 t5-640 PNG、1 张 Drone-PUR JPEG。算法均为 sha256。
- 大小口径：优先报告**逻辑字节**（文件大小之和）。符号链接不跟随；硬链接可能重复计数。`AerialVLN` 模拟器存在跨 env 的 Engine 共享文件，唯一磁盘占用低于逻辑值。

### 排除规则

- `archive/`、`release-v1-*/`、`ALVLN/references/` 记录为**非数据集**（代码/发布/资料），不计入数据总量。
- `exp-*`、`eval_*`、`runs_*`、`videos/`、checkpoint、日志默认视为实验输出；只有明确承载 teacher/DAgger 的 `collect_train/val/dagger` 子目录单独入账。
- `compass-v*` 的符号链接只按物理位置计一次；v1–v4 是同一库的版本，不当作四个独立来源。
- `t5-640` 是 `exp-m3-retrain` 的重渲染子集，不当作独立来源。
- `SAGE-3D sample` 中 841150 的 PLY/USD 与其它目录存在硬链接；按逻辑大小记录，唯一磁盘更小。
- 封存测试只记录清单/聚合值与文件大小；不读取样本、不导出、不调参。
- 不扫描 `/root/rivermind-fs` 全盘（inode 满）；不扫描 `/root` 全盘；不进入 `lost+found`；不访问权限 0700 的 `exp-paper-local-control-20261121-6IY4LE`。

## 2. 数据集家族总表

| # | 家族 | 记录数 | 逻辑大小 | 独立来源? | 状态/一句话 |
|---:|---|---:|---:|---|---|
| 1 | t5-full 程序化标签语料 | 1 | 28.9 MB | 是 | 599 集 / 23,960 步；0 PNG；test 封存 |
| 2 | t5-640 SAGE-3D 重渲染 | 1 | 3.20 GB | 否 | 90 集 / 8,941 帧；exp-m3 的 1:1 640 重渲染 |
| 3 | compass 位姿图像库 v1–v4 | 4 | 34.33 GB | 是 | 逻辑 4 万→10.4 万→16.8 万→24.1 万位姿；物理 35.3 万图 |
| 4 | same-start pairs v1/v2 | 2 | 0.75 MB | 是 | 每版 4 场景 ×10 对 = 40 对 / 80 集；v2 当前 |
| 5 | AerialVLN 注解 + 模拟器 | 2 | 40.94 GB | 是 | 完整；train/val 20,514 集；25 个 Unreal env |
| 6 | Wanderland 原始 + 转换场景 | 2 | 6.39 GB | 是 | 仅 2/335 场景；每场景 18 集 |
| 7 | SAGE-3D 场景 + VLN + 标签 | 3 | 1.88 GB | 是 | 7 个转换场景 / 671 条可行路线 / 656 条训练轨迹 |
| 8 | Mip-NeRF 360 预训练 3DGS | 1 | 4.26 GB | 是 | bicycle/garden/stump 三个 PLY；无源图 |
| 9 | LUH Callinstrasse 3DGS | 1 | 0.60 GB | 是 | 1 场景 / 6 路线；原始下载 rc=18，PLY 可用 |
| 10 | dylanebert luigi 3DGS | 1 | 0.99 MB | 是 | pilot；license UNKNOWN |
| 11 | synthetic corridor 3DGS | 1 | 11.3 MB | 是 | 自建合成场景；无路线 |
| 12 | Drone-PUR benchmark + 部分训练源 | 2 | 62.53 GB | 是 | test 完整；训练源仅 1 个 Dronemillion 分片 |
| 13 | geoecpt_vln（AerialVLN 派生） | 3 | 37.39 GB | 否 | 1,886 条 RGB-D 轨迹；26 GB 特征；498 条 DAgger |
| 14 | exp-m3 / exp-full teacher + DAgger | 3 | 10.55 GB | 否 | 90 集 teacher 示范；exp-m3 是 t5-640 的直接来源 |

> 合计 27 条记录 = 202.1 GB。`wanderland` 家族同时包含原始下载和转换场景（两种不同产物，均保留）；`SAGE-3D` 家族同时包含转换场景、VLN 注解和标签/碰撞资产。

## 3. 逐数据集记录

### 3.1 t5-full-1155（程序化标签语料）

- 绝对路径：`/root/rivermind-data/uav_rgb/t5-full-1155`
- kind：程序化 Gazebo/SDF 导航标签语料；**manifest-only**（无 RGB 帧）
- source：`sim/tools/collect_parallel.py`；模板 `sim/worlds/uav_rgb.sdf`；teacher `plan_action` / `uavrgb.teacher.v3`
- version/schema：`navlab.episode.v1` / `navlab.scene.v1`；`uavrgb.geom.v3`；split 规则 `sha256("uavrgb.geom.v3:<gid>") % 100`
- license：未知（树内无 LICENSE/NOTICE）
- splits：train 463 集 / 18,520 步；val 70 / 2,800；test 66 / 2,640（封存）
- counts：599 集 / 23,960 步；420 个唯一 geometry；每集 4 个文件；文件构成 **1,200 .json + 1,198 .jsonl + 1,200 .log = 3,598**；**0 个 PNG/JPG/EXR/NPY/NPZ/深度文件**。23,960 是步数，不是图像数。
- 异常项 `t5-full-missing-rgb`（high，未解决）：`actions.jsonl` 的 `frame` 指向 `rgb_*.png`；已核验 train+val 的 2,800 条 frame 引用**全部**以 `.png` 结尾，但这些文件不存在；test 未读取。磁盘 `du -sh` 为 **40M**（逻辑 28,928,529 B）。用途未明：不能作为视觉训练集，不能声称 “23,960 张图”。
- format：每集 `actions.jsonl`、`oracle.jsonl`、`scene.json`、`episode_manifest.json`；相机 320×240，fx=fy=277.128，cx=160，cy=120
- size：28,928,529 B
- provenance：collection_manifest 记录 600 集 / 24,000 步成功；audit.json 记录 599 / 23,960。缺失 test 集 `200207`，但其 `logs/collect_scene_200207.log` 与 `logs/sim_scene_200207.log` 存在。
- used_by：`sim/tools/test_split_manifest.py:140`（历史测试）；当前 `train.py` 未引用
- sealed：test 是；只使用 audit.json 聚合与目录计数
- confidence：高（计数/无 PNG）；高（split 几何）
- unknowns：RGB 帧去哪了；是否可重生成；200207 为何缺失；license

### 3.2 t5-640-batch-20261204-0205（SAGE-3D 重渲染子集）

- 路径：`/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205`
- kind：SAGE-3D teacher 集的 640×640 重渲染训练集
- source：`exp-m3-retrain-20261202/s1_subgoal/collect_train`（75）+ `collect_val`（15），经 `tools/rerender_640.py`
- version/schema：`navlab.episode.v1`；`3dgs.v1`；`t05.rerender640.batch_report.v1`
- license：继承 SAGE-3D `CC-BY-NC-4.0` + InteriorGS 非商业/不再分发条款
- splits：train 75 集 / 7,922 帧；val 15 / 1,019；total 90 / 8,941
- counts：4 个场景（840139/841012/841150 各 25 集；839992 15 集）；STOP 正例 72；失败/跳过 0
- format：`rgb_XXXXX.png` 640×640 + actions/oracle/scene/episode_manifest/replay_report；fx=fy=554.256，cx=cy=320；无深度（SAVE_DEPTH=0）
- size：3,202,754,826 B
- provenance：2026-12-04 02:05–02:21，989 s，90/90 成功；源帧 7,922+1,019 与输出帧数完全一致，证明 1:1 重渲染
- used_by：`proto/train_direct_vln.py:53-54` 的 `DEFAULT_TRAIN_ROOT` / `DEFAULT_VAL_ROOT`
- sealed：否
- confidence：高
- unknowns：无深度；未做全量 `--compare-source`（单集相关性 0.9966 为前序结论）；与 `t5-full-1155` 无派生关系

### 3.3 compass-v1 / v2 / v3 / v4

共同点：`tools/make_compass_data.py` 从 SAGE-3D 3DGS 场景渲染；`uavrgb.compass_data.v1`；每场景 `images/*.jpg`（320×240，fov 60）、`clip_image.npy`、`clip_text.npz`、`labels.npz`、`goals.json`、`meta.json`、`poses.png`；license 继承 SAGE-3D；7 个场景的 goals 总数 460，instructions 总数 12,036。

| 版本 | 路径 | 新渲染场景 | 符号链接复用 | 逻辑位姿 | 新增位姿 | 图数（新） | 大小 |
|---|---|---|---|---:|---:|---:|---:|
| v1 | `datasets/compass-v1` | 7 个全部 | — | 40,000 | 40,000 | 40,000 | 4,208,921,832 B |
| v2 | `datasets/compass-v2` | 839992/840139/841012/841150，各 24k | 839934/840865/841980 → v1 | 104,000 | 96,000 | 96,000 | 9,275,453,383 B |
| v3 | `datasets/compass-v3` | 839934/840865/841980，各 24k | 839992/840139/841012/841150 → v2 | 168,000 | 72,000 | 72,000 | 6,838,700,981 B |
| v4 | `datasets/compass-v4` | 839992 34k、840139 78k、841150 33k | 4 个 → v3 | **241,000** | 145,000 | 145,000 | 14,004,891,066 B |

- v1 每场景位姿：839934 3,000；839992 8,000；840139 8,000；840865 3,000；841012 8,000；841150 8,000；841980 2,000。
- v4 每场景逻辑位姿：24k/34k/78k/24k/24k/33k/24k = 241k；与 `docs/HANDOFF.md`、`progress.md` 的 “24.1 万”一致。
- 版本关系证据：抽样 `839992/000000.jpg` 与 `004000.jpg` 在 v1/v2 逐字节相同；`839934/000000.jpg` 在 v1/v3 相同；`840139/000000.jpg` 在 v2/v4 相同。说明后一版复用前一版已渲染前缀，再追加新位姿，**不是独立重渲染**。
- 物理图数：40k+96k+72k+145k = **353,000**；v4 单独拷贝时必须带符号链接，否则丢 4 个场景。
- used_by：`train.py:39` 默认 `UAVRGB_COMPASS_DATA=.../compass-v4`；`exp-m3-retrain-20261202/run_config.json`；`tools/probe_goal_likelihood.py:213`；v3 被 M4-0c bearing-net 实验引用。
- confidence：高；unknowns：复用前缀只做了抽样哈希，未全量比对。

### 3.4 same-start-pairs-v1 / v2

- v1 路径：`/root/rivermind-data/uav_rgb/datasets/same-start-pairs-v1`；size 552,324 B
- v2 路径：`/root/rivermind-data/uav_rgb/datasets/same-start-pairs-v2`；size 201,037 B
- kind：同起点、不同目标的任务对（评测用）；source `tools/make_same_start_pairs.py`
- version/schema：SAGE-3D scene JSON，含 `routes` + `multi_stage_routes`
- license：继承 SAGE-3D
- splits/counts：每版 4 个场景 ×10 对 = **40 对 / 80 集**（每场景 20 条 route）；无图像
- 差异：v1 起点取前 10 条 train 航线（学生训练过）；v2 用 `--skip 25` 避开前 25 条。v2 是 `train.py:46` 当前默认；v1 已退役。
- format：每场景 `scene.json`（+ v1 `pairs.png`）
- provenance：v1 2026-11-29 13:37；v2 2026-11-29 18:57–18:58
- sealed：否；confidence：高
- unknowns：路线/任务对未在 JSON 之外另建索引；渲染时依赖 SAGE-3D 场景

### 3.5 AerialVLN（注解 + 模拟器）

- 注解路径：`/root/rivermind-data/uav_rgb/downloads/AerialVLN`；模拟器：同目录 `env_*`
- kind：公开 VLN 数据集注解 + 25 个 Unreal Engine 模拟器场景
- source：HF 镜像 `LeonMiao/AerialVLN` revision `07e42576f569d8e58d006ce1384734c5f34c6103`；官方 AirVLN / Kaggle `shuboliu/aerialvln`；ICCV 2023
- version/schema：AerialVLN ICCV 2023；`{episodes:[{episode_id, trajectory_id, scene_id, instruction, goals, reference_path}]}`
- license：镜像卡 `apache-2.0`；原始 AerialVLN 为学术使用条款，再分发状态不明确
- splits / counts（train/val 由 JSON 解析；test 封存未解析）：
  - train：16,386 集 / 7,326 轨迹 / 17 场景（303,722,815 B）
  - val_seen：1,818 集 / 1,154 轨迹 / 16 场景（37,588,493 B）
  - val_unseen：2,310 集 / 942 轨迹 / 8 场景（48,982,587 B）
  - test：文件 3,548,819 B；集数未知（封存）
  - train+val：20,514 集 / 9,422 轨迹；25 个唯一场景
- 模拟器：25 个 env（`env_1..env_18, env_20..env_26`；`env_19` 不在 `simulator_tree.json` 的期望列表）；**277/277 个期望文件，0 缺失，0 大小不符**；40,541,074,951 B；`SIMULATORS_DONE` 标记存在
- format：`train.json`、`val_seen.json`、`val_unseen.json`、`test.json`、`train_vocab.txt`；模拟器为 `LinuxNoEditor/AirVLN.sh`、`AirVLN/Content/Paks`、`Engine/*`
- provenance：文件大小与 `manifest.json` 完全一致；`val_seen.json` sha256 = `183f8cea...f107d6`，与 manifest `lfs_sha256` 一致；`test.json` 只 stat
- used_by：`geoecpt_vln` 项目；`docs/REVIEW_2026-12-02_readonly_audit.md:368` 明确说只能作比较、动作空间不同；当前 `uav_rgb` 训练未直接使用
- sealed：test 是；confidence：高（train/val 计数、模拟器完整性）；test 仅大小
- unknowns：test 集数；原始 license 与镜像 Apache-2.0 的冲突

### 3.6 Wanderland（原始 + 转换）

- 原始路径：`/root/rivermind-data/uav_rgb/downloads/wanderland`；size 3,526,201,839 B
- 转换路径：`/root/rivermind-data/uav_rgb/3dgs-scenes/wanderland_10nvb`、`wanderland_1MlUucug`；合计 2,859,827,015 B
- kind：公开室外 3DGS 场景 + episodes；只下载了 **2/335** 个场景
- source：HF `ai4ce/wanderland` `data/v1/02_evaluation_ready`；arXiv 2511.20620
- version/schema：Wanderland v1；`episodes.json` + `scene.usdz` + `3dgs.ply` + `transforms.json` + `sparse/` + `raw_pcd.ply` + `usd/`
- license：Apache-2.0
- splits/counts：每场景 18 集，共 36 集；`episodes.json` 无 split 字段；转换后路线 13 / 15 条
- format：原始 USDZ/PLY/JSON；转换后 `scene.ply` + `collision_mesh.ply` + `lidar.ply` + `scene.json` + `routes_check.json`
- provenance：2026-11-14 下载；`CORE_OK_10nvb`、`1MlUucug/DONE` 标记
- used_by：`train.py:251` 场景资产检查；`train.py:584-593` outdoor long eval
- sealed：否；confidence：高
- unknowns：这 2 个场景属于上游哪个 split；剩余 333 个场景未下载

### 3.7 SAGE-3D（场景 + VLN + 标签）

**SAGE-3D InteriorGS 3DGS scenes（7 个）**

- 路径：`/root/rivermind-data/uav_rgb/3dgs-scenes/sage3d_*`
- kind：公开 3DGS 转换场景
- source：HF `spatialverse/SAGE-3D_InteriorGS_usdz`（NuRec USDZ → INRIA PLY，`tools/nurec_to_ply.py`）；路线/指令 HF `spatialverse/SAGE-3D_VLN_Data`
- version/schema：`uavrgb.3dgs_scene.v1`；`align.json` / `import_summary.json` / `routes_check.json`
- license：`CC-BY-NC-4.0`（InteriorGS 非商业科研教学、不得再分发）；VLN 数据 `CC-BY-4.0`
- counts：7 场景；可行路线 93/155/145/84/92/97/5，合计 **671**；multi-stage 24×6+3=171；gaussians 合计 4,924,227；PLY 合计约 1.221 GB；可行 instructions 合计 12,036
- format：`scene.ply`（INRIA 3DGS）、`collision_mesh.ply`、`scene.json`、`align.json`、`import_summary.json`、`routes_check.json`、`scene.gaussians_v1.json`
- size：1,356,272,304 B（含 839934 符号链接目标的 125,933,184 B）
- provenance：2026-11-24..29 转换；839934 实体在 `exp-vln-new-scenes-20261124/uav_rgb/3dgs-scenes/sage3d_839934`，本树用符号链接指向
- used_by：`train.py:86-92` 的 `TRAIN_SCENES`/`VAL_SCENE`/`COMPASS_*`；`sim/3dgs/*`；compass、same-start、t5-640 源集
- sealed：否；但文档描述的 840818 封存场景**不在树内**
- confidence：高

**SAGE-3D VLN annotations（6 个场景目录）**

- 路径：`/root/rivermind-data/uav_rgb/pubdata/sage3d/vln`
- kind：公开路线/指令注解；train 已解析，官方 test 封存
- format：`{scenes:[{scene_id, scene_name, samples:[trajectory_id, instructions, points]}]}`
- splits：
  - train：5 个场景（839992/840139/840865/841012/841150），共 **656 条轨迹 / 12,089 条指令**（每场景 195/154/99/104/104 条）
  - test 封存：5 个文件，2,831,111 B；`Instruction_Unseen`（839992、841012）、`Trajectory_Unseen`（840139、840865）、`Scene_Unseen`（841980）
  - 缺口：839934 无 VLN 目录；841150 只有 train；841980 只有 test
- size：68,944,765 B
- license：CC-BY-4.0
- used_by：`tools/scene_import_sage3d.py`；compass 指令数（12,036）与场景 import summary 的可行 instructions 一致
- sealed：test 是；confidence：高

**SAGE-3D collision / InteriorGS labels / sample**

- 路径：`/root/rivermind-data/uav_rgb/pubdata/sage3d`
- counts：collision USD 6 个（234,480,124 B）；InteriorGS labels 6 个场景（labels.json/occupancy.json/occupancy.png，1,465,584 B）；sample 仅 841150（`841150.usdz` 45 MB、`841150_collision.usd` 55 MB、`converted/841150.ply` 97.7 MB、轨迹 JSON 13 MB；逻辑 214,338,684 B）
- `pubdata/sage3d/usdz/` 为空：完整 USDZ 集合未保留
- license：InteriorGS 条款；confidence：高
- unknowns：完整 USDZ 缺失；sample 的 PLY/USD 为硬链接，逻辑大小高估唯一占用

### 3.8 其他公开 3DGS 场景

| 数据集 | 路径 | 场景/路线 | 大小 | license | 备注 |
|---|---|---|---:|---|---|
| Mip-NeRF 360 | `3dgs-scenes/{bicycle,garden,stump}` | 3 场景 / 各 6 路线 | 4,261,971,626 B | 照片 CC-BY-4.0（SMERF 页声明）；Inria PLY 条款未核实 | 只有预训练 PLY，无源图；bicycle/garden/stump 缩放 0.9367/0.5550/0.6319 |
| LUH Callinstrasse | `3dgs-scenes/callinstrasse` | 1 场景 / 6 路线 | 604,339,352 B | MIT | `assemble.rc=OK`，PLY 511,469,292 B；`download_full.rc=18`，2.4 MB `.partial` 残留 |
| dylanebert luigi | `3dgs-scenes/luigi` | 1 场景 / 0 路线 | 989,790 B | **UNKNOWN** | 14,526 gaussians；仅 pilot |
| synthetic corridor | `3dgs-scenes/synthetic` | 1 场景 / 0 路线 | 11,285,932 B | 自建 MIT-equivalent | 非真实采集 |

### 3.9 Drone-PUR

**Benchmark（test split，完整）**

- 路径：`/root/rivermind-fs/data/Drone-PUR/benchmark`
- kind：公开 UAV 感知/理解/推理 benchmark，test-only
- source：HF Drone-PUR；论文 arXiv 2610.40801；图像来自 VisDrone、DroneVehicle、DroneCrowd、MDMT、MDOT、DroneRGBT、AnimalDrone、Dronemillion
- version/schema：11 任务（OD、OC、OR、MIG、CJ、VG、PSJ、SI、CR、MMR-OC/VG/R、MVR-VG/R）；`annotations/*/test.json`
- license：`CC-BY-NC-SA-4.0`
- counts：**22,248 图 / 20,051 题 / 11 任务**；其中选择题 18,431；OD 为开放多框
- 每源图数：AnimalDrone 403、DroneBird 434、DroneCrowd 641、Dronemillion 8,046、DroneRGBT 1,234、DroneVehicle 5,311、MDMT 4,851、MDOT 531、VisDrone 797（合计 22,248）
- format：JPEG + 每任务 annotation JSON + `metadata/image_manifest.json`（含每图 sha256/bytes/宽高）
- size：40,464,211,985 B
- provenance：README 与目录计数完全一致；抽样 `img_000001.jpg` sha256 = `46391e93...c48d4ac`，与 `image_manifest.json` 一致
- used_by：UAV-PUR 模型训练/评测；`train.py:75` 把 `UAV-PUR-4B` 作为 VLM base
- sealed：test benchmark；未做推理/调参

**Training-source（部分）**

- 路径：`/root/rivermind-fs/data/Drone-PUR/training-source/Drone-PUR`
- counts：只有 `images/Dronemillion/DM_002`；**2,638 张完整 jpg + 28 个 `.partial`**
- size：22,060,969,327 B；license 继承 `CC-BY-NC-SA-4.0`
- 结论：训练源不完整，不能声称覆盖 Drone-PUR 全训练集

**模型（非数据，单列）**

- `UAV-PUR-4B`：8,891,687,455 B，3 个最终 safetensors 分片，完整；Apache-2.0
- `UAV-PUR-8B`：3,944,985,465 B，**只有 2/5 个分片且均为 `.partial`**，不完整；Apache-2.0
- `DINOv3_weights`：约 9.6 GB（含重复 `(1)` 副本）；`exp-s1-dagger-r2-cleanaug-20261123/.../ckpt_best.bin` 538 KB

### 3.10 geoecpt_vln（AerialVLN 派生的另一工程，已归档）

**compact_rgbd**

- 路径：`/root/rivermind-data/geoecpt_vln/compact_rgbd`
- kind：AerialVLN 派生的 RGB-D 轨迹数据集
- source：AerialVLN 25 个 env + 模拟器；geoecpt collector
- version/schema：`geoecpt.aerialvln_manifest.v1`；NPZ 成员 `meta_json.npy`、`poses.npy`、`actions.npy`、`rgb_jpeg.npy`、`depth_zlib.npy`
- splits（来自 `collect_m1_strat20/manifest.json` 的 20% 分层采样）：train 17 场景 / 1,464 轨迹 / 3,255 集 / 297,907 帧；val_seen 16 / 234 / 377 / 45,547；val_unseen 8 / 188 / 472 / 41,268
- counts：25 个 env 目录；**1,886 个 NPZ / 1,886 条轨迹**
- size：6,946,643,808 B
- provenance：`collect_m1_strat20/summary.json` 记录 `total_collected=0, skipped=1886`，说明该采集 pass 实际是 no-op；compact 数据早于该 pass
- used_by：geoecpt features/dagger/runs（已归档项目；当前 uav_rgb 训练不用）
- confidence：高；unknowns：compact 的具体生成批次

**features_r50_bert_strat20**

- 路径：`/root/rivermind-data/geoecpt_vln/features_r50_bert_strat20`
- kind：预计算 ResNet-50 视觉特征 + BERT 指令特征
- counts：1,886 条轨迹应有，**1,878 条成功**，382,525 帧；BERT 文件 564,826,798 B
- size：26,043,239,582 B
- used_by：geoecpt runs/eval；unknowns：8 条缺失原因

**dagger_m15_strat20**

- 路径：`/root/rivermind-data/geoecpt_vln/dagger_m15_strat20`
- kind：DAgger 训练集（2 轮）
- counts：round1 beta=0.50，249/255 采集，31,007 帧；round2 beta=0.25，249/255，35,482 帧；合计 **498 条轨迹 / 66,489 帧**
- size：4,404,233,518 B
- used_by：geoecpt 训练；frozen benchmark 记录 498 条 DAgger ×2 repeat = 996 训练集
- unknown：每轮 6 条未采到

**实验输出（不是数据集）**

- `runs_v1`、`runs_m1_strat20`、`eval_v1`、`eval_m1_strat20`、`benchmark_v1`：checkpoint/评估输出，合计约 0.20 GB。
- `benchmark_v1/DONE`：`rc=1 completed=2026-11-21T18:21:30+08:00 error=Stage stage3_eval_val_seen_117 failed with exit code 1`；已跑出的 val_seen_eval 123 集 SR 0.00–2.44%。不能当作干净 benchmark。

### 3.11 teacher / DAgger 训练集

| 集合 | 路径 | 集数/帧数 | 大小 | 用途 |
|---|---|---:|---:|---|
| exp-m3 collect_train/val | `exp-m3-retrain-20261202/s1_subgoal/collect_train` + `collect_val` | 90 集 / 8,941 帧（7,922+1,019） | 3,685,619,570 B | **t5-640 的直接源**；`proto/direct_dino_route.py` val |
| exp-m3 collect_dagger | `exp-m3-retrain-20261202/s1_subgoal/collect_dagger` | 45 集 / 10,097 文件 | 2,009,405,051 B | exp-m3 训练 |
| exp-full s1_direct | `exp-full_1019-1117-0828/s1_direct/collect_train` + `collect_val` + `collect_dagger` | 75+15 集 / 7,818 帧；45 dagger 集 | 4,856,905,893 B | `train.py:60 UAVRGB_EXISTING_S1_COLLECT` 复用 90 集 teacher 示范 |

- license：均继承 SAGE-3D 限制；均为实验输出，不是规范数据集。
- 注意：exp-m3 与 exp-full 是**不同的 rollout 集**（8,941 vs 7,818 帧），不是互为副本。

## 4. 公开数据下载状态

| 公开数据 | 状态 | 证据 |
|---|---|---|
| AerialVLN 注解 | **完整** | 4 个 JSON 大小与 manifest 完全一致；val_seen sha256 与 LFS 哈希一致；test 只 stat |
| AerialVLN 模拟器 | **完整** | 25 env；277/277 期望文件；0 缺失；0 大小不符；40.54 GB；`SIMULATORS_DONE` |
| AirVLN | **未下载** | `downloads/AirVLN/download_weight.log` 仅 237 B，curl 0 字节 |
| AirSim10K | **只有 marker** | `pubdata/airsim10k.zip.done` 398 B；无 zip |
| Wanderland | **部分（2/335 场景）** | 2 个场景各 18 集；其余 333 个未下载 |
| SAGE-3D InteriorGS | **部分** | 7 个转换 PLY；6 个 collision USD；只有 sample 841150 USDZ；`usdz/` 空 |
| SAGE-3D VLN | **部分** | 6 个场景目录；5 个 train JSON；5 个封存 test 文件；839934 缺失 |
| MatrixCity | **未下载** | `uav_datasets/matrixcity/aerial_street_fusion` 为空目录 |
| OpenFly | **只有资料/代码** | `references/snapshots/OpenFly-Platform.zip` 24.5 MB；无数据 |
| Mip-NeRF 360 | **部分（3 个预训练 3DGS）** | bicycle/garden/stump PLY；源图未下载 |
| LUH Callinstrasse | **部分/可用** | PLY 511 MB 已组装；原始下载 rc=18，2.4 MB `.partial` |
| Drone-PUR benchmark | **完整（test）** | 22,248 图 / 20,051 题 / 11 任务；每源图数合计一致 |
| Drone-PUR training-source | **部分** | 仅 `Dronemillion/DM_002`；2,638 完整 jpg + 28 `.partial` |
| UAV-PUR 模型 | **4B 完整；8B 部分** | 4B 3 个最终分片；8B 2/5 分片为 `.partial` |
| SAGE3D_VLN 占位目录 | **未下载** | `uav_datasets/sage3d_vln` 为空；实际 VLN 在 `pubdata` |

## 5. 封存项（只记录存在性与版本，未读取样本）

| 封存项 | 路径 | 已记录 | 未读取 |
|---|---|---|---|
| t5-full test | `t5-full-1155/test` | 66 集 / 2,640 步；类别 SAFE_NEUTRAL 440、FORWARD_SLOW 1,714、YAW_LEFT 213、YAW_RIGHT 273 | 4 个 episode 文件 |
| AerialVLN test | `downloads/AerialVLN/test.json` | 3,548,819 B；mtime 2026-11-14 | 内容 |
| SAGE-3D test splits | `pubdata/sage3d/vln/*/test_*` | 5 文件 / 2,831,111 B；Instruction/Trajectory/Scene Unseen 名称 | JSON 内容 |
| Drone-PUR benchmark | `rivermind-fs/data/Drone-PUR/benchmark` | 22,248 图 / 20,051 题 / 11 任务（来自 README/metadata） | 未做模型推理/调参 |
| geoecpt frozen benchmark | `geoecpt_vln/benchmark_v1` | 123 集 val_seen_eval；rc=1；SR 0.00–2.44% | 未调参 |
| SAGE-3D 840818（文档称封存） | 不在树内 | `present: false` | — |

## 6. 符号链接、权限与循环

- 符号链接共 **12** 个：
  - compass-v2 → v1：839934、840865、841980（3）
  - compass-v3 → v2：839992、840139、841012、841150（4）
  - compass-v4 → v3：839934、840865、841012、841980（4）
  - `3dgs-scenes/sage3d_839934` → `/root/rivermind-data/uav_rgb/exp-vln-new-scenes-20261124/uav_rgb/3dgs-scenes/sage3d_839934`（125,933,184 B，1）
- 目录循环：**0**（扫描器用 `(st_dev, st_ino)` 检测；不跟随符号链接）。
- 权限失败：**0**。`exp-paper-local-control-20261121-6IY4LE` 为 `drwx------`，但不在扫描根内且未访问；`/root/rivermind-fs` 只扫描了 `data/`，未触碰全盘 inode 压力区。
- 未访问：`trash-2026-11-29` 不存在；`lost+found` 未触碰；封存 test 未读；大文件除抽样外未哈希。

## 7. 版本关系（摘要，完整 Mermaid 见 `dataset_version_graph.md`）

- **compass**：v1（7 场景，4 万位姿）→ v2（4 场景扩到 24k，3 场景符号链接 v1）→ v3（3 个未见场景扩到 24k，4 场景符号链接 v2）→ v4（3 场景扩到 34k/78k/33k，4 场景符号链接 v3）。关系是“增量超集 + 符号链接复用”，不是“重渲染”。
- **t5-640**：`exp-m3-retrain collect_train/val`（320×240，90 集，8,941 帧）→ `t5-640`（640×640，同样 90 集，8,941 帧）。关系是“重渲染”，且 1:1 帧数吻合。
- **t5-full**：独立程序化语料；无后代、无 RGB。与 t5-640 只有命名相似。
- **SAGE-3D**：InteriorGS USDZ/VLN → 7 个转换 3DGS 场景 → compass / same-start / teacher episodes。
- **AerialVLN**：注解 + 25 模拟器 → geoecpt compact_rgbd（1,886 NPZ）→ features（1,878）→ DAgger（498）→ eval（rc=1）。
- **Wanderland**：2 个原始场景 → 2 个转换 3DGS 场景 → outdoor eval。
- **Drone-PUR**：benchmark + 部分训练源 → UAV-PUR 模型；UAV-PUR-4B 被 `train.py` 用作 VLM base。

## 8. 最大不确定点

1. `t5-full-1155` 有 599 个 manifest / 23,960 步，但树内只有 1,200 个 .json + 1,198 个 .jsonl + 1,200 个 .log（共 3,598 个文件），**0 个 RGB/深度文件**；`actions.jsonl` 的 `frame` 指向 `rgb_*.png`，文件不存在（train+val 的 2,800 条引用已核验，全部是 `.png`；test 未读）。原始 manifest 记录 600 集 / 24,000 步，磁盘上 599 / 23,960，test 集 `200207` 缺失（其日志存在）。**23,960 是步数，不是图像数**；该语料不能直接当视觉训练集，用途未明。帧是被删除、从未落盘，还是在别处，无法从现有元数据判定。
2. `t5-full-1155` 与 `t5-640-batch` 的 “t5” 命名容易误导；两者无派生边：前者程序化 Gazebo（`uavrgb.geom.v3`），后者 SAGE-3D 3DGS（`3dgs.v1`），episode id、场景、相机、源管线均不同。
3. `AerialVLN` 原始 license 是学术使用条款，镜像卡写 `apache-2.0`；再分发/发布前必须人工确认。
4. `SAGE-3D` / `InteriorGS` 是 `CC-BY-NC-4.0` 且明确“不得再分发”；`compass`、`same-start`、`t5-640`、teacher sets 全部继承该限制，不能随代码包一起发布。
5. `Drone-PUR` 8B 模型不完整（2/5 分片 `.partial`）；training-source 只有 1 个 Dronemillion 分片（2,638 jpg + 28 `.partial`）。
6. 完整 SAGE-3D USDZ 未保留：`pubdata/sage3d/usdz` 为空，只剩 sample 841150。
7. `geoecpt_vln` benchmark 在 stage3 `rc=1`，features 少 8/1,886 条轨迹；不能当作完成的评测。
8. `Callinstrasse` 原始下载 `rc=18` 且有 2.4 MB `.partial`；虽然组装 PLY 可用，但不能声称源下载完整。
9. 文档称 SAGE-3D `840818` 为封存场景，但树内不存在；无法核对。
10. 逻辑字节与唯一磁盘占用不同：AerialVLN 模拟器跨 env 共享 Engine 文件，SAGE-3D sample 有硬链接；报告的大小是逻辑值。

## 9. 复现命令

```bash
cd /root/claude-code-backup-20261028/audit-2026-12-04-alvln

# 1) 有界扫描（0 权限错误、0 循环）
python3 -I scripts/inventory_scan.py --out scan_all.json \
  --root /root/rivermind-data/uav_rgb/datasets::4 \
  --root /root/rivermind-data/uav_rgb/downloads::4 \
  --root /root/rivermind-data/uav_rgb/pubdata::4 \
  --root /root/rivermind-data/uav_rgb/t5-full-1155::3 \
  --root /root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205::4 \
  --root /root/rivermind-data/uav_rgb/3dgs-scenes::3 \
  --root /root/rivermind-data/uav_rgb/archive::3 \
  --root /root/rivermind-data/uav_rgb/release-v1-20261204-task54::3 \
  --root /root/rivermind-data/uav_datasets::4 \
  --root /root/rivermind-data/datasets::3 \
  --root /root/rivermind-data/geoecpt_vln::4 \
  --root /root/rivermind-fs/data::4 \
  --root /root/claude-code-backup-20261028/code/ALVLN/references::2

# 2) 深层补扫（Unreal Paks 在 depth 7+）
python3 -I scripts/inventory_scan.py --out scan_downloads.json --root /root/rivermind-data/uav_rgb/downloads::10
python3 -I scripts/inventory_scan.py --out scan_deep.json \
  --root /root/rivermind-data/uav_rgb/pubdata::6 \
  --root /root/rivermind-fs/data::6 \
  --root /root/rivermind-data/uav_rgb/release-v1-20261204-task54::6

# 3) 抽样哈希（不碰封存 test）
python3 -I scripts/hash_sample.py --out hashes.json \
  --item aerialvln_val_seen=/root/rivermind-data/uav_rgb/downloads/AerialVLN/val_seen.json \
  --item compass_839992_v1_img000000=/root/rivermind-data/uav_rgb/datasets/compass-v1/sage3d_839992/images/000000.jpg \
  --item compass_839992_v2_img000000=/root/rivermind-data/uav_rgb/datasets/compass-v2/sage3d_839992/images/000000.jpg \
  --item t5_640_png=/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/collect_train/sage3d_840139/tr_10_13/rgb_00000.png \
  --item drone_pur_img000001=/root/rivermind-fs/data/Drone-PUR/benchmark/images/AnimalDrone/img_000001.jpg

# 4) 生成 JSON 草稿
python3 -I scripts/build_inventory.py
```

## 10. 文件清单

| 文件 | 用途 |
|---|---|
| `inventory_scan.py` | 参数化、限深、防循环的只读目录扫描器 |
| `hash_sample.py` | 小样本 sha256（全文件/前 N 字节） |
| `build_inventory.py` | 从审计结论生成 JSON 草稿（可复现） |
| `DATASET_INVENTORY.json` | 机器可读事实源（27 条记录、14 家族、封存/下载状态/未知项） |
| `DATASET_INVENTORY.md` | 本文件 |
| `dataset_version_graph.md` | Mermaid 版本关系图与边说明 |
| `scan_all.json` / `scan_deep.json` / `scan_downloads.json` | 原始扫描统计 |
| `hashes.json` / `hashes_more.json` | 抽样哈希证据 |
