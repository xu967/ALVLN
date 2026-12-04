# ALVLN 数据集版本关系图（审计稿）

日期：2026-12-04。只读盘点产物。边标签说明：**派生**、**重渲染**、**子集**、**镜像**、**转换**、**评测/训练使用**。

## 1. Mermaid 总图

```mermaid
flowchart LR
  subgraph PUB["公开来源 / 下载"]
    AV_OFFICIAL["AerialVLN official / Kaggle"]
    AV_SIM_OFFICIAL["AerialVLN-Simulators official"]
    DP_OFFICIAL["Drone-PUR upstream"]
    WAND_UP["Wanderland upstream<br/>335 scenes"]
    AV_JSON["AerialVLN annotations (HF mirror)<br/>train 16,386 集 / val 4,128 集<br/>test 封存"]
    AV_SIM["AerialVLN simulators (HF mirror)<br/>25 envs / 277 files / 40.54 GB"]
    SAGE_USDZ["SAGE-3D InteriorGS USDZ<br/>仅 sample 841150"]
    SAGE_VLN["SAGE-3D VLN Data<br/>train 656 traj / 12,089 instr<br/>test 封存"]
    WAND_RAW["Wanderland raw<br/>2/335 scenes / 36 eps"]
    MIP["Mip-NeRF 360<br/>bicycle/garden/stump PLY"]
    CALL["Callinstrasse 3DGS<br/>1 scene / 6 routes"]
    LUIGI["dylanebert luigi<br/>license UNKNOWN"]
    SYN["synthetic corridor<br/>自建"]
    DP_BENCH["Drone-PUR benchmark<br/>22,248 img / 20,051 Q"]
    DP_TRAIN["Drone-PUR training-source<br/>仅 DM_002: 2,638 jpg + 28 partial"]
  end

  subgraph SAGE["SAGE-3D 场景资产"]
    SAGE_SCENES["7 converted 3DGS scenes<br/>671 feasible routes<br/>4.92M gaussians"]
  end

  subgraph CMP["compass 位姿图像库（同一库的 4 个版本）"]
    C1["compass-v1<br/>7 scenes / 40k poses"]
    C2["compass-v2<br/>logical 104k poses<br/>3 symlinks to v1"]
    C3["compass-v3<br/>logical 168k poses<br/>4 symlinks to v2"]
    C4["compass-v4<br/>logical 241k poses<br/>4 symlinks to v3"]
  end

  subgraph PAIR["same-start pairs"]
    P1["same-start-pairs-v1<br/>40 pairs / 80 eps<br/>starts = first 10 routes"]
    P2["same-start-pairs-v2<br/>40 pairs / 80 eps<br/>starts skip 25"]
  end

  subgraph T5["t5 家族（两个互不派生的语料）"]
    T5F["t5-full-1155<br/>599 eps / 23,960 steps<br/>3,598 files: 1,200 json + 1,198 jsonl + 1,200 log<br/>0 RGB/depth; test 封存"]
    T5R["t5-640-batch<br/>90 eps / 8,941 frames<br/>640x640"]
  end

  subgraph TEACH["teacher / DAgger 训练集"]
    M3["exp-m3 collect_train+val<br/>90 eps / 8,941 frames @320x240"]
    M3D["exp-m3 collect_dagger<br/>45 eps"]
    EF["exp-full s1_direct<br/>90 eps / 7,818 frames + 45 dagger"]
  end

  subgraph GEO["geoecpt_vln（AerialVLN 派生，已归档）"]
    GC["compact_rgbd<br/>1,886 NPZ / 25 envs"]
    GF["features_r50_bert<br/>1,878 traj / 382,525 frames"]
    GD["dagger_m15_strat20<br/>498 traj / 66,489 frames"]
    GB["benchmark_v1 frozen eval<br/>rc=1 at stage3"]
    GR["runs_v1 / eval_v1<br/>checkpoints + outputs"]
  end

  subgraph WAND["Wanderland 转换"]
    WC["2 converted 3DGS scenes<br/>13+15 routes"]
  end

  subgraph MODELS["模型"]
    PUR4["UAV-PUR-4B<br/>8.89 GB complete"]
    PUR8["UAV-PUR-8B<br/>3.94 GB PARTIAL 2/5"]
  end

  AV_OFFICIAL -->|镜像| AV_JSON
  AV_SIM_OFFICIAL -->|镜像| AV_SIM
  DP_OFFICIAL -->|镜像/下载| DP_BENCH
  WAND_UP -->|子集 2/335| WAND_RAW
  AV_JSON -->|派生 / 20% 分层采样| GC
  AV_SIM -->|运行环境| GC
  GC -->|特征提取| GF
  GC -->|DAgger rollout| GD
  GF -->|训练输入| GR
  GD -->|训练输入| GR
  GR -->|评测| GB

  SAGE_USDZ -->|转换（7 场景子集）NuRec USDZ→INRIA PLY| SAGE_SCENES
  SAGE_VLN -->|路线/指令导入| SAGE_SCENES
  SAGE_SCENES -->|渲染 320x240| C1
  C1 -->|增量超集 + 符号链接| C2
  C2 -->|增量超集 + 符号链接| C3
  C3 -->|增量超集 + 符号链接| C4
  SAGE_SCENES -->|派生新起点/新目标| P1
  P1 -->|另做一份，起点 skip 25| P2

  SAGE_SCENES -->|teacher rollout| M3
  M3 -->|重渲染（90 集子集，1:1 帧数）640x640| T5R
  M3 -->|DAgger| M3D
  SAGE_SCENES -->|teacher rollout| EF
  EF -->|DAgger| EF
  T5R -->|训练输入| TRAIN_DIRECT["proto/train_direct_vln.py"]
  M3 -->|val 输入| DINO["proto/direct_dino_route.py"]
  C4 -->|默认图像库| TRAIN["train.py locator/compass"]
  P2 -->|默认任务对| TRAIN
  EF -->|UAVRGB_EXISTING_S1_COLLECT| TRAIN

  WAND_RAW -->|转换 3DGS| WC
  WC -->|outdoor eval| EVAL["train.py eval_wanderland"]
  MIP -->|pilot render/eval| EVAL
  CALL -->|pilot render/eval| EVAL
  LUIGI -->|pilot render only| EVAL
  SYN -->|smoke test| EVAL

  DP_BENCH -->|评测/训练| PUR4
  DP_TRAIN -->|不完整训练源| PUR4
  DP_BENCH -->|评测/训练| PUR8
  PUR4 -->|VLM base| TRAIN

  T5F -.->|仅共享 t5 前缀，无派生边| T5R
```

## 2. 关键边说明

### 2.1 compass：增量超集，不是重渲染

```mermaid
flowchart LR
  V1["v1: 7 scenes, 40k poses<br/>physical 4.21 GB"] -->|"增量超集：4 场景扩到 24k；3 场景符号链接 v1"| V2["v2: logical 104k poses<br/>physical 9.28 GB"]
  V2 -->|"增量超集：3 个未见场景扩到 24k；4 场景符号链接 v2"| V3["v3: logical 168k poses<br/>physical 6.84 GB"]
  V3 -->|"增量超集：839992/840139/841150 扩到 34k/78k/33k；4 场景符号链接 v3"| V4["v4: logical 241k poses<br/>physical 14.00 GB; 353k JPEGs total"]
```

证据：

- `compass-v2/sage3d_839992/images/000000.jpg` 与 `compass-v1/.../000000.jpg` sha256 相同（`8849aea8...`）。
- `compass-v2/.../004000.jpg` 与 v1 相同（`2b312051...`）。
- `compass-v3/sage3d_839934/images/000000.jpg` 与 v1 相同（`d7d11752...`）。
- `compass-v4/sage3d_840139/images/000000.jpg` 与 v2 相同（`05d3cac4...`）。
- 因此 v2/v3/v4 都复用前一版已渲染前缀，再追加新位姿；后一版不是独立渲染源。

### 2.2 t5 家族：两个互不派生的语料

```mermaid
flowchart TB
  A["t5-full-1155<br/>procedural Gazebo/SDF<br/>navlab.episode.v1 + uavrgb.geom.v3<br/>599 eps / 23,960 steps (not images)<br/>3,598 files = 1,200 json + 1,198 jsonl + 1,200 log<br/>0 PNG/JPG/depth"]
  B["SAGE-3D 3DGS teacher episodes<br/>exp-m3 collect_train 75 + collect_val 15<br/>320x240 / 8,941 frames"]
  C["t5-640-batch-20261204-0205<br/>navlab.episode.v1 + 3dgs.v1<br/>90 eps / 8,941 frames / 640x640"]
  B -->|重渲染，帧数 7,922+1,019 完全一致| C
  A -.->|无派生边；仅命名同为 t5| C
```

判别依据：

| 维度 | t5-full-1155 | t5-640-batch |
|---|---|---|
| 场景 | 程序化柱状世界（scene.json 含 pillars/template/world_sha256） | SAGE-3D InteriorGS 3DGS（PLY + `uavrgb.3dgs_scene.v1`） |
| geometry_version | `uavrgb.geom.v3` | `3dgs.v1` |
| episode id | 200000–200599 | episode_id 8 等；scene_id 4164250416 |
| 相机 | 320×240，fx=fy=277.128 | 640×640，fx=fy=554.256 |
| 帧 | 0 PNG（仅 JSON 引用） | 8,941 PNG |
| 来源 | `sim/tools/collect_parallel.py` | `tools/rerender_640.py` ← exp-m3 collect |

### 2.3 SAGE-3D → compass / pairs / teacher

```mermaid
flowchart LR
  U["SAGE-3D InteriorGS USDZ<br/>7 scenes converted"] --> S["3DGS scenes<br/>671 feasible routes"]
  V["SAGE-3D VLN Data<br/>656 train traj / 12,089 instr"] --> S
  S -->|"make_compass_data.py 渲染 320x240"| C["compass v1→v4"]
  S -->|"make_same_start_pairs.py"| P["same-start v1/v2"]
  S -->|"train.py teacher rollout"| E["exp-m3 / exp-full teacher"]
  E -->|"rerender_640.py"| R["t5-640"]
```

- SAGE-3D 场景的 `import_summary.json` 记录每个场景的 `n_ok`（可行路线）：93/155/145/84/92/97/5；`scene.json` 的 `routes` 数量与之一致。
- compass 每场景的 instructions 数（1665/2740/2644/1516/1615/1831/25）与 SAGE-3D import summary 的可行 instructions 一致，证明 compass 的指令来自 SAGE-3D VLN。
- `same-start-pairs-v2` 的 80 集来自 4 个 SAGE-3D 场景的 40 对任务（每对 2 条 route）。

### 2.4 AerialVLN → geoecpt_vln

```mermaid
flowchart LR
  A["AerialVLN annotations<br/>train 16,386 / val_seen 1,818 / val_unseen 2,310"] -->|"20% 分层采样：1,886 traj / 4,104 eps"| C["compact_rgbd<br/>1,886 NPZ / 6.95 GB"]
  S["AerialVLN simulators<br/>25 envs"] -->|"运行环境"| C
  C -->|特征提取| F["features_r50_bert<br/>1,878 traj / 382,525 frames / 26.0 GB"]
  C -->|DAgger 2 轮| D["dagger_m15<br/>498 traj / 66,489 frames / 4.40 GB"]
  F --> R["runs_v1 / eval_v1"]
  D --> R
  R -->|"frozen 123 集 val_seen_eval"| B["benchmark_v1<br/>rc=1 at stage3; SR 0.00–2.44%"]
```

注意：`collect_m1_strat20/summary.json` 记录该采集 pass `total_collected=0, skipped=1886`，说明 compact_rgbd 不是这次 pass 产出的；它是更早的 AerialVLN RGB-D 采集。benchmark 本身失败，不能当作干净评测。

### 2.5 Wanderland / 其他 3DGS → 评测

```mermaid
flowchart LR
  W["Wanderland raw 2 scenes<br/>3.53 GB"] -->|转换| WC["2 converted 3DGS scenes<br/>2.86 GB / 28 routes"]
  WC -->|outdoor eval| E["train.py eval_wanderland"]
  M["Mip-NeRF 360 3 scenes"] -->|pilot/render| E
  C["Callinstrasse 1 scene"] -->|pilot/render| E
  L["luigi 1 scene"] -->|pilot only| E
  S["synthetic 1 scene"] -->|smoke test| E
```

### 2.6 Drone-PUR → 模型

```mermaid
flowchart LR
  B["Drone-PUR benchmark<br/>22,248 img / 20,051 Q / 11 tasks"] -->|评测/训练| P4["UAV-PUR-4B<br/>8.89 GB complete"]
  T["Drone-PUR training-source<br/>仅 DM_002: 2,638 jpg + 28 partial"] -->|不完整训练源| P4
  B --> P8["UAV-PUR-8B<br/>3.94 GB PARTIAL 2/5 shards"]
  P4 -->|VLM base| TR["train.py UAVRGB_VLM_MODEL"]
  P8 -.->|不完整，不可直接用| TR
```

## 3. 关系类型清单

| 边 | 类型 | 证据 |
|---|---|---|
| `compass-v1 → v2 → v3 → v4` | 增量超集 + 符号链接复用 | 抽样 JPEG sha256 相同；后版 symlink 前版场景目录 |
| `SAGE-3D USDZ → 7 converted scenes` | 转换 | `tools/nurec_to_ply.py`；`import_summary.json` |
| `SAGE-3D VLN → 场景 routes` | 派生/导入 | `routes` 数量与 `n_ok` 一致；compass instructions 一致 |
| `SAGE-3D scenes → compass` | 渲染 | `make_compass_data.py`；meta 记录 scene_json_sha256 |
| `SAGE-3D scenes → same-start v1/v2` | 派生 | `make_same_start_pairs.py`；v2 `--skip 25` |
| `SAGE-3D scenes → exp-m3/exp-full teacher` | teacher rollout | `run_config.json`；episode_manifest |
| `exp-m3 collect → t5-640` | 重渲染 | 7,922+1,019 帧 1:1；`rerender_index.json` |
| `AerialVLN ann + sims → geoecpt compact` | 派生/运行 | `geoecpt.aerialvln_manifest.v1` |
| `compact → features / dagger` | 特征提取 / DAgger | summary.json |
| `Wanderland raw → converted` | 转换 | `scene_import_wanderland.py` |
| `Drone-PUR → UAV-PUR models` | 训练/评测 | README / model card |
| `t5-full ↔ t5-640` | **无派生边** | 仅共享 “t5” 前缀；场景/几何/episode/相机均不同 |

## 4. 封存/不参与版本演化的项

- `t5-full-1155/test`：封存，只记录 66 集 / 2,640 步与类别聚合。
- `AerialVLN test.json`：封存，只记录 3,548,819 B。
- `SAGE-3D test_*`：封存，只记录 5 文件 / 2,831,111 B。
- `Drone-PUR benchmark`：test-only，不参与训练；UAV-PUR 模型另有训练源（本机只下载了 1 个分片）。
- `geoecpt benchmark_v1`：冻结评测协议，rc=1；不是数据集版本。
- SAGE-3D `840818`：文档称封存，树内不存在；版本图不包含。
