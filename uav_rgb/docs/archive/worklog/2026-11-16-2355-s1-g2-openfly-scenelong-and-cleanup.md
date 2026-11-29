# 执行计划 §10.18 四卡落地（S1/G2/OF-E1&E2/SCENE-LONG）与数据盘二次深度清理

- 时间：2026-11-16 23:55
- 范围：`src/`、`tools/`、`sim/tools/`、`sim/3dgs/`、`experiments/` 及数据盘 `/root/rivermind-data`
- 结论：完成（卡 S1、卡 SCENE-LONG、卡 OF-E1/E2 离线验证与卡 G2 零特权在线链路全部实测跑通；数据盘可用空间提升至 101 GiB；全量 `tools/check.sh` 退出码 0）

## 做了什么

- 数据盘 `/root/rivermind-data` 二次深度审计与安全清理：核查跨项目引用后，清理 1,088 个废旧目录/重复物理拷贝/中间轮次权重与 75,819 张未编码历史散帧 PNG（含 `root-offload-20261107`、`downloads/inria-3dgs-pretrained`、重复拷贝 `airvln-runtime-ubuntu/ENVs/env_5` 改软链、`exp-vln-m1-20261113`、`exp-proto-p1-20261112`、`tmp/phase12-cards` 变异构建草稿及新实验打包后的原始 `depth/*.npy`），在新增今日全部扩量数据与新虚拟环境后，`/root/rivermind-data` 可用容量从 `72 GiB` 提升至 `101 GiB`（较早间救急前 `1.5 GiB` 累计净增约 `99.5 GiB`）。
- 落地任务卡 S1（机载自研 C++/CUDA 动态导航条件与独立 STOP 头）：
  - 新增 `src/include/uavrgb/vln_head.hpp` 与 `src/vln_head.cpp`：实现 15 维动态导航条件混合基数单字节编解码 `(prev_action 0..3, bearing_bin 0..8, near_goal 0..1) -> 0..71`、翻转增强左右镜像映射 `flip_vln_nav_code`、第 5 维独立 `stop_logit` 的数值稳定带权二分类 BCE 损失与验证集阈值扫描。
  - 更新 `src/include/uavrgb/aux_sidecar.hpp`、`src/aux_sidecar.cpp`、`tools/read_dataset.cpp`、`tools/preprocess.py`：扩展 `UAVRAUX1` 侧车 `flags bit1`（`stop_target u8[N]`，优先取 `stop_expert` 防 DAgger 泄漏）与 `flags bit2`（`nav_cond u8[N]`），新增 `--cond vln-nav` 与 `--vln-search-dropout`，将 `"teacher_version"` 纳入 `FAMILY_KEYS` 防混包，提取 `vln.text` 写入 `vln_instructions.jsonl`。
  - 更新 `src/model.cpp`、`src/model_dev.cu`、`src/model_dev_film.cu`、`src/trainer*.cpp`、`src/train_main.cpp`、`src/checkpoint.*`、`src/infer*.cpp`：支持 `prev_dim=15` 三槽并发 FiLM 激活与 `fc.out=5` 联合训练；升版 `UAVRCK01 v7` 追加 32B `aux_sidecar_sha256` 与 `stop_threshold`（向下兼容 `v2..v6`）；`uavrgb_infer` 对 `prev_dim=15` 读 3 字节条件并输出 `"stop_prob"` 与 `"stop_requested"`；文本模型传 `flip` 显式报错拒绝。
  - 更新 `sim/tools/nav_cond.py`、`sim/tools/student.py`、`tools/select_ckpt.py`、`tools/average_ckpt.py`、`sim/3dgs/collect_3dgs.py`、`sim/3dgs/run_vln.py`：打通 3DGS 学生采集、DAgger 与闭环评测；新增 CTest `src/tests/test_vln_cond_stop.cpp` 与 Python 单测。
  - GPU + `cf_sitl` 闭环实测（产物 `/root/rivermind-data/uav_rgb/exp-s1-g2-scenelong-20261116/card_s1_v2/`）：仅用 3 个训练公寓 `train` 路线采集 + 1 轮 DAgger 训练自研 C++ 模型（`ckpt_best.bin`），在留出集（`839992` `test_Instruction_Unseen` + 完全未见公寓 `841980` `test_Scene_Unseen` 共 10 集）上自主 STOP `SR = 0.70`（达特权教师 `v5` `SR = 0.90` 的 `77.8%`，通过 `>= 75%` 门禁），`SPL = 0.587`、`nDTW = 0.444`、`SDTW = 0.441`；方位遮盲 `blind_unknown` 跌至 `SR = 0.0, stop_rate = 0.0`；零样本迁移至户外 `wanderland_1MlUucug` 街道长航线（最长 `52.86 m`，满电 `soc100`）取得 `3/3` 自主停靠（`SR = 1.000, SPL = 0.974, nDTW = 0.666`）。
- 落地任务卡 G2（零特权视觉语言 Grounder 在线闭环）：
  - 新建 `/root/rivermind-data/uav_rgb/envs/vlm-venv` 环境，新增 `sim/3dgs/vlm_grounder_worker.py` 并扩展 `sim/3dgs/grounder.py`、`sim/3dgs/reactive.py`、`sim/3dgs/run_vln.py`、`sim/3dgs/test_grounder.py`：只读挂载本地 `UAV-PUR-4B`（缓存全部指向数据盘，不写 `/root/rivermind-fs`），实现严格零特权签名 `ground_step(rgb_history, instruction)`、共享显卡自适应显存分层、1 Hz 目标信念更新与跨中线防过冲 `VlmBeliefTracker`。
  - 在未参与训练的公寓 `sage3d_840865` 两组原生同起点异目标对上完成 `correct / swap / zero` 12 集零特权 `cf_sitl` 闭环：全程 `0` 碰撞、`0` OOM，`correct` 组在 `sofa_1` 任务上纯靠单目画面与语言引导进入目标半径（`OSR = 0.25, NE = 1.19 m`），同时定位了航拍预训练 `UAV-PUR-4B` 在室内近景 `<=1.2m` 不触发 `near_goal=1` 导致 `stop_rate = 0.0` 的真实缺口。
- 落地任务卡 SCENE-LONG（室内碰撞网格解锁跨房间长航线与户外原生长航线导入）：
  - 新建 `/root/rivermind-data/uav_rgb/envs/usd-venv` 与 `tools/usdc_to_ply.py`，拉取全部 6 个 SAGE-3D 二进制 USDC 碰撞网格并转换开启门洞的 `collision_mesh.ply`；更新 `tools/scene_import_sage3d.py`，使 6 场景可行单段路线从 `249/676 (36.8%)` 解锁至 `578/676 (85.5%)`（`>=15m` 127 条，最长 `35.68 m`），并生成同 split 跨房间多阶段 `30–55 m` 长航线 `123` 条。
  - 更新 `tools/scene_import_wanderland.py`，参数化导入 `episodes.json` 原生街道语言长航线与优化渲染参数，`wanderland_1MlUucug` 解锁 `15/18` 条（最长 A* `52.86 m`），`wanderland_10nvb` 解锁 `13/18` 条（最长测地线 `42.03 m`）。
  - 更新 `sim/3dgs/renderer.py` 与 `tools/scene_probe_quality.py`：补齐 `last_alpha`、下半幅 `alpha >= 0.50` 门禁、每 `1.0 m` 处 `±45°, ±90°` 转向扫视检查与 `< 3` 台训练相机视锥掩码。
- 落地任务卡 OF-E1/E2（OpenFly 6 场景因果扩量与 `v2` 契约升级）：
  - 新建 `tools/prepare_openfly_expansion.py`，从国内镜像拉取并逐帧校验 6 个 AirSim 场景 100 条路线的 `pose.jsonl` 与 `960` 张组首 PNG（`575 MiB`），补齐 `4/5` 升降 `±3.0 m` 原语校验，按 `< 30 m` 3D 轨迹连通走廊聚簇划分为 `80 train / 20 validation`（跨划分同场景最小 3D 距离实测 `42.79 m`）。
  - 预缓存 `bert-base-uncased` 至 `/root/rivermind-data/uav_rgb/hf-cache`，升级 `tools/train_openfly_subset.py` 与 `tools/eval_openfly_subset.py` 支持 `uavrgb.openfly_external_bc.v2`（ImageNet 归一化、冻结 BERT 词表示、自动拐点与 `STOP` 权重、仅训练期激活的 `PROGRESS_MONITOR`、带 20% 训练 dropout 的因果 `prev_action`、6 场景评测支持）。
  - 完成 1,200 updates 三臂 GPU 训练与 20 条空间隔离验证集在线/离线逐帧对拍（产物 `/root/rivermind-data/uav_rgb/exp-openfly-v2-20261116/`）：`v2_cma_rgb_language` 的验证集 `STOP F1` 从 `v1` 的 `0.333` 提升至 `0.650`（高于 `rgb_only` 的 `0.600` 与 `swap` 的 `0.596`），二周期摆头 `0` 次，20 条验证序列 `argmax` 100% 一致（最大绝对 logit 差 `5.72e-6`）。

## 没做什么

- 未删除 `/root/rivermind-data/uav_rgb/downloads/OpenFly_DataGen/ue/*.zip`（4 个未解压 Linux UE 城市场景压缩包，共 `69.45 GiB`）与 `downloads/AerialVLN/`（`38.13 GiB`）
  - 原因：属于原始未解压大场景或软链被引用的外部基准资产，当前数据盘已有 `101 GiB` 可用空间，按规范留待用户确认是否需要跑 UE 大城市或 AerialVLN 原生场景后再删。
- 未删除用户其他项目目录（`YOLOVOmodal_3871538535` 145G、`Drone-PUR` 33G、`psg_hf` 22G、`MutilModel_3871538535` 12G、`scratch_audit` 2.3G）
  - 原因：属于其他项目现役数据与单测外部依赖（且用户 `train.py` 正在 GPU 上运行），严禁触碰。
- 未启动多场景 UE4/AirSim 实例跑 OpenFly `v2` 新权重的在线闭环录像
  - 原因：晚间 GPU 正被用户另一项目的 `/opt/conda/bin/python train.py`（PID 2014203，占显存 `8.9–12.6 GiB`、利用率 `83%`）持续使用，再拉起多个 Vulkan/OpenGL UE4 城市仿真进程会争抢显存导致对方训练 OOM；已完成全部 100 路线因果扩量、1,200 步 GPU 训练与 20 路线在线/离线 `sequence_parity` 门禁验证，在线 UE4 闭环命令已写入实验报告供显卡空闲时一键运行。
- 未在 SAGE 室内帧上微调 `UAV-PUR-4B` 的 `near_goal` 近距判停阈值，也未修改 `proto/` PyTorch 原型线的 `ckpt_io.py`（仍锁 `v6`）
  - 原因：本轮聚焦打通零特权 VLM 在线闭环基础设施并诚实暴露航拍模型在室内近距不报 `near_goal=1` 的瓶颈；`proto/` 原型线已被自研 C++ `v7` 主线超越，无需同步升版。
- 未执行任务卡 `ARCH-LEAN` 的死代码删除（约 6,500 行）与 `cf_sitl` 执行器 `lib32` 改动
  - 原因：计划明文规定这两项须经用户点头批准后方可执行。

## 待确认

- 是否不再需要未解压的 4 个 Linux UE 城市场景包 `downloads/OpenFly_DataGen/ue/*.zip`（删除可再释放 `69.45 GiB`，或仅删低画质副本释放 `34.72 GiB`）？
- 是否批准执行任务卡 `ARCH-LEAN` 清理零调用历史模块（`src/device/*`、`ui/monitor.py`、`sim/tools/cf_sil.py` 等约 6,500 行）并归档移除剩余 4 个 `wt/p12-*` 脏工作树？

## 验证到哪一步

| 项 | 结果 |
| --- | --- |
| 全量门禁 `UAV_RGB_BUILD_DIR=... CF_DRONE_DIR=../CF-Drone bash tools/check.sh` | 通过（`exit_code=0`，含 C++/CUDA 45/45 CTest、`read_dataset`、`cf_sitl` 9/9 CTest + 33/33 自检、`sim/tools`、`tools`、`sim/3dgs` 16 个测试文件、`ui` 全部绿灯，0 SKIP） |
| OpenFly 单元测试 `unittest discover -s tools -p 'test_*openfly*.py'` | 通过（76/76 OK） |
| 守护进程 `exp-openfly-v2-20261116`（OpenFly 6 场景扩量 + `v2` 三臂训练 + 20 集 parity） | 通过（`DONE rc=0`，跨划分最近 3D 距离 `42.79 m`，`STOP F1` `0.333 -> 0.650`） |
| 守护进程 `exp-s1-g2-scenelong-20261116`（SCENE-LONG 导入 + 卡 S1 DAgger 闭环 + 卡 G2 VLM 反事实 + Wanderland 53m 学生闭环） | 通过（`DONE rc=0`，留出集学生 `SR=0.70` vs 教师 `0.90`，户外零样本长航线学生 `SR=1.00, SPL=0.974`） |

## 风险与遗留

- 当给机载学生喂 A* 局部子目标方位（`_g0_subgoal`）时，子目标本身已绕开静态墙体，因此 `student_blind_rgb` 仍能取得高成功率（`SR = 0.80`）；要强制检验机载网络的纯视觉避障贡献，后续需用不经过 A* 的直线地标方位或 VLM 扇区方位训练/评测。
- 零特权 `UAV-PUR-4B` 在未见室内场景中虽能把无人机引导进目标半径（`sofa_1` `OSR=1, NE=1.19m`），但因航拍域差异在室内近景不输出 `near_goal=1`，下一步需用 SAGE 训练集终点近景帧做轻量 LoRA/线性探针校准 `near_goal`，或结合机载前视深度扇区触发停靠。
- `/root/rivermind-fs` 的 Inode 仍为 100% 满载（`IFree=0`），所有后续脚本必须继续保持缓存与输出落盘在 `/root/rivermind-data`（当前剩余 `101 GiB`）。

## 更新 2026-11-19 03:28

### 做了什么

- 复核 OpenFly 训练数据和权重。六场景清单包含 80 条训练路线和 20 条验证路线。960 张 PNG 和 100 份位姿文件的 SHA-256 均与清单一致，两组 CMA v2 训练权重均存在。
- 核对 11 月 17 日 10:12 完成的闭环记录。env18 的 20 条任务已分别用语言版与纯视觉版跑完，故 11 月 16 日记录的在线闭环待办已部分完成。结果见 [闭环汇总](/root/rivermind-data/uav_rgb/exp-full_1019-1117-0828/summary.json) 和 [逐集视频](/root/rivermind-data/uav_rgb/exp-full_1019-1117-0828/index.html)。
- 统计公开划分。六个 AirSim 场景在 `train.json` 内有 61,004 条标注和 1,080,528 个帧索引，统计的是标注条目，实际可用训练路线与图像字节以筛选后的文件清单为准。官方 Seen 共 1,800 条，其中六个已装 AirSim 场景共有 1,210 条。官方 Unseen 共 1,200 条，包含 UE SmallCity、3DGS sjtu02 和 GTA V。论文可先在 1,210 条 AirSim Seen 任务上同协议复跑自研策略与公开基线，报告每场景得分及总体 NE、SR、OSR、SPL。[官方评测说明](https://github.com/SHAILAB-IPEC/OpenFly-Platform#evaluation)
- 核对资源。RTX 2080 Ti 有 22 GiB 显存，容器内存上限 58 GiB，数据盘余 17 GiB，JuiceFS inode 余量为零。第一轮轻量训练和本地闭环已有实测先例。OpenFly-Agent 权重约 15.1 GB，UE BigCity 和 SmallCity 的 Linux 标准包已下载，解包各需 18.48 GiB 和 18.75 GiB。把数据盘扩到至少 50 GiB 可用可容纳权重、一个 UE 场景及运行文件，这是试跑预算。[官方权重文件清单](https://huggingface.co/IPEC-COMMUNITY/openfly-agent-7b/tree/main)

### 验证到哪一步

- `UAVRGB_NAME=openfly-resource-check-20261119 python3 train.py openfly_eval --check` 与 `UAVRGB_NAME=openfly-resource-check-20261119 python3 train.py openfly_v2 --check` 均退出 0，覆盖现有入口的配置和文件预检。

### 没做什么

- 本轮只核对资源、既有实验和测试配置。新训练和公开评测尚未启动，因此 1,210 条 AirSim 任务目前没有同协议论文分数。
- 全量测评尚缺可用的官方 3DGS 场景及 GTA V 运行环境。复跑官方 7B 权重还需要核验 BF16 推理与模拟器同时运行的显存峰值。

## 更新 2026-11-19 08:40　论文的三项公开评测

### 做了什么

- 对照 ProtoVis-Nav 的第 4 节、附录 E 和三个项目的公开代码。论文用 OpenUAV 的 L1 辅助导航作主表，在 HUGE-Bench 选避障穿越，另在 UAV-Flow 原版测试短程动作。OpenUAV 与 HUGE-Bench 分别训练和评估，论文没有给三套任务共享同一个冻结权重的结论。[实验设置和表 1、2](https://arxiv.org/html/2611.17330v1#S4.SS1) · [UAV-Flow 附录](https://arxiv.org/html/2611.17330v1#A5)
- 核对本地 `train.py` 及 `tools/eval_openfly_subset.py`。已有 OpenFly CMA 消费指令、前视 RGB 和历史，输出 0–9 离散动作。本地入口注册的是 OpenFly 和自建场景实验；这三个公开评测须分别适配。11 月 17 日 OpenFly env18 的 20 题只作内部参照。

### OpenUAV 主实验

1. 论文任务名为 UAV-Need-Help，官方代码库名为 TravelUAV。先固定 L1 辅助级别、相机、状态输入、航点预算和停止规则。L1 允许根据专家路线生成提示；自研策略接入时须明确哪些提示、状态或目标信息实际进入策略。要支持“仅靠初始指令自主导航”的论点，另列无辅助实验。作者报告 Seen 1,410 条、Unseen 1,587 条。团队仓库所附 Seen 文件去重得 1,418 个路线路径，正式运行要固定清单版本并对账实际完成的 ID、失败和跳过。[原论文](https://proceedings.iclr.cc/paper_files/paper/2025/file/15ce8e7afe5ee95bad56e3b9be28d3d1-Paper-Conference.pdf) · [闭环及助手输入](https://github.com/buaa-colalab/TravelUAV/blob/5730117a572cc80c6dc6c47bda0e4a6043e56c9e/src/vlnce_src/eval.py)
2. 从公共元数据取 Seen 或 Unseen 清单、地图生成位置和对象描述。单图联调可选 `Carla_Town06/0cab68a3-a33a-4b33-af5e-0df74bc0fd94`。运行时需该路线的 `merged_data.json`、`mark.json`、`object_description.json` 和对应 UE 场景。若解包后缺合并文件，按作者的数据预处理从该路线的原始记录生成。评测时相机图像由模拟器实时产生。按 Hugging Face 常规整卷下载，`carla_town_envs` 约 44.63 GB，加 Town06 的轨迹分卷约 10.17 GB，合计约 54.8 GB，解压、依赖和基线权重另算。本机数据盘此次查看可用 16 GiB。已装的 AerialVLN 场景尚无与这一发行版兼容的验证。[元数据](https://huggingface.co/datasets/wangxiangyu0814/TravelUAV_data_json/tree/main) · [场景包](https://huggingface.co/datasets/wangxiangyu0814/TravelUAV_env/tree/main) · [轨迹分卷](https://huggingface.co/datasets/wangxiangyu0814/TravelUAV/tree/main) · [数据预处理](https://github.com/prince687028/TravelUAV/tree/main/Model/LLaMA-UAV#dataset)
3. 按固定版 TravelUAV 的 `scripts/eval.sh` 配好数据、权重、输出路径、单卡模拟器分配，并与服务端统一端口（例如 25000）。从作者仓库根目录依次执行下列入口，第一条在单独终端驻留。单条联调使用只含选定路线记录的清单，正式评测分别指向完整 Seen、Unseen 文件，输出分目录。代码实际调用 `utils/metric.py`，原仓库 shell 示例内有作者机绝对路径。[脚本参数](https://github.com/buaa-colalab/TravelUAV/blob/5730117a572cc80c6dc6c47bda0e4a6043e56c9e/scripts/eval.sh) · [评分器](https://github.com/buaa-colalab/TravelUAV/blob/5730117a572cc80c6dc6c47bda0e4a6043e56c9e/utils/metric.py)

```bash
python airsim_plugin/AirVLNSimulatorServerTool.py --port 25000 --root_path /path/to/TravelUAV_envs
bash scripts/eval.sh
python utils/metric.py --root_dir /path/to/outputs --analysis_list seen unseen --path_type_list full easy hard
```

4. 先用公开权重或已知动作核对一条轨迹的实时取帧、坐标、STOP、输出和指标。保留基线的输入和辅助设置，再接入自研模型的航点和停止输出。现有权重可以用固定几何映射做跨数据集试验；域内训练使用 Train 专家示范监督局部航点与停止，只用独立开发集选择权重和阈值。对比语言版、纯视觉版、同题换指令，报告 NE、SR、OSR、SPL 及有效题数。正式表注明输入相机、辅助级别和训练数据，区分论文引用值与本机复跑值。ProtoVis-Nav 也公开了一套复跑其权重的配置。[公开基线复跑说明](https://github.com/ygs0002/protovis-nav#evaluation)

### HUGE-Bench 避障穿越

- 在固定版本的三份 `episode_mapping/*.jsonl` 按 `task_id == "obstacle"` 筛选，得到 Train 441、Test Seen 49、Test Unseen 34。可从 Seen 的 `episode_index=341` 验证前视相机和坐标，该题在 `2_city`，参考记录长 270 帧。复现实验时保存原始 ID；论文表 2 没有公布逐题清单，83 条是这版公开映射的测试计数。[作者映射说明](https://github.com/jingyu198/HUGE-Bench/blob/e80e8ac6c39b7503aea31d9c288d24591c0a0a79/trajectory_generation/stage_annotations/README.md)
- 准备所选场景的 3DGS 点云、同坐标系碰撞 mesh、LeRobot 测试记录和所用策略。启动 `3dgs_renderer.py`，用 `openpi/scripts/action_infer.py` 在每次预测后的新位姿取图，保存预测轨迹。混合数据发布在 `task_overall`；按映射构建穿越子集时保留原 ID，使用 `obstacle` 的相机和坐标约定。在 `task_obstacle` 输出上用 `python metric.py --out_dir /path/to/rollouts --tasks obstacle --mesh_root /path/to/data_3d --per_episode`。要验收四项 nDTW、SR、CSPL、CR 均取到有效值。整套八任务的 `task_overall` 输出目录要显式传 `--tasks overall`。默认时限来自参考轨迹长度，这项结果应与模型自主判停的实验分别解释。[复现指南](https://github.com/jingyu198/HUGE-Bench/blob/e80e8ac6c39b7503aea31d9c288d24591c0a0a79/docs/reproduction.md) · [推理程序](https://github.com/jingyu198/HUGE-Bench/blob/e80e8ac6c39b7503aea31d9c288d24591c0a0a79/openpi/scripts/action_infer.py) · [评分程序](https://github.com/jingyu198/HUGE-Bench/blob/e80e8ac6c39b7503aea31d9c288d24591c0a0a79/metric.py)

### UAV-Flow 短程动作

- 对齐 ProtoVis-Nav 附录 E 时固定 Colosseo 原版。273 个测试 JSON 已在 GitHub。准备官方指向的 Windows UnrealZoo 场景并配置 `DowntownWest.json`。如仿真与 Linux 推理分机部署，要配置可达的策略服务地址。先启动作者 OpenVLA-UAV 的 `vla-scripts/openvla_act.py`，再从 `UAV-Flow-Eval` 运行 `python batch_run_act_all.py`、`python metric.py`。真实飞行示范供训练使用。[评测环境和权重](https://github.com/buaa-colalab/UAV-Flow#evaluation) · [测试清单](https://github.com/buaa-colalab/UAV-Flow/tree/dbcee9e553f7fb5cffae91c941b0d3c27bf190e8/UAV-Flow-Eval/test_jsons)
- 自研模型提供 `/reset`、`/predict`，接收图像、状态和指令，返回以起始位姿为参考的位置序列和偏航角，核对位置单位 cm、偏航单位 rad。对账应有 273 条有效输出，评分脚本可跳过缺文件。原版 nDTW 自动计算，复现 ProtoVis-Nav 的 SR 要用双盲人工判断语义是否完成。UAV-Flow++ 引入按任务自动计分，论文另列版本和判定规则。[原版评分源码](https://github.com/buaa-colalab/UAV-Flow/blob/dbcee9e553f7fb5cffae91c941b0d3c27bf190e8/UAV-Flow-Eval/metric.py) · [原版论文](https://arxiv.org/abs/2505.15725) · [UAV-Flow++ 论文](https://arxiv.org/abs/2611.17163)

### 验证到哪一步

- 三个作者仓库的程序、模型接口和公开任务清单已交叉核对，本项目现有训练与评测入口已审阅。以上命令须在相应作者仓库和依赖环境中使用。

### 没做什么

- 本次交付为协议调研。尚未下载场景大包、启动模拟器、训练模型或生成三项公开分数。显卡容量按一图一策略实测峰值后再决定，磁盘先按所选分卷、解压体积与权重核算。

## 2026-11-19　论文对照模型与填表办法

| 问题 | 第一组对照 | 论文参照 |
| --- | --- | --- |
| OpenUAV 长程找目标 | 优先用 TravelUAV 的作者权重检查官方程序。在相同任务上运行本项目适配的 CMA 和自研策略。TravelUAV 的导航权重已查到文件清单；ProtoVis-Nav 作者给出了权重链接，本机尚未核实其文件可取。 | L1 Full 的 Seen / Unseen 成功率分别为 CMA 8.37% / 4.98%，TravelUAV 16.10% / 11.41%，ProtoVis-Nav 50.78% / 30.12%。TravelUAV 和其数据增强版各占独立一行。正式表同时列 NE、SR、OSR、SPL。[OpenUAV 原论文](https://arxiv.org/html/2410.07087v2#S7.SS2) · [ProtoVis-Nav 表 1](https://arxiv.org/html/2611.17330v1#S4.SS2) · [TravelUAV 权重和评测入口](https://github.com/buaa-colalab/TravelUAV/tree/main/Model/LLaMA-UAV#evaluation) |
| HUGE-Bench 穿过障碍区域 | 优先选官方 HUGE_PI0 权重，记录其训练任务范围，和自研策略在同一批 Traversal 题逐题计分。 | ProtoVis-Nav 表 2 的 SR 为 47.47%，CR 为 39.76%，是五次独立训练和评测的平均。逐题 ID 未披露，公开映射与论文清单的一致性尚待确认。八任务平均另列。[权重](https://huggingface.co/yu781986168/HUGE_PI0) · [论文表 2](https://arxiv.org/html/2611.17330v1#S4.T2) |
| UAV-Flow 短程语言动作 | 用 OpenVLA-UAV 的已微调权重和自研策略执行原版 273 条指令。 | ProtoVis-Nav 附录 E 的 nDTW 为 0.3104，成功 197/273（72.16%）。用官方代码算 nDTW；复用这张表的 SR 口径时，将录像匿名，以相同的语义判定标准做双盲标注并记录分歧。论文的 Base 是该文自己的消融模型。[OpenVLA-UAV 权重](https://huggingface.co/wangxiangyu0814/OpenVLA-UAV) · [论文附录 E](https://arxiv.org/html/2611.17330v1#A5) |

执行顺序如下。

1. 先在 OpenUAV 一条路线核对坐标、每次执行后的新图像、自主停止和评分。用训练集内留出的开发路线做调试。测试前冻结模型、STOP 阈值、执行步长、最大步数、评测代码版本和测试 ID 清单。
2. 论文每行标明“原文报告”“作者权重本机复跑”或“本项目训练”。写明训练数据、测试相机、状态、辅助信息和动作接口。用 OpenFly 已训练权重直接测 OpenUAV 时单列跨数据集迁移；同域训练的轻量基线与自研方法共用 OpenUAV 训练划分。OpenFly CMA 与自研 3DGS 的语言跟踪和控制是两条现有策略。
3. 先完成相同 ID 的本机对照。小规模结果给成功数、总题数和任务 ID；全量结果按 Seen / Unseen 分开报告。保存逐题轨迹、停止原因和失败，核对计分分母。复跑有差异时保留原文行和复跑行。只有拿到双方逐题记录，才对成功率差做配对区间估计。
4. 检验算法贡献时，用同一视觉语言骨干、训练数据、传感器和执行器对比基础版本与新增模块。另做仅初始指令实验，在相同起点给两条分别指向不同目标的有效指令，检查能否分别在所指目标停下。OpenUAV L1 的在线助手能给路线提示，实验记录应将两种设置分开。

本节交付为对照设计与来源核查，未产生新模型权重或公开测试分数。

## 2026-11-19 10:18 CST　清理 OpenFly 下载资产

### 做了什么

- 删除数据盘上的专属 OpenFly 下载目录 `downloads/OpenFly_DataGen`（UE/AirSim/点云资产，删除前约 124.37 GB）、`downloads/OpenFly`（标注和子集，约 1.19 GB）及独立运行环境 `openfly-runtime-ubuntu`（约 28.12 GB）。
- 删除前确认没有 OpenFly 仿真进程在运行。核对 AirVLN 使用单独的 `vendor/ENVs`，与本次删除路径没有共享软链接。
- 删除后运行 `df -B1 --output=size,used,avail,pcent,target /root/rivermind-data`，数据盘显示可用 218,164,301,824 字节，约 203.19 GiB。
- 以此前规划的 OpenUAV 单地图首轮 100 GiB 工作预算计算，当前多出约 103.19 GiB，可用空间不再短缺。Seen+Unseen 完整评测的压缩归档预计约 437.3 GB，仍需额外约 204 GiB，且这还没有计算解压、模型和运行产物。

### 没做什么

- 保留 `code/uav_rgb` 中 OpenFly 的数据处理和训练代码，以及 `exp-openfly-*`、`exp-full_1019-1117-0828` 等训练权重和实验记录，避免删除仍可用于论文复核的结果。
- 没有下载 OpenUAV 文件、修改模拟器启动映射或启动评测。空间计算按发布分卷大小和之前核实的任务清单估算，未实测完整评测时的磁盘峰值。

### 验证到哪一步

| 项 | 结果 |
| --- | --- |
| 三个目标下载/运行时目录 | 删除完成 |
| `df -B1 --output=size,used,avail,pcent,target /root/rivermind-data` | 可用 218,164,301,824 字节 |
| OpenFly / AirVLN 运行时软链接隔离检查 | 删除前确认未发现共享链接 |
| `git diff --check` | 通过 |

## 更新 2026-11-19 14:35 CST　OpenUAV 首轮下载与工作区清理

### 做了什么

- 已从 Hugging Face 镜像准备 OpenUAV `ModernCityMap` 单场景首轮资产。Seen 验证清单与地图/对象元数据约 10.06 MB 已在 `/root/rivermind-data/uav_rgb/datasets/openuav-moderncity`。
- 已完成脱离会话的并行下载，固定 TravelUAV 数据版本 `faa8f2514156455ea7423464cc1295e6f92575cb` 和环境版本 `44de5739a95a2f6a88767446421cddada9606642`。28,492,759,660 字节压缩资产分别写入 `assets/traveluav` 与 `assets/environment`，完成时间为 2026-11-19 12:24 CST。
- 清理 `code/` 下 8 个 Python `__pycache__` 目录。三个各约 27 MB 的忽略构建目录暂时保留，因为仓库当前已有 375 个跟踪文件删除和其他未提交修改，无法从 Git 状态确认这些删除的来源。
- 下载进程 PID/PGID `1053768` 已退出。总日志是数据目录的 `run.log`，分卷日志为 `traveluav.log` 与 `environment.log`，`DONE` 记录 `rc=0 traveluav_rc=0 environment_rc=0`。本次大包实际约 33 分钟下载完成，早于初始预计。

### 没做什么

- 未解压、启动仿真器或运行 OpenUAV 评测。评测前还需验证该 ModernCityMap 与所选服务器启动器兼容。
- 未删除训练源码、实验日志、权重或旧构建目录。工作树已有的大量删除和修改未由本次任务处理或恢复。
- 未提交或推送 Git 改动。当前仓库包含大量既有未提交变更，不能把它们并入本次清理记录。

### 验证到哪一步

| 项 | 结果 |
| --- | --- |
| Seen 清单和两个元数据文件 | 已存在，合计 10,060,038 字节 |
| `DONE` 下载状态 | `rc=0 traveluav_rc=0 environment_rc=0` |
| TravelUAV 分卷 | 3 个分卷存在，7-Zip 识别为 Zip64 多卷归档，9,847,057,165 字节 |
| 仿真环境分卷 | 5 个分卷存在，7-Zip 识别为 Zip64 多卷归档，18,645,702,495 字节 |
| `__pycache__` 清理 | 8 个目录删除，复查剩余 0 个 |
| 旧构建目录 | 保留，合计约 81 MB |
| `git diff --check` | 对本次过程文档通过 |

### 风险与遗留

- 已通过 7-Zip 归档目录读取确认两套多卷包结构完整可识别，尚未执行全量 CRC 测试或解压。
- `/root/rivermind-data` 当前约有 177 GiB 可用空间。完整 Seen+Unseen 数据集不在本轮下载范围内。
