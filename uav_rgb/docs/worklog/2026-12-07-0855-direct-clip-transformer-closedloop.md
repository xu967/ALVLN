# 端到端 CLIP-448 + 图文联合自注意力 + 因果 ALiBi Transformer 算法优化与闭环验证

- 时间：2026-12-07 08:55
- 范围：`uav_rgb` 端到端 `DirectVLN`（`proto/`、`sim/3dgs/run_vln.py`、`tools/eval_direct_vln_suite.py`、`train.py`）与全局个人 skill
- 结论：部分完成（第二轮在线闭环 DAgger 代码与全仓门禁通过，守护实验流水线后台运行中）

## 做了什么

- 在全局规范 [SKILL.md](file:///root/.claude/skills/personal-skill/SKILL.md) 新增 §6.11「租用大显存显卡的多实验并行规范」，明确规定冻结主干预缓存与严禁为凑并行数改动任何对比超参数。
- 新建 [clip_encoder.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/clip_encoder.py)，封装冻结本地 CLIP ViT-B/32（支持 `224x224` `7x7` 与扩展输入 `448x448` `14x14` 位置插值及 MaskCLIP 值旁路对齐特征 `[B, P, 1280]`）与 `64` 词完整 BPE 词元编码，并将 `PatchGrid` 延迟导入以兼容无 `transformers` 的 `3dgs-venv` 单测环境。
- 升级 [direct_vln.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/direct_vln.py)，实现 4 层全词元图文联合自注意力融合器 `ClipJointPatchLanguageFusion`（含 `14x14` MaskCLIP 语义亲和图、相机射线几何编码与 `2x2` 邻域空间卷积）、4 层 Pre-LN 因果 ALiBi Transformer `CausalALiBiTemporal`（消除 16 帧清零失配，移除绝对步下标编码）以及帧级视觉到达头 `visual_stop_logit` 与时序停机头解耦机制。
- 升级 [direct_dino_adapter.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/direct_dino_adapter.py) 与 [run_vln.py](file:///root/claude-code-backup-20261028/code/uav_rgb/sim/3dgs/run_vln.py)，支持 CLIP 分词、空指令反事实（`--counterfactual zero`）、`min_stop_steps` 起飞保护与多进程并行显存门禁调整。
- 新建 [direct_vln_data.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/direct_vln_data.py) 与 [pose_graph_data.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/pose_graph_data.py)，重渲染 45 集原生 `640x640` DAgger 恢复轨迹，构建零评测泄漏特征缓存与 GPU 常驻向量化采样库 `GpuPoseGraphBank`（严格剔除全部 `test_*`、`final` 封存航线与各闭环评测集选中指令）。
- 升级 [train_direct_vln.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/train_direct_vln.py) 并接入仓库根统一入口 [train.py](file:///root/claude-code-backup-20261028/code/uav_rgb/train.py)（`direct_vln` 模式），锁定 `PARALLEL_LOCKED_ARGS` 执行 `E0` 至 `E8c` 多实验并行消融，加入 `5600` 步连续米级 `goal_vec / log_path` 与同位姿双目标对比预对齐及真实飞行前向动作先验校正。
- 新建 [eval_direct_vln_suite.py](file:///root/claude-code-backup-20261028/code/uav_rgb/tools/eval_direct_vln_suite.py)，并行运行 7 组 `3DGS + CF-SITL` 闭环基准与语言反事实对照，产出互斥五分类物理失败归因与同起点任务对 McNemar 检验表。
- 扩充 [test_direct_vln.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/test_direct_vln.py) 与 [test_train_entry.py](file:///root/claude-code-backup-20261028/code/uav_rgb/tools/test_train_entry.py)，新增因果逐步推理等价断言、`min_stop_steps` 断言、`direct_vln` 入口断言及覆盖 7 个文件的马尾辫 AST 最大嵌套深度不超过 2 层静态检查。
- 更新 [results.md](file:///root/claude-code-backup-20261028/code/uav_rgb/docs/results.md)、[HANDOFF.md](file:///root/claude-code-backup-20261028/code/uav_rgb/docs/HANDOFF.md)、[PLAN.md](file:///root/claude-code-backup-20261028/code/uav_rgb/docs/PLAN.md)、[progress.md](file:///root/claude-code-backup-20261028/code/uav_rgb/progress.md) 并导出网页端交换报告 [direct_clip_transformer_closedloop_20261207.md](file:///root/rivermind-data/exchange/direct_clip_transformer_closedloop_20261207.md)。

## 没做什么

- 未触碰或评测 `final` 封存集（各场地 `train` 第 71 条及以后航线）、`/root/rivermind-data/uav_rgb/downloads/AerialVLN/test.json` 与 `/root/rivermind-data/uav_rgb/t5-full-1155/test/`
  - 原因：[EVAL_STANDARD.md](file:///root/claude-code-backup-20261028/code/uav_rgb/docs/EVAL_STANDARD.md) 明确规定上述划分为正式报数封存集，开发迭代阶段严禁读取或飞行以免污染证据。
- 未将 PyTorch 原型 `DirectVLN` 移植至板端 C++/CUDA 推理器 `src/infer_main.cpp`
  - 原因：本轮任务目标是算法架构创新、根因定位与 `3DGS + CF-SITL` 端到端闭环指标验证；CLIP ViT-B/32（1.51 亿冻结参数）与 8 层 Transformer 的板端量化蒸馏属于后续部署阶段独立课题。
- 未在完全零样本的后 3 个新公寓（`sage3d_840865 / 841980 / 839934`）上加入任何轨迹或位姿图训练样本（因此 `unseen_3apts` 当前 `SR = 0.000`，仅碰撞率由 `0.48` 降至 `0.24–0.33`）
  - 原因：严格遵守未见公寓零数据泄漏边界；仅靠 4 个开发公寓难以覆盖全新户型的跨墙房间拓扑，需后续引入外部大规模多户型公开数据集扩充预对齐场景池。
- 未删除 `/root/rivermind-data/uav_rgb/` 下历史实验的 `vln_eval.json`、`summary.json` 及本轮 `v2 / v4 / v5` 对照产物目录
  - 原因：[results.md](file:///root/claude-code-backup-20261028/code/uav_rgb/docs/results.md) 引用这些 JSON 作为历史与本轮实验对标证据，且数据盘当前剩余空间充足。
- 未进行真机实飞验证与板端推理时延标定
  - 原因：当前服务器环境无物理无人机硬件连接，所有动力学与碰撞结果均在 `3DGS + CF-SITL`（占据网格碰撞代理）中测得。

## 待确认

- 下一步默认部署权重选型：高召回零调参版 `E8c`（`stop_threshold = 0.50`，`val_unseen_apt SR = 0.333`、`sage_test_unseen SR = 0.154`）与高精确率校准版 `E8b`（`stop_threshold = 0.72`，`pairs_20 原任务 SR = 0.250`、`same_start_pairs` 零早停）已同时保留在 `ABLATION_ARMS`，后续在线 DAgger 第二轮默认以 `E8c` 作为采样策略是否合适。
- 是否允许在下一阶段引入外部公开室内三维数据集（如 HM3D / Matterport 渲染图）扩充 Stage-0 跨户型预对齐，以突破 `unseen_3apts` 的跨户型拓扑泛化上限。

## 验证到哪一步

| 项 | 结果 |
| --- | --- |
| `vlm-venv/bin/python -m unittest proto/test_direct_vln.py proto/test_direct_dino_adapter.py` | 通过（29 项全过，含因果逐步等价 `<1e-5` 与 7 文件马尾辫 AST 最大嵌套 `<=2` 门禁） |
| `.venv-tools/bin/python train.py --check` 与 `train.py direct_vln --check` | 通过（`rc=0`，GPU UUID、依赖资产与预计耗时核验正常） |
| `bash tools/check.sh`（全量 C++/CUDA 42 项 CTest、`cf_sitl_selftest`、打包防泄漏负例、`sim/tools`、`tools`、`sim/3dgs`、`proto`） | 通过（`rc=0`） |
| 锁死超参多实验并行消融（`E0..E8c`）与 6 进程 7 基准 `3DGS + CF-SITL` 闭环评测 | 通过（`val_unseen_apt SR: 0.067 -> 0.333`、`SPL: 0.043 -> 0.258`；`sage_test_unseen SR: 0.077 -> 0.154`；`pairs_20 原任务 SR: 0.000 -> 0.250`；`ti_0/0` 末距 `0.43m` 自主停机成功） |
| 四格闭环关键帧视觉核查（`ti_0_0/views_key_03.png`、`p00_own_0/views_key_03.png`、`tr_1_0/views_key_03.png`） | 通过（轨迹沿最短路平顺逼近红圈内停稳，无原地死锁摆头） |

## 风险与遗留

- `task73_retest` 单集说明：`E4` 与 `E8a` 在该集实现了零碰撞绕过书架，而 `E8b/E8c` 在该集走廊拐角处仍存在航向犹豫导致超时未进圈（`CR = 0.00`，无撞墙），建议通过第二轮在线 DAgger 补充书架窄角恢复轨迹解决。
- 跨全新户型泛化限制：`E8b/E8c` 的跨房间隔墙推理依赖对同类公寓空间布局的视觉先验，面对从未见过的 `unseen_3apts` 新户型时仍需更多训练户型支撑。

## 更新 2026-12-07 15:52：以 E8c 启动第二轮在线闭环 DAgger 与窄角防擦碰同超参并行流水线

### 做了什么

- 排查 `E8c` 走廊拐角擦碰与摆头根因：定位出第一轮 `45` 集 DAgger 由旧 C++ 双帧深度门控学生采集而非 `DirectVLN` 自身状态分布，且轨迹微调期 `T=1` 位姿图 `45°` 宽桶（`[-22.5°, +22.5°]`）以 `5.2` 高权重直接更新 `action_head`，在 `15°–20°` 斜向贴墙走廊中覆盖了刹停 A* 教师 `±12°` 的航向修正。
- 升级 [run_vln.py](file:///root/claude-code-backup-20261028/code/uav_rgb/sim/3dgs/run_vln.py) 与 [test_direct_integration.py](file:///root/claude-code-backup-20261028/code/uav_rgb/sim/3dgs/test_direct_integration.py)：新增 `DirectDinoDaggerPolicy`（支持 `direct_dino --collect --teacher-clearance braking`，在窄角擦墙临界步、远距误停与连续二周期摆头步由教师接管续飞并保留无碰撞近墙帧与纠错标签）。
- 升级 [direct_vln.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/direct_vln.py)：为 `ClipJointPatchLanguageFusion` 增加 `384` 帧无损分块前向（数学输出与梯度等价误差 `< 1e-5`），降低长轨迹批次激活显存峰值，使 `3` 组同超参 `E9` 模型可在单张 `32 GiB` 显卡上并行训练而不改动 `batch_size=8` 等任何对比超参。
- 升级 [direct_vln_data.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/direct_vln_data.py)、[train_direct_vln.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/train_direct_vln.py) 与 [train.py](file:///root/claude-code-backup-20261028/code/uav_rgb/train.py)：修复 `stop_expert` 优先权（防止学生早停污染正例），提取近墙净空与策略分歧标记，新增视觉净空辅助头 `fused_clear`、连续转向防回摆边际损失与轨迹期位姿图空间解耦正则（`pg_spatial_only`），登记 `E9a / E9b / E9c` 三组严格同超参递进对比臂，并在根 `train.py` 串接 `6` 进程在线 DAgger 采集、特征缓存、并行训练与 `7` 基准加反事实闭环评测。
- 扩充 [test_direct_vln.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/test_direct_vln.py) 与 [test_train_entry.py](file:///root/claude-code-backup-20261028/code/uav_rgb/tools/test_train_entry.py)，跑通 1 集 `3DGS + CF-SITL + E8c` 在线 DAgger 真机固件在环冒烟与全仓 [check.sh](file:///root/claude-code-backup-20261028/code/uav_rgb/tools/check.sh) 门禁，随后以 `setsid nohup` 启动正式守护流水线。

### 守护进程登记（单次存活确认）

- 启动时刻：`2026-12-07 15:51:24 +0800`
- 输出根目录：`/root/rivermind-data/uav_rgb/exp-direct-clip-tf-dagger-r2-20261207`
- 第二轮在线 DAgger 数据集目录：`/root/rivermind-data/uav_rgb/t5-640-dagger-r2-e8c-20261207`
- 启动命令：`UAVRGB_NAME=exp-direct-clip-tf-dagger-r2-20261207 UAVRGB_EVAL_WORKERS=5 UAVRGB_DIRECT_DAGGER_CKPT=/root/rivermind-data/uav_rgb/exp-direct-clip-tf-ablation-v5-20261207/E8b_v5_tau050/best.pt UAVRGB_DIRECT_DAGGER_R2=/root/rivermind-data/uav_rgb/t5-640-dagger-r2-e8c-20261207 setsid nohup .venv-tools/bin/python train.py direct_vln >> /root/rivermind-data/uav_rgb/exp-direct-clip-tf-dagger-r2-20261207/run.log 2>&1 < /dev/null &`
- 进程号与进程组号：`PID = 884440`，`PGID = 884440`（`run.pid`：`/root/rivermind-data/uav_rgb/exp-direct-clip-tf-dagger-r2-20261207/run.pid`）
- 停止命令：`kill -- -884440`
- 日志与完成标记：[run.log](file:///root/rivermind-data/uav_rgb/exp-direct-clip-tf-dagger-r2-20261207/run.log)、`/root/rivermind-data/uav_rgb/exp-direct-clip-tf-dagger-r2-20261207/DONE`
- 预计总耗时与完成时刻：约 `30` 分钟（`6` 进程采集 `120` 集约 `4.5` 分钟 + `CLIP-448` 增量缓存与 `E9a/E9b/E9c` 三臂同超参并行训练约 `10` 分钟 + `5` 进程 `7` 基准及置零反事实闭环评测约 `12` 分钟 + 视频画廊汇总 `0.5` 分钟 + `12%` 余量），预计 **`16:22`（北京时间）** 完成。

### 没做什么

- 未在验证公寓 `sage3d_839992`、训练公寓第 `26` 条及以后航线（`fresh_unseen_routes` 与 `final` 封存段）或后 3 个零样本公寓（`840865 / 841980 / 839934`）上采集任何在线 DAgger 轨迹
  - 原因：严格锁定仅使用 3 个训练公寓（`840139 / 841012 / 841150`）的 `train` 前 25 条允许训练航线（`skip=0, limit=25/15`），杜绝任何评测航线或未见公寓几何泄漏。
- 未轮询或阻塞等待守护进程结束，尚未汇总 `E9a / E9b / E9c` 的最终闭环数值表
  - 原因：严格遵守 `experiment-daemon-eta` 与个人规范 §6.9，单次确认守护进程存活后立即交付预计完成时间，待用户回来检查进度时再读取 `DONE` 与 `closed_loop_summary.json` 更新实验报告。
- 未修改 `PARALLEL_LOCKED_ARGS` 中的任何训练超参数（未改 `batch_size=8`、`lr=2e-4`、`epochs=16`、`seed=0` 等）
  - 原因：严格遵守个人规范 §6.11，确保 `E9a / E9b / E9c` 与 `E0..E8c` 的横向指标变化完全归因于在线恢复数据与窄角防擦碰监督。

### 待确认

- 待 `16:22` 左右守护流水线落盘 `DONE` 后，对比 `E9a / E9b / E9c` 与 `E8c` 在 `val_unseen_apt`、`fresh_unseen_routes`、`task73_retest`、`sage_test_unseen` 及 `pairs_20` 上的碰撞率（`CR`）与成功率（`SR / SPL`），确认新的默认交付权重。

### 验证到哪一步（本次更新）

| 项 | 结果 |
| --- | --- |
| `3dgs-venv/bin/python sim/3dgs/test_direct_integration.py`（含 `DirectDinoDaggerPolicy` 拐角接管、早停否决与终点停机单测） | 通过（3 项全过） |
| `vlm-venv/bin/python -m unittest proto/test_direct_vln.py proto/test_direct_dino_adapter.py` | 通过（31 项全过，含分块融合精确等价、连续转向防回摆损失与马尾辫 AST `<=2` 门禁） |
| `.venv-tools/bin/python -m unittest tools/test_train_entry.py` 与 `train.py direct_vln --check` | 通过（25 项全过，`--check` 预检与耗时估算正常） |
| 1 集 `3DGS + CF-SITL + E8c` 在线恢复 DAgger 真机固件在环冒烟（`sage3d_841012/tr_1_2`） | 通过（`77` 步零碰撞，最小净空 `0.21m` 捕获 `35` 帧纠错样本，末距 `0.77m` `SPL=0.936` 停稳，`scan_episodes` 解析通过并已清理临时目录） |
| 全量 `bash tools/check.sh`（42 项 C++/CUDA CTest、`cf_sitl_selftest`、防泄漏负例、23 个 3DGS/proto 测试文件） | 通过（`rc=0`，无跳过项） |
| `setsid nohup` 正式守护流水线启动存活检查（`PID=884440, PGID=884440`） | 通过（6 个并行在线 DAgger 采集子进程已正常拉起） |

### 风险与遗留

- 数据盘剩余空间风险：当前 `/root/rivermind-data` 剩余约 `28 GiB`，本次 `120` 集 `640x640` 在线 DAgger 图像、增量特征与 `3` 臂闭环评测预计占用约 `11–12 GiB`（完成后剩余约 `16 GiB`）；若后续继续开启更大规模实验，需先归档或清理早期中间实验帧目录。

## 更新 2026-12-07 17:15：采集与特征缓存完成核验、位姿图显存分批并行修复与训练评测重拉

### 做了什么

- 核验上一轮守护进程进度：确认第一阶段 **`120` 集第二轮在线闭环恢复 DAgger 采集**（`16:11:54` 落盘 `/root/rivermind-data/uav_rgb/t5-640-dagger-r2-e8c-20261207/DONE`）与 **`119/119` 集非空轨迹的 `CLIP-448` 特征增量缓存**（共 `13,694` 帧，含 `7,893` 帧 `57.6%` 策略分歧纠错帧、`2,440` 帧 `17.8%` `<0.45 m` 窄走廊近墙帧、`274` 帧早停负例与 `45` 集到达停机正例）均已 **100% 完成**。
- 定位 `16:17:00` 并行训练退出原因：3 个 `use_pose_graph=True` 子进程各自常驻约 `7.1 GiB` GPU 位姿图库，叠加父进程 `0.38 GiB` 上下文与长轨迹反向图（`0.38 + 11.13 + 10.02 + 9.92 = 31.45 GiB`），以 `16 MiB` 之差触发 `31.48 GiB` 显存上限 `OutOfMemoryError`。
- 严格遵循个人规范 §6.11（绝不缩减 `batch_size=8` 或修改任何对比超参）修复 [direct_vln.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/direct_vln.py) 与 [train_direct_vln.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/train_direct_vln.py)：1) 对训练期超过 `384` 帧的融合切片启用无损重计算 `torch.utils.checkpoint`（前向与梯度逐位等价，激活显存减半）；2) 新增 `PARALLEL_PG_MAX_JOBS = 2`，对常驻位姿图库的实验组按 `2+1` 同超参分批并行（先并行跑无需预热的 `E9c` 与 `E9a`，`E9c` 结束后同槽位立即接力 `E9b`，预留 `>12 GiB` 显存安全余量），并在父进程派生子进程前执行 `torch.cuda.empty_cache()`。
- 重跑 31 项 `proto` 单测（含马尾辫 AST `<=2` 门禁）与 25 项 `train.py` 入口单测全部通过，清理失败残余日志目录后重新以 `setsid nohup` 守护拉起（秒级跳过已完成的采集与特征缓存，直接进入 `E9` 并行训练与闭环评测）。

### 守护进程最新登记（单次存活确认）

- 启动时刻：`2026-12-07 17:14:54 +0800`
- 输出根目录：`/root/rivermind-data/uav_rgb/exp-direct-clip-tf-dagger-r2-20261207`（直接复用已 `DONE` 的 `/root/rivermind-data/uav_rgb/t5-640-dagger-r2-e8c-20261207` 与预提特征缓存）
- 进程号与进程组号：`PID = 934380`，`PGID = 934380`（`run.pid`：`/root/rivermind-data/uav_rgb/exp-direct-clip-tf-dagger-r2-20261207/run.pid`）
- 停止命令：`kill -- -934380`
- 日志与完成标记：[run.log](file:///root/rivermind-data/uav_rgb/exp-direct-clip-tf-dagger-r2-20261207/run.log)、[direct_train.log](file:///root/rivermind-data/uav_rgb/exp-direct-clip-tf-dagger-r2-20261207/direct_train.log)、`/root/rivermind-data/uav_rgb/exp-direct-clip-tf-dagger-r2-20261207/DONE`
- 预计剩余耗时与完成时刻：`2+1` 分批同超参并行训练约 `13` 分钟 + `5` 进程 `7` 基准及置零反事实闭环评测约 `12` 分钟 + 视频画廊 `0.5` 分钟（含 `10%` 余量合计约 **`28` 分钟**），预计 **`17:43`（北京时间）** 完成。

### 没做什么

- 未重新执行 `120` 集在线 DAgger 采集或重复提取 `CLIP-448` 特征
  - 原因：`/root/rivermind-data/uav_rgb/t5-640-dagger-r2-e8c-20261207/DONE` 与 `119` 个缓存 `.pt` 文件已在上一轮完整校验落盘，直接复用避免浪费算力。
- 未缩减 `batch_size=8` 或减少 `GpuPoseGraphBank` 采样对数来强塞 3 进程同跑
  - 原因：严格遵守个人规范 §6.11，用 `2+1` 同超参分批并行解决显存边界，保持与 `E0..E8c` 完全一致的训练动力学。
