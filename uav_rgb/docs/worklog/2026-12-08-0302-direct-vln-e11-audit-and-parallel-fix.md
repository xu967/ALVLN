# 2026-12-08 03:02 — DirectVLN 无人机 VLN 深度根因修复、电子云台/协调弧线接入与 32 GiB 并行流水线 E11 启动

## 1. 做了什么

1. **全仓代码、实验记录与失败现场（`e10` `rc=-9`）根因审计**：
   - 完成 [train.py](../../train.py)、`proto/` 全部 6 个模块、`sim/3dgs/` 仿真与动力学栈、`sim/cf_sitl/` 固件在环执行器、`tools/eval_direct_vln_suite.py` 及交接文档的全量逐行审查，产出并获用户批准深度审计报告 `/root/.gemini/antigravity/brain/80009162-59ec-4ffc-b031-2a7f56a2a22d/uav_vln_deep_audit_20261208.md`。
   - 查明前序 `exp-direct-vln-e10-20261207` 于 `2026-12-07 21:33:00` 崩溃（`DONE: rc=1`，`E10b` 在 Epoch 2 报 `rc=-9`）的真实原因：单进程将 `clip448` + `clip448_flip` + `pose_graph_448_flip` 私拷进匿名主机内存（约 `34.3 GiB/进程`），双进程峰值 `~71.6 GiB` 突破容器 `cgroup memory.max = 68.0 GiB`（`Swap = 0`）触发内核 `SIGKILL`，且未崩溃的 `E10a/E10c` 均陷入 `episode_goal_stop_hits = 0/13` 停机死锁。

2. **数据盘软链实体化与无损空间回收（`21 GiB -> 48 GiB -> 缓存落盘后约 37 GiB`）**：
   - 核查全盘软链依赖后，将 `exp-direct-clip-tf-ablation-v5-20261207` 与 `exp-direct-clip-tf-closedloop-v5-20261207` 中指向 `v2/v3/v4` 的 16 处软链接逐一实体化拷贝校验，随后安全清理过期的 `ablation-v2/v3/v4`、`closedloop-v2/v3/v4`、失败的 `exp-direct-vln-e10-20261207` 及旧反射填充 `pose_graph_448*` 缓存，保留全部基础与翻转轨迹特征缓存。

3. **修复 `proto/` 核心算法、标签、选模与内存并行十处缺陷**：
   - **BPE 单目标介词切分反转修复**（[clip_encoder.py](../../proto/clip_encoder.py)）：移除将 `in / on / near / beside / under / next` 无条件当作起止切分点的 `_LOC_PIVOTS`，仅在显式二阶段转移谓词（`_CLAUSE_PIVOTS`，含 `place/put/.../then/;`）或显式 `from ... to/toward/...` 结构下分离起点子句；单目标导航句（如 `"Fly near the armchair in the living room."`）不再把目标主语误减为 `start_vec`。同步将文本库升级为 `clause_ver = 2` 并重提全部 `5,166` 条指令特征。
   - **位姿图 `40px` 反射填充伪影修复与 GPU 常驻指令去重**（[pose_graph_data.py](../../proto/pose_graph_data.py)）：以保持等焦距针孔中心 `4:3` 射线几何的「边缘均值 + 边界延拓平滑过渡」替代 `mode="reflect"` 上下倒置家具伪影，重提 `pose_graph_448_v2` / `pose_graph_448_flip_v2` 纯张量缓存；并在 `_GpuSceneBank` 中按唯一句子（`text_uid`）去重 GPU 词向量，使单进程常驻库显存从 `9,205.6 MB` 降至 `5,902.1 MB`（省下 `3.3 GiB/进程`）。
   - **`mmap=True` 零拷贝共享内存并行**（[direct_vln_data.py](../../proto/direct_vln_data.py)、[pose_graph_data.py](../../proto/pose_graph_data.py)）：对 `clip448`、`clip448_flip` 与 `pose_graph_448*_v2` 启用 `torch.load(..., weights_only=True, mmap=True)` 并消除多余 `.to(bfloat16)` 克隆，使多进程共享内核页缓存，彻底根治 `68 GiB` 主机内存 OOM，解锁 **32 GiB 显卡 3 臂同超参一次性全并行训练**（实测 3 臂同时峰值显存 `9.14 + 9.81 + 9.81 = 28.76 GiB / 32.0 GiB`）。
   - **因果时序层动作嵌入污染与滑窗起点跳变修复**（[direct_vln.py](../../proto/direct_vln.py)）：在 `CausalALiBiTemporal._forward_dual_stream` 中先于纯视觉/语义 `fused` 空间计算帧间光流差分 `delta_from_prev` 与真起点差分 `delta_from_spawn`，再注入 `prev_action_embed`，并在 `hidden` 前缀锚定第 `0` 帧真起点特征，消除 `>256` 步滑窗截断跳变，严格保持全序列与逐步闭环推理数值等价。
   - **路线 A（`E10c`）子目标热身/选模闭环对齐与 `0/13` STOP 死锁根治**（[train_direct_vln.py](../../proto/train_direct_vln.py)、[pose_graph_data.py](../../proto/pose_graph_data.py)）：在 GPU 位姿图采样器中每批注入 `1/6` 同位姿「真视场到达 `STOP=1` vs 异目标远距 `STOP=0`」对比对（3 公寓分别预建 `229 / 634 / 534` 组）及同图真假到达边际损失；在位姿图热身与空间正则中直接监督机载 `subgoal_head`（8 桶测地方位 + 同图异目标边际）与 `progress_head`；`evaluate_protocol` 新增 `subgoal` 准确率/邻桶率/宏 F1 与无教师 `prev_action` 闭环代理指标，令 `use_onboard_student=True`（`E10c`）按 `0.5 * subgoal_macro_f1 + 0.5 * stop_auc` 选模；并将 `calibrate_stop_threshold` 升级为严格复现 `DirectDinoAdapter` 的 `min_stop_steps`、`stop_confirm_streak` 与 `min_stop_progress` 规则且不覆盖双流配置。

4. **无人机三维姿态消抖、协调弧线机动、`v2` 扫掠碰撞与四重反事实闭环接入**：
   - **双轴电子云台 `level_horizon` 与协调弧线 `CF_EXEC_ARC_LEFT(4)/ARC_RIGHT(5)`**（[dynamics.py](../../sim/3dgs/dynamics.py)、[collect_3dgs.py](../../sim/3dgs/collect_3dgs.py)、[vln.py](../../sim/3dgs/vln.py)、[direct_dino_adapter.py](../../proto/direct_dino_adapter.py)、[run_vln.py](../../sim/3dgs/run_vln.py)）：打通 `cf_sitl_proc` 已内置的 `4/5` 号协调弧线动作（`0.75 * v_fwd` + `0.6 * yaw_rate`），在开阔前向扇区（`d_center >= 1.15m`、`subgoal_bin in {0,1,7}`）将原地急停转向平滑升级为协调弧线飞行，同时开启基于机载 IMU 四元数的 `level_horizon` 电子云台消除急停俯仰点头；条件回传层自动将 `4/5` 归一映射回 `2/3` 并按 `0.6x` 角速度折算方位信念更新。
   - **路线 A 双层策略底层盲停否决与 `--blind-rgb` 透传**（[collect_3dgs.py](../../sim/3dgs/collect_3dgs.py)、[run_vln.py](../../sim/3dgs/run_vln.py)）：为 `StudentAdapter` 增加 `allow_student_stop` 开关，在 `DirectDinoOnboardStudentPolicy` 中设为 `False` 并移除重复的 `self.note_executed`，彻底阻止不看指令的底层 46K 控制器用 `SAFE_NEUTRAL` 覆写高层导航动作或提前误停；同时为 `DirectDinoEpisodePolicy` 与 `DirectDinoOnboardStudentPolicy` 接通 `rgb_transform`（`--blind-rgb`）。
   - **四重反事实与配对精确 McNemar 统计评测**（[eval_direct_vln_suite.py](../../tools/eval_direct_vln_suite.py)）：默认启用 `--collision-model v2 --level-horizon --arc-turn`、`EVAL_WORKERS = 6`，`--with-counterfactuals` 同时评测 `correct`、`zero`（空指令）、`swap`（同起点异目标交换指令）与 `blind_rgb`（全黑无视觉）四重反事实，并自动输出各实验臂间同种子配对精确双侧 McNemar `p` 值。

5. **启动 32 GiB 显卡并行训练 + 6 进程并行闭环评测守护流水线 `exp-direct-vln-e11-20261208`**：
   - 启动时刻：`2026-12-08 03:00:28 +0800`
   - 输出目录：`/root/rivermind-data/uav_rgb/exp-direct-vln-e11-20261208`
   - `PID = 184413`，`PGID = 184413`（已单次确认主进程与 `parallel_ablation` 子进程存活）。

## 2. 没做什么（及具体原因）

1. **未在本轮加入显式 `UP / DOWN` 垂直变高离散动作**：按用户在审计方案确认阶段的明确选择（`A1`），本轮聚焦室内 SAGE-3D 3DGS + CF-SITL 主战场，优先打通 `level_horizon` 电子云台与 `ARC_LEFT/ARC_RIGHT` 协调弧线转弯并保持与既有 C++/CUDA 46K 双帧深度学生权重的接口兼容，暂不改动高度动作维度。
2. **未触碰任何封存集与红线路径**：严格遵守评估红线，未读取或评测 `final`（`--skip 70`）、`sage3d_840818`、`AerialVLN/test.json` 及 `t5-full-1155/test/`。
3. **未执行 `git commit` 或 `git push`**：严格遵守 `CLAUDE.md` 与 `ENGINEERING_RULES.md` §15，在用户明确下达“提交”或“推送”指令前不操作 Git 历史。
4. **未在会话内轮询等待 50 分钟全量守护实验结束**：严格遵守 `CLAUDE.md` 第 5 条规则（超过两分钟实验以 `setsid nohup` 守护启动、单次确认存活后结束会话、严禁轮询空转）。

## 3. 待确认

1. 待 `/root/rivermind-data/uav_rgb/exp-direct-vln-e11-20261208/DONE` 落盘（预计北京时间 `03:46`–`03:54` 完成）后，汇总 `E10a / E10b / E10c` 在 7 大基准（含 `pairs_20` 40 集同起点异目标配对、`unseen_3apts` 零样本新公寓）及四重反事实（`correct / zero / swap / blind_rgb`）上的闭环结果与 McNemar 显著性检验，更新 [results.md](../results.md)。
2. 验收通过后，由用户确认是否执行 Git 分主题提交并同步镜像仓 `../ALVLN`。

## 4. 验证到哪一步（真实命令与输出）

1. **`vlm-venv` 下 DirectVLN 核心契约、BPE 介词单目标回归与 7 文件 Ponytail AST 嵌套门禁**：
   - `proto/test_direct_vln.py`：`Ran 24 tests in 11.705s — OK`
   - `proto/test_direct_dino_adapter.py`：`Ran 9 tests in 0.491s — OK`
   - `sim/3dgs/test_direct_integration.py`（含新增 `StudentAdapter` 底层盲停否决、`--blind-rgb` 与 `arc_turn -> 4` 集成回归测试）：`Ran 5 tests in 1.801s — OK`
   - `tools/test_train_entry.py` & `train.py direct_vln --check`：`Ran 25 tests in 1.639s — OK`，`[train.py] --check 通过`
2. **全仓一键门禁 `tools/check.sh`（零 SKIP）**：
   - 命令：`env -u PYTHONHOME -u PYTHONPATH -u LD_LIBRARY_PATH CF_DRONE_DIR=/root/claude-code-backup-20261028/code/CF-Drone UAV_RGB_BUILD_DIR=/root/rivermind-data/uav_rgb/tmp/build-check UAV_RGB_SITL_BUILD_DIR=/root/rivermind-data/uav_rgb/tmp/build-cf-sitl bash tools/check.sh`
   - 结果：`42/42` C++/CUDA CTests、`cf_sitl_selftest`、UAVR 读写互验、打包防泄漏负例、`sim/tools`、`tools` 及 `23` 个 `sim/3dgs` + `proto` 测试文件全部 `PASS`（退出码 `0`，无 `SKIP`）。
3. **`v2` 缓存重提、`mmap` 内存/显存去重探针与真实 3 路并行 GPU 训练 + `3DGS + CF-SITL` 闭环冒烟**：
   - `clip_text_bank.pt`（5,166 条 v2 双子句）与 `pose_graph_448_v2` / `pose_graph_448_flip_v2`（3 公寓 × 3,500 位姿 × 原图/真翻转）全部落盘；去重后单进程常驻库显存 `DEDUP_BANK_VRAM_MB: 5902.1`，同位姿视场到达对比三元组数 `[229, 634, 534]`。
   - 3 臂同时在 RTX 4080 SUPER（32 GiB）上并行跑完热身+训练+验证+语言检查，单臂峰值显存 `9135.0 MB`（`E10a`）/ `9810.5 MB`（`E10b`）/ `9810.5 MB`（`E10c`），3 臂并发总和 `~28.1 GiB < 32 GiB`；随后 `E10b` 与 `E10c`（联动 C++ `uavrgb_infer`）在 `--collision-model v2 --level-horizon --arc-turn` 下双进程跑通 `3DGS + CF-SITL` 闭环评测（`error_rate = 0.0`）。

## 5. 风险与遗留

1. **显存共卡注意**：3 臂并行训练阶段（前 ~10 分钟）约占用 `26–28.5 GiB / 32 GiB` 显存，之后进入 6 进程并行闭环评测阶段（后 ~36 分钟）显存回落至 `~10 GiB / 32 GiB`；训练窗口期间同机不宜再叠加额外 >5 GiB 的大模型训练任务。
2. **机载 PyTorch 原型向纯 C++/CUDA 栈收敛的长期路线**：路线 A（`E10c`）底层避障与脉冲控制已运行于纯 C++/CUDA 46K `uavrgb_infer`，高层 CLIP-448 语义子目标网络目前仍在 `proto/` PyTorch 原型层验证，待闭环架构胜出定型后再按路线图蒸馏/导出至机载推理栈。
