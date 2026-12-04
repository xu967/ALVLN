# PROJECT_CONTEXT（证据化审计稿）

- 生成时间：2026-12-04（Asia/Shanghai）
- 范围：`/root/claude-code-backup-20261028/code/{uav_rgb,ALVLN,geoecpt_vln,CF-Drone}`、`/root/rivermind-data/uav_rgb/`、`ALVLN/references/`
- 方法：只读 Git/文件/JSON/元数据；未训练、未跑闭环、未打开封存测试集样本、未改仓库/数据/权重；另对 task73 的 75 张保存帧做了离线前向重放（GPU bf16 与 CPU float32，只读）。
- 证据标签：
  - **[已核实]** 本轮命令或源码/原始 JSON 直接得到。
  - **[文档声称]** 只来自文档，未独立复算。
  - **[推断]** 由已核实事实推出，未直接观测。

> 结论先行：主线是“地面站定位罗盘 + 45,789 参数机载学生”的语言导航线（最新正式口径 holdout SR 0.439，3 种子/180 集）；2026-12-04 另起了一条 **Direct DINO v1/v2** 单阶段原型线（离线 15 集/1,019 帧，STOP 全灭，仅有 task73 单集闭环失败证据）。当前机器实际是 **RTX 4080 SUPER**，与所有现行文档写的 RTX 2080 Ti 不一致；`train.py` 默认 UUID 已失效。

---

## 1. 四个 Git 仓库的真实状态

### 1.1 状态表

| 仓库 | 绝对路径 | 分支 / HEAD | 工作区 | remote | 角色 |
| --- | --- | --- | --- | --- | --- |
| uav_rgb | `/root/claude-code-backup-20261028/code/uav_rgb` | `main` / `7073ea161aa9090db6eb5a5e4ca5e11674902772` | 干净，`git status --porcelain` 0 行 **[已核实]** | 无 remote **[已核实]** | 唯一开发主线；本地独立仓库 |
| ALVLN | `/root/claude-code-backup-20261028/code/ALVLN` | `main` / `59205e53bf99a6a2882776cf7b44dc0922649e55` | 5 项：`M uav_rgb/sim/3dgs/run_vln.py`、4 个未跟踪 direct 文件 **[已核实]** | `origin git@github.com:xu967/ALVLN.git`；本地 `origin/main` 仍是 `59205e5`，但 `git ls-remote` 与 GitHub API 显示远端 `main` 已是 `49393fb78de32d1b64affd49be2df74724d09a57` **[已核实]** | GitHub 镜像 + 已冻结的 TinyAerialVLN V8 外层包 |
| geoecpt_vln | `/root/claude-code-backup-20261028/code/geoecpt_vln` | `main` / `c9c521c68246d00b56d9239aee1d441f7a8b39a8` | 41 项：12 M、4 D、25 ?? **[已核实]** | 无 remote **[已核实]** | 另一个工程（AerialVLN 上的 AeroBelief），与主线无调用关系 |
| CF-Drone | `/root/claude-code-backup-20261028/code/CF-Drone` | `main` / `e7f507f62f8352183d75e356fbb5ed7d33ab480c` | 36 个“修改”全部是 CRLF 换行差异：`git diff --stat` +6,730/−6,730，`git diff --ignore-all-space --stat` 为空 **[已核实]** | `origin https://github.com/songge8/CF-Drone.git` **[已核实]** | ESP32 飞控固件；冻结，作为 CF-SITL 原样编入 |

### 1.2 uav_rgb 与 ALVLN 的实际关系（不是 README 关系）

- **[已核实] 结构**：`uav_rgb` 是本地独立仓库，没有 remote；`ALVLN` 是完整克隆，根目录是已冻结的 TinyAerialVLN Final V8（`README.md`、`START_HERE.md`、`frontend/`、`server/`、`docs/` 等），`ALVLN/uav_rgb/` 才是主线的子树镜像。
- **[已核实] 镜像点**：`ALVLN/uav_rgb/.mirror_src_commit` 在 `ALVLN` HEAD 中记录 `1d3b4a6651351f8862255e8d9562595abf44a494`；`ALVLN` HEAD 的 `uav_rgb/` 树共 384 个文件，与 `uav_rgb` 的 `1d3b4a6` 树逐 blob 对比，除多出的 `.mirror_src_commit` 外 **diff 为 0**。
- **[已核实] 镜像机制**：`uav_rgb/tools/git_mirror_alvln.sh` 用 `git archive <uav_rgb提交>` 解到 `ALVLN/uav_rgb/`，再在 ALVLN 里提交；一个 uav_rgb 提交对应一个 ALVLN 提交，提交说明里带 `uav_rgb 源提交：<sha>`。因此两边 hash 必然不同，不能按 hash 找同一提交。
- **[已核实] 远端已领先本地克隆**：GitHub API `repos/xu967/ALVLN/commits/main` 返回 `49393fb`，message 为“发布 Direct DINO 单路线仿真入口与 v1/v2 离线对照”，并写明 `uav_rgb 源提交：7073ea161aa9090db6eb5a5e4ca5e11674902772`；`2541d36efc535137c4a42275a785cee2a1f353b8` 的 message 写明 `uav_rgb 源提交：db9bd8e...`。本地 ALVLN 克隆停在 `59205e5`，本地对象库没有 `2541d36`（`git cat-file -t` 失败），`origin/main` 引用也未更新；两个新提交都未反映在本地克隆。
- **[已核实] 本地 ALVLN 脏工作区是过期的 direct_vlm 尝试，不是当前 direct_dino**：
  - `ALVLN/uav_rgb/sim/3dgs/direct_policy.py`、`direct_action_worker.py` 的 sha256 与 `uav_rgb` HEAD 中同名文件**逐字节相同**（`5ef288b9…`、`77e84c98…`），但它们在 ALVLN 中未跟踪；mtime 为 2026-12-03 21:16。
  - 两个测试文件与 `uav_rgb` HEAD 不同（`test_direct_integration.py`：ALVLN `4ac6d2ed…` vs HEAD `0ed82570…`；`test_direct_policy.py`：ALVLN `09de1d5e…` vs HEAD `ece1f39b…`）。
  - `ALVLN/uav_rgb/sim/3dgs/run_vln.py` 有 34 行新增/1 行删除，内容是旧的 `DirectEpisodePolicy` + `direct_vlm`（allowlist `sage3d_839992/route:30`），**没有** `DirectDinoEpisodePolicy`；当前 uav_rgb HEAD 的 `run_vln.py` 有 direct_dino，且 `direct_vlm` 是 fail-closed。
  - **[推断]** 这是 12-03 某次 direct_vlm 尝试留在镜像工作区的残片；`tools/git_mirror_alvln.sh` 在开头就要求 ALVLN 工作树干净，所以现在直接跑镜像脚本会 `exit 1`，必须先处理这 5 项。
- **[已核实] 根目录不是主线**：`ALVLN/README.md` 自述“当前是可运行的管理框架，不是已训练完成的导航系统”；`ALVLN/START_HERE.md` 说“尚未实际测试 Gazebo 四旋翼物理闭环、自研 C++/CUDA CNN/GRU 完整训练、SG2002、ESP32 实飞”。这与 `uav_rgb` 的 3DGS/C++ 训练栈是两套东西，不能把 ALVLN 根 README 当成 uav_rgb 现状。
- **[已核实] geoecpt 归档**：`/root/rivermind-data/uav_rgb/archive/geoecpt-vln-20261202/` 存在，含 `code-with-git.tar.gz`（2,527,858 B）、`head.txt`、`MANIFEST.txt`、`uncommitted.txt`、`progress.md`；原目录仍在，未移动。

---

## 2. 机器环境：文档与硬件已经错位

| 项 | 文档说法 | 本轮实测 | 状态 |
| --- | --- | --- | --- |
| GPU | “只有一张 RTX 2080 Ti，22 GB，UUID `GPU-4910bb04-2d00-ca81-f64a-2031568758ad`”（`CLAUDE.md:24`、`docs/HANDOFF.md:111`、`docs/HANDOFF_2026-12-02.md:29`、`docs/PLAN_2026-12-02_next.md:16`） | `nvidia-smi -L`：`GPU 0: NVIDIA GeForce RTX 4080 SUPER (UUID: GPU-b6779aa8-7e1e-8ad3-f821-ee0ecc77f5c0)` **[已核实]** | **冲突**；文档全部过期 |
| `train.py` 默认卡 | `GPU-4910bb04-…`（`train.py:34-35`） | 该 UUID 不在本机；`_load_config` 的 UUID 校验会直接 `SystemExit`（`train.py:161-166`） **[已核实源码 + 命令]** | **默认值失效**；按约束未运行 `train.py --check` |
| CUDA 架构 | `env.sh` 写 “Turing (sm_75) + CUDA 12.8”；`CLAUDE.md` 要求只编 sm_75 | 4080 SUPER 是 sm_89；T05 640 重渲染实际用 `TORCH_CUDA_ARCH_LIST=8.9`、`torch-extensions-sm89`（`$D/t5-640-batch-20261204-0205/NOTES.md`） **[已核实]** | **冲突**；文档停留在旧机 |
| 根盘 | `docs/HANDOFF.md:107` 约 1.5 GB；`HANDOFF_2026-12-02.md:32` 1.4 GB | `df -h /`：30G 总，979M 可用（97%） **[已核实]** | 文档过期；构建/缓存仍可能写爆 |
| 数据盘 | `HANDOFF_2026-12-02.md:32` 剩 55 GB；`progress.md` 12-02 清理后 69 GB | `df -h /root/rivermind-data`：492G 总，446G 已用，46G 可用（91%） **[已核实]** | 文档过期 |
| 数据盘占用 | `HANDOFF_2026-12-02.md` 未给分项 | `datasets` 33G、`3dgs-scenes` 8.4G、`downloads` 39G、`pubdata` 348M、`baselines` 2.8G、`t5-640-batch-20261204-0205` 3.1G、`t5-full-1155` 40M（`du -sh`） **[已核实]** | 仅记录 |

**影响 [推断]**：任何写着“按 GPU-4910… 钉卡”的命令、任何依赖 22 GB 显存估算的并行度、任何 sm_75 构建假设，在当前机器上都不能直接照抄。`train.py --check` 会先卡在 UUID；`tools/check.sh` 的 C++ 构建若仍按 sm_75 编，需重新确认。

---

## 3. 主线入口：`train.py`（定位罗盘 + 学生，不是 Direct DINO）

### 3.1 入口与配置区

- **[已核实]** `train.py` 是主线唯一入口（文件头 `train.py:2`；README 表格 `README.md:50`；`CLAUDE.md` 未单独列入口）。模式：`locator`（默认）、`compass`、`s1_subgoal`、`s1_direct`、`g3_vlm`（`train.py:31`、`:88-89`）。
- **[已核实]** 配置区在文件顶部 `train.py:27-103`，所有参数可用同名环境变量覆盖；未登记的 `UAVRGB_*` 会拒绝启动（`train.py:144-152`）。
- **[已核实] 默认路径**：
  - 输出/数据根：`/root/rivermind-data/uav_rgb`（`train.py:33`）。
  - 图像库：`/root/rivermind-data/uav_rgb/datasets/compass-v4`（`train.py:39`）。
  - 学生权重：`/root/rivermind-data/uav_rgb/exp-s1-dagger-r2-cleanaug-20261123/train_r2_subgoal/model/ckpt_best.bin`（`train.py:44`）。
  - 同起点任务对：`/root/rivermind-data/uav_rgb/datasets/same-start-pairs-v2`（`train.py:46`）。
  - 闭环并行度：`UAVRGB_EVAL_WORKERS=4`（`train.py:48`）；`UAVRGB_EVAL_GROUPS` 空 = 除 `final` 外全部组（`train.py:50`、`:285-296`）。
- **[已核实] 学生数据划分**：
  - 训练场景 `sage3d_840139`、`841012`、`841150`；验证/选模场景 `sage3d_839992`；未见场景 `840865`、`841980`；`839934` 只在隐式罗盘的未见集里；`840818` 封存（`train.py:86-92`）。
  - 教师示范：每个训练场景前 25 条，共 75 集；839992 前 15 条选模；DAgger 每个训练场景前 15 条，共 45 集；`DAGGER_BETA=0.3`（`train.py:60-64`）。
  - 闭环评测避开前 25 条（`STUDENT_ROUTES="25"`，`train.py:94`、`:398`）。
- **[已核实] 闭环任务组**（`train.py:391-411`，集数见 `train.py:96`）：
  - `fresh`：4 场景 × 第 26–40 条 = 60 集；
  - `holdout`：4 场景 × 第 56–70 条 = 60 集（11-30 已飞，之后只作旧对照）；
  - `final`：4 场景 × 第 71 条后 15 条 = 60 集；841012 只到 71–85（`train.py:404` 注释；`docs/EVAL_STANDARD.md:487`）；
  - `seen_test`：SAGE 测试航线 13 集；
  - `unseen`：后 3 场景 × 前 8 条 = 21 集；
  - `pairs`：4 场景 × 10 对 × 2 = 80 集。
- **[已核实] 闭环六臂**（`train.py:416-427`）：`teacher`、`gt_bearing`、`no_bearing`、`locator`、`locator_true_goal`、`locator_no_odometry`；另有 E2 三臂 `locator_near09`、`locator_hold2`、`locator_abstain`（`train.py:424-426`）。E2 三臂全部不采纳（`docs/experiments/2026-12-02-e2-stop-abstain.md`）。

### 3.2 动作表与 STOP 语义（主线与 direct 共用四动作）

- **[已核实] 四个高层动作**：`SAFE_NEUTRAL=0`、`FORWARD_SLOW=1`、`YAW_LEFT=2`、`YAW_RIGHT=3`，`kNumActions=4`（`src/include/uavrgb/action.hpp:7-15`）；Direct 侧同表（`proto/direct_vln.py:37`、`sim/3dgs/direct_action_worker.py:10`）。
- **[已核实] 动力学参数**（`sim/dynamics/e1_mini.json`，schema `e1_mini.v2`）：前进 0.3 m/s、偏航 0.6 rad/s、前进加速度限幅 0.7 m/s²、偏航加速度限幅 4.8 rad/s²、最大倾角 10°；1 ms 锁步。E3 就是这组参数；M3 验收退步，当前参数不采纳（`docs/results.md:5-18`）。
- **[已核实] STOP 语义**：
  - `SAFE_NEUTRAL` 是“这一帧不动”，**不等于**任务完成；STOP 是独立 bool/独立 sigmoid 头（`sim/3dgs/vln.py:8-10`；`proto/direct_vln.py:16-18`；`sim/tools/student.py:90-98` 接受 4 类或 5 类模型，5 类 = 四动作 + 独立 STOP 头）。
  - 闭环里 `collect_3dgs.run_episode(stop_on_request=True)`：策略公开 `stop_requested: bool`；为真时本步强制 `SAFE_NEUTRAL`，执行一个 SAFE 窗口后结束本集（`sim/3dgs/collect_3dgs.py:531-540`、`:628-636`）。
  - 旧 `legacy-safe` 的“连续 3 步 SAFE 才停”只在显式 `--stop-mode legacy-safe` 下复现（`sim/3dgs/vln.py:26`；`run_vln.py:830-831`）。
  - 成功定义：没撞 + 自己喊停 + 停在目标 `reach_radius_m=1.0 m` 内（`docs/EVAL_STANDARD.md` §5.7）。
- **[已核实] `run_vln` 策略入口**：`--policy` 可选 `teacher|reactive|forward|student|direct_vlm|direct_dino`（`sim/3dgs/run_vln.py:781`）；`--stop-mode` 默认 `explicit`（`:830-831`）。

### 3.3 学生权重

- **[已核实] 文件**：`/root/rivermind-data/uav_rgb/exp-s1-dagger-r2-cleanaug-20261123/train_r2_subgoal/model/ckpt_best.bin`，549,953 B，sha256 `513e95a7a26709ab38a0157453138ea28ef0dac663e8f267919c2c64e397e667`（与 `docs/HANDOFF.md:121` 的 `513e95a7…` 一致）。
- **[已核实] 训练配置**：`.../model/config.json` 记录 `text_dim=0`、`two_frame=true`、`vln_nav=true`、`stop_head=true`、`max_updates=8375`、`dataset_sha256=fc59eaeb…`、`source_git=463be09b…`、`hold_s=0.5`、`split_scheme=geometry_gid`。即：**学生不读任何词**，语言只经 3 字节条件（方位桶 + 是否到达）进入。
- **[文档声称] 45,789 个参数**（`README.md:15`、`docs/PLAN_2026-11-29_language_student.md:51`、`docs/HANDOFF_2026-12-02.md:7`、`docs/REVIEW_2026-12-02_readonly_audit.md:241`）。本轮只核对了 `text_dim=0`、`stop_head=true`、权重 SHA 和大小，**没有从二进制独立复算参数量**。

---

## 4. Direct DINO v1/v2：另一条单阶段入口

### 4.1 真正的训练入口与配置

- **[已核实] 入口**：`/root/claude-code-backup-20261028/code/uav_rgb/proto/train_direct_vln.py`；`--mode train|overfit|langcheck`（`:1143`）。
- **[已核实] 配置区** `proto/train_direct_vln.py:50-71`：
  - 数据根 `DATA_ROOT=/root/rivermind-data/uav_rgb`；
  - 默认训练/验证集 `t5-640-batch-20261204-0205/collect_train`、`collect_val`（`:52-54`）；
  - 图像 640×640；clip 长度 16、stride 8；batch 8 clips（8×16=128 帧/步）；epochs 8、LR 2e-4、weight decay 0.01、grad clip 1.0；STOP loss 权重 1.0；max 25 分钟；patience 2；早期停止看 **val 动作 macro-F1**（`proto/train_direct_vln.py:976-980`）。
  - 动作权重可选 `inverse`（默认）或 `sqrt_inverse`（`:1159`）；v2 用 `sqrt_inverse`。
- **[已核实] 模型**：`proto/direct_vln.py` 的 `DirectVLN`：
  - 输入 640×640 RGB + 指令 token（`max_instruction_len=32`，vocab 300）；
  - 冻结 DINOv3 ViT-B/16（85,660,416 参数），可训练 1,094,149 参数（`train_config.json` 的 `model`/`dino`；`proto/direct_vln.py:162-210`）；
  - 文本编码器 + 语言条件注意力 + 时序 GRU（hidden 256）+ 4 动作头 + 1 个独立 STOP logit（`proto/direct_vln.py:162-210`）；
  - STOP 阈值固定 0.5：`stop_prob >= 0.5` 即 task_stop（`proto/direct_vln.py:313-330`）；STOP 与 SAFE_NEUTRAL 不互斥。
- **[已核实] 数据组成**：`t5-640-batch-20261204-0205` 由 `exp-m3-retrain-20261202/s1_subgoal/collect_train` 和 `collect_val` 用 `tools/rerender_640.py` 重渲染成 640×640（`$D/t5-640-batch-20261204-0205/NOTES.md`、`batch_report.json`）：
  - train：3 场景 ×25 集 = 75 集，7,922 帧；动作计数 SAFE 156 / FORWARD 5,541 / LEFT 1,065 / RIGHT 1,160；STOP 正例 59；
  - val：839992 ×15 集，1,019 帧；动作计数 SAFE 13 / FORWARD 700 / LEFT 159 / RIGHT 147；STOP 正例 13；
  - 90/90 集结构核对通过；camera 640、fx=fy=554.256、cx=cy=320。
- **[已核实] 数据划分的来源风险**：这 75/15 集来自 M3 重训的教师采集（3 训练场景前 25 条 + 839992 前 15 条）；839992 的 15 集同时是主线学生选模集，也是 direct v1/v2 的 val，并参与 v1 模型选择。**不是独立 holdout**。

### 4.2 v1 / v2 / memory / task73 反查表

| 实验 | 目录（绝对路径） | 训练配置 / 代码版本 | 数据 | checkpoint | 关键结果 |
| --- | --- | --- | --- | --- | --- |
| Direct v1 | `/root/rivermind-data/uav_rgb/exp-direct-dino-v1-20261204-025625/` | `train_config.json`：seed 0、8 epochs、early stop 6 轮、best epoch 4；`git.head=1d3b4a6651351f8862255e8d9562595abf44a494`、`dirty_worktree=true`；`code_sha256["proto/train_direct_vln.py"]=1d961b13275dea2de25e2ecc3b005021789e4c9bbdcdf91480c715d36df5e2f4`；默认 inverse 权重 | 75 集/7,922 帧；val 15 集/1,019 帧 | `best.pt` 4,393,059 B，sha256 `0cea7cf67e32b0f99e632964e0e05509944c6ea08ffe947a18f04190ffa705a0`（本轮 `sha256sum` 复算一致）；`DONE rc=0` 2026-12-04T03:26:13+08:00 | 动作 544/1,019 = 0.5338567；4 类 macro-F1 0.3697665；STOP TP/FP/FN/TN = 0/2/13/1,004（正例 13、负例 1,006），recall 0/13，AUC 0.7230463；overfit 门槛 passed=false（4 集/173 帧，acc 0.8959538 < 0.90） |
| Direct v2 | `/root/rivermind-data/uav_rgb/exp-direct-dino-sqrtinv-v2-20261204-155000/` | `train_config.json`：seed 0、同 split/超参；`action_weighting=sqrt_inverse`；`git.head=1c9233a5c2c795a09357bbc5b8c20bc54b50dd43`、`dirty_worktree=true`；`code_sha256["proto/train_direct_vln.py"]=f6bbf5926d5deb3b1337dac3b72ec162e40c259a68210df3a8e95d7a40afe186`（与当前工作树一致） | 同上 | `best.pt` 4,393,123 B，sha256 `0a6629a9c8398b72ba1241bfaa9fa12ffac62297a526a6407a09994265e9abc7`（复算一致）；`DONE rc=0` 2026-12-04T16:12:18+08:00 | 动作 684/1,019 = 0.6712463；macro-F1 0.3301250；SAFE support 13 / predicted 0；STOP TP/FP/FN/TN = 0/5/13/1,001，recall 0/13，AUC 0.7069124 |
| memory ablation | `/root/rivermind-data/uav_rgb/exp-memory-ablation-v1-best-20261204-182700/` | `config.json`：`no_training=true`、`stop_threshold=0.5`、`threshold_fitting=false`、`checkpoint_sha256=0cea7cf6…`；`source_git_head=1c9233a5…`、dirty=true；设备 **RTX 4080 SUPER** | 同一 val 15 集/1,019 帧，按 episode 顺序 | 冻结 v1 `best.pt`（同上） | `reset16`：543/1,019 = 0.5328754，macro-F1 0.3685450，STOP 0/13 recall，FP 2/1,006，AUC 0.7228934，AP 0.060999；`carry_episode`：571/1,019 = 0.5603533，macro-F1 0.3888863，STOP 0/13 recall，FP 6/1,006，AUC 0.7300046，AP 0.052241；`DONE rc=0` 18:30:11 |
| task73 单集 | `/root/rivermind-data/uav_rgb/task73-v1-cfsitl-Yqw7XH/` | `WORKLOG.md`：v1 checkpoint `0cea7cf6…`；CF-SITL profile `cf_sitl_v1:0f948460:lib31`、640×640/60°、hold 0.5、explicit stop；v1 单路线隔离 fixture | 1 集；`sage3d_839992/tr_1_0`；源 route key `sage3d_839992/tr_1/1`（route index 5 / instruction 1） | 同 v1 | 75/75 步耗尽；YAW_LEFT 38、YAW_RIGHT 37、FORWARD 0、STOP 0、碰撞 0；SR 0/1、OSR 0/1、SPL 0、NE 4.5768806356 m、nDTW 0.0891438935；`n_failed=0` 仅表示运行记录完整 |

- **[已核实] worklog 的 SHA 声明全部对上**：`task73` 的 `vln_eval.json` `be096850…`、`actions.jsonl` `eb534b75…`、`direct_dino_trace.jsonl` `461879e2…`、`WORKLOG.md` `940eba61…`，本轮 `sha256sum` 逐项一致（见 `docs/worklog/2026-12-04-1912-direct-v1-v2-memory-closure.md:49`）。
- **[已核实] v1 overfit**：`exp-direct-dino-v1-20261204-025625/overfit/metrics.json` 记录 `passed=false`；`action_accuracy_at_least_0_9=false`（0.8959538），`stop_auc_at_least_0_8=true`，`plain_loss_relative_drop=0.8468541`；checkpoint `overfit/checkpoint.pt` sha256 `7c25e4d6…`。worklog 说“上游任务交接记 rc=4”；本轮只读到 `metrics.json` 的 passed=false，未看到 rc=4 的原始退出码文件。
- **[已核实] v1/v2 不是严格单变量**：v1 trainer SHA `1d961b…`，v2 trainer SHA `f6bbf5…`，两者代码快照不同；虽然 seed/split/超参相同、名义变化是动作类别权重 `inverse → sqrt_inverse`，但不能作严格因果归因（worklog 同结论）。v1/v2 的 `proto/direct_vln.py`、`dino_encoder.py` SHA 相同。
- **[已核实] memory 的选择偏差**：v1/v2/memory 使用同一 15 集/1,019 帧 val，且该 val 参与 v1 模型选择；memory 只是冻结 v1 的离线状态对照，不是训练消融，也不是泛化证据。`reset16` 历史参考 544/1,019 与本次 543/1,019 只差 1 帧，逐帧差异未核实。
- **[已核实] task73 的选择偏差**：WORKLOG 明说路线来自 `collect_val`，且用于 v1 模型选择；source route split 为 train，episode manifest split 为 val；只能作为一次开发 smoke 失败，不能估计总体 SR。

### 4.3 仿真入口与硬门槛

- **[已核实] `run_vln.py` 的 Direct DINO 接线**：`DirectDinoEpisodePolicy`（`sim/3dgs/run_vln.py:112-127`）调用 `adapter.step(rgb, instruction)`；`adapter` 只吃 RGB、instruction token、GRU hidden，不吃 depth/pose/goal（`proto/direct_dino_adapter.py:44-100`）。
- **[已核实] 硬门槛**（`sim/3dgs/run_vln.py:871-900`）：
  - 必须恰好一个 `--scene` + 一个 `--route-key`；
  - `--ckpt` 必须**精确等于** `/root/rivermind-data/uav_rgb/exp-direct-dino-v1-20261204-025625/best.pt`（即 v1），否则 `p.error`；
  - 必须 `grounder=none`、正确指令、evaluation-only RGB；`stop_mode=explicit`；不允许 `all_instructions`；`skip=0`、`limit` 只能 0/1；
  - 路由预算 `ceil(route_max_steps * 0.5 / hold) <= 200` 帧。
  - **推论 [已核实源码 + 推断]**：v2 checkpoint（`0a6629…`）不能直接通过 `run_vln --policy direct_dino` 跑；当前仿真入口只授权 v1。
- **[已核实] 路由隔离 fixture**：`proto/direct_dino_route.py` 只接受 `exp-m3-retrain-20261202/s1_subgoal/collect_val/direct-dino-fixtures/` 下的单路线 scene，校验源 scene/hash、episode manifest/hash、`runtime_oracle_used=false`、`runtime_inputs_allowlist=[rgb,instruction,causal_history]`、`route_count=1`、`multi_stage_route_count=0`、split=`val`、selection bias 文本。
- **[已核实] `direct_vlm` 是另一条被阻断的线**：`sim/3dgs/direct_policy.py` + `direct_action_worker.py` 是 4B VLM（Qwen3VL 类，`UAV-PUR-4B`）的 direct action 客户端/worker，输出 4 动作或 `task_stop`，STOP 需 receipt；`run_vln.py:861-864` 对 `--policy direct_vlm` 直接 `p.error`（“DINO adapter is not integrated / missing isolated single-route scene”）。**这不是 Direct DINO 的训练/推理路径**，当前报告没有它的闭环结果。

---

## 5. 主线当前证据（避免与 Direct 线混表）

### 5.1 最新正式口径与开发集

- **[已核实/文档一致]** holdout（4 场景第 56–70 条，3 种子 ×60 集 = 180 集）：教师 0.928、学生+真值方位 0.622、定位罗盘目标给真值 0.611、定位罗盘按指令选目标 **0.439**、不做航位推算 0.328、没有方位 0.000（`docs/results.md:89-102`、`docs/HANDOFF_2026-12-02.md:11-18`）。
- **[已核实]** `fresh`（第 26–40 条，60 集/种子）compass-v4 密集库：定位罗盘 **0.500**、目标给真值 0.689、教师 0.883、真值方位 0.778、没有方位 0.000；`seen_test` 0.436、`pairs` 0.492、任务对两个都成功 0.283；McNemar p = 9.1e-13 / 2.3e-10 / 3.6e-12（`docs/results.md:37-76`）。**fresh 是跟踪组，不能替代 holdout 的 0.439 当门槛结论。**
- **[已核实]** M3 重训（E3 契约）退步：开发集 locator 0.444/0.436/0.254（旧 0.500/0.436/0.302），教师也退步；当前参数不采纳（`docs/results.md:5-18`、`docs/experiments/2026-12-02-m3-retrain.md`）。
- **[已核实]** E2 三臂全部不采纳：near09 0.461/0.410/0.286、hold2 0.511/0.436/0.302、abstain 0.483/0.410/0.270，基线 0.500/0.436/0.302（`docs/experiments/2026-12-02-e2-stop-abstain.md`）。
- **[已核实]** E1 三探针结论：E1-a 到达头低召回是阈值操作点伪影，不是“没有信号”，但没有单帧高精确+高召回点；E1-b 候选似然整体配对 AUC 0.405（51/126，95% CI 0.269–0.548），按预设砍掉飞行中信念更新；E1-c 建议 k=3（主表两组 fresh+pairs 覆盖 0.934，分母 212 句；三组混合 0.896，分母 249 句）（`docs/experiments/2026-12-02-e1-decision.md`）。
- **[已核实]** `final` 组从未飞：`progress.md:47`、`docs/results.md:40` 都写“final 没飞”；`train.py:285-296` 默认不飞 final。

### 5.2 证据边界

- 所有主线数字都是 **3DGS 仿真**，碰撞是占据代理，不是接触物理；没有真机数据（`README.md` 末尾、`docs/EVAL_STANDARD.md` §5.7）。
- 三个种子飞同一批航线，只换每条航线抽到的句子和仿真噪声；主表一组三种子只差 1.7 个点（`docs/HANDOFF.md` §8）。
- `pairs` 的两个成员跑在不同仿真种子（own=2k，other=2k+1），McNemar 检验的是“同一对任务、换一句指令”的配对差异，不是同噪声下只换词的严格消融（`docs/BUGS_2026-12-02.md:19`、`docs/EVAL_STANDARD.md` §5.7）。
- Direct DINO v1/v2 的 15 集 val 参与过模型选择，task73 来自 collect_val，均不是独立泛化证据；v2 没有闭环，task73 只有 1 集。

---

## 6. 数据根、封存与只读资产

数据根：`/root/rivermind-data/uav_rgb`（下文 `$D`）。**[已核实]** 当前 128 个顶层目录，关键分项：

| 路径 | 内容/规模 | 状态 |
| --- | --- | --- |
| `$D/datasets` | 33G；`compass-v4`（7 场景；840139 78,000、839992 34,000、841150 33,000、841012 24,000，其余 24,000/软链 v3） | 主线图像库，可读 |
| `$D/3dgs-scenes` | 8.4G；`sage3d_{839934,839992,840139,840865,841012,841150,841980}` | 主线场景；839934 软链到 `exp-vln-new-scenes-20261124` |
| `$D/t5-640-batch-20261204-0205` | 3.1G；75 train + 15 val，640×640，8,941 帧 | Direct v1/v2 数据；`NOTES.md`/`batch_report.json` |
| `$D/t5-full-1155` | 40M；599 集（train 463 / val 70 / test 66），23,960 步；`audit.json` 全 PASS；`test/` 封存 | **只记录元数据，未打开 test 样本** |
| `$D/downloads/AerialVLN` | 39G；test.json 3,548,819 B、val_seen 37,588,493 B、val_unseen 48,982,587 B；manifest 记录 mirror `LeonMiao/AerialVLN@07e42576…` | 外部数据；**test 样本未打开**；geoecpt 用 |
| `$D/pubdata` | 348M；`pubdata/sage3d/{vln,usdz,collision,interiorgs_labels,...}` | SAGE-3D 原始数据；主线导入来源 |
| `$D/baselines` | 2.8G；`clip-vit-base-patch32`、`depth-anything-v2`、`dronet`、`grounding-dino-tiny`、`navzoo`、`pulp-dronet`、`trailnet` | 基线/工具权重 |
| `$D/downloads` | 39G；AerialVLN、AirVLN、wanderland；`OpenFly` 目录已不存在 | 外部下载；OpenFly 数据已清理 |
| `$D/archive` | 含 `geoecpt-vln-20261202/` | 归档 |
| `$D/task73-v1-cfsitl-Yqw7XH` | 单集 task73 证据（vln_eval/actions/trace/WORKLOG/视频） | 只读证据 |
| `$D/exp-direct-dino-*` | v1/v2/memory/多次失败尝试（`024727`、`025019`、`025231`、`025625`、`152900 rc=1`、`155000 rc=0`、`task65` 空） | 只读实验产物 |
| `$D/exp-m3-retrain-20261202` | M3 教师/DAgger 采集与重训 | 只读实验产物 |
| `$D/exp-locator-holdout-seed{0,1,2}-20261130` | 主线 holdout 结果 | 只读实验产物 |
| `$D/exp-locator-dense-seed{0,1,2}-20261130` | 主线 fresh/seen_test/pairs 结果 | 只读实验产物 |
| `/root/rivermind-fs` | 只读挂载；`UAV-PUR-4B` 权重 | 只读，禁止写 |

- **[已核实] `t5-full-1155` 没有图像帧**：599 个 manifest / 23,960 步，但树内 0 个 PNG/JPG/EXR/NPY/NPZ；`actions.jsonl` 的 `frame` 指向不存在的 `rgb_*.png`。23,960 是动作步数，不是图像数；它不能直接当视觉训练集。详见 `DATASET_INVENTORY.md`。
- **[已核实] 840818 封存**：文档多处写“840818 封存，只在最后测一次”；但 `find $D -maxdepth 3 -iname '*840818*'` 无结果，`$D/3dgs-scenes`/`$D/datasets` 也没有。**当前磁盘上没有找到 840818 场景/库**；是未下载、已移走还是仅逻辑封存，未确认。
- **[已核实] t5-full-1155/test**：只列了 66 个顶层 episode 目录与 `audit.json`/`collection_manifest.json` 元数据；未打开任何 `test` 样本。
- **[已核实] AerialVLN test**：只记录 `test.json` 存在和大小；未打开样本。

---

## 7. OpenFly / OpenFly V2 的本地证据

**先区分两个“OpenFly V2”**：

1. **上游 OpenFly-Platform**（论文/平台，arXiv 2502.18041；“V2”不是它的版本名）。
2. **本项目 2026-11-16 的 OpenFly v2 内部实验线**（`experiments/2026-11-16-openfly-v2/run.py`，已从工作树删除）。

### 7.1 有本地源码/资料证据

- **[已核实] 平台快照**：`/root/claude-code-backup-20261028/code/ALVLN/references/snapshots/OpenFly-Platform.zip`
  - 24,499,402 B；sha256 `9b7de3c548608b3b29e96ee4075c2efb86e32d6e209a3e2e208cdfb7b49f2a82`（与 `ALVLN/SHA256SUMS.txt:108`、`PACKAGE_MANIFEST.json:650` 一致；本轮 `sha256sum` 复算一致）。
  - 内含完整 git 目录；`.git/config` remote `https://github.com/SHAILAB-IPEC/OpenFly-Platform`，`.git/refs/heads/main` = `c075075497a7122bad82f5b76b9be926ad5a81b3`。
  - README 自述 Python 3.10/ROS2 Humble/AirSim-UE-3DGS；链接 [arXiv 2502.18041](https://arxiv.org/abs/2502.18041)。
  - 状态：**用户上传快照，未安装、未执行、未作为默认训练依赖**（`ALVLN/references/snapshots/README.md`）。
- **[已核实] 论文线索（本地文档，不是 PDF）**：`ALVLN/docs/13_PROVENANCE_LICENSE.md:27` 给出 OpenFly ICLR 2026 链接；`ALVLN/references/snapshots/OpenFly-Platform.zip` 的 README 给出 arXiv 2502.18041。**在 `code/ALVLN/references` 与 `$D` 的文件名/内容检索中没有找到 OpenFly 论文 PDF**。
- **[已核实] 内部 OpenFly v2 代码在 Git 历史里，不在工作树**：
  - `1da7c96 chore(cleanup): 删除 OpenFly 外部基线线` 删除 12 个文件、4,481 行：`tools/{audit_openfly_annotations,download_openfly_datagen,eval_openfly_subset,prepare_openfly_expansion,train_openfly_subset}.py`、对应 4 个测试、`config/openfly_download.supervisor.conf`、`docs/OPENFLY_LOCAL_EVAL.md`。
  - `4b40c20` 删除 `experiments/2026-11-16-openfly-v2/run.py`（该文件在 `864bd85` 出现）。
  - 恢复方式（只读）：`git -C /root/claude-code-backup-20261028/code/uav_rgb show 1da7c96^:tools/train_openfly_subset.py`；`git show 1da7c96^:docs/OPENFLY_LOCAL_EVAL.md`。
- **[已核实] 本地 OpenFly v2 实验产出**：`/root/rivermind-data/uav_rgb/exp-full_1019-1117-0828/openfly_v2/`
  - `closedloop/` 下共 10 个 run：env_airsim_16 ×4（`rgb_only`、`rgb_language`、`rgb_language_correct`、`rgb_language_swap`）、env_airsim_23 ×4（同四档）、seen20 ×2（`rgb_only`、`rgb_language`）。
  - `official_seen_tasks_bound.json`：预注册 20 条 official seen 任务，scope 仅 `env_airsim_18 medium_short`；source repo `IPEC-COMMUNITY/OpenFly`，revision `a12316d56a4e35a32ad626fb725ed7089937a1c4`；online policy inputs 只有 `instruction` + `current_rgb`。
  - 单 run episode 很短（4–10 steps），终止多为 `collision_reported`/`predicted_stop`；有 `within_20m_diagnostic` 类诊断指标，**不是主线的 1 m 成功口径**。
- **[已核实] OpenFly 标注审计元数据**：`$D/tmp/openfly-annotation-audit-20261115.json` 记录 103,226 条：seen 1,800 / train 100,226 / unseen 1,200；每条含 action/gpt_instruction/image_path/index_list/pos/yaw；轨迹长度 min 3 m / p50 75 m / max 1,170 m。**原始 `$D/downloads/OpenFly` 目录现已不存在**，只剩审计 JSON 和实验产物。

### 7.2 明确没有的东西

- **[已核实] 工作树没有 OpenFly 活代码**：`grep -ril openfly code/uav_rgb` 只命中 docs/test 字符串；`tools/*openfly*` 不存在。
- **[已核实] 没有 OpenFly 官方数据集全量、没有 OpenFly-Agent 权重、没有 openfly 论文 PDF**。只有 24.5 MB 平台快照、审计 JSON、v2 实验产出和 Git 历史源码。
- **[文档声称]** `docs/PLAN_2026-11-29_language_student.md:157` 说“OpenFly Seq2Seq/CMA 本地训过 100 条路线，资产已清理，代码成了死代码”；本轮核实到“代码已删、数据目录已无、产出仍在”，与文档一致。

---

## 8. 文档与源码/数据不一致表

| # | 文档说法（位置） | 源码/数据证据 | 状态 |
| --- | --- | --- | --- |
| 1 | “只有一张 RTX 2080 Ti，22 GB，UUID `GPU-4910bb04-…`”（`CLAUDE.md:24`、`docs/HANDOFF.md:111`、`docs/HANDOFF_2026-12-02.md:29`、`docs/PLAN_2026-12-02_next.md:16`） | `nvidia-smi -L` = RTX 4080 SUPER 32 GB，UUID `GPU-b6779aa8-…`；`train.py:34-35` 默认仍是 `GPU-4910…`，`:161-166` 会拒绝 **[已核实]** | **冲突/过期**；环境已换机 |
| 2 | `env.sh` “Turing (sm_75)”；`CLAUDE.md` 只编 sm_75 | 4080 SUPER 是 sm_89；T05 640 重渲染实际 `TORCH_CUDA_ARCH_LIST=8.9`、`torch-extensions-sm89` **[已核实]** | **冲突/过期** |
| 3 | “`train.py` 唯一实验入口”（`train.py:2`、`README.md:50`） | Direct DINO 用独立入口 `proto/train_direct_vln.py`；`sim/3dgs/run_vln.py --policy direct_dino` 是独立闭环入口 **[已核实]** | **表述不完整**；对主线成立，对全仓不成立 |
| 4 | `README.md:13` “现状（2026-11-30）”，只写 0.444/holdout 之前的状态 | HEAD 已是 `7073ea1`（12-04 Direct DINO v1/v2），`GITHUB_RELEASE_NOTES.md` 与 `progress.md:377+` 有 12-04 结果 **[已核实]** | **过期/遗漏** |
| 5 | `docs/HANDOFF.md:3` “最后更新 2026-11-30”，README 仍把它列为先读现状 | 12-02 有 `docs/HANDOFF_2026-12-02.md`；12-04 有 direct 工作日志；`HANDOFF.md` 没有 M3/E2/Direct **[已核实]** | **层级过期**；应指向最新 handoff |
| 6 | `progress.md` 约定“新开会话先读顶部”，顶部是 2026-12-02 一节（`progress.md:6`） | 12-04 的 v1/v2/memory 更新在文件底部（`progress.md:377-413`） **[已核实]** | **组织冲突**；最新内容不在顶部 |
| 7 | `docs/results.md` 只记录真实结果（`:1-3`），顶部最新是 2026-12-02 M3 | `grep -ni direct docs/results.md` 无命中；v1/v2/memory/task73 只写在 `progress.md`、`GITHUB_RELEASE_NOTES.md`、worklog **[已核实]** | **遗漏**；results 未收 12-04 实验 |
| 8 | `GITHUB_RELEASE_NOTES.md:22` “v1 源提交 `db9bd8e…`” | v1 `train_config.json` 记录 `git.head=1d3b4a6…`、`dirty_worktree=true`；v1 trainer SHA `1d961b…`；v2 `git.head=1c9233a…`、dirty=true **[已核实]** | **口径差异**；“源提交”是发布提交，不是训练快照；checkpoint 不能绑定干净提交 |
| 9 | `docs/HANDOFF_2026-12-02.md:74` “841012 只剩第 71–87 条” | `docs/EVAL_STANDARD.md:487` 与 `train.py:404` 的 `--limit 15` 实际取 71–85；`final` 分母 60 **[已核实]** | **文档内部冲突**；HANDOFF 多算 2 条 |
| 10 | `docs/PLAN_2026-12-02_next.md:70` 建议 `final` = 4 场景第 71+ + SAGE 13 + unseen 21，合计 40–60 | 实际 `train.py:404` 的 `final` 只有 4 场景 ×15 = 60，不含 SAGE/unseen；`GROUP_EPISODES["final"]=60` **[已核实]** | **计划建议 vs 实现**；实现更窄 |
| 11 | `docs/HANDOFF.md:118` “839992 和 841150 按规则要 34,000 和 33,000 个（还没建，第一次跑时现做）” | `$D/datasets/compass-v4/sage3d_839992/meta.json` n_poses=34,000；`sage3d_841150/meta.json` n_poses=33,000；均已存在 **[已核实]** | **过期**；11-30 已建 |
| 12 | 根盘 1.4–1.5 GB、数据盘 55/69 GB（`docs/HANDOFF.md:107`、`HANDOFF_2026-12-02.md:32`、`progress.md` 12-02） | 当前 `/` 979M 可用（97%），`/root/rivermind-data` 46G 可用（91%） **[已核实]** | **过期**；空间更紧 |
| 13 | `README.md`/`HANDOFF` 把“学生 + 定位罗盘 SR 0.444”作为现状 | 该 0.444 是 fresh 组（60 集/种子，3 种子）；正式 holdout 是 0.439（180 集）；`final` 未飞 **[已核实]** | **口径易混**；数字本身不假，但必须带组名 |
| 14 | `docs/HANDOFF_2026-12-02.md:7` 称“语言不在机载模型里”“学生 45,789 参数” | `config.json` 核实 `text_dim=0`、`stop_head=true`；参数量 45,789 未独立复算 **[已核实 + 文档声称]** | 事实方向一致；参数量待复算 |

---

## 9. 未确认项与开放问题

1. **GPU/机器迁移原因**：当前是 4080 SUPER；文档是 2080 Ti。`train.py` 默认 UUID、sm_75 构建假设、显存估算都需按新机改。未运行 `--check`，未确认门禁在当前机是否仍绿。
2. **45,789 参数**：只核对 `text_dim=0`、`stop_head=true`、权重 SHA；没有从 `ckpt_best.bin` 解析参数量。
3. **v1 checkpoint 的训练快照**：v1 `git.head=1d3b4a6`、dirty=true；发布提交是 `db9bd8e`；无法证明 checkpoint 对应哪一版完整工作树，只能按 `code_sha256` 的三文件 SHA 复现。
4. **v2 能否闭环**：`run_vln` 硬编码只接受 v1 `best.pt`；v2 只有离线结果，没有闭环入口/结果。若要跑 v2，需要改门槛（本轮不改）。
5. **task73 的代表性**：单集、collect_val、参与 v1 模型选择；不能外推。没有多 episode 闭环分母。
6. **ALVLN 本地克隆与 GitHub 远端不一致**：本地 `origin/main=59205e5`，远端 `49393fb`（=7073ea1）；本地工作区还有 5 项未提交。镜像前必须 fetch + 处理脏文件；本轮未改 Git。
7. **`final` 组 841012 的 15 vs 17**：`train.py` 实际只取 71–85；HANDOFF 写 71–87。正式报数必须用 60 的分母，不能写 62。
8. **t5-full-1155 的用途/封存策略**：599 集，train/val/test = 463/70/66；`audit.json` 全 PASS；`test/` 未打开。它是旧的 Gazebo 柱阵数据还是别的线，文档没有在活文档中说明；按约束只记录存在性。
9. **840818 封存集不在磁盘**：`find` 无结果；文档说封存，但没有场景/库文件。需要确认是否在别处/未下载。
10. **memory reset16 的 1 帧差异**：历史 544/1,019 vs 本次 543/1,019；逐帧差异未核实。
11. **task78 CPU/mock**：worklog 说 32 calls/23 cases，没有日志路径；本轮未找到 `task78` 目录，不能当 GPU/仿真证据。
12. **OpenFly v2 的结论**：只有短 episode 诊断性产出，不能当官方 benchmark 或主线 SR；平台快照未安装/未执行；数据目录已清理。
13. **`docs/results.md` 未收 Direct 结果**：需要决定是补一节，还是明确 results 只收主线；本轮不改文档。
14. **根盘 979M**：低于文档的 1.4–1.5 GB，构建/缓存可能失败；任何新实验应继续把产物放数据盘。

---

## 10. 五分钟复核命令（全部只读）

```bash
cd /root/claude-code-backup-20261028/code/uav_rgb
# 仓库状态
git status --short && git log --oneline -3
git -C ../ALVLN status --short --branch
git -C ../ALVLN rev-parse HEAD; cat ../ALVLN/uav_rgb/.mirror_src_commit
git ls-remote git@github.com:xu967/ALVLN.git refs/heads/main

# 硬件
nvidia-smi -L; df -h / /root/rivermind-data

# 主线配置
sed -n '27,103p' train.py
sed -n '391,438p' train.py

# Direct v1/v2 配置与指标
jq '{git,code_sha256,data,model,dino}' \
  /root/rivermind-data/uav_rgb/exp-direct-dino-v1-20261204-025625/train_config.json
jq '{git,code_sha256,data,model,dino}' \
  /root/rivermind-data/uav_rgb/exp-direct-dino-sqrtinv-v2-20261204-155000/train_config.json
sha256sum /root/rivermind-data/uav_rgb/exp-direct-dino-v1-20261204-025625/best.pt \
          /root/rivermind-data/uav_rgb/exp-direct-dino-sqrtinv-v2-20261204-155000/best.pt

# task73
cat /root/rivermind-data/uav_rgb/task73-v1-cfsitl-Yqw7XH/WORKLOG.md
sha256sum /root/rivermind-data/uav_rgb/task73-v1-cfsitl-Yqw7XH/episode/vln_eval.json \
          /root/rivermind-data/uav_rgb/task73-v1-cfsitl-Yqw7XH/episode/sage3d_839992/tr_1_0/actions.jsonl \
          /root/rivermind-data/uav_rgb/task73-v1-cfsitl-Yqw7XH/episode/sage3d_839992/tr_1_0/direct_dino_trace.jsonl

# 封存/数据存在性（不打开样本）
find /root/rivermind-data/uav_rgb/t5-full-1155 -maxdepth 1 -printf '%f\n'
find /root/rivermind-data/uav_rgb -maxdepth 3 -iname '*840818*'
```

---

## 11. 结论边界

- 本轮只做只读审计；没有重跑训练或闭环，没有改任何仓库文件、数据、权重、部署阈值。另对 task73 的 75 张保存帧做了离线前向重放（GPU bf16 + CPU float32），不是闭环。
- 所有成功率都是 3DGS 仿真结果；碰撞是占据代理，不是接触物理；没有真机数据。
- Direct DINO v1/v2 的数字是 **离线单步指标**（15 集/1,019 帧），不是闭环 SR；task73 是 **1 集 smoke**，不是泛化估计。
- 主线 holdout 0.439 是当前正式口径（3 种子/180 集）；fresh 0.500 是跟踪组；`final` 未飞。不要把三者混成一张表。
