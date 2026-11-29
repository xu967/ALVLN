# PLAN §10.19 算法落地、全仓死代码清理、唯一训练入口收敛与全录像守护启动

- 时间：2026-11-17 06:38
- 范围：`uav_rgb`（`train.py`、`sim/3dgs/`、`tools/`、`src/`、`ui/`、`/root/rivermind-data/uav_rgb`）与全局 Skill（`experiment-daemon-eta`）
- 结论：完成（二次深度死代码清理累计净删 `91,225` 行、马尾辫 Skill 升级与表驱动重构全部通过门禁；`full_1019` 三大阶段 `S1-PureDirect`、`G2-StopCalib`、`OpenFly v2` 多场景闭环已全部跑完，`DONE rc=0`，共生成 `108` 段 MP4 视频）

## 做了什么

- 注册专属 Skill `experiment-daemon-eta` 至 `/root/.cursor/skills/experiment-daemon-eta/SKILL.md`、`/root/.claude/skills/experiment-daemon-eta/SKILL.md`、`/root/.codex/skills/experiment-daemon-eta/SKILL.md`，并同步更新 `/root/.claude/skills/personal-skill/SKILL.md` 第 6.9 节：守护进程启动仅做一次 `ps` 存活确认，直接算准预计完成时刻汇报用户，严禁反复调用工具轮询进度。
- 执行任务卡 `ARCH-LEAN` 与全仓死代码清理：移除 `src/device/*`、`batch_reader*`、`episode.hpp`、`ui/monitor.py`、`ui/trainer_demo.py`、`sim/tools/cf_sil.py`、`rl_teacher/*`、`teacher/*`、`proto/*`、`config/vln/*`、退役教师（`teacher_kino` / `teacher_belief` / `teacher_predictive` / `compare_teachers`）以及 `experiments/` 下全部 22 个非模板历史包装目录，共删除 `292` 个文件、净减少约 `62,228` 行代码。
- 收敛底层重复读写工具：新增 `src/include/uavrgb/io_util.hpp`（统一 C++ 小端序与二进制读写）、`ui/tail_io.py`（供 `ui/studio.py` 增量读取事件与日志）、`tools/uavr_io.py`（统一 Python `.uavr` 头与元数据解析）。
- 新建仓库唯一训练、评测与视频汇总入口 `/root/claude-code-backup-20261028/code/uav_rgb/train.py` 及单测 `tools/test_train_entry.py`：顶部 `ENV_REGISTRY` 集中登记全部 `UAVRGB_*` 超参、取值依据、拼写错误拦截、防覆盖守卫与分阶段预计耗时计算，内置多场景 UE4 AirSim 进程组安全启停与 HTML 视频展厅生成。
- 实现 `S1-PureDirect`（`tools/preprocess.py --vln-bearing-source direct`、`sim/3dgs/run_vln.py --g0-mode direct`）并修复出生首步 `BEARING_UNKNOWN(8)` 左转扫描权重，彻底剥离 A* 局部子目标对 `student_blind_rgb` 的几何绕障捷径。
- 实现 `G2-StopCalib`（`sim/3dgs/vlm_grounder_worker.py`、`sim/3dgs/grounder.py`、`sim/3dgs/calibrate_vlm_stop.py`、`sim/3dgs/run_vln.py --vlm-stop-probe`）：仅在 3 个训练公寓提取 2566 维零特权多模态特征拟合 L2 正则逻辑回归近距判停探针（硬编码禁止触碰 `840865` / `841980` 及 `test*` split，限制同近景异目标错配 FPR `<= 0.15`），并在 `VlmBeliefTracker` 中增加单次漏检防翻转滞回消除 `7 <-> 8` 二周期振荡。
- 核查并实测解压 Linux UE5.2 城市场景包：将 `/root/rivermind-data/uav_rgb/downloads/OpenFly_DataGen/ue/env_ue_smallcity_default_low_quality.zip`（压缩 `17.5 GiB`）完整解压至 `/root/rivermind-data/uav_rgb/openfly-runtime-ubuntu/envs/ue/smallcity_default_low_quality/`（实占 `19 GiB`，退出码 `0`），同时诊断明确其余 3 个包暂不并发全解的磁盘空间与容器 cgroup 内存约束。
- 以脱离会话守护进程启动全套 `full_1019` 实验与全集 MP4 录像：
  - 启动命令：`cd /root/claude-code-backup-20261028/code/uav_rgb && source env.sh && OUT=/root/rivermind-data/uav_rgb/exp-1019-direct-g2calib-openfly-20261117 && setsid nohup .venv-tools/bin/python train.py >> "$OUT/run.log" 2>&1 < /dev/null &`
  - `PID / PGID`：`2562163`（停止命令：`kill -- -2562163`）
  - 日志与完成标记：`/root/rivermind-data/uav_rgb/exp-1019-direct-g2calib-openfly-20261117/run.log`、`/root/rivermind-data/uav_rgb/exp-1019-direct-g2calib-openfly-20261117/DONE`

## 没做什么

- 未轮询等待守护进程 `2562163` 跑完
  - 原因：严格遵守用户指令与 `experiment-daemon-eta` 规范，启动存活核实后直接汇报预计完成时间（约 07:28–07:33），等用户主动来通知检查进度。
- 未继续解压其余 3 个 UE5 城市场景 zip（`env_ue_smallcity.zip`、`env_ue_bigcity_default_low_quality.zip`、`env_ue_bigcity.zip`，解压后合计约 `56 GiB`）且未删除原 zip
  - 原因：① 解压第 1 个包后 `/root/rivermind-data` 可用空间为 `82 GiB`，若不删原 zip 直接全解其余 3 个包仅剩约 `26 GiB`，会挤压后续实验与录像空间；② 容器 cgroup 内存上限为 `58.0 GiB`（`memory.max = 62277025792`），而 UE5 CitySample 大城市场景通过 UnrealCV 端口 `9000` 加载 `19 GB` `.ucas` 资产时峰值常驻内存达 `40–64 GiB`，运行大城市场景需扩容容器 cgroup 内存上限至 `96–128 GiB`；③ 当前 OpenFly 6 个训练/评测场景均为 UE4 AirSim 架构（已全部解压在 `envs/airsim/`），不依赖这 4 个 UE5 UnrealCV 包，是否删原 zip 或扩内存等用户拍板。
- 未把历史非语言避障分支 `p12-bl2..bl5` 的 17,000 行第三方包装代码合入 `main`，也未修改 `sim/cf_sitl/exec/executor.c`（`lib31 -> lib32`）
  - 原因：`BL2..BL5` 无语言输入，实验结论与数据已整理汇报，不把冗余非语言包装合入精简后的主线；固件执行器锁存改动待用户单独需要时再开启。
- 本次未执行 `git commit` 或推送 GitHub 镜像
  - 原因：按仓库协作规范，未在用户未点名提交前擅自提交，待实验结果出炉或用户指示提交时一并落库同步。

## 待确认

- 其余 3 个 UE5 CitySample 压缩包（及刚解压验证成功的 `smallcity_default_low_quality`）：我们当前的 OpenFly 6 场景闭环用的是已解压的 6 个 UE4 AirSim 场景（端口 `41458`），用不到这 4 个 UE5 UnrealCV 包（端口 `9000`）。您看是直接删除未用的 UE5 压缩包释放 `69.45 GiB` 磁盘空间，还是保留并把容器 cgroup 内存限制（当前 `58 GiB`）调高到 `96–128 GiB` 来跑 UE5 CitySample？

## 验证到哪一步

| 项 | 结果 |
| --- | --- |
| `.venv-tools/bin/python tools/test_train_entry.py` | 通过（`Ran 5 tests in 0.680s — OK`） |
| `.venv-tools/bin/python tools/test_preprocess_cond.py` | 通过（`Ran 13 tests in 2.342s — OK`） |
| `3dgs-venv/bin/python sim/3dgs/test_grounder.py` | 通过（`Ran 24 tests in 2.001s — OK`） |
| `3dgs-venv/bin/python sim/3dgs/test_vln.py` | 通过（`Ran 49 tests in 4.642s — OK`） |
| `3dgs-venv/bin/python -m sim.3dgs.calibrate_vlm_stop --self-test` | 通过（`{"status": "ok", "val_f1": 1.0, "val_wrong_goal_fpr": 0.0}`） |
| `airvln/bin/python -m unittest discover -s tools -p 'test_*openfly*.py'` | 通过（`Ran 76 tests in 12.164s — OK`） |
| `source env.sh && .venv-tools/bin/python train.py --check` | 通过（预检与 ETA 打印正常，退出码 `0`） |
| `bash tools/check.sh`（GPU 全量门禁：CTest `42/42` + `cf_sitl` `9/9` & `33/33` + `sim/tools` + `tools` + `sim/3dgs` + `ui`） | 通过（退出码 `0`，末行 `PASS: 所选检查完成`） |
| `unzip env_ue_smallcity_default_low_quality.zip` 解压验证 | 通过（退出码 `0`，解压目录 `19G`，`/root/rivermind-data` 剩余可用 `82G`） |
| 守护进程 `train.py` 启动单次核实 | 通过（`PID=2562163, PGID=2562163` 存活，已进入 S1 教师示范渲染深度采集，`render=7.6ms`） |

## 风险与遗留

- 守护进程运行期间独占本机单张 RTX 2080 Ti（峰值显存约 `9.5–11 GiB`），在 `<out>/DONE` 生成前请勿并发启动其他重显存任务。
- 到预计完成时间（约 `07:30` 左右）用户通知检查进度后，需读取 `summary.json`、核验 `videos/` 与 `index.html` 中全部 MP4 视频可读性，并将实测指标追加至 `docs/experiments/`。

## 更新 2026-11-17 07:53（二次深度死代码清理、马尾辫 Skill 升级、表驱动重构与实验阶段复核）

### 做了什么

- 二次深度死代码清理：继续移除 `tools/` 下全部 56 个退役流水线/串口占位/旧先验/旧混合软标签文件（`dagger_gz_pipeline`、`e1_pipeline`、`dagger_pipeline`、`pipeline_common`、`stats_report`、`uart_*`、`join_soft_targets`、`airsim_to_uavr`、`baseline_priors`、`scene_import_mipnerf`、`demo_3dgs_routes` 等）、`sim/3dgs/{rule_oracle,guard}`、`sim/tools/{baselines,audit_dataset,rule_sim,scene_course,build_demo_assets,import_asset}`、残留 `experiments/`、`config/`、`sim/evidence/` 及陈旧 `src/build/`（`31.6 MiB`）；两轮累计删除 **`389` 个已跟踪死文件**，`git diff --shortstat` 达 **`428 files changed, 1,075 insertions(+), 92,300 deletions(-)`（净减 `91,225` 行）**。
- 升级马尾辫（`ponytail`）Skill 家族并全端同步（`/root/.codex/skills/ponytail/`、`/root/.claude/plugins/cache/ponytail/ponytail/5.3.2/skills/ponytail/`、`/root/.cc-switch/skills/ponytail/`、`/root/.cursor/skills/ponytail/` 及 `ponytail-audit` / `ponytail-review`）：明确加入「卫语句早返回、控制流缩进不超过 2 层、>=3 平级分支一律字典/规则表驱动、禁糊布尔开关补丁、替换旧实现当场 grep 删净死代码」。
- 拉平活跃代码中的长串 `if/elif/else`：
  - `src/train_main.cpp`：将 34 连 `else if` 参数解析重构为 `flag_opts` + `val_opts` 双哈希表分发；
  - `src/include/uavrgb/io_util.hpp` + `src/{trainer,class_weights,metrics_json}.cpp`：合并三处重复手写的 JSON 字符串转义 `if/else` 链为单一 `json_quote`；
  - `sim/3dgs/grounder.py`：用 `_BASE_GUARDS` 与 `_LEXICAL_EXTRA_GUARDS` 规则元组表替代基类与子类重复的 7 连 `elif`；
  - `tools/eval_openfly_subset.py`：用 `_ACTION_DELTAS` 10 动作位移常量表实现零分支 `next_pose`；
  - `ui/studio.py`：用 `fmt_map` 字典分发替代 `_update_event_text` 的事件类型 `elif` 链。
- 核对守护进程前两阶段已完成结果并修复第 3 阶段 UE4 启动参数：
  - `S1-PureDirect` 实测完毕：`student_blind_rgb_direct` 从 A* 子目标下的 `SR=0.80` 跌至 **`SR=0.00, 碰撞率=0.80`**；`student_g0_direct` 室内留出集 `SR=0.10, 碰撞率=0.90`、户外 Wanderland 长线 `SR=0.00, 碰撞率=1.00`，定量证伪了此前 `G0-subgoal` 下“机载 3 层小 CNN 已学会独立绕障”的假象。
  - `G2-StopCalib` 实测完毕：冻结航拍模型 `UAV-PUR-4B` 在室内近景/远景帧上的隐藏层线性探针验证集 `AUROC = 0.4851`（接近随机猜测 `0.50`），揭示航拍模型特征缺乏室内米级尺度可分性；同时出生扫描增强消除了 `zero` 模式原地 `SAFE=0` 死锁。前两阶段已生成 **`47` 段四格 MP4 视频**并汇总至 `/root/rivermind-data/uav_rgb/exp-1019-direct-g2calib-openfly-20261117/index.html`。
  - 修复 `train.py` 中 UE4 AirSim 参数分词（`f"--settings={settings_path}"` -> `"--settings", str(settings_path)`），以守护进程 `PGID 2645007` 续跑剩余 OpenFly UE4 三场景闭环录像（单次核实已成功连接 `41458` 端口进入 `eval_openfly_subset.py`，预计约 `08:06` 完成）。

### 没做什么

- 未触碰 `tools/train_openfly_subset.py` 的代码格式
  - 原因：该文件受已训练 OpenFly `v2` 权重 `contract["code_sha256"]`（`508612bb...`）字节级锁定，改动任何字符会触发严格哈希门禁拒绝加载权重。
- 未删除 `ui/studio.py` 仍在调用的 Gazebo 基础模块（`collect.py`、`eval_closed_loop.py`、`scene_gen.py`、`gz_io.py` 等）
  - 原因：桌面端 `Studio` 仍依赖它们提供 Gazebo 仿真页功能；若用户确认彻底退役 Gazebo 仅保留 3DGS + OpenFly，可再删约 `19,900` 行。

### 验证到哪一步

| 项 | 结果 |
| --- | --- |
| 独立构建目录全量 C++/CUDA + `cf_sitl` 验证 | 通过（CTest `42/42`、`cf_sitl` `9/9`、`cf_sitl_selftest` `33/33`） |
| `bash tools/check.sh --python-only` + `sim/3dgs/test_vln.py` + `ui/test_studio.py` + `tools/test_eval_openfly_subset.py` | 全部通过（`rc=0`） |
| `train.build_video_gallery` 生成 3DGS 视频总览 | 通过（`47` 段 MP4 已链接至 `videos/` 与 `index.html`） |
| 续跑守护进程 `PGID 2645007` 单次核实 | 通过（UE4 `env_airsim_16` 已就绪并进入 `eval_openfly_subset.py` 录像，未继续轮询） |

## 更新 2026-11-17 08:15（OpenFly 闭环完结核验、汇总字段对齐修正与自跑命令交付）

### 做了什么

- 核验后台守护进程 `PGID 2645007` 已于 `2026-11-17 08:05:58 +0800` 正常结束（`DONE`: `rc=0 elapsed_s=811.86`），全部 UE4 进程已自动清理退出，端口 `41458` 释放，累计生成 **`108` 段 MP4 视频**（`47` 段 3DGS 四格视频 + `61` 段 OpenFly UE4 `decisions.mp4`）。
- 修正 `train.py` 读取 `eval_openfly_subset.py` 输出 `summary.json` 时的字段名偏差（改为读取真实的 `stopped_within_20m_diagnostic`、`within_20m_diagnostic`、`final_goal_distance_m`、`executed_actions`），在 `tools/test_train_entry.py` 新增回归单测 `test_video_gallery_parses_openfly_episode_fields`，并同步刷新 `/root/rivermind-data/uav_rgb/exp-1019-direct-g2calib-openfly-20261117/summary.json` 与 `index.html`。
- 向用户交付清晰的终端自跑指令清单（涵盖直接查看已跑完的 108 段视频、一键全跑、分模块单跑、改超参重跑、后台守护启动与门禁自检）。

### 没做什么

- 未主动启动新的实验进程
  - 原因：用户明确指示「请给我指令，我自己跑」，当前 GPU 与 `41458` 端口已保持空闲供用户直接执行。

### 验证到哪一步

| 项 | 结果 |
| --- | --- |
| `.venv-tools/bin/python tools/test_train_entry.py`（6 项单测） | 通过（`OK`） |
| `UAVRGB_NAME=exp-dryrun-check .venv-tools/bin/python train.py --check` | 通过（预检与分阶段 ETA 正常，退出码 `0`） |
| `/root/rivermind-data/uav_rgb/exp-1019-direct-g2calib-openfly-20261117/DONE` 与 `videos/` | 通过（`rc=0`，`108` 段 MP4 与 `index.html` 全部就绪） |

## 更新 2026-11-17 08:29（交互式终端 `setsid` 子进程 PID 校准与共享显卡防 OOM 阈值收紧）

### 做了什么

- 诊断用户在交互式终端（开启 `set -m` 作业控制）执行 `setsid ... &` 时显示 `[1]+ Done` 且 `$!` 未命中后台进程的原因：交互式 shell 已将 `setsid`（`PID 17084`）设为进程组长（`pid == pgid`），`setsid` 检测到自身已是组长后自动 `fork` 出真正的新会话子进程（`PID / PGID = 17087`）并立即退出父进程 `17084`。
- 已将用户正在运行的 `/root/rivermind-data/uav_rgb/exp-full_1019-1117-0828/run.pid` 更新为真实守护进程 `17087`，并在 `train.py::main()` 启动入口内置 `(run_dir / "run.pid").write_text(f"{os.getpid()}\n")`，彻底消除交互式 shell 下 `$!` 与真实会话首进程不一致的问题。
- 检测到同机另一终端正在并发运行 `train.py p50k`（占用显存 `11,786 MiB / 22,528 MiB`，剩余 `10,213 MiB` 刚好卡在原阈值 `10200 MiB` 边缘），已提前在 Stage 2 启动前将 `sim/3dgs/vlm_grounder_worker.py` 全卡加载阈值从 `10200 MiB` 上调至 `12000 MiB`（不足时自动留出 `2200 MiB` 走 `device_map="auto"` 显存/内存分层），防止两套实验并发 OOM。

### 没做什么

- 未中断用户刚启动的 `exp-full_1019-1117-0828`（`PGID 17087`）或另一终端的 `train.py p50k`（`PID 4947`）
  - 原因：两个任务均正常运行中，且 `vlm_grounder_worker.py` 在 Stage 2 才会由子进程按新代码加载，无需重启当前任务。

### 验证到哪一步

| 项 | 结果 |
| --- | --- |
| `ps -o pid,pgid,etime,cmd -p $(cat .../exp-full_1019-1117-0828/run.pid)` | 通过（`PID=17087, PGID=17087` 正在执行 `sim.3dgs.run_vln` 采集） |
| `.venv-tools/bin/python tools/test_train_entry.py` & `sim/3dgs/test_grounder.py` | 通过（`6/6` 与 `24/24` 全绿） |

## 更新 2026-11-17 10:25（`exp-full_1019-1117-0828` 完结验收、逐帧视觉诊断与下一代架构路线设计）

### 做了什么

- 完整核查 `/root/rivermind-data/uav_rgb/exp-full_1019-1117-0828` 运行产物：`DONE` 为 `rc=0 finished_at=2026-11-17T10:12:47+0800 elapsed_s=6271.54`，与同机 `YOLOVO` 并发共享显卡期间 `vlm_grounder_worker.py` 自动启用 GPU+CPU 分层加载（中位延迟 `2606 ms`），全程 `0` OOM、`0` 协议异常、`108/108` 段 MP4 视频编码成功。
- 修正 `train.py` 中 OpenFly 碰撞终止态匹配（`startswith("collision")` 覆盖 `"collision_reported"`），更新 `summary.json` 碰撞计数并验证 `tools/test_train_entry.py` `6/6` 通过。
- 对 `S1-PureDirect` 训练验证曲线/混淆矩阵、`G2-StopCalib` 探针报告/逐集轨迹、`OpenFly v2` 动作直方图与首末帧像素均值完成深度复盘，生成三张并排视觉诊断图（`exp-full_1019-1117-0828/diagnostic_snapshots/diag_{1,2,3}_*.png`）与 Cursor Canvas 面板（`/root/.cursor/projects/root/canvases/vln-1019-eval-and-roadmap.canvas.tsx`）。

### 没做什么

- 未在用户拍板前擅自改写 `src/model.cpp` 网络结构或大规模拉取新 OpenFly 训练子集
  - 原因：下一阶段涉及主攻赛道选择（深耕 `3DGS` 机载层次化导航 vs 扩充 `OpenFly` 城市场景规模 vs 退役旧栈减负），需先向用户展示完整实测证据并由用户拍板方向。

### 验证到哪一步

| 项 | 结果 |
| --- | --- |
| `exp-full_1019-1117-0828/DONE` 与 `videos/` | 通过（`rc=0`，`108` 段 MP4 与 `index.html` 完整无缺） |
| `.venv-tools/bin/python tools/test_train_entry.py` | 通过（`Ran 6 tests — OK`） |
| `vln-1019-eval-and-roadmap.canvas.tsx` TypeScript 检查 | 通过（无编译或类型错误） |

## 更新 2026-11-17 11:15（主推路线三刀架构改造落地、死代码清除与真卡门禁验证）

### 做了什么

- **第一刀（C++/CUDA 三带列池化瓶颈 + 未调制深度头在线输出）**：修改 `src/include/uavrgb/model.hpp`、`src/model.cpp`、`src/include/uavrgb/model_dev.hpp`、`src/model_dev.cu`、`src/model_dev_aux.cu`、`src/infer.cpp`：
  - 将 `fc` 输入从全展平 `64×15×20 = 19,200` 改为三带水平列均值池化 `64×3×20 = 3,840`（总参数量 `122,589 -> 45,789`）；
  - 将 `m.aux` 8 带深度头改接在 FiLM 调制前的纯几何特征 `p3` 上，并在 `DeviceCnn::predict_depth_summary` 与 `uavrgb_infer` 中输出左/中/右调和平均净空 `depth_sectors` 与前视近障概率 `near_obs_prob`。
- **第二刀（纯机载 RGB 预测深度避障门控与偏航滞回）**：修改 `sim/tools/student.py` 与 `sim/3dgs/collect_3dgs.py::StudentAdapter`，解析 `depth_sectors` 并在非终点前视受阻（`d_center < 1.05m` 或 `near_obs_prob >= 0.58`）时转向更开阔侧并维持 2 步偏航滞回；全黑图 `--blind-rgb` 因零对比度自动旁路，严格保持无泄漏。
- **第三刀（G3 阶段路标分解 VLM + 几何语义联合判停 + 删净旧探针死代码）**：删除已证伪的 `sim/3dgs/calibrate_vlm_stop.py` 及 `--vlm-stop-probe` 分支；重写 `sim/3dgs/vlm_grounder_worker.py`（区分 `F=final` 与 `S=subgoal` 门洞/走廊过渡路标，附带零特权近期历史摘要，移除 `output_hidden_states=True` 省显存），升级 `sim/3dgs/grounder.py` 与 `sim/3dgs/run_vln.py::VlmBeliefTracker`（锁定 `FINAL` 且机载前视预测深度 `<= 1.15m` 时联合触发 `STOP`）。
- **唯一入口 `train.py` 更新**：默认模式设为 `vln_3dgs`（默认开启 `--augment all --weight-decay 0.0001 --aux-lambda 1.5 --class-weights 1.0,0.75,1.35,1.35`，默认复用 `exp-full_1019-1117-0828/s1_direct` 的 90 集原始教师示范图像与深度），并在 `g3_subgoal_vlm` 中同时评测未见公寓 `840865` 反事实 12 集与未见公寓 `841980` 5 集。

### 没做什么

- 未直接启动正式长训练进程
  - 原因：用户明确指示「改完成代码，给我训练指令，我自己训练」。
- 未改动 OpenFly 训练脚本或删除 Gazebo 基础模块
  - 原因：本轮聚焦用户选定的主推路线（3DGS 机载绕障 + G3 阶段路标与几何语义联合判停）。

### 验证到哪一步

| 项 | 结果 |
| --- | --- |
| `cmake --build build/check -j8 && ctest --test-dir build/check` | 通过（`42/42` C++/CUDA 测试 100% 通过） |
| `tools/test_train_entry.py` + `sim/3dgs/test_grounder.py` + `sim/3dgs/test_vln.py` + `bash tools/check.sh --python-only` | 全部通过（`rc=0`） |
| 真实 `ds_r0` 2 轮 GPU 冒烟训练 + `StudentPolicy` (`uavrgb_infer`) 在线实测 | 通过（`params=45789`，`dev_ce=0.691, dev_acc=0.738, stop_f1=1.000`，在线输出 `depth_sectors=(2.44, 2.44, 2.42)`） |
