# 仓库收口，测地方位监督与离机罗盘

- 时间：2026-11-29 12:31 起（北京时间）
- 范围：`code/uav_rgb` 主线、`code/ALVLN` 镜像与 GitHub、数据盘 `/root/rivermind-data/uav_rgb`
- 结论：部分完成。P0（仓库收口）做完并推送，只剩 Gazebo 柱阵线没有移出；M1 第一轮出数，差一点没过放行判据；M2 闭环和 M1 第二轮已启动，结果还没有

用户对 [计划](../PLAN_2026-11-29_language_student.md) 三个问题的回复：语言用 A（地面站编码成向量，机上 FiLM 读），动作契约用 A（弧线动作加加速度限幅），清理范围按提议执行并推 GitHub。

## 做了什么

### 仓库收口（P0）

- 动手前把工作区整体备份到 `$D/archive/worktree-backup-20261129/`（tar、相对 HEAD 的补丁、状态清单）。
- 提交 11 月 17 日的精简清理：370 个删除，加上对它们的引用调整（`check.sh`、`CMakeLists.txt`、`collect*.py`、`eval_closed_loop.py`、相关测试、Studio 改读 `ui/tail_io.py`）。
- 另删 `tools/exp_lib.sh`、`experiments/_template/`、`experiments/2026-11-12-e2e-heading-code/verify_infer_vs_evalonly.py`：`experiments/` 清空后它们没有调用方。
- 从 HEAD 恢复并保留真机串口占位协议：`tools/uart_action.py`、`tools/uart_codec.py`、两个测试、`config/uart_protocol.example.json`。
- `tools/check.sh` 加一行，把仓库根放进 `PYTHONPATH`。
- 分主题提交此前只在工作区的改动：训练器的 `--max-updates`、`--prev-action-dropout` 和 checkpoint v9；`preprocess.py --vln-bearing-source subgoal`；
  `reactive.py` 的后方目标修复；11 月 17 至 29 日的 12 份文档。
- 删 OpenFly 线：5 个工具、4 个测试、下载守护配置、`docs/OPENFLY_LOCAL_EVAL.md`、`requests` 依赖。
- `train.py` 重写：1,221 行到 523 行。删 OpenFly 三个模式、运行契约、指纹、阶段标记、文件锁、复合模式；新增 `UAVRGB_GPU`。`tools/test_train_entry.py` 重写为 11 项。
- 文档：182 个历史文件移进 `docs/archive/`（保持原来的子目录名）；`docs/HANDOFF.md`、`CLAUDE.md`、`README.md`、`progress.md` 重写。

### 算法（M1）

- `sim/3dgs/geodesic.py` 和 `sim/3dgs/test_geodesic.py`：目标的最短路代价场和方位标签。
- `tools/make_compass_data.py`：撒位姿、渲染、打标签。生成 `$D/datasets/compass-v1/`（7 个场景，40,000 张图）。
- `proto/compass.py` 和 `proto/test_compass.py`：冻结 CLIP 加小 Transformer 头的罗盘，含特征缓存、训练、分层评测和闭环用的推理类。
- `sim/3dgs/run_vln.py`：`--grounder compass --compass-ckpt`；`test_vln.py` 加 2 项。
- 启动 M1 第一轮训练（两张卡各一个头）。

## 没做什么

- **没有删 Gazebo 柱阵线，Studio 的 Gazebo 页也没有下线。**
  - 原因：它和 3DGS 线共用 5 处模块（清单在 HANDOFF §8），直接删会打断闭环评测和数据打包。解耦要改 `preprocess.py`（1,966 行）、`split_manifest.py`、`eval_3dgs.py` 和 Studio（3,604 行），这些文件这一轮没有读完。
- **没有恢复 `tools/stop_daemon.sh`**（计划原文写的是恢复）。
  - 原因：它只认 `exp_lib.sh` 写的四行式 `run.pid`，而 `exp_lib.sh` 已经没有调用方并被删除；现行约定是 `kill -- -<PGID>`。
- **数据盘只做了移动，没有删除；没有归档 `geoecpt_vln`。**
  - 原因：删除不可逆，数据盘还有 161 GB，不挡事，所以先移进 `$D/trash-2026-11-29/`，等用户确认再删。`geoecpt_vln` 是另一个工程，有 41 项未提交，归档要替它提交和搬目录；它依赖的 `downloads/AerialVLN`（39 GB）和 `envs/airvln` 因此也没有动。
- **没有重跑 `train.py` 的学生阶段和 VLM 阶段。** 只跑了三种模式的 `--check` 和 11 项入口测试。
  - 原因：两个阶段的命令行参数逐项未改，完整跑一遍要 16 到 54 分钟显卡时间。
- **没有把 `train.py` 的学生配方改成 R2-subgoal 的原样配方**（多一轮 DAgger、固定 8,375 步、`--vln-bearing-source subgoal`）。
  - 原因：没有实跑验证的默认值不改；M3 换动作契约时学生要重训，届时一起定。
- **没有做 M0**：已知地图基线、录像四处修改、Studio「语言飞行」页、零样本 VLM 去偏基线的闭环。
  - 原因：先验证方法本身是否成立（M1），再做展示。
- **M2 只是启动了，没有结果**；动作契约（M3）、机载语言学生（M4）、公开基线（M5）没有开始。零样本 VLM 臂没有放进 M2。
- **没有逐个验证中间提交能否通过门禁。** 只在最终提交的干净导出上跑完整 `check.sh`。
- **没有修 11 月 27 日 fork 系列工具的 `KeyError`，没有重跑那次补采。** 这批工具计划在 M2 判据通过后删除。
- **没有处理 C++ 文件超过 280 行的旧问题**（`trainer.cpp` 805 行等）。
- **没有查新。** 测地方位监督是否有人做过，仍是待查状态（计划 §3.5）。
- 子代理和八戒工作区工具在这个会话里不可用，全部由主会话直接完成。

## 待确认

- Gazebo 柱阵线解耦后删除的范围：`sim/tools/` 里只留 3DGS 线用到的 9 个模块，`tools/preprocess.py` 去掉校园和森林任务的分支。要不要保留 Gazebo 数据的打包能力。
- `docs/archive/` 现在有 182 个文件。要不要直接删掉（Git 历史里都有）。
- 数据盘清理清单（计划 §5.4）里 `downloads/AerialVLN` 39 GB、`datasets/openuav-moderncity` 27 GB 是否确认删除。

## 验证到哪一步

| 项 | 结果 |
| --- | --- |
| 干净导出（`git archive` 到数据盘）上的 `tools/check.sh`，提交 `7367e8b` | 失败 `rc=1`：`test_average_ckpt.py` 读一个已删除的实验脚本 |
| 同上，提交 `cc15e43` | 失败 `rc=1`：`test_vln.py` 给 `train._paths` 打的桩用旧键 |
| 同上，提交 `67d8614`、`22d7094`、`fb0e354`、`5123054` | 四次都是 `rc=0`，末行 `PASS: 所选检查完成`，没有 SKIP；CTest 42/42 |
| `tools/test_train_entry.py` | 11 项通过 |
| `train.py --check`、`train.py s1_direct --check`、`train.py g3_vlm --check` | 通过 |
| `sim/3dgs/test_geodesic.py` | 6 项通过 |
| `proto/test_compass.py` | 6 项通过 |
| `sim/3dgs/test_vln.py` | 86 项通过 |
| `tools/test_uart_codec.py`、`tools/test_uart_action.py`（恢复后） | 通过 |
| 罗盘数据生成 7 个场景 | `rc=0`，8 分 47 秒 |
| 罗盘三个子命令和 `Compass` 推理类（600 个位姿的冒烟数据） | 跑通，单帧 28 ms |

## 风险与遗留

- `train.py` 去掉了断点续跑。54 分钟的套件中途失败要从头再来。
- 罗盘的方位标签与运行时 A* 有约 10% 的样本差一个桶（等代价路径的取舍不同）。闭环里学生是按 A* 那一份训练的。
- 撒点的朝向是均匀的，闭环里的朝向分布不是。位姿数量够不够，要看起点未见这一层的成绩。
- 归档后，代码注释里的 `docs/experiments/…`、`docs/worklog/…` 路径要到 `docs/archive/` 下找。

## 更新 2026-11-29 13:35

### 做了什么

- 推 GitHub：`bash tools/git_mirror_alvln.sh` 把 16 个提交逐个重放，`84baa4e..0ed63ba main -> main`；`git ls-remote` 与本地一致，镜像里 `uav_rgb/` 从 915 个文件变成 552 个。之后的提交在本轮结束前再推一次。
- `train.py` 加 `compass` 模式并设为默认（数据 → 特征 → 训练 → 离线评测），新增 `UAVRGB_GPU_TRAIN`。用小参数实跑了一遍：7 个场景各 200 至 300 个位姿、200 步，`rc=0`，440 秒。
- 录像三处改动（`sim/3dgs/video.py`）：状态栏人话、顶视图的最短路与方向箭头与罗盘认为的目标位置、跟拍机位拉近。
- 评测报告加 SAGE-Bench 的路径平顺度 `ps`（`sim/3dgs/vln.py`）。
- 罗盘的到达门限可调（`run_vln --compass-near-prob`），离线评测多报 0.9 门限下的精确率与召回率。
- 数据盘整理：74 项（64.5 GB）移进 `$D/trash-2026-11-29/`，清单在 `MANIFEST.txt`。`$D/3dgs-scenes/sage3d_839934` 加软链接。
- 工作区根目录：`undefined/registration.json` 是 11 月 23 日一次实例消歧探针的登记草稿，与数据盘上的正式登记不同，移到
  `$D/exp-vln-instance-disambiguation-20261123/registration.draft-from-workspace-undefined.json`；删 3 个旧构建目录（81 MB）和各处 `__pycache__`；重写 `code/README.md`。
- `docs/ENGINEERING_RULES.md` 去掉指向已删模块和已归档文档的条目。
- M1 第一轮训练与评测完成，结果写进 [实验文档](../experiments/2026-11-29-compass-m1.md) 和 `docs/results.md`。
- 启动 M2 闭环（6 臂）和 M1 第二轮（位姿三倍）两个守护进程，PID、预计完成时刻和停法在 `progress.md`。

### 没做什么

- 没有等 M2 和 M1 第二轮跑完。
  - 原因：分别要到约 14:00 和 15:30，按实验规范只确认启动，把预计时刻交给用户。
- 没有把闭环对照臂并进 `train.py`。
  - 原因：M2 的任务划分和到达门限是这一轮才定的，先用一次性脚本跑通，结果站得住再并进入口。
- 没有改机载格的刷新率，没有加目标距离曲线。
  - 原因：现有测试钉住了「机载格显示决策帧」，改动面更大，排在算法之后。
- 没有给新代码做消融，没有换骨干，只有一个种子。

### 验证到哪一步

| 项 | 结果 |
| --- | --- |
| `train.py` compass 模式小参数实跑 | `rc=0`，440 秒；`summary.json` 里有五层离线指标 |
| `tools/test_train_entry.py` | 12 项通过 |
| `sim/3dgs/test_video.py`、video 自检 | 24 项通过，自检 PASS |
| `sim/3dgs/test_vln.py` | 87 项通过 |
| 学生 + 罗盘闭环冒烟（冒烟权重，1 集） | 跑通，`grounding_trace.jsonl` 和带新标注的 `views.mp4` 都写出 |
| M1 第一轮（宽 384 × 4 层） | 训练 12,000 步 28 分钟，评测 `rc=0`；数字见实验文档 |
| M2、M1 第二轮 | 已启动，各做了一次存活确认；M2 启动 2 分钟后各臂已跑完 5 至 11 集 |

## 更新 2026-11-29 13:50

### 做了什么

- `tools/make_same_start_pairs.py`（13:38 提交）：M2 的交换指令臂 74 集全部是 `invalid_counterfactual_pair`，因为 SAGE 的航线没有两条同起点。
  这个工具给每个起点另配一个目标和它的指令，生成 `$D/datasets/same-start-pairs-v1/`（4 个训练场景各 10 对）。计划 §3.4 的 M2 判据相应改写，写在结果出来之前。
- 启动同起点换目标的闭环（4 臂 × 80 集，PGID 220452），以及一个等第二轮罗盘出来后自动重跑罗盘臂的守护进程（PGID 220453）。
- 13:46 读了一次中途数字，并对罗盘臂已跑完的 31 集逐步对过真值方位和到达（一次性脚本 `$D/tmp/m2-dev/diag.py`，没有进仓库）。
  读数和由此定下的两件下一步写在 `progress.md`。
- `progress.md` 登记全部五个守护进程的 PID、预计完成时刻和停法。

### 没做什么

- 没有等任何一个实验跑完，表里的数字都是中途读数。
  - 原因：最晚的要到约 15:55；按实验规范只做启动确认，把预计时刻交给用户。
- 没有实现「到达标签缩小半径」和「闭环位姿加进训练数据」。
  - 原因：第二轮训练和后面的闭环重跑还没启动，它们会从工作区加载 `proto/compass.py`、`tools/make_compass_data.py` 和 `sim/3dgs/run_vln.py`，现在改这些文件会让同一个实验前后用了两套代码。
- 最后两个提交（`44b2d93`、`5d0fa48`）和本次文档更新没有在干净导出上跑完整门禁，只单独跑了相关测试。
  - 原因：机器被五个实验占满，完整门禁要十几分钟并且会拖慢实验。
- 13:07 到 13:39 之间这个会话的上下文丢过一次，那一段的工作是从 Git 提交、`progress.md`、本文件和正在跑的进程里重新对上的，没有重做，也没有覆盖。

### 验证到哪一步

| 项 | 结果 |
| --- | --- |
| `tools/test_make_same_start_pairs.py`（`.venv-tools`） | 7 项通过 |
| `tools/test_train_entry.py` | 12 项通过 |
| 五个守护进程 | 13:46 都在跑；M2 的无方位臂和空指令臂三组任务已出报告 |
| 一次性诊断脚本，罗盘臂 `seen_train` 前 31 集 | 闭环方位三类正确率 0.52；进过 1 m 圈 4 集；圈内 44 步里到达概率过 0.9 的 3 步 |
