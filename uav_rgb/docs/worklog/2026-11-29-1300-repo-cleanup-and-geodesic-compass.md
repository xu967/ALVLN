# 仓库收口，测地方位监督与离机罗盘

- 时间：2026-11-29 12:31 起（北京时间）
- 范围：`code/uav_rgb` 主线、`code/ALVLN` 镜像与 GitHub、数据盘 `/root/rivermind-data/uav_rgb`
- 结论：部分完成。P0（仓库收口）除数据盘清理外做完并推送；M1 的代码和数据做完，训练结果见文末更新；M2 及之后没有开始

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
- **没有做数据盘清理（P0-7），没有归档 `geoecpt_vln`。**
  - 原因：不可逆，排在算法实验之后；数据盘还有 165 GB，不挡事。
- **没有重跑 `train.py` 的学生阶段和 VLM 阶段。** 只跑了三种模式的 `--check` 和 11 项入口测试。
  - 原因：两个阶段的命令行参数逐项未改，完整跑一遍要 16 到 54 分钟显卡时间。
- **没有把 `train.py` 的学生配方改成 R2-subgoal 的原样配方**（多一轮 DAgger、固定 8,375 步、`--vln-bearing-source subgoal`）。
  - 原因：没有实跑验证的默认值不改；M3 换动作契约时学生要重训，届时一起定。
- **没有做 M0**：已知地图基线、录像四处修改、Studio「语言飞行」页、零样本 VLM 去偏基线的闭环。
  - 原因：先验证方法本身是否成立（M1），再做展示。
- **没有做 M2 及之后**：罗盘闭环、对照臂、动作契约、机载语言学生、公开基线。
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
| 同上，提交 `67d8614` | 见文末更新 |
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
