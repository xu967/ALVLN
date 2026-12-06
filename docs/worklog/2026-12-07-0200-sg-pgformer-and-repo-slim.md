# 工作日志：SG-PGFormer 架构实现、双仓彻底瘦身与门禁修复（2026-12-07）

## 做了什么

1. **全盘磁盘急救与废弃产物清理**
   - 根分区 `/` 清理遗留 AppImage 解压包、Cursor 远端残余与临时评测目录，可用空间从 443 MB（99%）恢复至 2.2 GB（93%）。
   - 数据盘 `/root/rivermind-data` 去重 DINOv3 重复权重（4.8 GB）、删除已弃用的 GeoECPT R50 特征（29.2 GB）、清除已淘汰实验目录内的冗余 `.mp4` 与原始 PNG 帧、删除 63 个重复 `last.pt` 与 147 个 0 字节空日志，并将根目录散落审计文档归档至 `/root/rivermind-data/uav_rgb/archive/audits-2026-12/`；保留 100% 历史 `.json / .jsonl / .log / DONE` 指标文件，数据盘可用空间从 21 GB（96%）恢复至约 117 GB（77%）。
2. **`uav_rgb` 彻底瘦身、飞控防抖与全量门禁修复**
   - 创建不可变归档标签 `archive/pre-slim-20261207` 与 16 个历史分支标签 `archive/branches/*`，清理 17 个本地旧分支及 5 个干净旧 worktree。
   - 删除约 2.1 万行废弃 Gazebo 仿真栈（`sim/worlds/`、`sim/assets/`、`sim/cf_sitl/gz/` 与相关采集工具）及约 5200 行旧版 `ui/studio.py`，保留纯 3DGS 与 `cf_sitl` 闭环栈。
   - 修复 `env.sh` 宿主 `PYTHONHOME / squashfs-root` 污染，`train.py` 更新为本机 RTX 4080 SUPER UUID，`src/CMakeLists.txt` 为 `test_cuda_alloc_errors` 补齐 `RUN_SERIAL TRUE`。
   - `sim/cf_sitl/exec/executor.h`、`executor.c` 与 `proc/cf_sitl_proc.cpp` 新增协调弧线转向（`CF_EXEC_ARC_LEFT=4`、`CF_EXEC_ARC_RIGHT=5`），`sim/dynamics/e1_mini.json` 恢复敏捷加减速档位，`sim/3dgs/collect_3dgs.py` 将偏航死区滞回置 0，`sim/3dgs/scene.py` 增加 `level_horizon` 双轴电子云台与 `stabilize_roll_pitch` 单应性增稳。
   - 解除 `sim/3dgs/run_vln.py` 对 `direct_dino` 的硬编码 SHA-256 锁死，修复 `tools/make_same_start_pairs.py` 独立任务对 McNemar 检验伪重复与空集除零问题。
3. **`ALVLN` 历史修复与 `repo_next` 收敛**
   - 在 `/root/claude-code-backup-20261028/code/ALVLN` 执行 `git fetch --unshallow origin` 并快进对齐远端 `main`，打通 `tools/git_mirror_alvln.sh` 增量镜像链路。
   - 在 `repo_next` 创建 `archive/pre-sg-pgformer-20261207` 标签后，移除 `legacy/V7_1_patched/`、18 个散落的 `run_*.sh` 脚本及一次性文本探测死代码；修复 `tools/eval_metrics.py` 中 `SPL > 1.0` 公式缺陷，补齐 `CLS` 与 `Strict-SR` 指标。
4. **`SG-PGFormer` 核心算法与公开基线实现及守护拉起**
   - 在 `repo_next/research/aerialvln_next_generation/` 遵循马尾辫规范实现 `sg_pgformer/` 包（`geometry.py`、`encoder.py`、`model.py`、`baselines.py`、`data.py`、`visualize.py`）与唯一入口 `train.py`：
     - 输入扩容：冻结 CLIP `7x7x512` 空间补丁 + 相机射线与 IMU 横滚俯仰重力对齐编码 + `225` 词无截断滑窗长指令序列 + `prev_action` 历史（含 20% 训练随机丢弃）；
     - 架构创新：单调阶段高斯门控跨模态定位（输出 7 水平方位槽 + 2 俯仰高度槽 + 1 语言聚焦槽）+ 因果 ALiBi 时序注意力 + 解耦 7 类运动头与软到达终止头；
     - 同框架公开基线：`Official-CMA`、`Seq2Seq`、`Pooled-Transformer` 统一由 `MODEL_BUILDERS` 表驱动调度；
     - 纠偏教师与闭环适配：`pure_pursuit_teacher_action` 接入 `tools/dagger_build.py`，连续双步确认停机逻辑接入 `tools/airvln_adapter.py`。
   - 以后台脱离守护进程方式启动全量数据集特征抽取与 7 组基线/消融顺序训练管线。

## 没做什么

1. **未触碰任何封存测试集**：严格遵循全局红线，未读取 `/root/rivermind-data/uav_rgb/downloads/AerialVLN/test.json`、`/root/rivermind-data/uav_rgb/t5-full-1155/test/` 与 `uav_rgb` 的 `final` 划分。
2. **未在本次交互回合内阻塞等待数小时全量训练跑完**：原因在于全量 10,434 条样本抽取特征加 7 组完整训练预计耗时约 4.1 小时；按实验守护规范，已在完成单批过拟合与 48 轨迹真实数据端到端冒烟验证后，使用 `setsid nohup` 单进程组顺序拉起并执行单次存活确认，不做循环轮询。
3. **未启动 AirSim 图形进程执行全量在线闭环评测**：原因在于在线闭环需依赖后台守护管线产出的全量收敛权重；适配器 `tools/airvln_adapter.py` 与指标器 `tools/eval_metrics.py` 已提前完成对接与单测验证。

## 待确认

1. 待后台全量守护任务写出 `/root/rivermind-data/uav_rgb/exp-sg-pgformer-20261207/DONE` 后，确认 `SG-PGFormer` 相对 `Official-CMA`、`Seq2Seq` 与 `Pooled-Transformer` 在 `val_seen / val_unseen` 离线指标及 `fork_eval` 分叉双对率上的提升幅度，并据此启动阶段四 AirSim 在线闭环评测。
2. 若后续在 `uav_rgb` 3DGS 线路中启用协调弧线转向（动作码 4、5）训练新学生权重，需确认是否同步扩展 C++ 学生分类头至 6 维（当前默认保持 4 动作向后兼容已有权重）。

## 验证到哪一步

| 检查项 | 执行命令 | 真实结果 |
| :--- | :--- | :--- |
| `SG-PGFormer` 静态马尾辫 AST + 几何因果 + GPU 单批过拟合 | `$PY -I test_sg_pgformer.py` | `Ran 6 tests in 6.739s - OK`（嵌套深度全部 <= 2，3 种架构单批动作准确率均为 `1.00`，`STOP` 首尾分离度 `> 0.70`） |
| 公开评估指标、AirSim 适配器与回合框架单测 | `$PY -I tools/test_eval_metrics.py && $PY -I tools/test_airvln_adapter.py && $PY -I tools/test_rollout_harness.py` | 全部输出 `OK`（验证短路径提前进圈时 `0 < SPL <= 1.0` 且 `CLS = 1.0`） |
| `SG-PGFormer` 真实数据 48 轨迹端到端冒烟（含热力图渲染） | `SGPG_LIMIT_TRAJ=48 SGPG_EPOCHS=3 $PY -I train.py all` | `rc=0`（68 秒跑通全阶段，`val_loss` `1.494 -> 1.312`，`bearMAE` `47.0` 度，产出诊断图并人工视觉核验通过） |
| `uav_rgb` C++/CUDA 42 项算子与训练器测试 | `ctest --test-dir /root/rivermind-data/uav_rgb/tmp/build-check` | `100% tests passed, 0 tests failed out of 42` |
| `cf_sitl` 固件在环 CTest 与 6 场景长航时自检 | `cf_sitl_selftest --params sim/dynamics/e1_mini.json` | `0 项失败，33 项通过，0 项跳过` |
| `uav_rgb` 全量一键门禁与配置预检 | `bash tools/check.sh && .venv-tools/bin/python train.py --check` | 全部 `PASS`（退出码 `0`） |

## 风险与遗留

1. **磁盘余量监控**：全量 `7x7x512` `float16` 空间补丁缓存约占 19 GB，7 组模型权重与评估产物约占 1 GB，写入后数据盘仍余约 97 GB；后续若开展多轮大规模 AirSim 闭环原始帧采集，完成后应及时将 PNG 序列压缩或清理，仅保留特征与轨迹 JSON。
2. **离线代理指标与在线闭环差异**：离线动作准确率、`STOP F1` 与同起点分叉双对率用于快速筛选架构与超参，最终对外汇报的 `SR / SPL / SDTW / CLS` 必须在阶段三权重产出后通过 AirSim 在线闭环实测给出。
