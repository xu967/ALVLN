# UAV VLN 工程统一交接文档（2026-12-07）

## 1. 当前项目定位与双仓结构

本项目聚焦无人机端到端视觉语言导航（UAV Vision-Language Navigation），包含两条职责明确的代码线：

1. **主战场（公开基准与核心创新算法）：AerialVLN-S 端到端 CLIP + Transformer（`SG-PGFormer`）**
   - 工作树路径：`/root/rivermind-data/scratch_audit/nextgen/repo_next`（分支 `research/aerialvln-next-generation-20261205`，远端 `git@github.com:xu967/ALVLN.git`）
   - 核心包：`research/aerialvln_next_generation/sg_pgformer/`
   - 唯一实验入口：`research/aerialvln_next_generation/train.py`
   - 综合测试入口：`research/aerialvln_next_generation/test_sg_pgformer.py`
2. **机载执行器与 3DGS 闭环仿真线：`uav_rgb`**
   - 仓库路径：`/root/claude-code-backup-20261028/code/uav_rgb`（通过 `tools/git_mirror_alvln.sh` 镜像同步至 `/root/claude-code-backup-20261028/code/ALVLN` 的 `uav_rgb/` 子目录）
   - 核心职责：C++/CUDA 轻量机载推理引擎、E1 MINI 固件在环动力学（`sim/cf_sitl/`，含协调弧线转向）、3DGS 电子云台增稳渲染与闭环评估（`sim/3dgs/`）
   - 唯一实验入口：`train.py`，全量门禁入口：`tools/check.sh`

历史废弃代码（旧 Gazebo 世界与采集脚本约 2.1 万行、旧版 Tkinter `ui/studio.py` 约 5200 行、`repo_next` 散落的 18 个 `run_*.sh` 包装器与废弃探测脚本）已从主分支清理；清理前均已打上不可变 Git 归档标签（`uav_rgb` 标签 `archive/pre-slim-20261207` 与 `archive/branches/*`，`repo_next` 标签 `archive/pre-sg-pgformer-20261207`），随时可按标签完整回溯。

## 2. 本轮定位并根治的核心缺陷

### 2.1 `CLIP + Transformer` 端到端链路根因与修复

| 问题现象 | 旧代码根因定位 | `SG-PGFormer` 解决方案 |
| :--- | :--- | :--- |
| 语言未能指导方向决策（分叉双对率仅 7.8% 至 12.2%，置零图像反而涨分） | 1. `offline_baseline.py` 仅存 `get_image_features()` 单一 512 维全局向量，丢失 7x7 空间方位；2. 文本在 77 词处硬截断，腰斩 49.5% 的长指令；3. 反事实分支传错 `txt_mask` | 1. `sg_pgformer/encoder.py` 保留冻结 CLIP 全部 `7x7x512` 空间补丁并注入相机射线与机载 IMU 横滚俯仰重力对齐编码；2. 滑窗编码完整 `225` 词序列；3. 单调阶段高斯门控生成 10 个有序方位与高度几何槽；4. 修复伙伴独立掩码与同起点分叉边际损失 |
| `STOP` 判断困难（精确率仅 0.08 至 0.14，召回率低） | 1. `STOP(0)` 混入 8 类动作交叉熵并赋予高类权重，与 `FORWARD` 直接竞争；2. 终点 20m 圈内 15.3% 的进近帧被标为非 `STOP`，与末帧产生同图异标冲突 | 1. 运动头解耦为纯 7 类非终止动作（`FORWARD/LEFT/RIGHT/UP/DOWN/MOVE_LEFT/MOVE_RIGHT`）；2. 独立软到达终止头对终段圈内帧施加距离高斯平滑监督；3. 在 `internal_dev` 上自动校准 `STOP` 阈值并配合预测进度门限触发 |
| 长期训练过拟合步数下标（`val_loss` 从 1.45 飙升至 4.22） | 绝对步下标位置编码 `pos.weight[:t]` 让模型背诵「第几步该停」，且未输入历史执行动作 `prev_action` | 移除绝对步编码，改为因果 ALiBi 相对距离线性偏置，并显式输入带 20% 训练随机丢弃的 `prev_action` |
| DAgger 自主纠错退化（轨迹前飞占比跌至 11%） | 旧 `world_label` 缺少机体系航向对准先决条件，当无人机背向目标 180 度时误输出纯爬升 `UP(4)` | 在 `sg_pgformer/geometry.py` 与 `tools/dagger_build.py` 实现机体系胡萝卜点 `pure_pursuit_teacher_action`（偏航超 15 度先掉头对准，缓坡优先前飞） |
| 公开指标 `SPL > 1.0` 失真 | `tools/eval_metrics.py` 分母写为 `path_len` 而非 `max(path_len, gt_len)` | 修正为标准 `max(path_len, gt_len)`，并新增 `CLS`（路径覆盖加权长度分）与 `Strict-SR`（无碰撞、显式停机且三维误差达标） |

### 2.2 `uav_rgb` 飞控抖动与门禁修复

1. **制动与偏航抖动**：`sim/cf_sitl/exec/executor.h` 与 `executor.c` 新增协调弧线转向指令（`CF_EXEC_ARC_LEFT=4`、`CF_EXEC_ARC_RIGHT=5`），保持 75% 前飞速度平顺过弯，避免每次微调航向都切入 `position_hold` 急刹反打俯仰杆；`sim/dynamics/e1_mini.json` 恢复敏捷加减速档位（消除 M3 慢斜坡造成的过冲摆尾）；`sim/3dgs/collect_3dgs.py` 将 `STUDENT_YAW_HYSTERESIS_MARGIN` 设为 `0.0`。
2. **机载画面俯仰晃动**：`sim/3dgs/scene.py` 的 `viewmat_from_quat` 增加 `level_horizon=True` 双轴电子云台模式，并提供纯旋转单应性增稳函数 `stabilize_roll_pitch`。
3. **宿主环境隔离**：`env.sh` 自动剥离容器宿主注入的 `PYTHONHOME` 与 `squashfs-root` 动态库路径，消除 `encodings` 与 `libcurl` 符号冲突；`train.py` 对齐本机单卡 RTX 4080 SUPER UUID。

## 3. 运行环境与关键路径速查

| 资源项 | 绝对路径与说明 |
| :--- | :--- |
| 硬件显卡 | 单张 NVIDIA GeForce RTX 4080 SUPER（32 GiB 显存，`GPU-b6779aa8-7e1e-8ad3-f821-ee0ecc77f5c0`） |
| AerialVLN Python 环境 | `/root/rivermind-data/uav_rgb/envs/airvln/bin/python`（运行前加 `env -u PYTHONHOME -u PYTHONPATH -u LD_LIBRARY_PATH`） |
| `uav_rgb` 工具与 3DGS 环境 | `/root/claude-code-backup-20261028/code/uav_rgb/.venv-tools/bin/python`、`/root/rivermind-data/uav_rgb/3dgs-venv/bin/python` |
| AerialVLN-S 标注与渲染帧 | `/root/rivermind-data/scratch_audit/nextgen/variants`、`/root/rivermind-data/geoecpt_vln/compact_rgbd:/root/rivermind-data/uav_rgb/alvln-render` |
| 本地 CLIP 权重 | `/root/rivermind-data/uav_rgb/baselines/clip-vit-base-patch32/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` |
| 封存测试集（严禁触碰） | `/root/rivermind-data/uav_rgb/downloads/AerialVLN/test.json`、`/root/rivermind-data/uav_rgb/t5-full-1155/test/`、`uav_rgb` 的 `final` 划分 |

## 4. 标准复现与检查命令

### 4.1 `SG-PGFormer` 与公开基线（`repo_next`）

```bash
cd /root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation
PY=/root/rivermind-data/uav_rgb/envs/airvln/bin/python

# 1. 运行代码规范（马尾辫 AST）、几何因果不变量与 GPU 单批过拟合门禁
env -u PYTHONHOME -u PYTHONPATH -u LD_LIBRARY_PATH $PY -I test_sg_pgformer.py

# 2. 预检配置与显卡
env -u PYTHONHOME -u PYTHONPATH -u LD_LIBRARY_PATH $PY -I train.py --check

# 3. 切换架构运行同特征对照（sg_pgformer | cma | seq2seq | pooled_tf）
env -u PYTHONHOME -u PYTHONPATH -u LD_LIBRARY_PATH SGPG_ARCH=cma SGPG_FEAT_ROOT=/root/rivermind-data/uav_rgb/exp-sg-pgformer-20261207/master_feats SGPG_OUT=/root/rivermind-data/uav_rgb/exp-sg-pgformer-20261207/cma_baseline $PY -I train.py train
```

### 4.2 `uav_rgb` 门禁与镜像同步

```bash
cd /root/claude-code-backup-20261028/code/uav_rgb
UAV_RGB_BUILD_DIR=/root/rivermind-data/uav_rgb/tmp/build-check UAV_RGB_SITL_BUILD_DIR=/root/rivermind-data/uav_rgb/tmp/build-cf-sitl bash tools/check.sh
.venv-tools/bin/python train.py --check
```

## 5. 后续接力指南

1. **查看后台全量守护训练结果**：检查 `/root/rivermind-data/uav_rgb/exp-sg-pgformer-20261207/DONE` 与 `run.log`；完成后读取各子目录 `eval/offline_eval.json`、`eval/fork_eval.json` 与 `vis/*.png` 汇总正式对比表。
2. **AirSim 在线闭环评测与 DAgger 迭代**：待离线主表与消融表跑完后，使用已接入 `SG-PGFormer` 双步确认停机逻辑的 `tools/airvln_adapter.py` 在 AirSim 二进制环境中评测 `val_seen / val_unseen` 在线闭环 `SR / OSR / SPL / SDTW / CLS`，并用 `tools/dagger_build.py --teacher pursuit` 执行 1 至 2 轮机体系 Pure-Pursuit DAgger 微调。
