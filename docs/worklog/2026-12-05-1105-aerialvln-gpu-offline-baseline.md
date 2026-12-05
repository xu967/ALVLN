# AerialVLN-S GPU 离线动作基线：GeoECPT 真帧 + 冻结 CLIP

- 时间：2026-12-05 11:05
- 范围：`research/aerialvln_next_generation/tools/`、AirVLN 适配器、本机 NVIDIA 图形栈诊断
- 结论：部分完成。GPU 离线基线跑通并产出真实数字；官方 AirVLN 闭环仍被容器图形用户态库阻塞。

## 做了什么

- 核查 GPU：`nvidia-smi` 可见 RTX 4080 SUPER 32 GB；`torch 2.5.1+cu124`（系统 conda）与 `torch 2.1.2+cu118`（airvln venv）都能完成 CUDA 矩阵乘。GPU 计算可用，问题只在 UE4 需要的 GL/Vulkan 用户态。
- 新增 `research/aerialvln_next_generation/tools/offline_baseline.py`：index / features / train / eval 四阶段，配置区在文件顶部。
- 建轨迹互斥索引：train 822 轨迹 / 1,905 episode-instruction / 94,635 帧；val_seen 60 轨迹 / 63 集；val_unseen 13 轨迹 / 37 集。
- 用冻结 CLIP ViT-B/32 抽 895 条轨迹的图像特征（fp16，512 维）和 2,005 条指令特征；帧已是 224×224，跳过 PIL resize，抽取约 3 分钟。
- 训练 4 层因果 Transformer（d=384，8 头）+ 8 动作头 + 独立 STOP 头；40 epoch 共 6 分 28 秒。
- 评估 best checkpoint（epoch 6）：
  - val_seen acc 0.4893、macro F1 0.3000、STOP P/R 0.100/0.048、末帧 STOP 0.508。
  - val_unseen acc 0.4151、macro F1 0.2171、STOP P/R 0.125/0.081、末帧 STOP 0.541。
- 指令错配对照：val_seen acc 0.4825（-0.68pp）、val_unseen acc 0.4153（+0.02pp）。模型基本没用指令，这是本轮最重要的负面结果。
- 新增 `tools/OFFLINE_BASELINE.md`：数据协议、模型、指标口径、实际结果、局限。
- `tools/airvln_adapter.py` 增加 `--save-rgb`，AirSim 后端可把每集首帧落 PNG；dry-run 回归与合成测试通过。
- NVIDIA 图形栈诊断补进 `tools/AIRVLN_ADAPTER.md`：
  - 内核模块 595.99.02，容器可用用户态 595.112.07，`vkCreateInstance` 在打开 `/dev/nvidia*` 之前就失败，符合版本不匹配。
  - 只映射 `/dev/nvidia2`；mknod 出的 0/1/3 节点 `open` 返回 `EPERM`。
  - lavapipe 软件 Vulkan 仍在 `Resizing viewport` 后 `Signal 11`。
  - 精确版 `libnvidia-gl-595_595.99.02` 已在 Launchpad 确认存在，后台断点续传中。

## 没做什么

- 没有真实 AirVLN/AirSim 闭环，也没有任何官方 SR/OSR/NE。原因：UE4 渲染需要与内核 595.99.02 完全匹配的用户态 GL/Vulkan 库，当前容器没有；软件渲染两种方式都崩。
- 没有渲染 AerialVLN-S 全量 RGB，也没有核对 FOV/帧时序与 AeroAct 是否同源。依赖官方模拟器。
- 没有微调 CLIP（LoRA/全量）或做子指令、地标、阶段标签监督。本轮只验证最弱的冻结特征基线。
- 没有在 test split 上评估。test 无 goals/actions，只能走官方服务器。
- 没有把离线准确率换算成闭环成功率，也没有与 AeroAct 数字比较。口径不同，比较会误导。
- 没有用 3DGS/CF-SITL 环境跑这条策略。那是部署协议，需要单独适配。
- 没有改 AerialVLN 原始数据、GeoECPT NPZ 或既有 `uav_rgb` 实验目录。

## 待确认

- 精确版驱动装好后，是否优先把 env_1 闭环打通，还是先把离线基线做语言监督消融。
- val_seen 的 60 条轨迹同时出现在 S train 标注里（S 重划分导致），本实验按轨迹剔除；正式报告需要沿用这个口径并写明。
- 是否接受把这条离线基线作为后续模型的预训练初始化，还是只作为数据管线验证。

## 验证到哪一步

| 项 | 结果 |
|---|---|
| `torch.cuda.is_available()`（conda 2.5.1 / airvln 2.1.2） | True，RTX 4080 SUPER，矩阵乘通过 |
| `offline_baseline.py index` | 通过，2,005 行样本，split 计数与轨迹数写入 `index/summary.json` |
| `offline_baseline.py features` | 通过，895 个 `.npy`，text 特征 (2005, 512) |
| `offline_baseline.py train` | 通过，exit=0，40 epoch，6 分 28 秒，best epoch 6 |
| `offline_baseline.py eval` | 通过，val_seen 63 集 / val_unseen 37 集，报告落盘 |
| `offline_baseline.py eval --shuffle-text` | 通过，指标几乎不变，证明指令未被使用 |
| `py_compile offline_baseline.py` | 通过 |
| `test_airvln_adapter.py` | 通过 |
| AirVLN env_1 真实启动 | 未通过：llvmpipe/OpenGL 挂起，Vulkan（NVIDIA 595.112 与 lavapipe）段错误 |

## 风险与遗留

- 离线动作准确率受动作先验影响大：FORWARD 占 36%，转向类准确率只有 0.17–0.20，不能外推为导航能力。
- val_unseen 只有 13 条轨迹，任何小数点后的差异都不稳定。
- 40 epoch 内 train loss 降到 0.05、val loss 升到 4.70，说明模型记忆轨迹；后续要么加正则/早停，要么换更强的语言与历史建模。
- 若精确版驱动下载失败，UE4 闭环只能换宿主或让宿主机补齐 595.99.02 用户态库；容器内无法自行解决版本不匹配。
- 驱动包来自 Launchpad 的旧版本文件，安装前需要核对 sha256 与依赖，且只解包使用、不覆盖系统现有 595.99.02 计算库。
