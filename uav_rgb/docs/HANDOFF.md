# UAV VLN 工程统一交接文档（2026-12-07）

## 1. 当前项目定位与代码结构

本项目聚焦无人机端到端视觉语言导航（UAV Vision-Language Navigation），主仓库位于 [uav_rgb](file:///root/claude-code-backup-20261028/code/uav_rgb)（通过 [git_mirror_alvln.sh](file:///root/claude-code-backup-20261028/code/uav_rgb/tools/git_mirror_alvln.sh) 自动镜像同步至 `/root/claude-code-backup-20261028/code/ALVLN` 的 `uav_rgb/` 子目录并推送至远端 `git@github.com:xu967/ALVLN.git`）：

1. **端到端 `CLIP-448 + 图文联合自注意力 + 因果 ALiBi Transformer` 主线（`DirectVLN`）**
   - 核心模块：[clip_encoder.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/clip_encoder.py)、[direct_vln.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/direct_vln.py)、[direct_dino_adapter.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/direct_dino_adapter.py)、[direct_vln_data.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/direct_vln_data.py)、[pose_graph_data.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/pose_graph_data.py)
   - 训练与同超参并行消融入口：[train.py](file:///root/claude-code-backup-20261028/code/uav_rgb/train.py)（`direct_vln` 模式）及底层 [train_direct_vln.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/train_direct_vln.py)
   - 多进程闭环评测与五类物理失败归因入口：[eval_direct_vln_suite.py](file:///root/claude-code-backup-20261028/code/uav_rgb/tools/eval_direct_vln_suite.py)
   - 运行时契约：输入仅为单目 `640x640` RGB 帧与自然语言指令，直接输出 4 类离散飞行动作（`SAFE_NEUTRAL / FORWARD_SLOW / YAW_LEFT / YAW_RIGHT`）与独立 `STOP` 概率，运行时零深度输入、零真值位姿、零离线检索库、零两阶段子控制器。
2. **机载动力学、3DGS 渲染与 C++/CUDA 基础栈**
   - E1 MINI 固件在环动力学：`sim/cf_sitl/`（含协调弧线转向与敏捷加减速档位）
   - 3DGS 双轴电子云台增稳渲染与闭环评测器：[run_vln.py](file:///root/claude-code-backup-20261028/code/uav_rgb/sim/3dgs/run_vln.py)
   - 全量一键门禁：[check.sh](file:///root/claude-code-backup-20261028/code/uav_rgb/tools/check.sh)（含 42 项 C++/CUDA CTest、固件在环自检、打包防泄漏负例、3DGS/Adapter/马尾辫 AST 嵌套深度门禁）

## 2. 本轮根因定位与算法方案闭环验证

通过严格锁死训练超参数（`seed=0, batch_size=8, steps_per_epoch=25, epochs=16, patience=6, lr=2e-4, weight_decay=0.01, grad_clip=1.0`）的递进消融实验，逐一定位并解决了旧版端到端模型的四类核心问题：

| 核心问题 | 实证定位出的代码与优化根因 | 本文解决方案与闭环实测提升 |
| :--- | :--- | :--- |
| 语言不指导决策（换指令动作翻转率仅 `5.0%`，同起点任务对 `SR=0.000`） | 1. 75 句自建词表在未见公寓存在 `26.8%` `<unk>` 盲区；2. 早期单向瓶颈注意力在小步数离散分类下陷入随机鞍点（三元组准确率仅 `0.303`） | 1. 冻结本地 CLIP ViT-B/32 保留 `64` 词完整 BPE 与 `EOS` 全局句向量；2. 构建 4 层全词元图文联合自注意力（`ClipJointPatchLanguageFusion`）；3. 引入 GPU 常驻米级连续 `goal_vec / log_path` 与同位姿双目标边际损失预对齐，离线同图异目标准确率升至 **`0.838`**，语言翻转率升至 **`0.463`**，`pairs_20` 原任务 `SR` 由 `0.000` 升至 **`0.250`**，置零指令正向增益达 **`+33.3 pp`** |
| 输入空间粒度不足与远距小目标漏检 | `224x224` 仅 `7x7=49` 个补丁，走廊尽头灯具与装饰物占不足半个补丁 | 扩展视觉输入至 `448x448`（`interpolate_pos_encoding=True`，`14x14=196` 补丁 + MaskCLIP 值旁路对齐 + `2x2` 邻域卷积），离线 `STOP PR-AUC` 提升 **`4.1x–5.4x`**（`0.030 -> 0.161`） |
| 飞行摆头失稳与跨房间迷航（`task-73` 摆头撞墙） | 1. 16 帧窗口截断清零隐藏状态，与中位 101 步长航程失配；2. 逆频率权重将左右转向放大 `5.2x`；3. 位姿图均匀采样转向占 `87.5%` 偏置动作先验 | 1. 替换为 4 层 Pre-LN 因果 ALiBi Transformer（`max_history=256`，全集训练与逐步闭环推理误差 `< 1e-5`）；2. 按真实飞行 `70%` 前向比例对齐动作先验；`val_unseen_apt` 碰撞率由 `0.33` 降至 **`0.07–0.13`**，攻克历史顽疾 `sage3d_839992/ti_0/0`（末距 **`0.43 m`**，`SPL = 0.934`） |
| `STOP` 判断困难（早停高达 `53%–60%`，单帧抖动误停） | 1. `T=1` 单帧位姿图样本污染时序停机头首帧偏置，导致第 `0` 步起飞即停；2. 近处非目标家具触发纯距离误停 | 1. 解耦帧级视觉到达头 `visual_stop_logit(fused)` 与时序到达头，单帧预对齐绝不触碰时序停机头；2. 施加 `min_stop_steps = 5` 起飞保护；`val_unseen_apt` `SR` 由 `0.067` 跃升至 **`0.333`（`5.0x`）**、`SPL` 升至 **`0.258`（`6.0x`）**，`tau=0.72` 下 `sage_test_unseen` 与 `same_start_pairs` 闭环早停降为 **`0`** |

## 3. 关键路径与复现速查

| 资源项 | 绝对路径与说明 |
| :--- | :--- |
| 硬件显卡 | 单张 NVIDIA GeForce RTX 4080 SUPER（32 GiB 显存，`GPU-b6779aa8-7e1e-8ad3-f821-ee0ecc77f5c0`） |
| Python 环境 | 训练与闭环：`/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python`；工具检查：`/root/claude-code-backup-20261028/code/uav_rgb/.venv-tools/bin/python`（统一加 `env -u PYTHONHOME -u PYTHONPATH -u LD_LIBRARY_PATH`） |
| 冻结主干与多房间特征缓存 | `/root/rivermind-data/uav_rgb/cache/direct-vln-feats-v1`（含 `dino640`、`clip224`、`clip448`、`pose_graph_448`、`clip_text_bank.pt`，已剔除全部封存与评测指令） |
| 最优模型权重 | 标准零调参高召回峰值：`/root/rivermind-data/uav_rgb/exp-direct-clip-tf-ablation-v5-20261207/E8b_v5_tau050/best.pt`；高精确率零早停版：`/root/rivermind-data/uav_rgb/exp-direct-clip-tf-ablation-v5-20261207/E8b_clip448_joint_grounded_vln/best.pt` |
| 闭环评测与视频目录 | `/root/rivermind-data/uav_rgb/exp-direct-clip-tf-closedloop-v5-20261207/` |
| 网页端交换目录报告 | `/root/rivermind-data/exchange/direct_clip_transformer_closedloop_20261207.md` |
| 封存测试集（严禁触碰） | `uav_rgb` 各场地 `final` 航线（`skip=70`）、`/root/rivermind-data/uav_rgb/downloads/AerialVLN/test.json`、`/root/rivermind-data/uav_rgb/t5-full-1155/test/` |

### 标准检查与运行命令

```bash
cd /root/claude-code-backup-20261028/code/uav_rgb

# 1. 预检统一训练入口（含新增 direct_vln 模式）
env -u PYTHONHOME -u PYTHONPATH -u LD_LIBRARY_PATH .venv-tools/bin/python train.py direct_vln --check

# 2. 全量 C++/CUDA、固件在环与 Python/AST 门禁
env -u PYTHONHOME -u PYTHONPATH -u LD_LIBRARY_PATH \
  UAV_RGB_BUILD_DIR=/root/rivermind-data/uav_rgb/tmp/build-check \
  UAV_RGB_SITL_BUILD_DIR=/root/rivermind-data/uav_rgb/tmp/build-cf-sitl \
  bash tools/check.sh

# 3. 镜像同步至 ALVLN 并推送 GitHub
bash tools/git_mirror_alvln.sh
```

## 4. 后续接力建议

1. **跨公寓零样本结构泛化提升**：当前 `E8b/E8c` 在 4 个开发公寓的未见新航线、未见测试指令与未见验证轨迹上均取得 `2x–5x` 闭环提升，但在完全零样本的后 3 个新公寓（`unseen_3apts`：零轨迹、零位姿图样本）上仍受限于 4 个训练公寓的场景多样性。下一步可将开源大规模室内/室外 3DGS 或 Matterport/HM3D 多房间渲染轨迹纳入 Stage-0 图文米级预对齐，打破 4 公寓几何过拟合瓶颈。
2. **闭环在线 Pure-Pursuit DAgger 第二轮微调**：以当前 `E8c`（`val_unseen_apt SR = 0.333`）作为采集策略，在训练公寓前 25 条航线上采集在线偏移恢复样本并微调 6 轮，进一步降低走廊拐角处的擦碰率。
