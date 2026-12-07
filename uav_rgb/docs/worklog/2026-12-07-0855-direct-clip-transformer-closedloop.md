# 端到端 CLIP-448 + 图文联合自注意力 + 因果 ALiBi Transformer 算法优化与闭环验证

- 时间：2026-12-07 08:55
- 范围：`uav_rgb` 端到端 `DirectVLN`（`proto/`、`sim/3dgs/run_vln.py`、`tools/eval_direct_vln_suite.py`、`train.py`）与全局个人 skill
- 结论：完成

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
