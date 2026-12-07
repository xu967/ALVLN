# 项目进度（更新于 2026-12-07 20:30）

## 已完成的事项

1. **端到端 `CLIP-448 + 图文联合自注意力 + 因果 ALiBi Transformer` 基线体系与 `E0..E9c` 两轮闭环对照**：落地 [clip_encoder.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/clip_encoder.py)、[direct_vln.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/direct_vln.py)、[direct_vln_data.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/direct_vln_data.py)、[pose_graph_data.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/pose_graph_data.py)、[train_direct_vln.py](file:///root/claude-code-backup-20261028/code/uav_rgb/proto/train_direct_vln.py) 与 [eval_direct_vln_suite.py](file:///root/claude-code-backup-20261028/code/uav_rgb/tools/eval_direct_vln_suite.py)；于 `18:10` 完成 `E9a/E9b/E9c` 二轮在线闭环 DAgger（`E9c` 碰撞率降至 `0.067` 至 `0.231`，但总 `SR` 停留在 `0.000` 至 `0.200`），真实结果已归档入 [results.md](file:///root/claude-code-backup-20261028/code/uav_rgb/docs/results.md)。
2. **四路多 Agent 并行深度代码根因审计**：并行完成算子表示审计、CF-SITL 动力学与可观测性复核、闭环轨迹关键帧核查与仓内 46K 两阶段强基线同题对标，精准定位出 `POSE_GRAPH_SCENES` 混入验证公寓 `sage3d_839992`、`_mirror_cached_or_rgb` 直接翻转 ViT 缓存特征造成 `31.55%` L2 畸变、位姿图 `87.45%` 的 `STOP=1` 正样本为视野外贴脸白墙帧、测地 A* 与穿墙欧氏辅助监督 `62.6%` 冲突、无监督 `dest_gate` 锁死起点词与逐帧 Z-score 永久伪造假热点、`DAgger R2` 死转污染及缺少 `prev_action` / 语言隔离三扇区净空门控 / 迟滞死区等九大根因；审计报告已同步至 `/root/rivermind-data/exchange/direct_vln_deep_audit_and_redesign_20261207.md`。
3. **数据盘无引用废弃产物清理**：核查软链依赖后清理已终止的 `/root/rivermind-data/uav_rgb/exp-sg-pgformer-20261207`（释放 `28.0 GiB`，可用空间恢复至 `35 GiB`，完整保留 `E0..E9` 历史评测产物）。
4. **`E10a / E10b / E10c` 根治重构、四宫格可解释性视频升级与全量门禁测试通过**：彻底修复全部 4 处训练污染缺陷与验证集泄漏，实现双短语零特权 BPE 切分、真像素翻转特征提取、双流物理正交解耦 `DirectVLN-v2`（路线 B，`E10b`）、全机载双层 `GeoSubgoal-VLN + 46K 双帧深度局控器` 零特权耦合（路线 A，`E10c`）以及 [video.py](file:///root/claude-code-backup-20261028/code/uav_rgb/sim/3dgs/video.py) `14x14` 热力图与概率面板叠加；`33` 项 `proto` 单测（含 7 文件马尾辫 AST `<=2` 门禁）、`4` 项集成单测、`25` 项 `train.py` 单测、`3DGS + CF-SITL` 实机出片冒烟与全仓 `bash tools/check.sh`（`42/42` C++/CUDA CTests + `23` 个 Python 测试文件）全部 `PASS`。
5. **`E10a / E10b / E10c` 同超参并行守护流水线已脱离会话启动（单次存活已确认）**：
   - 启动时刻：`2026-12-07 20:28:36 +0800`
   - 输出目录：`/root/rivermind-data/uav_rgb/exp-direct-vln-e10-20261207`
   - 启动命令：`env -u PYTHONHOME -u PYTHONPATH -u LD_LIBRARY_PATH UAVRGB_NAME=exp-direct-vln-e10-20261207 UAVRGB_EVAL_WORKERS=5 setsid nohup .venv-tools/bin/python train.py direct_vln >> /root/rivermind-data/uav_rgb/exp-direct-vln-e10-20261207/run.log 2>&1 < /dev/null &`
   - 进程标识：`PID = 1074891`，`PGID = 1074891`（`run.pid`：`/root/rivermind-data/uav_rgb/exp-direct-vln-e10-20261207/run.pid`）
   - 停止命令：`kill -- -1074891`
   - 日志与完成标记：`/root/rivermind-data/uav_rgb/exp-direct-vln-e10-20261207/run.log`、`direct_train.log`、`direct_eval.log`、`/root/rivermind-data/uav_rgb/exp-direct-vln-e10-20261207/DONE`
   - 预计总耗时与完成时刻：真像素镜像缓存与双子句文本库增量预提约 `1.5` 分钟 + `E10a/E10b/E10c` `2+1` 同超参并行训练约 `14` 分钟 + `5` 进程 `7` 基准及 `E10b/E10c` 空指令反事实闭环评测（共 `25` 个子任务、`408` 集）约 `34` 分钟 + 视频画廊汇总 `0.5` 分钟 + `12%` 余量，总计约 **`56` 分钟**，预计 **`21:24`（北京时间，区间 `21:21` 至 `21:28`）** 完成。

## 关键决策

1. **彻底隔离验证公寓并废除 ViT 特征层镜像翻转**：`POSE_GRAPH_SCENES` 仅保留 `840139 / 841012 / 841150` 三套训练公寓；水平镜像增广律改用预先对翻转像素 RGB 提取的 `clip448_flip` 与 `pose_graph_448_flip` 真实特征，消除 `31.55%` 位置编码畸变。
2. **统一纯绕墙测地监督与视场一致停机标签**：剔除穿墙欧氏直线 `goal_vec` 监督，全部对齐绕墙 A* 测地子目标方向；位姿图 `STOP=1` 严格限定为 `near & (bearing_bin == 0)`，并截断 `DAgger R2` 尾部原地死转冗余帧。
3. **起止双短语解耦与去 Z-score 伪热点**：从 `token_ids` 零特权分离编码终点子句 `goal_eos_aligned` 与起点子句 `start_eos_aligned`，用终点实词掩码直接监督 `dest_gate`，改用绝对余弦对比亲和度，使空指令与白墙响应严格归零。
4. **同超参三臂并行对决与容器 cgroup 内存边界保护**：容器 `cgroup` 内存上限实测为 `68.0 GiB`（`12` 核 CPU），训练按 `PARALLEL_PG_MAX_JOBS=2` 执行 `2+1` 同超参分批并行（峰值主机内存约 `48 GiB < 68 GiB`、显存约 `13.5 GiB < 32 GiB`），闭环评测按 `5` 进程并行，严格锁定 `PARALLEL_LOCKED_ARGS`（`batch_size=8, lr=2e-4, epochs=16, seed=0`）同时检验 P0 清洗对照 `E10a`、路线 B 单网双流 `E10b` 与路线 A 全机载双层耦合 `E10c`（`640x640 -> 480x640` 等焦距针孔中心裁剪，显式传入 `depth=None, state=None`）。

## 未完成的待办

1. 等待守护流水线 `/root/rivermind-data/uav_rgb/exp-direct-vln-e10-20261207/DONE` 落盘（严禁轮询，预计 `21:24` 完成）。
2. 待实验完成后，汇总 `E10a / E10b / E10c` 与 `E8c / E9c` 及两阶段强基线的同口径对比表（含 `pairs_20` 全量 `SR`、`pair-both`、`cf_zero_val`、`cf_zero_fresh` 与 `unseen_3apts`），更新 [results.md](file:///root/claude-code-backup-20261028/code/uav_rgb/docs/results.md) 并导出对比视频至交换目录。
