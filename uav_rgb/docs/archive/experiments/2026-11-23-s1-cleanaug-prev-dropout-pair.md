# S1 上一动作条件配对诊断

日期：2026-11-23。目的在固定 S1 数据上验证：修正 RGB 平移与深度辅助标签错位后，上一动作 dropout 是否改善学生局部控制。该实验用于阶段 1 故障定位，不是正式论文结果。

## 依据

数据包 `dataset.uavr` SHA256 为 `1727bbdd1a1350ccaa041979595c94c182b47d79ce9b14fb04f878772a814aee`，`dataset.aux` SHA256 为 `255a6ddca2187fa064af2d7525e03b43917f801a4f3d48d2bac811632681bbc9`。训练集 10,708 个样本，动作标签 SAFE/FORWARD/LEFT/RIGHT 数量为 207/7,008/1,767/1,726。`prev=FORWARD,bearing=1,near=0` 有 1,278 个样本，其中 1,032 个标签为 FORWARD；`prev=SAFE,bearing=1,near=0` 只有 16 个样本。既有 dropout 0.2 checkpoint 的同帧条件扫描显示，bearing=1 时前进概率从 prev=SAFE 的 0.498 升至 prev=FORWARD 的 0.673。

训练实现中的 `shift` 会移动 RGB，但不移动 15×20 深度辅助标签。两组统一使用 `photo,flip`，避免这个已知标签错位影响在线深度门控。两组都复用同一固定数据集、seed、模型结构、训练更新数和选模规则，唯一组间变量是 `prev_action_dropout`。

## 固定设置

- 数据：`/root/rivermind-data/uav_rgb/exp-vln-3dgs-g3-1117-1817/s1_direct/ds_dagger/dataset.uavr`
- 训练：25 epochs，batch 32，lr 0.001，seed 20261117，8375 updates，cosine LR，weight decay 0.0001
- 模型与损失：双帧、VLN nav、独立 STOP 头、深度辅助损失 1.5、类别权重 `1.0,0.75,1.35,1.35`、drop collision
- 增强：`photo,flip`
- 唯一变量：control dropout 0；treatment dropout 0.2
- 设备：只暴露 GPU 0，GPU 1 不使用；两组串行训练，避免同卡争用

## 运行与判据

输出目录：`/root/rivermind-data/uav_rgb/exp-s1-history-cleanaug-paired-20261123/`。先比较两组 dev macro-F1、动作混淆矩阵和同一批 104 个教师缓存帧上的专家动作一致率、方向条件分层动作概率。只有离线回放显示真实 bearing=1/7 时能按正确方向转向，才运行同一两条冻结路线的局部子目标闭环；闭环保存 RGB 与真实渲染深度，使用 GPU 0 串行。路线主门槛是无碰撞通过首个需要转向的门洞，不能以分类分数替代。

即便两条诊断路线通过，也只说明开发门禁可继续，不构成算法有效性的论文证据。正式结论仍需固定未见路线簇、配对 seed 和完整 VLN 任务评测。

## 运行记录

训练命令使用现有 `build/check/uavrgb_train`，不新增训练包装脚本：

```bash
build/check/uavrgb_train --data /root/rivermind-data/uav_rgb/exp-vln-3dgs-g3-1117-1817/s1_direct/ds_dagger/dataset.uavr --out <组目录>/model --epochs 25 --batch 32 --lr 0.001 --seed 20261117 --two-frame --vln-nav --prev-action-dropout <0|0.2> --stop-head --depth-aux --aux-lambda 1.5 --augment photo,flip --weight-decay 0.0001 --class-weights 1.0,0.75,1.35,1.35 --cosine-lr --drop-collision --cuda-blocking-sync
```

守护任务顺序运行 dropout 0 和 0.2，两组分别写入独立目录及 `DONE`，总完成标记为实验根目录 `DONE`。日志、PID 与 progress 位于 `/root/rivermind-data/uav_rgb/exp-s1-history-cleanaug-paired-20261123/`。GPU 0 UUID 为 `GPU-e9d01956-88db-b317-ea53-be3fb6cf7190`。实际启动时间为 2026-11-23 10:03:03 CST，PID/PGID 为 `271493`/`271493`，两组均在 10:10:13 前以 `rc=0` 完成。

### 训练与冻结帧结果

两组配置逐字段核对只有 `prev_action_dropout` 不同，数据集哈希、代码版本、seed 和 8,375 updates 一致。best checkpoint 均在 step 1,005（第 3 轮），dropout 0 的 dev macro-F1 为 0.67154、balanced accuracy 为 0.67600，dropout 0.2 分别为 0.65805 和 0.65778。末轮 macro-F1 分别为 0.61601 和 0.61731。该 seed 下没有证据表明 dropout 0.2 改善验证表现，且两组都在早期达到峰值。验证 SAFE 类仅 14 条，不能据其单类分数推断稳定 STOP 能力。

同一批 104 个缓存教师帧的 actual-previous-action 回放中，dropout 0 和 0.2 的教师动作一致数分别为 69/104 与 68/104。筛选 `near_goal=0` 且 bearing 为 1/7 的 18 个应转向帧，dropout 0 正确方向为 12/18（bearing 1 左转 7/11，bearing 7 右转 5/7），dropout 0.2 为 11/18（左转 7/11，右转 4/7）。样本小且来自教师状态，只作为进入闭环门禁的依据。

### 闭环结果与输入反事实

`g0-mode=subgoal` 的两组各跑同一 2 条路线，SR/OSR 均为 0/2，STOP 均为 0/2。dropout 0 无碰撞但 140/140 步都是转向动作；dropout 0.2 为 34/34 步 FORWARD，并在第 24、8 步发生 voxel proxy 碰撞。所有 174 个实际渲染深度文件均已落盘。

数据包元数据确认训练时 `vln_bearing_source=direct`。为排除条件语义分布差异，使用相同 checkpoint、路线和 seed 再跑 `g0-mode=direct`，结果仍 SR/OSR 0/2、STOP 0/2。dropout 0 两条路线均耗尽预算，140 步全部是左右转向（94 次 RIGHT、46 次 LEFT）；dropout 0.2 两条路线仍为 34/34 次 FORWARD，并在相同步数碰撞。这个配对诊断没有证明 direct 模型有效，也没有支持将先前失败归因于 subgoal/direct 不匹配。

对实际闭环 RGB 序列用现有推理程序回放，actual previous action 条件逐步复现日志动作，174/174 匹配。将 previous action 固定为 SAFE 仅有 8/174 个 argmax 改变；在每帧固定比较 bearing 1 与 7 仅有 3/174 个 argmax 改变。模型在这些 rollout 图像上几乎不响应 bearing。动作 ID、条件字节与记录的 bearing 映射没有发现接口错误。

深度分带按训练预处理从同一 NPY 帧重建。两次碰撞时模型输出中央深度 2.38 m 和 2.08 m，重建监督为 0.42 m 和 0.20 m；near-obstacle 概率为 0.187 和 0.261，真实近障格占比为 0.778 和 1.0。深度训练目标、推理汇总网格和单位一致，现有证据说明头部泛化失准，尚未定位到计算实现错误。实际闭环 RGB 与教师缓存首帧像素一致，渲染没有黑屏或空帧问题。

首次启动于 2026-11-23 10:18:35 CST，但评测器因 `--out` 不是空目录以 `rc=2` 拒绝，发生在 GPU 初始化前，没有运行仿真。原失败日志保留在 `/root/rivermind-data/uav_rgb/exp-s1-history-cleanaug-paired-20261123/closed-loop/`。修正为全新输出路径后，10:22:14 CST 完成两组 `g0-mode=subgoal` 评测；随后于 10:41:45 至 10:42:12 CST 完成相同两组 `g0-mode=direct` 配对评测。输出分别在 `closed-loop/retry-1/` 和 `closed-loop/direct-matched/`。两种输入均为 privileged-bearing，语言文本未进入学生模型，结果不能解释为端到端 VLN 成绩。
