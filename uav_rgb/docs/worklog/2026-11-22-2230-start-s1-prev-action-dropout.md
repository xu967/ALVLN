# S1 Previous-Action Dropout 诊断训练启动

- 时间：2026-11-22 22:30
- 范围：`code/uav_rgb` 的 S1 训练器、测试、实验记录及 GPU 训练启动
- 结论：训练与验证完成；阶段 1 闭环门禁未通过

## 做了什么

- 在训练器增加 `--prev-action-dropout` 训练期参数，默认值为 `0`，训练 batch 内按概率以 `SAFE_NEUTRAL` 替代上一动作。验证和推理仍使用真实上一动作。
- 将该参数纳入随机种子控制、配置记录、续训继承与契约检查；checkpoint 升至 v9，并兼容读取 v2-v8。
- 更新对应的训练器、CLI 和 checkpoint 测试，并在数据盘记录本次实验输入哈希与单因素诊断计划。
- 在 RTX 2080 Ti 上启动 25 epoch 训练，固定原 R1 数据、seed 与超参数，仅设置 `--prev-action-dropout 0.2`。
- 将进程信息、日志、完成标记和预计时间写入 `/root/rivermind-data/uav_rgb/exp-s1-prev-action-dropout-20261122/`。

## 没做什么

- 尚未进行教师帧回放或两条冻结路线的闭环门禁。原因：当前 `uavrgb_infer` 与 `uavrgb::forward` 都调用 CUDA，仓库没有保留 CPU 推理入口；检查时 GPU 被 PID `44220` 的 `train.py pf_ra_base` 占用，因此没有启动新的 GPU 推理。
- 未将本次诊断作为论文结果或 stage 1 通过结论。原因：闭环门禁尚未通过。
- 未做超参数搜索或第二组实验。原因：本次只验证一个预先指定的单因素改动。
- 本次没有新增训练入口包装脚本。此前启动时保存过一个已退出 launcher 的旧 PID，已由训练进程自身写入的有效 PID 覆盖。

## 待确认

- 如果 teacher-frame replay 与双路线门禁通过，再决定是否修正 `augment=all` 的 RGB/depth 对齐问题后开展正式论文实验。

## 验证到哪一步

| 项 | 结果 |
| --- | --- |
| `cmake --build build/check -j` | 通过 |
| `ctest --test-dir build/check --output-on-failure` | 42/42 通过；之后 `test_train_cli` 因新增非法值用例再次通过 |
| `git diff --check` | 通过 |
| `nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv` | RTX 2080 Ti 可见，启动前 1 MiB 占用、0% 利用率 |
| 25 epoch GPU 训练 | `DONE` 为 `rc=0`；267,700 样本，208.9 秒，1,281.4 样本/秒 |
| 最佳 dropout checkpoint | epoch 3，dev macro-F1 `0.663187`；SHA256 `d37c944cdac4526f527616afc5cb31e788bd8036bc7395eafc9b66912e7528e4` |
| dropout=0 对照 | epoch 3 dev macro-F1 `0.667299`；本次 dropout 组低 `0.004112` |
| teacher-frame replay | 已在 GPU 0 完成 104 帧配对回放；帧加权 probability L1 控制 `0.7528`、dropout `0.3817` |

## 风险与遗留

- 此诊断保留旧配置的 `augment=all` 以隔离上一动作 dropout 因素，但已知 RGB shift 与 depth target 可能错位，因此不应用于正式论文结论。
- 验证集 macro-F1 未优于 dropout=0 对照，且最终 epoch 25 的验证指标回落；后续判断应使用 `ckpt_best.bin` 和固定帧配对回放，不能以最后一轮权重替代。

## 更新 2026-11-22 22:55 CST

### 做了什么

- 读取完成标记与训练产物，确认 `rc=0`、25 轮和 267,700 个样本。
- 记录最佳 epoch、末轮指标、对照差值以及 checkpoint SHA256 到数据盘实验记录。
- 核实回放输入为 104 张已保存教师帧，条件来自两条原始 `actions.jsonl`。

### 没做什么

- 未启动教师帧配对回放或闭环门禁。回放需要 CUDA，而检查时 GPU 0 被 PID `44220` 的 `train.py pf_ra_base` 占用；没有中断或争用该进程。
- 未据验证集结果宣称 dropout 有效；最佳 dev macro-F1 比 dropout=0 控制低 `0.004112`。

### 验证到哪一步

| 项 | 结果 |
| --- | --- |
| 训练完成标记 | `rc=0 completed_utc=2026-11-22T14:32:20Z` |
| 最佳 checkpoint | epoch 3，dev macro-F1 `0.663187` |
| 旧 R1 dropout=0 控制 | epoch 3，dev macro-F1 `0.667299` |
| checkpoint/config 摘要 | SHA256 已记录于数据盘 `experiment.md` |
| GPU 状态 | PID `44220` 正在运行 `train.py pf_ra_base`，约 6,132 MiB、47% 利用率 |

### 风险与遗留

- `augment=all` 有已知 RGB 平移与 depth target 未同步问题，本次仅可作诊断。
- 相同教师帧 replay 尚未验证 action-history 依赖是否下降，闭环门禁未运行。

## 更新 2026-11-23 03:53 CST

### 做了什么

- 按用户要求只绑定 GPU 0。启动前确认两张 RTX 2080 Ti 均空闲，GPU 1 未分配给本实验。
- 新增实验专用回放器 `replay_teacher_frames.py`，以与 `StudentPolicy` 一致的 Pillow bilinear resize 读取原有两条教师路线 104 帧，配对比较 dropout=0 和 dropout=0.2 checkpoint；每个输入同时使用真实前一执行动作和 `SAFE_NEUTRAL`。
- 在 GPU 0 完成回放。上一动作变化导致 argmax 改变从控制组 `81/104` 降至 dropout 组 `38/104`；按 104 帧加权的平均 probability L1 从 `0.7528` 降至 `0.3817`；专家动作匹配为 `69/104` 和 `68/104`。
- 启动原冻结双路线的三个学生臂，使用新 checkpoint 和独立输出目录，未触碰旧门禁产物。

### 没做什么

- 尚未读取闭环门禁最终指标。原因：三臂正在通过守护进程串行运行。
- 未重跑训练或教师基线。原因：训练已完成，教师基线 `2/2` 可复用，当前仅验证新的 dropout 权重。
- 未使用 GPU 1。原因：用户明确要求本次只跑第 0 卡。

### 验证到哪一步

| 项 | 结果 |
| --- | --- |
| GPU 预检 | GPU 0/1 均为 RTX 2080 Ti 且空闲 |
| 两份 checkpoint 加载 | 控制与 dropout v9 checkpoint 均成功，结构为 120x160、双帧、5 类、VLN 条件 15 维、8 类 depth aux |
| 104 帧配对回放 | 通过；详细输入指纹、计数与 per-route 输出在数据盘 `teacher_frame_replay.json` |
| 三臂双路线闭环 | 已启动；结果待 `gate-20261123/DONE` |

### 风险与遗留

- 教师帧回放观察到动作对上一动作输入的敏感度降低，但专家动作匹配略低，不能替代真实闭环成功率。
- checkpoint 在 dev macro-F1 上仍低于 dropout=0 控制 `0.004112`；本次闭环结果仍属于诊断。
- `augment=all` 的 RGB/depth 对齐问题仍限制正式论文使用。

### 门禁进程

- PID/PGID：`10085` / `10085`。
- 运行期间停止命令：`kill -- -10085`（当前进程已退出）。
- 日志与完成标记：数据盘 `exp-s1-prev-action-dropout-20261122/gate-20261123/run.log`、`DONE`。
- 启动时间：2026-11-23 03:54 CST；预计 03:59 CST 左右完成，基于旧三臂 385 秒中剔除 141 秒首编译并增加 15% 余量。
- 每臂指标写入对应输出目录的 `vln_eval.json`。

## 更新 2026-11-23 门禁完成

### 做了什么

- 读取 `DONE`、三个 `vln_eval.json`、逐集 `episodes.jsonl` 和逐步 `actions.jsonl`，核验三臂已正常结束。
- 确认 `subgoal_rc=0 direct_rc=0 subgoal_blind_rc=0`，结束时间 03:59:59 CST，总运行 311 秒。
- 对比各 arm 的两条路线动作和指标，并把阶段 1 结论写入 `docs/experiments/2026-11-21-vln-paper-plan.md`、`docs/results.md` 与数据盘实验记录。

### 没做什么

- 未重跑训练、教师臂或 dropout=0 闭环。原因：本次只核验治疗权重，原固定控制结果作为历史对照。
- 未使用 GPU 1；三臂启动环境仅暴露 GPU 0。
- 未独立解码六段新视频。原因：运行环境没有 `ffprobe`，但 episode 元数据和 MP4 文件均已生成。
- 未把诊断结果写为论文有效性结果。原因：三臂成功率均为 `0/2`，且每条路线均碰撞。

### 验证到哪一步

| 项 | 结果 |
| --- | --- |
| 门禁完成标记 | 三臂 rc 均为 0，`completed_utc=2026-11-22T19:59:59Z` |
| 每臂请求/失败 | `n=2`，`n_failed=0`；runner 无失败不代表任务成功 |
| 每臂 SR/OSR | `0/2` / `0/2` |
| 每臂碰撞/STOP | `2/2` / `0/2` |
| 每臂均值 NE / nDTW / SPL | `2.268 m` / `0.4244` / `0` |
| 逐步动作 | 每臂 34 步全为 `FORWARD_SLOW`；ti_0 第 24 步碰撞，ts_0 第 8 步碰撞 |
| 视频文件 | 六段 MP4 存在；`ffprobe` 不可用，未独立解码 |
| GPU 0 | 本实验只用 GPU 0，结束后空闲 |

### 结论与遗留

- 对比旧控制模型持续右转且从未前进，新 checkpoint 解除右转锁定，却在所有图像/局部目标设置下退化为持续前进并碰撞。
- teacher-frame replay 的上一动作敏感度改善没有转化为闭环成功。阶段 1 未通过，阶段 2、3 继续暂停。
- `augment=all` 的 RGB/depth 对齐风险未解决，训练权重只保留为诊断对照。

### 汇总指标口径更正

- 两条路线 probability L1 的简单等权平均为控制 `0.7543`、dropout `0.3803`；按所有 104 帧加权的总体均值为控制 `0.7528`、dropout `0.3817`。结果文档统一采用帧加权值。
