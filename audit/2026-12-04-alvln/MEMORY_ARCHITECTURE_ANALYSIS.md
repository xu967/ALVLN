# ALVLN 记忆架构与记忆假设分析（审计稿）

- 审计日期：2026-12-04
- 代码：`/root/claude-code-backup-20261028/code/uav_rgb`，HEAD `7073ea1`（main）
- 数据/实验：`/root/rivermind-data/uav_rgb`（v1/v2、memory ablation、task73）
- 约束：只读；不训练、不改权重；未占用共享 GPU；封存 test 未读取。
- 标注：**观察** = 文件/产物/实际运行可复核；**推断** = 由代码与产物推导、尚未直接验证。

## 0. 结论摘要

1. **DirectVLN 没有外部记忆、地图、帧堆叠或事件记忆；只有一个 1 层 256 维 GRU hidden**（`proto/direct_vln.py:205,275-310`）。
2. **训练时记忆只有 16 步**：clip_len=16、stride=8，每个 clip 从 `hidden=None`（全零）开始；模型从未在训练中见过超过 15 步的连续状态（`proto/train_direct_vln.py:56-58,314-347,516-553`）。
3. **验证也按 16 帧 chunk 清零**，不是整集延续；`val_metrics.json` 的 note 与代码/`evaluation.hidden_reset_per_chunk=true` 矛盾（`proto/train_direct_vln.py:465-513,1042-1063`）。
4. **闭环推理是整集 carry**：`DirectDinoEpisodePolicy` 构造时 `adapter.reset()` 一次，之后每步把 `out["hidden"]` 写回，整集不再 reset（`sim/3dgs/run_vln.py:112-126`；`proto/direct_dino_adapter.py:44-47,69-85`）。
5. **memory ablation 确实改变了记忆，也改变了输出**：reset16 vs carry_episode 在 step 0–15 完全一致，step≥16 后 60/1,019 帧动作 argmax 改变；净 +28 正确帧（543→571），但 STOP 仍 0/13，误报 2→6。carry 是推理时的状态干预，不是训练消融（`exp-memory-ablation.../evaluate_memory_ablation.py:79-104`）。
6. **task73 的 75 步失败不是“记忆跨 75 步才出现的振荡”**：GPU replay 中 carry 复现实际 75/75；reset16 仍 71/75、reset_each 仍 65/75，三种模式 FORWARD 都是 0；同帧换“Go forward”文本也仍是 0 FORWARD。本轮 CPU replay 独立复现同一模式：carry 73/75、reset16 70/75、reset_each 65/75，三种模式 FORWARD/SAFE 仍为 0。记忆 reset 不是该集左右振荡的必要条件（`audit-.../STATISTICS/task73_memory_replay.json`；`task73_language_replay.json`；`STATISTICS/task73_cpu_replay.json`）。
7. **543 vs 历史 544 的边界已定位到混淆矩阵的一个单元格**：gold=YAW_RIGHT 的 1 帧，历史预测 YAW_RIGHT（正确），本次 reset16 预测 FORWARD（错误）；其余 14 个混淆矩阵单元格完全相同。不是数据/分母变化（见 §5）。
8. **对“记忆不足”假设**：有弱支持（carry 在已选择 val 上 +28 帧、task73 carry 比 reset16 高 4 帧），但**不足以解释 STOP 失败和闭环动作塌缩**；reset_each 仍不前进、STOP 仍不触发，说明还有更强的动作先验/分布偏移/目标证据问题。

## 1. 记忆模块的静态结构

| 项 | 事实 | 证据 |
| --- | --- | --- |
| 模块 | `nn.GRU(model_dim=256, temporal_hidden=256, batch_first=True)`，1 层 | `proto/direct_vln.py:205`；config `temporal_hidden=256` `:87` |
| hidden 形状 | `[1,B,256]`，float32 | `direct_vln.py:256-265` |
| 初态 | `hidden=None` -> `torch.zeros(1,B,256)` | `direct_vln.py:256-259` |
| reset API | `reset_hidden(batch_size, device)` 返回零状态 | `direct_vln.py:267-272` |
| 输入 | 每帧融合向量 `[B,T,256]` | `direct_vln.py:295-299` |
| 输出 | `temporal [B,T,256]`、`hidden_out [1,B,256]` | `direct_vln.py:299-309` |
| 外部记忆 | 无：没有 key-value memory、map、frame stack、episode buffer、event memory | 静态检查 `direct_vln.py` 全文 |
| 上一动作 | 不是输入；没有 `prev_action` 嵌入 | `direct_vln.py:275` 参数表；`train_direct_vln.py` 无 prev_action |
| 事件/分段 | 没有学习到的 reset gate 或事件边界；reset 完全由外部调用决定 | `direct_vln.py` 无 reset 逻辑；reset 只在训练/评估/适配器外部 |

**注意**：语言编码器本身也是 GRU（双向），但它的 hidden 不跨时间步保存；每个 forward 重新编码指令。它不是记忆（`direct_vln.py:126-138`）。

## 2. 训练时的记忆：16 帧 clip，零初态

- `CLIP_LEN=16`、`CLIP_STRIDE=8`、`BATCH_CLIPS=8`（`train_direct_vln.py:56-58`）。
- `build_clip_index`：长度 ≤16 的 episode 只有一个 start=0；更长 episode 从 0 开始每 8 帧一个窗口，并补最后一个 `length-clip_len` 窗口，确保尾部 STOP 正例被采到（`train_direct_vln.py:314-326`）。
- `collate_clips`：对每个窗口取 `indices=[min(start+offset,length-1)]`；短集/尾部重复最后一帧；`valid=[start+offset<length]`（`train_direct_vln.py:329-347`）。
- `model(batch["frames"], batch["tokens"])` 没有传 hidden，因此**每个 clip 的 GRU 从零开始**（`train_direct_vln.py:529-531`）。
- `loss_parts` 只对 `valid` 帧计算 loss/accuracy；重复的补齐帧不进入 loss（`train_direct_vln.py:350-371`）。
- 采样器每个 epoch 打乱 947 个 clip；119 steps/epoch；每 epoch 实际计入 15,146 帧（947×16=15,152，减去短集 6 个补齐帧）——`run.log` epoch 记录。
- 同一帧可能出现在相邻两个重叠 clip 中，但两个 clip 的 GRU 状态都从零开始；模型没有“跨 clip 状态”训练（`train_direct_vln.py:314-326,516-553`）。
- 训练时没有 BPTT 跨 clip；梯度只在一个 16 步窗口内回传（`train_direct_vln.py:531-535`）。
- 训练时也没有显式 reset 事件；reset 是采样器结构性行为，不是模型学到的。

**推断**：模型最多学会“在 0–15 步窗口内使用状态”，没有学会“状态延续到第 16 步之后仍可信”。这与闭环整集 carry 的分布不一致。

## 3. 验证时的记忆：16 帧 chunk，零初态

- `evaluate()` 把每个 episode 切成 `range(0,len,clip_len)` 的不重叠 chunk；每个 chunk 调 `model(frames,tokens)`，hidden=None（`train_direct_vln.py:465-513`）。
- 每个 chunk 内用 `indices=[min(start+step,length-1)]`、`valid[position,:valid_len]=True`；指标只取 valid 帧；每帧只算一次（`train_direct_vln.py:482-499`）。
- 15 集 / 1,019 帧 -> 72 个 chunk；`evaluation.hidden_reset_per_chunk=true`，`frames_counted_once=true`（v1/v2 `val_metrics.json`）。
- 但 `evaluate` 的 docstring 写“每个 clip 的 GRU 清零”，训练脚本开头写“验证按 episode 顺序整段跑（GRU 状态在 episode 内延续、开头清零）”，`val_metrics.json` note 写“episode 内 GRU 延续”（`train_direct_vln.py:16-17,469-473,1042-1063`）。
- **以代码为准**：验证是 chunk 级 reset，不是 episode 级 carry。任何引用“验证时 GRU 在 episode 内延续”的说法都与实现不符。

**影响**：v1/v2 的 1,019 帧指标是“短窗口单步诊断”，不是长程记忆指标。memory ablation 的 reset16 才是与验证协议一致的复现；carry_episode 是额外的推理干预。

## 4. 推理时的记忆：整集 carry

- `DirectDinoAdapter.__init__` 调 `self.reset()`；`reset()` 把 `self.hidden=None`（`proto/direct_dino_adapter.py:42-47`）。
- `DirectDinoEpisodePolicy.__init__` 再次 `self.adapter.reset()`；每个 episode 构造一次（`sim/3dgs/run_vln.py:115-119`）。
- 每步 `adapter.step(rgb,instruction)`：`hidden_in=self.hidden`；`model.act(rgb,token_ids,hidden_in)`；成功后 `self.hidden=out["hidden"]`（`direct_dino_adapter.py:69-85`）。
- `model.act` 单帧 forward（`frames` 3 维 -> `[1,1,3,640,640]`），`hidden=None` 时为全零，之后返回 `hidden_out`（`direct_vln.py:219-238,312-330`）。
- 没有按 16 步、事件、STOP、碰撞或指令阶段 reset；只有新 episode 的 `reset()`。
- task73 是单集进程，因此整个 75 步只 reset 一次（`sim/3dgs/run_vln.py:624-625,1019-1032`；`collect_3dgs.py:519-580`）。
- 推理每次只喂当前帧，不喂历史帧堆叠；历史只在 GRU hidden 中（`direct_dino_adapter.py:57-73`）。

**与训练的不一致（观察）**：训练状态长度 ≤15 步；推理可以到 75 步。carry 到第 16 步之后的状态是训练分布外（OOD）。因此 memory ablation 的 carry 臂即使指标更高，也不能直接证明“训练更多记忆会更好”；它测的是一个未训练过的推理状态。

## 5. memory ablation：reset16 vs carry_episode

### 5.1 实验协议

来源：`/root/rivermind-data/uav_rgb/exp-memory-ablation-v1-best-20261204-182700/`。

| 项 | 值 | 证据 |
| --- | --- | --- |
| 类型 | 冻结 v1 的离线评估，`no_training=true` | `config.json:80-81` |
| checkpoint | v1 best.pt `0cea7cf67e32b0f99e632964e0e05509944c6ea08ffe947a18f04190ffa705a0` | `config.json:78-79`；`results.json` |
| 数据 | `t5-640-batch.../collect_val`，15 集 / 1,019 帧 | `config.json:70-71`；脚本 51-52 行 |
| 两臂 | `reset16`, `carry_episode` | `config.json:72-73` |
| 视觉 | 冻结 DINO 特征每帧只算一次，按 episode 顺序缓存；两臂共享；无 padding/future/episode mixing | `config.json:74`；脚本 63-77 行 |
| 阈值 | STOP 0.5；未拟合阈值 | `config.json:76-77` |
| 设备 | RTX 4080 SUPER，31.7 s | `config.json:80-81`；`results.json` |
| 代码 | `source_git_head=1c9233a...`，dirty=true | `config.json:5-6` |

实现差异（脚本 88-96 行）：

```python
if mode == 'reset16':
    for st in range(0, len(ep), 16):
        h = model.reset_hidden(1, device)
        out, h = model.temporal(fused[:, st:st+16], h)
        temporal_parts.append(out)
else:  # carry_episode
    temporal, _ = model.temporal(fused, model.reset_hidden(1, device))
```

- `reset16`：每个 episode 内每 16 帧清零一次；与训练/验证的 chunk 协议一致。
- `carry_episode`：每个 episode 只在开头清零；episode 之间仍会重置（外层循环每集重新 `reset_hidden`）。名字里的 “episode” 指“跨 16 帧 chunk 直到 episode 结束”，不是“跨 episode 不重置”。
- 两者使用同一份冻结视觉特征、同一文本编码、同一 checkpoint；唯一变量是 GRU 状态是否在 16 帧边界重置。

### 5.2 是否真的改变了记忆

**是。观察：**

- step 0–15 共 238 帧（15 集中前 16 帧；其中一集只有 14 帧）两臂的动作 argmax 完全相同，STOP 分数逐位相同。
- 第一处差异恰好出现在 **step 16**（所有长度 ≥17 的 episode）；这是 reset16 第一次清零的位置。
- 1,019 帧中 **60 帧动作 argmax 改变**（5.89%）；**753/1,019 帧 STOP 分数逐位改变**（浮点比较），平均 |Δ| 0.00519，最大 0.2296。
- 动作翻转方向：`(3→1)` 28 帧、`(3→2)` 13、`(2→1)` 7、`(1→2)` 5、`(0→1)` 4、`(1→3)` 2、`(2→3)` 1。
- 60 个翻转中：carry 从错变对 35 帧，从对变错 7 帧，两臂都错但换类 18 帧；净 +28 正确帧（571−543）。
- 这证明“记忆改变”不是实现空转；它确实改变了后续帧的输出。

### 5.3 动作与 STOP 指标

| 臂 | 正确帧 / 分母 | accuracy | 4 类 macro-F1 | STOP TP/FN（正例 13） | STOP FP/TN（负例 1,006） | STOP AUC | STOP AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reset16 | 543/1,019 | 0.5328754 | 0.3685450 | 0/13 | 2/1,006 | 0.7228934 | 0.060999 |
| carry_episode | 571/1,019 | 0.5603533 | 0.3888863 | 0/13 | 6/1,006 | 0.7300046 | 0.052241 |

来源：`results.json`；本轮从 `per_step.csv` 复核。

**STOP 是否受影响？**

- 阈值 0.5 下：两臂 TP 都是 0/13，FN 都是 13/13；recall 都是 0。carry 没有救回任何应停样本。
- 误报：FP 从 2/1,006 增到 6/1,006；TN 从 1,004 降到 1,000。
- 正例上的 STOP 分数：reset16 最大 0.4111，carry 最大 0.4378，都低于 0.5；中位数 0.0280→0.0307，只有轻微上移。
- 13 个验证 STOP 正例的 `gold_action` 全部是 SAFE_NEUTRAL（0）；`per_step.csv` 中正例与 SAFE 动作完全重合。这说明验证集里的 STOP 标签与“这一帧不动”强耦合，STOP 头可能学到的是 SAFE/末帧先验，而不是目标到达证据（推断；需要独立 STOP 诊断集验证）。
- AUC 0.7229→0.7300（+0.0071），但 AP（grouped ties）0.0610→0.0522（−0.0088）；正例排名没有整体变好，反而平均精度略降。
- **结论（观察）**：carry 改变了 STOP 的连续分数（753 帧），但没有改变阈值决策中的 TP/FN；它把少数负例推过 0.5，增加了 4 个误报。没有证据表明“记忆不足”是 STOP 失败的主因。

### 5.4 543 vs 历史 544 的差异边界

**观察（由两个混淆矩阵逐格比较）**：

- v1 历史 `val_metrics.json` 的 4×4 混淆矩阵最后一行（gold=YAW_RIGHT）是 `[1, 56, 33, 57]`，正确数 544。
- 本次 memory reset16 的最后一行是 `[1, 57, 33, 56]`，正确数 543。
- 其余 14 个单元格完全相同；唯一的差别是 **1 帧 gold=YAW_RIGHT**：历史预测 YAW_RIGHT（正确），本次 reset16 预测 FORWARD（错误）。
- 因此 544→543 的差异边界是一个 **YAW_RIGHT vs FORWARD 的边界帧**，不是数据条数、分母、split 或 checkpoint 变化。

**一致性核对（观察）**：

- checkpoint SHA 相同：`0cea7cf6...`（v1 `val_metrics.json` 与 memory `config.json`）。
- DINO SHA 相同：`73cec8be...`。
- 数据根相同：`t5-640-batch-20261204-0205/collect_val`；15 集/1,019 帧。
- episode 顺序相同：memory `config.json:ordered_episodes` 与 v1 `scan_episodes` 的排序一致。
- 因此不是“换了数据/权重/分母”；差异只能来自评估实现或数值路径。

**候选原因（推断，未验证）**：

1. v1 `evaluate()` 一次 batch 8 个 clip（128 帧）走 `model.forward`，DINO batch=128；memory 脚本按 4 帧一批缓存 DINO，再按 episode 做 fusion/temporal。bf16 在不同 batch/GEMM 形状下可能产生微小数值差。
2. v1 训练进程设置 `torch.backends.cudnn.deterministic=True`、`benchmark=False`（`train_direct_vln.py:916-917`）；memory 脚本没有设置。DINO 的 patch embedding 是 conv，kernel 选择可能不同。
3. memory 脚本是独立重实现，不是调用 v1 的 `evaluate()`；虽然协议等价，但代码路径不同。
4. 该帧本身可能是近似 tie；没有历史逐帧 logits，无法确认边界余量。

**未知**：具体是哪一帧、该帧的历史 logits、以及上述哪个因素导致翻转。现有产物只有汇总混淆矩阵，无法定位单帧身份；不能把 543 vs 544 解释为“记忆改变”或“数据错位”。

## 6. task73 75 步：GRU 是否延续、是否 reset、图像是否过期

### 6.1 代码路径（观察）

- `DirectDinoEpisodePolicy` 构造时 `adapter.reset()` 一次；之后每步 `adapter.step` 内部把 `hidden` 写回（`run_vln.py:115-126`；`direct_dino_adapter.py:69-85`）。
- `run_episode` 每步先渲染当前 RGB，再调用 `policy(rgb, depth, dyn)`；direct 策略忽略 depth/state（`collect_3dgs.py:519-530`；`run_vln.py:121-126`）。
- 没有 16 步 reset；没有事件 reset；没有 STOP/collision reset（本集也没有 STOP/碰撞）。
- 因此**代码上 GRU 每步延续，整集只 reset 一次**。

### 6.2 产物（观察）

- task73 有 75 个 `rgb_%05d.png`，75 条 `actions.jsonl`，75 条 `direct_dino_trace.jsonl`；步号 0–74。
- 75 张 PNG 的 SHA-256 全部不同；`rgb_ts` 从 0 到 37.0 s 单调递增；每步 `render_ms`/`infer_ms` 都有记录；每步 `rgb_ok=true`。
- 动作：YAW_LEFT 38/75，YAW_RIGHT 37/75，FORWARD 0/75，SAFE 0/75；切换 40 次；总位移 0.5485 m；速度最大 0.0555 m/s；无碰撞、无 STOP。
- 推理延迟：step0 678.4 ms（冷启动），其余中位数 22.4 ms、最大 24.9 ms；渲染 step0 1,275.7 ms，其余约 3–4 ms。
- **图像没有过期**：每步都重新渲染并写入新文件，策略调用发生在渲染之后；没有复用上一帧。  
- **注意**：task73 的 `direct_dino_trace.jsonl` 字段与预修复快照的结果级 trace 一致（`step/kind/action_name/action_code/stop_requested/latency_ms/reason`），不含 hidden 统计；它本身不能逐帧证明 hidden 连续（见 `TRAINING_HISTORY.md` §6）。hidden 连续性由代码路径 + carry replay 75/75 匹配实际动作共同支持。

### 6.3 memory replay（GPU 产物，主 Agent 实际运行）

来源：`/root/claude-code-backup-20261028/audit-2026-12-04-alvln/scripts/replay_task73_memory.py`，结果 `.../STATISTICS/task73_memory_replay.json`。脚本用 v1 checkpoint、task73 的 75 张保存帧，比较三种模式：

| 模式 | 定义 | 动作匹配实际 | 动作计数 | 切换次数 | STOP max | hidden norm first/last |
| --- | --- | ---: | --- | ---: | ---: | --- |
| carry | 整集延续 hidden（实际闭环） | **75/75** | LEFT 38 / RIGHT 37 / FWD 0 / SAFE 0 | 40 | 0.03013 | 8.426 / 9.966 |
| reset16 | 每 16 步清零（训练/验证协议） | 71/75 | LEFT 34 / RIGHT 41 / FWD 0 / SAFE 0 | 34 | 0.05908 | 8.426 / 9.816 |
| reset_each | 每帧清零 | 65/75 | LEFT 28 / RIGHT 47 / FWD 0 / SAFE 0 | 28 | 0.05908 | 8.426 / 6.936 |

**观察**：

- carry 与实际闭环动作 75/75 完全一致，说明该离线 replay 复现了闭环策略（至少 argmax 一致）。
- reset16 与 carry 只在 4 个 step 上动作不同（17、23、33、50）；reset_each 与 carry 在 10 个 step 上不同。三种模式都没有 FORWARD/SAFE。
- 三种模式的 hidden norm 不同（carry 末 9.97；reset16 末 9.82；reset_each 末 6.94），证明 reset 确实改变了记忆状态，但没有改变“只转不走”的定性行为。
- 逐帧看，前 16 步三种模式动作完全相同且动作序列是 `RIGHT, LEFT, LEFT, LEFT, RIGHT, RIGHT, ...` 的左右交替；第 16 步 reset16 的 logits 与 carry 不同，但 argmax 直到第 17 步才分叉。

**结论（观察 + 有限推断）**：在该单集上，长期 carry 不是左右振荡的必要条件；每帧清零仍然只输出左右转；记忆 reset 不能解释“零前进、零 STOP”。

### 6.4 语言 replay（GPU 产物）

来源：`.../STATISTICS/task73_language_replay.json`；同一 75 帧、同一 carry 策略、5 种指令：

| 文本 | 动作计数 | 切换 | STOP max |
| --- | --- | ---: | ---: |
| original（书架取书） | LEFT 38 / RIGHT 37 | 40 | 0.0301 |
| `Go forward along the corridor.` | LEFT 30 / RIGHT 45 | 28 | 0.0317 |
| `Turn left and move forward.` | LEFT 3 / RIGHT 72 | 4 | 0.0514 |
| `Turn right and move forward.` | LEFT 0 / RIGHT 75 | 0 | 0.0886 |
| `You have arrived. Stop now.` | LEFT 0 / RIGHT 75 | 0 | 0.1620 |

**观察**：文本确实改变输出（右转文本把动作推成 75/75 右转），但五种文本下 FORWARD 都是 0；STOP 文本的 stop_max 只有 0.162，远低于 0.5。  
**推断**：语言通路不是完全无效，但在该帧序列上无法把动作头推向 FORWARD，也无法触发 STOP；这更像是动作头/视觉融合的偏置或训练分布问题，而不是“记忆跨步不足”。

### 6.5 CPU 独立 replay（本轮实际运行，已完成）

- 脚本：`/root/claude-code-backup-20261028/audit-2026-12-04-alvln/scripts/cpu_task73_replay.py`；CPU float32 DINO；75 帧 × 3 模式；耗时 261.15 s；`CUDA_VISIBLE_DEVICES=""`，不占 GPU。
- 结果：`/root/claude-code-backup-20261028/audit-2026-12-04-alvln/STATISTICS/task73_cpu_replay.json`。

| 模式 | 匹配实际 | 动作计数 | 切换 | STOP max | hidden norm 末 |
| --- | ---: | --- | ---: | ---: | ---: |
| carry | 73/75 | LEFT 36 / RIGHT 39 / FWD 0 / SAFE 0 | 38 | 0.03098 | 9.951 |
| reset16 | 70/75 | LEFT 33 / RIGHT 42 / FWD 0 / SAFE 0 | 34 | 0.06097 | 9.800 |
| reset_each | 65/75 | LEFT 28 / RIGHT 47 / FWD 0 / SAFE 0 | 28 | 0.06097 | 6.901 |

**观察**：CPU float32 与 GPU bf16 数值不同（carry 匹配 73/75 vs GPU 75/75），但**定性结论完全一致**：三种模式都没有 FORWARD/SAFE；reset16/reset_each 的匹配数低于 carry；reset_each 的切换数最低（28）但仍持续左右转。  
**边界**：CPU replay 只核对定性结论与 reset 行为，不能替代 GPU 全量指标；它也不是独立路线/多集闭环。

另外，3 帧小样本核验（`MODEL_INPUT_ANALYSIS.md` §10）中，CPU 与 GPU 的 step0-2 动作一致；carry 与 reset 的 hidden 形状、动作、logits 差异均符合预期。

## 7. train / eval / inference 的记忆口径对照

| 阶段 | 状态长度 | reset 规则 | 代码 | 指标含义 |
| --- | --- | --- | --- | --- |
| 训练 | 16 帧 | 每个 clip `hidden=None` | `train_direct_vln.py:529-531` | 短窗口拟合 |
| 验证 | 16 帧 | 每个不重叠 chunk `hidden=None` | `train_direct_vln.py:465-513` | 短窗口单步诊断 |
| memory reset16 | 16 帧 | 每个 chunk `reset_hidden` | `evaluate_memory_ablation.py:88-94` | 与验证协议一致的离线复现 |
| memory carry | 整集 | 每集开头一次 | `evaluate_memory_ablation.py:95-96` | 推理时状态干预（OOD） |
| 闭环 direct_dino | 整集 | 每集一次 `adapter.reset()` | `run_vln.py:115-126`；`direct_dino_adapter.py:69-85` | 实际飞行策略 |
| task73 replay carry | 75 步 | 开头一次 | `replay_task73_memory.py` | 复现闭环 |
| task73 replay reset16 | 16 步 | 每 16 步 | 同上 | 训练/验证协议 |
| task73 replay reset_each | 1 步 | 每帧 | 同上 | 无记忆基线 |

**关键结论**：训练和验证是 reset16，实际闭环是 carry；memory ablation 的 carry 不是训练消融，而是把一个 reset16 训练的模型放到长 carry 状态评测。因此：

- carry 指标更高不代表“训练时应加长记忆”；
- carry 指标更低也不代表“记忆有害”；
- 若要判断记忆是否不足，必须做**训练时**状态长度对照（例如 clip 32/64、跨 chunk carry、BPTT 截断），而不是只做推理时 reset/carry。

## 8. 对“记忆不足”假设的证据清单

### 8.1 支持

1. **carry 在已选择 val 上净 +28 正确帧**：543→571（+2.75 pp），macro-F1 +0.02034；说明长状态含有对动作预测有用的信息（`results.json`）。
2. **task73 carry 比 reset16 更接近实际闭环**：75/75 vs 71/75；说明实际运行确实在使用跨步状态（`task73_memory_replay.json`）。
3. **训练只覆盖 16 步**：模型没有在训练中见过更长状态；如果任务需要更长历史，当前训练配方不会教它使用（`train_direct_vln.py:56-58,314-326`）。
4. **没有上一动作/事件记忆**：模型只能靠 GRU 隐式携带历史；闭环中左右振荡可能部分来自缺少显式动作历史（静态结构，`direct_vln.py:205,275`）。

### 8.2 反驳/削弱

1. **reset_each 仍然零前进**：每帧清零（完全无记忆）时 task73 仍 65/75 匹配实际、FORWARD 0/75；说明左右振荡不需要记忆（`task73_memory_replay.json`）。
2. **reset16 仍然零前进**：按训练协议每 16 步清零，仍 FORWARD 0/75；记忆长度不是该集动作塌缩的必要条件。
3. **STOP 失败与记忆无关**：memory ablation 两臂 TP 都是 0/13；carry 只增加误报；语言 “Stop now” 的 stop_max 0.162；STOP 头没有因为长记忆而被救回（`results.json`；`task73_language_replay.json`）。
4. **图像不 stale、没有 reset 异常**：task73 每步新帧、hidden 连续；失败不是“忘了”或“看了旧图”（§6.2）。
5. **carry 是 OOD 状态**：模型训练时状态最多 15 步；carry 到 75 步的 hidden 分布没有训练保证，carry 的 +28 不能直接外推为“更长记忆更好”（§7）。
6. **val 选择偏差**：memory 的 +28 来自参与 v1 模型选择的 15 集；不是独立泛化（`config.json`；worklog 第 45 行）。

### 8.3 平衡结论

**观察支持的版本**：记忆/状态在短窗口内确实影响动作，carry 能在已选择 val 上改善帧级动作准确率；但“记忆不足”不是 STOP 失败或 task73 左右振荡的充分解释。  
**不能被当前证据支持的版本**：“只要把 GRU 状态延长/加记忆，就能解决停得准和闭环前进”。当前数据反而显示：无记忆（reset_each）仍然不前进，长记忆（carry）也不产生 STOP。  
**最大未知**：在**训练时**加入更长状态/BPTT 后，动作分布和 STOP 是否会改变；这需要新的训练对照，不能用现有冻结模型推断。

## 9. task73 元数据：`tr_1/0` vs `tr_1/1`（不是数据错位）

**观察**：

- 本地 task73 目录/`episodes.jsonl` key：`sage3d_839992/tr_1/0`，route_index=0，instruction_index=0；文本是书架取书指令（`task73.../episode/episodes.jsonl`；`episode_manifest.json`）。
- fixture proof 的 canonical source：`source_route_index=5`、`source_route_name=tr_1`、`source_instruction_index=1`、`episode_key=sage3d_839992/tr_1/1`；源场景/源 manifest 的 SHA 都写入 proof 并在 `validate_direct_dino_fixture` 中校验（`exp-m3-retrain.../collect_val/direct-dino-fixtures/task65-tr1-canonical-20261204-1643.scene.json`；`proto/direct_dino_route.py:42-158`）。
- 独立核对源场景 `/root/rivermind-data/uav_rgb/3dgs-scenes/sage3d_839992/scene.json`：route 5 的 name=`tr_1`、max_steps=75、spawn/waypoint 与 fixture 相同；其 instructions[1] 文本正是书架取书指令；源场景 SHA-256=`ce2e6791c53998b88b77fad7ff2020cfba7cca3783ce8cfd30147c276e78364e`，与 proof 一致。
- WORKLOG 明确写：canonical `tr_1/1`（route 5/instruction 1）被 remap 到 isolated pool 的 0/0（`task73.../WORKLOG.md` 第 3 行；总 worklog 第 51 行）。

**解释（推断，proof 支撑）**：

1. SAGE 源场景里这条路线是 route 5、instruction 1，源 episode key `tr_1/1`；
2. 隔离 fixture 只保留这一条 route/instruction，本地重新编号为 route 0/instruction 0，因此目录 `tr_1_0`、本地 key `tr_1/0`；
3. fixture 构建/校验时保留 source indices 和 hashes，并核对 instruction 文本、spawn、waypoint、max_steps、collision 配置与源一致（`direct_dino_route.py:111-157`）。

**结论**：`tr_1/0` 是 fixture 本地 key，`tr_1/1` 是 canonical source key；两者指向同一条路线/同一条指令，不是两个样本，也不是数据错位。下游 join 必须使用 fixture proof 的 source indices，不能直接拿目录名/本地 key 去源数据里找同名 episode。

## 10. 候选研究点（有证据，未实施）

### 10.1 记忆模块（训练时状态长度对照）

**证据**：训练 reset16、推理 carry；carry 在已选择 val 上 +28 帧，但 task73 reset_each 仍不前进。  
**候选**：训练时使用更长的截断 BPTT（如 clip 32/64，或跨 chunk carry + stop-gradient），并在独立路线做 reset16/carry/reset_each 三臂闭环。  
**依赖**：需要重训（当前约束不允许）；需要独立 val/holdout，避免再用 839992 选择；需要固定 DINO 和相同数据。  
**验证**：预注册分母（集数、种子、每集步数）；报告 action acc/macro-F1、STOP recall/FP、闭环 SR/OSR/SPL、每米切换、FORWARD 比例、碰撞；三臂配对同种子。

### 10.2 事件/历史窗口（显式动作历史）

**证据**：模型没有上一动作输入；task73 75 步 40 次切换、零前进；train 数据 FORWARD 70%，但闭环只输出左右转。  
**候选**：加入上一动作 embedding、短动作历史（如最近 2–4 个动作）或动作迟滞/切换惩罚；与 GRU carry 解耦做消融。  
**依赖**：不改动作表；先在离线数据上验证可学性，再做闭环；需要防止用 GT 动作（推理时只能用预测的上一动作）。  
**验证**：同路线多集闭环，比较切换率、FORWARD 比例、SR/SPL、STOP；检查是否只是“平滑”而非真正前进。

### 10.3 训练策略（闭环分布/DAgger）

**证据**：训练帧全部来自教师轨迹，推理帧来自学生执行；没有 DAgger；v1/v2 离线 acc 53%/67%，闭环 task73 失败。  
**候选**：在仿真中对 DirectVLN 做 DAgger/on-policy 纠正，或加入学生状态的回放；先小规模验证分布偏移是否是主因。  
**依赖**：需要仿真闭环采集、教师动作标签、GPU 训练；不能用 sealed test；需要固定路线划分。  
**验证**：训练前后同一组独立路线闭环；比较离线 val 与闭环 SR 的相关性；报告失败分类。

### 10.4 STOP 证据与校准（不是纯记忆）

**证据**：STOP 正例 59/7,922 训练、13/1,019 验证；pos_weight 133；v1/v2 TP 0/13；memory 两臂 TP 0/13；task73 stop_max 0.030；stop 文本 0.162；另有审计显示 13 个 STOP 正例中 5 个目标 bbox 在 FOV 内 0 点（`STATISTICS/stop_goal_visibility.json`，来源为另一审计）。  
**候选**：STOP 正例重采样/独立 STOP 数据、目标可见性/进度辅助信号（仅 RGB 可得的）、阈值校准、事件式 STOP 标签；不要直接把“记忆”当 STOP 修复。  
**依赖**：需要独立 STOP 诊断集和阈值校准集；不能在同一 13 个正例上既调阈值又报指标。  
**验证**：报告 TP/FN/FP/TN、recall、precision、AUC/AP、按目标可见性分层；闭环停率与误停率。

### 10.5 评估协议（记忆结论的前提）

**证据**：v1/v2/memory/task73 共用参与选择的 val；memory carry 是推理干预；验证文档与实现矛盾。  
**候选**：预注册独立路线集；固定 reset16/carry/reset_each 三臂；所有数字带分母；记忆结论必须来自训练时对照或独立闭环。  
**依赖**：先冻结路线与种子，再跑；不与 sealed test 混用。  
**验证**：配对种子、置信区间/种子范围；报告选择偏差。

## 11. 最大未知

1. **543 vs 544 的具体帧**及翻转原因（数值路径 vs 代码版本）；现有产物没有历史逐帧 logits。
2. **v1 trainer 源码 `1d961b...`** 未保存，v1/v2 代码差异不可逐行核对。
3. **训练时加长记忆是否有效**：当前只有推理时 reset/carry 对照，没有训练时状态长度对照。
4. **task73 的单集结论能否推广**：n=1、路线参与过模型选择；没有多集闭环分母。
5. **STOP 失败的主因**：标签稀疏、目标不可见、语言/视觉融合、动作先验，四者未分离。
6. **闭环动作塌缩的机制**：为什么训练数据 70% FORWARD，闭环却只输出左右转；是分布偏移、动作头偏置、视觉融合还是缺少动作历史。
7. **图像管线差异**：训练是 320x240 源轨迹重渲染到 640；推理是 3DGS 在线 640 渲染；像素级差异对策略的影响未量化。
