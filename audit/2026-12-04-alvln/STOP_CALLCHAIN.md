# STOP 调用链（源码级）

只读审计。所有行号基于 `/root/claude-code-backup-20261028/code/uav_rgb` 当前工作区（git HEAD 附近，v1/v2 训练时记录 `dirty_worktree=true`）。本文件区分两条栈：

- **A. T05 direct-DINO（v1/v2、task73 实际使用）**：PyTorch，RGB + 指令 + GRU hidden，独立 STOP sigmoid。
- **B. C++ 主线（preprocess + src/，本次未训练/未评测）**：aux sidecar `stop_target`，可选 15 维 nav 条件（含 `near_goal`），验证集选阈值。两条栈的 STOP 可观测性不同，不能混为一谈。

---

## 0. 动作与 STOP 的类型定义

`proto/direct_vln.py:37`、`proto/direct_dino_adapter.py:11`、`sim/3dgs/planner.py:20`：

```python
ACTION_NAMES = ("SAFE_NEUTRAL", "FORWARD_SLOW", "YAW_LEFT", "YAW_RIGHT")
```

STOP 不是第 5 个 softmax 类：

- `proto/direct_vln.py:207-208`：`action_head = Linear(..., 4)`，`stop_head = Linear(..., 1)`。
- `proto/direct_vln.py:17-18` 注释：STOP 与 SAFE_NEUTRAL 不互斥；STOP 是任务完成意图，SAFE 是这一帧不动。
- 闭环终止只认 `stop_requested`，SAFE 本身不终止（显式 STOP 模式）。

C++ 侧同样把 STOP 作为第 5 维独立 logit：`src/include/uavrgb/vln_head.hpp:16` `kActionStopClasses = 5`；前 4 维仍是机动动作。

**STOP 实现变体（同一仓库内，不要混用）**

| 策略/入口 | STOP 判据 | 是否使用 pose/waypoint | 本审计是否涉及 |
|---|---|---|---|
| `planner.OccAstarTeacher`（`sim/3dgs/planner.py:425`） | xy 距 waypoint <= stop_radius | ✅ 特权坐标 | ✅ 生成 640 标签 |
| `reactive.ReactiveGoalPolicy`（`sim/3dgs/reactive.py:177-180`） | `near_goal==1` 且前向深度 <= stop_depth；`del state` 不读真值位姿 | 通过 goal_fn/深度间接 | ❌ 未用于 v1/v2 |
| `StudentAdapter`（`sim/3dgs/collect_3dgs.py:257-262`） | 模型 `last_stop_requested`；有 grounder 时用 `goal_fn.confirmed_target` | 视 grounder 而定 | ❌ 未用于 v1/v2 |
| `DirectPolicy`（direct VLM，`sim/3dgs/direct_policy.py:138-193`） | LLM 直接输出 `{"kind":"task_stop"}`；`_parse` 只接受固定 JSON | ❌ 最多 4 帧 RGB + 指令 | ❌ 本次未跑 |
| `direct_action_worker.py`（VLM 子进程） | SYSTEM prompt 要求“Only if the instruction is complete, output task_stop”；serve 后发 stop_receipt | ❌ 只看图像+指令 | ❌ 本次未跑 |
| `DirectDinoEpisodePolicy`（`sim/3dgs/run_vln.py:112-126`） | 模型 `stop_prob>=0.5` | ❌ 只看 RGB+指令+hidden | ✅ v1/v2/task73 |
| C++ 主线（`src/include/uavrgb/vln_head.hpp`） | 第 5 维 sigmoid，阈值来自 checkpoint（验证集选） | 可选 near_goal 条件 | ❌ 未训练/未评测 |

direct VLM 路径（`direct_policy.py` + `direct_action_worker.py`）与 v1/v2 无关，但属于“STOP 实现入口”，已核对：

- `sim/3dgs/direct_policy.py:160-178`：`frames = rgb_history[max(0, t-3):t+1]`，最多 4 帧；请求只含 `instruction`、`frames_b64`、`request_id`。
- `sim/3dgs/direct_policy.py:79-92`：stop 由 worker 的 decision 决定；客户端要求匹配的 `stop_receipt` 才提交 `task_stop`，否则不认。
- `sim/3dgs/direct_action_worker.py:8-12`：SYSTEM prompt 明确 `SAFE_NEUTRAL means no motion, not completion. Only if the instruction is complete, output {"kind":"task_stop"}`。
- 这条路径没有数值 stop 阈值；STOP 是 VLM 文本决策。它不在 640 数据训练链上，也没有 v1/v2 checkpoint。

**语义区分（已核实）**

| 概念 | 实现 | 是否终止 | 是否算成功 |
|---|---|---|---|
| 离散 STOP | 独立 bool `stop_requested`；执行一步 SAFE 后 `break` | 是 | 是（还需无碰撞、末位姿在半径内） |
| 连续零位移 SAFE | 4 动作里的 `SAFE_NEUTRAL`；旧 `legacy-safe` 才连续 3 步喊停 | 仅 legacy-safe | legacy-safe 可被评测为 stopped |
| 序列结束 | 无 EOS token；episode 只有 stop/collision/budget/error 四种结束方式 | — | 否 |
| 任务成功 | `sim/3dgs/vln.py:425` `success = stopped and not collided and ne<=radius and all_stages_reached` | — | 是 |
| 预算耗尽 | `terminal_reason="budget_exhausted"` | 是（截断） | 否 |
| 超时 | 无 `timeout` terminal；策略 timeout → invalid/error；外部 runner 墙钟 | 异常路径 | 否 |

---

## 1. 专家/教师如何生成 STOP 标签

### 1.1 A* 教师判定

`sim/3dgs/planner.py:58`：

```python
STOP_RADIUS_M = 0.5    # goal-stop 半径（teacher v5 同值）；到达判定仍是 scene.reach_radius_m
```

`sim/3dgs/planner.py:419-431`：

```python
def __call__(self, rgb, depth, state):
    self.stop_requested = False
    x, y, z = float(state.x), float(state.y), float(getattr(state, "z", 2.0))
    yaw_deg = math.degrees(float(state.yaw))
    ...
    if math.hypot(x - self.wp[0], y - self.wp[1]) <= self.stop_radius:
        self.last_branch = "stop"
        self.stop_requested = True
        ...
        self.last_near_goal = 1
        return SAFE_NEUTRAL, None
```

- 判据是 **xy 平面欧氏距离 <= stop_radius**；z 不参与。
- 默认常量 0.5 m，但 collect 时由 `run_vln` 传入 `stop_radius=radius`（`sim/3dgs/run_vln.py:647-650`），radius 来自 `eval_3dgs.reach_radius_of(scene)`；本批 640 数据 scene `reach_radius_m=1.0`，所以实际 stop_radius=**1.0 m**（manifest 已验证）。
- 教师用**特权坐标**（waypoint + pose），不是视觉。它只生成标签，不进学生输入。

### 1.2 collect 如何写 STOP 行

`sim/3dgs/collect_3dgs.py:531-537`：

```python
action, infer_ms = policy(rgb, depth, dyn)
stop_requested = False
if stop_on_request:
    stop_requested = policy.stop_requested
    if not isinstance(stop_requested, bool):
        raise ValueError("策略 stop_requested 必须是 bool")
    if stop_requested:
        action = SAFE_NEUTRAL
```

`sim/3dgs/collect_3dgs.py:571-584`：

```python
stop_expert = (policy.last_stop_expert if isinstance(policy, DaggerPolicy)
               else stop_requested if policy.name == "plan_action" else None)
actions.append({
    ...
    **({"stop_requested": stop_requested} if stop_on_request else {}),
    **({"stop_expert": stop_expert} if (stop_on_request and stop_expert is not None) else {}),
    **({"bearing_bin": policy.last_bearing_bin} ...),
    **({"near_goal": policy.last_near_goal} ...),
    ...
})
```

`sim/3dgs/collect_3dgs.py:633-637`：

```python
if stop_on_request and stop_requested:
    stopped_by_agent = True
    terminal_reason = "agent_stop"
    print(f"step {i}: 智能体显式 STOP，SAFE 窗口执行后结束本集", file=sys.stderr)
    break
```

已核实的行为：

1. STOP 判定发生在**动作前**位姿 `pose_before`；该步动作被强制为 `SAFE_NEUTRAL`，执行一个 `hold_s` 窗口后立即 break。
2. `stop_requested` 与 `stop_expert` 在这一批教师数据中同时为 True；`near_goal=1`；`action_expert=0`。
3. STOP 行就是 actions.jsonl 的最后一行；停止后没有记录（post-stop 为空）。
4. `terminal_reason` 写 `agent_stop`；`stopped_by_agent=True`；`stopped_on_goal=False`。
5. 旧 goal-stop（连续 3 步 SAFE + 动作前在半径内）只在不使用 explicit STOP 时启用：`collect_3dgs.py:644-651`，本批 0 集。

---

## 2. 数据转换/重渲染是否保留 STOP

### 2.1 640 重渲染

`tools/rerender_640.py:334-350`：

```python
def build_actions(actions, replay_steps, save_depth=False):
    """新 actions.jsonl：标签/stop 原样保留，位姿与帧/渲染耗时换成重放结果。"""
    ...
    for row, st in zip(actions, replay_steps):
        out = dict(row)
        out["frame"] = "rgb_%05d.png" % int(row["step"])
        out["pose_before"] = dict(st["render_pose"])
        out["pose_gt"] = dict(st["pose_after"])
```

本次完整性检查（`scripts/check_data_integrity.py` → `data_integrity.json`）：

- 90/90 集、8941/8941 行：`action_expert`、`stop_requested`、`pose_before` 与源 collect 完全一致。
- 8941/8941 帧存在且 640x640。
- 72/72 个 `stop_requested=True` 行都是该集最后一行；terminal 全部 `agent_stop`。
- 源 collect_val `vln_eval.json`：teacher v5、SR/OSR 13/15、stop_rate 13/15（0.8667）。

### 2.2 preprocess（B 栈）

`tools/preprocess.py:756-763`：

```python
if "stop_expert" in row and row["stop_expert"] is not None:
    ...
    stop_val = int(row["stop_expert"])
elif "stop_requested" in row and row["stop_requested"] is not None:
    ...
    stop_val = int(row["stop_requested"])
```

- **优先 `stop_expert`，其次 `stop_requested`**。DAgger 集里二者可能不同；教师集相同。
- `tools/preprocess.py:1482,1508`：写入 `stop_target`；`1712-1719` 打包进 aux sidecar（flag bit1）。
- `tools/preprocess.py:1491-1492`：`--cond vln-nav` 还要求 `stop_target`、`bearing_bin`、`near_goal`，即 B 栈 STOP 头可同时看到 `near_goal` 条件。

**A 栈（v1/v2）不经过 preprocess，直接读 raw collect**，见下。

---

## 3. 训练读取器与损失（A 栈 v1/v2）

`proto/train_direct_vln.py:214-229`：

```python
for row in action_rows:
    action = row.get("action_expert")
    ...
    frames.append(frame_path)
    actions.append(int(action))
    stops.append(1.0 if row.get("stop_requested") else 0.0)
```

- 只读 `stop_requested`，**不读 `stop_expert`**；当前 640 教师数据两者一致（72/72），若换 DAgger 数据会读成学生/执行侧 STOP 而不是教师 STOP。这是 A/B 栈的一个约定差异，不是本批数据错误。
- 不检查 `collision`、`completed`、`validity`；6 个 collision 截断集和 3 个 budget 末尾入圈集也进训练（见异常索引）。
- 指令文本来自 `manifest.vln.text`（`:202-205`）；图像路径来自 `row.frame`；一个 episode 内按行序。

窗口采样 `proto/train_direct_vln.py:314-326`：

```python
if length <= clip_len:
    starts = [0]
else:
    starts = list(range(0, length - clip_len + 1, stride))
    if starts[-1] != length - clip_len:
        # 必须补最后一个窗口：否则 episode 尾部的帧（STOP 正例基本都在最后一步）永远采不到。
        starts.append(length - clip_len)
```

- clip_len=16, stride=8；947 个 clip；15,146 次帧访问。
- 59 个唯一正例帧在 clip 访问中出现 **75 次**（0.495% of 15,146）；`pos_weight` 用唯一帧 59/7922 算出 133.27，不是按 clip 访问算的 200.95。
- `collate_clips` 用 `min(start+offset, length-1)` 复制尾帧，`valid` mask 排除 padding（`:329-347`）。

损失 `proto/train_direct_vln.py:350-360`：

```python
action_loss = F.cross_entropy(action_logits, actions, weight=class_weights)
stop_loss = F.binary_cross_entropy_with_logits(stop_logit, stops, pos_weight=pos_weight)
total = action_loss + stop_loss_weight * stop_loss
```

- `pos_weight_from_stops` `:280-285`：`(N-P)/P = 7863/59 = 133.2712`。
- `stop_loss_weight=1.0`。
- 动作 CE 权重：v1 inverse 频率 `[3.0555, 0.0860, 0.4476, 0.4109]`；v2 sqrt_inverse `[2.0863, 0.3501, 0.7985, 0.7651]`。

验证/阈值 `proto/train_direct_vln.py:427-453`：

```python
stop_pred = (torch.sigmoid(stop_logit) >= 0.5).long()
...
"threshold": 0.5,
```

- 验证按不重叠 16 帧 chunk，每 chunk 清零 GRU；1019 帧每帧一次。
- **阈值硬编码 0.5**；没有在验证集选 STOP 阈值，也没有写入 checkpoint。

checkpoint 选择 `proto/train_direct_vln.py:977-1011`：

```python
macro_f1 = val_metrics["action"]["macro_f1"]
improved = macro_f1 is not None and macro_f1 > best_macro_f1 + args.min_delta
if improved:
    best_macro_f1 = macro_f1
    ...
    save_checkpoint(best_path, ...)
```

- **best checkpoint 只按 4 类动作 macro-F1 选，STOP 头不参与选择**。
- v1 best epoch=4（macro-F1 0.3698），但 STOP AUC 最高是 epoch 2（0.7441）；v2 best epoch=4（macro-F1 0.3301），STOP AUC 最高是 epoch 2（0.7212）。
- 早停也按 macro-F1（patience=2）。

---

## 4. 模型输出与判定（A 栈）

`proto/direct_vln.py:301-330`：

```python
action_logits = self.action_head(temporal)                     # [B,T,4]
stop_logit = self.stop_head(temporal).squeeze(-1)              # [B,T]
...
def act(self, frames, instruction_tokens, hidden=None):
    out = self.forward(frames, instruction_tokens, hidden)
    action_logits = out["action_logits"][:, -1].float()
    stop_logit = out["stop_logit"][:, -1].float()
    action_prob = torch.softmax(action_logits, dim=-1)
    stop_prob = torch.sigmoid(stop_logit)
    action = action_prob.argmax(dim=-1)
    return {..., "stop_prob": stop_prob, "stop": stop_prob >= 0.5, ...}
```

`proto/direct_dino_adapter.py:73-94`：

```python
out = self.model.act(rgb, token_ids, hidden_in)
...
self.hidden = out["hidden"]
if bool(_scalar(out["stop"])):
    return DirectDinoResult("task_stop", action_name="SAFE_NEUTRAL",
                            action_code=ACTION_TO_CODE["SAFE_NEUTRAL"],
                            stop_requested=True, latency_ms=latency_ms)
```

- 适配器**只接收 rgb、instruction tokens、hidden**；显式拒绝 depth/pose/goal/labels（`direct_dino_adapter.py:28` 注释）。
- STOP 判定完全由 `model.act` 的 `stop_prob >= 0.5` 决定；adapter 不再做阈值。
- trace 可记录 `raw_stop_logit`/`raw_stop_prob`（`:96-126`），但 task73 的 `direct_dino_trace.jsonl` 没有这些字段（只有 decision 级字段），见 §6。

---

## 5. 闭环终止（run_vln + collect）

`sim/3dgs/run_vln.py:112-126`：

```python
class DirectDinoEpisodePolicy:
    name = "direct_dino"
    def __call__(self, rgb, _depth, _state):
        result = self.adapter.step(rgb, self.instruction)
        if result.kind == "invalid":
            raise RuntimeError("direct_dino policy failure: " + str(result.reason))
        self.stop_requested = result.stop_requested
        return result.action_code, result.latency_ms
```

`sim/3dgs/run_vln.py:663-664`：

```python
stop_on_request=args.stop_mode == "explicit",
stop_after_safe=vln.STOP_STREAK if args.stop_mode == "legacy-safe" else None)
```

`sim/3dgs/run_vln.py:1028-1032`：

```python
from proto.direct_vln import load_policy_from_checkpoint
from proto.direct_dino_adapter import DirectDinoAdapter
...
direct_model, _checkpoint = load_policy_from_checkpoint(args.ckpt, device="cuda", map_location="cpu")
direct_dino_adapter = DirectDinoAdapter(direct_model, trace_enabled=args.direct_dino_trace)
```

闭环链路：

```
run_vln --policy direct_dino
  -> DirectDinoEpisodePolicy.__call__(rgb, _depth, _state)   # depth/state ignored
  -> DirectDinoAdapter.step(rgb, instruction)               # only RGB + tokens + hidden
  -> DirectVLN.act -> sigmoid(stop_logit) >= 0.5
  -> DirectDinoResult(stop_requested=True, action_code=0)
  -> collect_3dgs.run_episode:
        action = SAFE_NEUTRAL
        write stop_requested=True / stop_expert=None / near_goal=None
        terminal_reason="agent_stop"; break
```

注意：`direct_dino` 教师字段 `teacher="direct_dino"`，不是 `plan_action`，所以 collect 写 `stop_expert=None`（`:571-572`）。task73 的 actions 行确实没有 `stop_expert`。

失败路径：adapter `invalid`（超时/坏输出/推理异常）→ `DirectDinoEpisodePolicy` 抛 RuntimeError → `run_episode` `terminal_reason="error"` → 该集失败。没有“timeout”终点类型。

---

## 6. 评测“成功”与 STOP 的关系

`sim/3dgs/vln.py:425`：

```python
success = bool(stopped and not collided and ne <= radius and all_stages_reached)
```

`sim/3dgs/vln.py:437`：

```python
"oracle_success": (all_stages_reached if stage_count else min(safe) <= radius),
```

- `oracle_success` 只看轨迹是否进过半径；可以 true 而 `success` false（未 STOP）。
- 3 个训练集 budget 集就是这种情况：末位姿 0.836/0.937/0.945 m，但 `stopped=False`，所以按评测口径 success=false。
- `episode_metrics` 的 `ne` 用 oracle 最后位姿；STOP 后最后一步 SAFE 的漂移会改变 ne（例如 tr_1_1 动作前 0.9909 m，SAFE 后 0.8931 m）。

---

## 7. B 栈（C++ 主线）的差异（未运行）

`src/include/uavrgb/checkpoint.hpp:67,84`：

```cpp
float stop_threshold = 0.5f;     // v7：第 5 维独立 STOP 头触发阈值（验证集选出，默认 0.5）
```

`src/include/uavrgb/vln_head.hpp:81`：

```cpp
// 从验证集 stop_logit 扫描阈值 {0.20..0.85} 选最大 F1（平局优先贴近 0.50）；测试集固定用 given_threshold 评估。
```

`src/include/uavrgb/vln_head.hpp:66`：

```cpp
// 训练集自动正例权重：clamp(neg / max(pos, 1), 1.0, 20.0)。
```

差异总结：

1. B 栈在验证集选 STOP 阈值并写入 checkpoint；A 栈硬编码 0.5。
2. B 栈 pos_weight 截断到 20；A 栈 v1/v2 用 133.27。
3. B 栈 `--cond vln-nav` 可把 `near_goal`（由位姿/目标算出的 0/1）作为 FiLM 条件输入；A 栈 direct-DINO 没有 near_goal/bearing 输入。
4. B 栈 `preprocess` 优先 `stop_expert`；A 栈只读 `stop_requested`。
5. 因此 **C++ 主线的 STOP 可学习性不能由 v1/v2 的 TP=0 直接推断**；本次没有训练/评测 B 栈。

---

## 8. 已核实 / 推断 / 未确认

**已核实**

- STOP 是独立 bool，不是 4 动作之一；闭环只在 `stop_requested=True` 时终止。
- 640 数据的 STOP 标签 = 动作前 xy 距 waypoint <= 1.0 m；13/13 val、59/59 train 正例逐行复算一致，0 错配。
- 72/72 正例行：`stop_requested=True`、`stop_expert=True`、`near_goal=1`、`action_expert=0`、最后一帧。
- 640 重渲染 1:1 保留源 stop/action/pose；无数据错位。
- v1/v2 在 0.5 阈值下 STOP TP=0/13；v1 AUC 0.7230、v2 AUC 0.7069。
- v1 memory carry 不产生 TP（0/13）；reset16/carry AUC 0.7229/0.7300。
- task73 75 步 38/37/0/0，budget_exhausted，无 STOP/无碰撞。

**推断（有证据，未做控制实验）**

- 1.0 m 边界在单帧 RGB 上可观测性弱：正例都在 0.86-0.99 m，前一帧都在 1.00-1.14 m；两帧像素 MAE 处于该集相邻帧的正常范围（0.42-1.70× 中位）。
- 5/13 val 正例的最近同类目标 bbox 完全在 60°×60° FOV 外；其中 4 个是 ceiling light/track light，相机 pitch=0 且动作集无 pitch，目标在 4.2-4.4 m 高、仰角 55-78°。
- STOP 头在距离 4.9-5.7 m 的负例上给出 0.52-0.57（v1），图像是近距格栅/人体模型；说明分数并非单调于目标距离，存在场景内容混杂。
- 10/13 val 正例的目标类别在训练集 75 集中未出现；val 场景 839992 与训练 3 场景不同。跨场景/跨类别泛化是竞争解释。
- v1/v2 checkpoint 只按动作 macro-F1 选择，STOP 头没有模型选择压力；但这不是 TP=0 的充分解释（epoch 2 AUC 也只有 0.744）。

**未确认**

- 单帧 RGB + 指令 + 因果 hidden 的接口是否能学到 1.0 m 边界；没有做特征探针/控制实验。
- 场景外观 vs 语言 grounding vs 距离不可观测，三者的相对贡献。
- task73 的 STOP 概率：trace 无 raw logits；没有离线重放。
- B 栈 C++ 模型的实际 STOP 表现：未训练/未评测。
