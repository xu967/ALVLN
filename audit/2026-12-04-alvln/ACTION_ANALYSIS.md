# ALVLN 动作决策与闭环振荡审计（审计稿）

- 状态：final audit（只读审计，不训练、不仿真、不发飞控、不改原始数据/代码）
- 日期：2026-12-04
- 审计范围：动作枚举与真实调用链；`t5-640-batch-20261204-0205/collect_{train,val}`、`t5-full-1155/{train,val}` 的动作统计；task73 单集 75 步闭环复核；同一 scene/route/instruction 的专家轨迹对照；左右振荡证据。
- 封存约束：`t5-full-1155/test` **未读取**。本审计只新增文件到 `/root/claude-code-backup-20261028/audit-2026-12-04-alvln/`。
- 证据分级：**观察** = 直接从代码/日志/数据算出的数；**推断** = 由观察支持但未被单独实验证实的解释；**假设** = 待验证的候选根因。单集结果不外推为总体成功率或总体根因。

---

## 0. 结论摘要

**已确定的动作链路事实**

1. 四级动作枚举在所有相关位置一致：`0=SAFE_NEUTRAL, 1=FORWARD_SLOW, 2=YAW_LEFT, 3=YAW_RIGHT`。依据：`sim/3dgs/planner.py:20`、`sim/tools/teacher.py:20`、`proto/direct_vln.py:37`、`proto/direct_dino_adapter.py:11-13`、`sim/cf_sitl/include/cf_sitl.h:9-11`、`sim/cf_sitl/exec/executor.h:14`、`tools/uart_action.py:21` 与 `config/uart_protocol.example.json:10`。离线脚本核对 `all_int_enums_consistent=true`。
2. 训练标签取自 `actions.jsonl` 的 `action_expert`：`proto/train_direct_vln.py:207-225`，`L216 label = row["action_expert"]`，`L225 stop = row["stop_requested"]`。`action_executed` 不进入监督。
3. 闭环预测为 4 类 softmax 的 argmax（`proto/direct_vln.py:316-320`），STOP 为独立 sigmoid，阈值 0.5（`L327`）。适配器把动作名映射回 0..3（`proto/direct_dino_adapter.py:90-94`）；STOP 时返回 SAFE_NEUTRAL 的 code 0（`L86-89`）。
4. 仿真执行：`cf_sitl_proc` 按 action 执行——SAFE 原地位置保持，FORWARD 机体系 +x 0.3 m/s，YAW_LEFT 绕 +z 0.6 rad/s，YAW_RIGHT −0.6 rad/s（`sim/cf_sitl/exec/executor.c:191-199`；`sim/dynamics/e1_mini.json` executor 项）。动作窗口 `hold_s=0.5 s`，下发 `until_s = t_sitl + dt + 0.5 ms`（`sim/3dgs/dynamics.py:269`）。
5. 本次 75 步实验**没有经过 UART**；走的是 `cf_sitl_proc` stdin/stdout 管道。`tools/uart_action.py` / `tools/uart_codec.py` 是上真机的占位协议（`config: placeholder=true`，`ttl_ms=300`、`duration_ms=950`、心跳 10 Hz），未在任何固件验证。离线 roundtrip 四动作全部一致，但这是纯函数测试，不是飞行确认。

**75 步复核（单集，task73）**

- `actions.jsonl` 与 `direct_dino_trace.jsonl` 各 75 行；动作 `SAFE_NEUTRAL=0/75, FORWARD_SLOW=0/75, YAW_LEFT=38/75, YAW_RIGHT=37/75`（即 38/37/0/0）。`action_switches=40/74 对`，`turn_reversals=40/74 对`，41 个连续段，段长只有 1/2/3（1:14, 2:20, 3:7），反转间隔中位 2 步（1.0 s）。
- 预测/选择/发送/执行/仿真回报在本次 run 中**五者一致**：`trace action_code` = `action_executed` = `cf_sitl trace action`，75/75 窗口；`exec_state=ACTING` 375/375 个 10 Hz 采样，`action=-1` 0/375。原 trace 没有 raw logits/stop prob；离线 replay 用同一 checkpoint 对同一批 75 帧重算，carry hidden 复现 75/75 动作，stop_max=0.0301。
- 左右振荡：YAW_LEFT 平均 dyaw +10.71°，YAW_RIGHT 平均 −10.63°（方向 100% 正确）；yaw 均值 48.65°、标准差 11.31°，范围 22.36°–74.19°；净 dyaw +13.65°。位置几乎原地：路径 0.5485 m、净漂移 (−0.1131, −0.0151) m、到目标距离 4.5389→4.5769 m（略变远）；离障碍净空 0.3162→0.2037 m。
- 目标方位仅用于评估、不是模型输入：75/75 步目标都在机头左侧（方位误差 +4.09°…+56.44°）。38 次左转全部朝目标方向、37 次右转全部背离目标方位；但模型仍左右交替，说明该单集行为不是简单的“朝目标方位转”控制器。

**同路线专家对照（单集，开发集）**

- 同一 scene/route/instruction（源 `sage3d_839992/tr_1/1`，见 §2.6）的专家 75 步：`SAFE 1, FORWARD 41, LEFT 18, RIGHT 15`，路径 6.7695 m，终点距目标 0.8931 m，第 74 步显式 STOP。模型同起点、同路线/指令，但未到达同一终点：`SAFE 0, FORWARD 0, LEFT 38, RIGHT 37`，路径 0.5485 m，终点 4.5769 m。同一步动作一致 18/75；专家 41 个 FORWARD 步模型一个也没有复现。
- 该专家轨迹来自 `collect_val`，且被 WORKLOG/fixture 明确标注“v1 模型选择时用过的开发样本，smoke only”；不能当独立 holdout。

**最可能的未确认点**

1. 模型在该路线视觉状态下**从不输出 FORWARD**。离线 val 的 FORWARD recall 是 431/700，并非全局坍塌；但 replay 中 FORWARD logit 在每一步都比最佳 yaw logit 低 0.49–1.32，且所有模式/所有指令下 FORWARD 都是 0。为什么偏偏在这个状态序列里被系统性压低，尚未定位。
2. L/R 极限环的直接触发因素未定：可能是近距红墙/柱的视觉反馈，也可能是 L/R 近 tie 的输出不稳（8/75 步 top-2 margin <0.05，最小 0.001），还可能是语言条件与视觉冲突。replay 的 reset16/reset_each 仍有 28–34 次 switch 且 0 FORWARD，说明“75 步 hidden 漂移”不是必要条件，但这是 off-policy 单帧干预，不能当反事实闭环。
3. 动作标签在“转弯→下一窗 FORWARD”的过渡窗与运动不一致：t5-640 train 有 599/5541（10.81%）FORWARD 标签的前向位移 ≤0，且全部发生在上一动作是 YAW 的窗口（599/984=60.9%）。这是标签-动力学口径问题，不是随机错标；但它是否对本次振荡有因果贡献未验证。
4. 75 步 run 的原始代码版本与当前 HEAD 不一致：`direct_dino_trace.jsonl` 的字段是 `kind/action_name/action_code/...`，而当前 `proto/direct_dino_adapter.py:96-126` 的 trace 会写 `raw_action_logits/argmax_index/...`；commit `7073ea1`（19:49）晚于 run（18:37–18:38），run 使用的是未提交工作树。行为可由 replay 复现，但当时 trace writer 无法从 HEAD 逐字复现。
5. 没有真实飞控确认。`trace.jsonl` 是 cf_sitl 进程内的执行器回报，不是独立飞控/UART ACK；UART 协议仍是 placeholder，未上固件验证。

---

## 1. 口径、证据与分母

### 1.1 代码与数据版本

| 项 | 值 |
|---|---|
| 仓库 | `/root/claude-code-backup-20261028/code/uav_rgb` |
| HEAD | `7073ea161aa9090db6eb5a5e4ca5e11674902772`（2026-12-04 19:49:13 +0800） |
| 关键代码 SHA-256 | `planner.py af507196…`；`collect_3dgs.py d4b4818f…`；`run_vln.py 2fec1631…`；`train_direct_vln.py f6bbf592…`；`direct_dino_adapter.py a4539c3b…`；`uart_action.py 72ef33c0…`；`uart_codec.py db5faecb…` |
| 75 步 checkpoint | `/root/rivermind-data/uav_rgb/exp-direct-dino-v1-20261204-025625/best.pt`，SHA-256 `0cea7cf67e32b0f99e632964e0e05509944c6ea08ffe947a18f04190ffa705a0` |
| 75 步 actions SHA-256 | `eb534b75aaeaa9b74703d4e1800a960c9c23c9b9d8eee69277263477ee0e3e15` |
| 75 步 trace SHA-256 | `461879e28593f973731b820ddbf3df93ec5285f9f8b711aabaf2a3e097f79fbf` |
| vln_eval SHA-256 | `be096850fee69a8ab3896aa3a5fe0653d5719607ffc0bb41984f9fbd72e2d2fd` |
| episode_manifest SHA-256 | `05ba03547e434ec9773a13364983f85b6f0915ae5c4cdacbffbf566dd437ac47` |
| trace.jsonl SHA-256 | `cac1ca9044c2ba6ff272d26990c353fd0d10622b8bbd4db3c9d503e6819d4f94` |

注意：HEAD 的提交说明写“记录 … 一次 collect_val 闭环失败”；run 本身发生在提交之前，见 §8。

### 1.2 数据根与分母

| 数据 | 根 | 集数 | 帧/步 | 说明 |
|---|---|---|---:|---|
| t5-640 train | `/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/collect_train` | 75 | 7,922 | 3 个场景（840139/841012/841150），teacher v5 braking，hold 0.5 |
| t5-640 val | `…/collect_val` | 15 | 1,019 | 全部 sage3d_839992，teacher v5 braking，hold 0.5 |
| t5-full train | `/root/rivermind-data/uav_rgb/t5-full-1155/train` | 463 | 18,520 | 旧 schema，hold 1.0，teacher v3，固定 40 步 |
| t5-full val | `…/val` | 70 | 2,800 | 同上 |
| t5-full test | `…/test` | — | — | **未读取；本审计不引用其任何统计** |
| task73 | `…/task73-v1-cfsitl-Yqw7XH/episode/sage3d_839992/tr_1_0` | 1 | 75 步 / 74 对 | direct_dino v1 闭环 smoke |

分母约定：动作率的分母是对应 split 的 `action_expert` 有效行数（无非法动作；四份数据都 0 行非法）；左右反转率的分母是**集内相邻对**（`帧数 − 集数`），不跨集配对；每集反转率的分母是该集 `帧数−1`。连续段在集边界截断，不跨集合并。

### 1.3 连续/离散口径

- 四份数据集的动作值本来就是整数枚举 0..3，**未做任何阈值离散化**；`action_expert` 与 `action_executed` 在四份数据中逐行完全相等（0 不一致）。本文用 `action_expert` 统计标签分布，用 `action_executed` 统计闭环执行；两者在采集数据上同值。
- `dyaw_deg`、位移、时间戳、延迟、clearance 等连续量保留原值；75 步完整逐值表在 `STATISTICS/action_stats.json → historical_75_step.steps`。

---

## 2. 动作链路（确定事实）

动作链路图：`ACTION_CALLCHAIN.svg`（预览 `evidence/action/action_chain_preview.png`，源 `ACTION_CALLCHAIN.mmd`）。

### 2.1 枚举、角度、距离、单位

| 层级 | 位置 | 取值/单位 | 事实 |
|---|---|---|---|
| 枚举 | `sim/3dgs/planner.py:20`；`sim/tools/teacher.py:20` | 0/1/2/3 | 四个高层动作，顺序固定 |
| 枚举 | `proto/direct_vln.py:37`；`proto/direct_dino_adapter.py:11-13` | 同名 tuple/dict | 0 SAFE、1 FORWARD、2 LEFT、3 RIGHT |
| 枚举 | `sim/cf_sitl/include/cf_sitl.h:9-11`；`exec/executor.h:14` | 0/1/2/3 | 与 Python 侧一致；`YAW_LEFT` 绕 +z 为正 |
| 角度 | `planner.py:50-56` | 度 | `YAW_TOL_DEG=12`；`YAW_RATE_RPS=0.6`；hold 推导容差 |
| 速度 | `sim/dynamics/e1_mini.json` executor | m/s、rad/s | forward 0.3；yaw 0.6；forward_accel 0.7；yaw_accel 4.8 |
| 窗口 | `run_vln.py:50,829-830`；`collect_3dgs.py:598` | 秒 | 本次 `hold_s=0.5`；`sim_dt=0.5`；每窗口 5 个 10 Hz trace 采样 |
| 坐标 | `sim/cf_sitl/include/cf_sitl.h` 头部注释 | 世界 ENU、机体 FLU | `pose_before/pose_gt` 是导航系米；yaw 在 actions 里是度，dynamics 内部是弧度 |
| 名义步长 | 计算 | 度/米 | hold 0.5：偏航 17.19°、前进 0.15 m、教师容差 12°；hold 1.0：34.38°、0.30 m、教师容差 18.91° |
| UART | `tools/uart_action.py:21`；`config/uart_protocol.example.json:7-10` | 动作码无物理单位 | 默认 `action_encoding=[0,1,2,3]`；`ttl_ms=300`、`duration_ms=950`、心跳 10 Hz |

**注意**：UART 的 `duration_ms=950` 与仿真 `hold_s=0.5` 不同；UART 的 ttl(300 ms) 比 duration(950 ms) 短，正常流靠 10 Hz 心跳续链路。两者不可混用。

### 2.2 专家与训练标签链路

1. 教师 `OccAstarTeacher.__call__` 在 `sim/3dgs/planner.py:419-468` 输出 0..3：
   - goal-stop/规划失败 → `SAFE_NEUTRAL`（`L425-431`、`L433-440`）；
   - 航向误差/前向净空 → `YAW_LEFT/RIGHT`（`L446-458`）；
   - 否则 `FORWARD_SLOW`（`L467-468`）。
   - v5 braking 模式在 `L364-417`：转向滞回承诺 `_turn_dir`、`tol_exit=0.75×tol`（`L25-27,378-387`）、刹停保护 `L352-362`。
2. 采集循环 `collect_3dgs.run_episode`：
   - `L530 action, infer_ms = policy(rgb, depth, dyn)`；
   - `L541-542 expert = policy.last_expert if DaggerPolicy else None if policy.name=="student" else action`；
   - `L546 state = dyn.step(action, hold_s)`；
   - `L573-606` 写每步行：`L577 action_expert`、`L578 action_executed`、`L590 frame`、`L598 sim_dt`、`L593-605 pose_before/pose_gt/dyaw_deg`；
   - `L657` finally 落 `actions.jsonl`，`L658` 落 `oracle.jsonl`，`L659-660` 落 `trace.jsonl`。
3. 训练 `proto/train_direct_vln.py`：
   - `scan_episodes L207-225`：`L216 action=row.get("action_expert")`，校验 0..3；`L225 stops=1.0 if row.get("stop_requested")`；
   - clip：`L314-326` 长 16、stride 8、补最后窗口；`L329-347` collate；`L350-371` 动作 CE（加权）+ STOP BCE；`L465-513` 验证按 16 帧 chunk、每 chunk hidden 清零；
   - 训练/验证都**不读** `action_executed`。
4. 模型 `proto/direct_vln.py`：`L301-302` 输出 4 维 action logits + 1 维 stop logit；`L316-320` 在 4 类内 softmax+argmax；`L327` stop_prob≥0.5；`L37` 动作名表。

**关键别名风险（观察）**：对 `direct_dino` 这种既不是 `DaggerPolicy` 也不是 `student` 的策略，`collect_3dgs.py:541-542` 把**执行动作本身**写进 `action_expert`。因此 task73 的 `actions.jsonl` 中 `action_expert == action_executed` 是代码路径的别名，不是“专家标签”。训练脚本 `L216` 读 `action_expert` 只对采集数据（teacher 自执行）成立；把 direct_dino 闭环 actions 当训练集会自我监督。

### 2.3 闭环推理、选择、发送、执行

注：任务描述中的 `sim/3dgs/direct_dino_adapter.py` 实际路径是 `proto/direct_dino_adapter.py`（`sim/3dgs/` 下没有该文件）。

1. `run_vln.py:112-126 DirectDinoEpisodePolicy`：`__call__` 调 `adapter.step(rgb, instruction)`，`L126 return result.action_code, result.latency_ms`；不接收 depth/pose/goal（形参 `_depth,_state` 被忽略）。
2. `run_vln.py:1032` 构造 `DirectDinoAdapter(model, trace_enabled=...)`；`run_vln.py:652-663` 调 `collect_3dgs.run_episode(..., stop_on_request=args.stop_mode=="explicit")`。
3. `proto/direct_dino_adapter.py:57-94 step`：输入单帧 RGB（`L61-67` 校验 640×640×3 uint8）、指令 token、上一 hidden（`L70 hidden_in`）；`L73 model.act(rgb, tokens, hidden_in)`；`L85 self.hidden=out["hidden"]`；`L86-89` stop→SAFE code 0；`L90-94` 动作名→code。
4. STOP 门：`collect_3dgs.py:532-537` 在 `stop_on_request` 时把 action 改为 `SAFE_NEUTRAL`；本次 stop 全 false，所以 `L537` 未触发。
5. 发送/执行：`dynamics.py:269` 向 `cf_sitl_proc` 发 `{"cmd":"act","action":action,"until_s":...}`；`L255-262` 校验 action ∈ `VALID_ACTIONS` 和 dt 是 1 ms 整数倍；`L278-285` 每 0.1 s 记 trace（`action` 来自执行器回报）；`L288` 由 yaw 差算 yaw_rate。
6. 执行器语义：`executor.c:191-199`：
   - `act == FORWARD` → `vx=p->forward_speed_mps`（0.3 m/s），清位置保持；
   - `act == YAW_LEFT` → `yaw=+p->yaw_rate_rps`；`YAW_RIGHT` → `-p->yaw_rate_rps`；
   - SAFE/YAW 都开位置保持；动作只在 `t < action_until_s` 有效，过期回 SAFE（`cf_sitl.h:9-11`）。

### 2.4 UART 映射（旁路，未接入本次闭环）

| 环节 | 位置 | 事实 |
|---|---|---|
| 编码 | `tools/uart_action.py:220-258` | `wire_action = cfg["action_encoding"][action]`（`L224-225`）；默认 identity `[0,1,2,3]` |
| 配置校验 | `uart_action.py:194-200` | 必须 4 个元素，每项在字段取值域内；不要求四项互异（默认互异） |
| 帧 | `config/uart_protocol.example.json` | magic `aa55`、version 1、seq u16、action u8、heartbeat u8、ttl u16、duration u16、crc16 |
| 流循环 | `uart_action.py:369-440` | 上游超时（默认 1200 ms）发 SAFE（`L421-426`）；stdin EOF 先发 SAFE 再退出（`L412-419`） |
| 接收解码 | `tools/uart_codec.py:193-198` | `_decode_action` 按 `action_encoding` 反查 0..3；重复/旧 seq 丢弃（`L281-288`） |
| 接收状态 | `uart_codec.py:269-302` | 心跳只续链路不改动作（`L293-294`）；动作 duration 到期回 SAFE（`L297-301`）；整链路 ttl 到期回 SAFE（`L203-209`） |

离线 roundtrip：四动作编码/解码全部 `roundtrip_ok=true`（例如 action 0 帧 `aa 55 01 00 00 00 00 2c 01 b6 03 b9 f1`）；心跳不改动作；duration 到期回 SAFE；ttl 到期回 SAFE；-1/4 被拒。**但这只是 Python 纯函数测试，不能证明 ESP32 固件行为；本次闭环也没有发过 UART 帧。**

### 2.5 预测、发送、执行、飞控确认的区分

| 概念 | 本次 75 步的实际载体 | 证据 | 是否独立 |
|---|---|---|---|
| 预测动作 predicted | DirectDinoAdapter 的 4 类 argmax → action_code | 原 trace `action_name/action_code`；replay `model.act` 逐帧 argmax，carry 75/75 复现 | 模型输出 |
| 选择动作 selected | `DirectDinoEpisodePolicy.__call__` 返回值 | `run_vln.py:121-126`；无深度避障、无 yaw 滞回 | 与 predicted 相同（无 stop/无护栏） |
| 发送动作 sent | `cf_sitl_proc` 的 `act` JSON | `dynamics.py:269`；`action=code`，`until_s=t+0.5s+0.5ms` | 仿真管道，不是 UART |
| 执行动作 executed | `dyn.step(action)` 的入参 + `actions.jsonl action_executed` | `collect_3dgs.py:546,578` | 与 sent 相同 |
| 飞控确认 FC confirm | `trace.jsonl` 每 0.1 s 的 `action/exec_state` | `dynamics.py:278-285`；75 窗口×5 样本，action 全匹配，exec_state=3 | **仿真执行器回报，不是独立飞控 ACK** |
| UART 发送/确认 | 无 | 本次未接入；占位协议未验证 | 不存在 |

本次 run 的五者在 75/75 步同值（2 或 3）；这是“无 STOP、无护栏改写”的直接结果，不是接口独立验证。

### 2.6 两个已确认的日志/元数据风险

1. **`action_expert` 别名**：见 §2.2。task73 actions 的 `action_expert` 不能当教师标签，也不能用于“专家 vs 模型”监督口径。本文的专家对照用的是**同源 collect_val 的教师轨迹**，不是 task73 的 `action_expert`。
2. **运行时 key 与源 episode 不一致**：
   - `episode/episodes.jsonl` 与 `episode_manifest.json`：`key=sage3d_839992/tr_1/0`，`instruction_index=0`；
   - fixture proof（`…/direct-dino-fixtures/task65-tr1-canonical-20261204-1643.scene.json` 的 `direct_dino_isolation`）：`episode_key=sage3d_839992/tr_1/1`、`source_instruction_index=1`、`selection_bias="collect_val sample used during v1 model selection; smoke only"`；
   - task73 WORKLOG：canonical source key `sage3d_839992/tr_1/1`，route index 5 / instruction 1 remapped to 0/0。
   - 结论：运行时 `tr_1/0` 是重映射后的**显示 key**；源身份和专家对照必须用 fixture proof 的 `tr_1/1`。本审计的专家目录 `collect_val/sage3d_839992/tr_1_1` 与 fixture proof 的 `episode_manifest_path` 一致。

---

## 3. 数据集动作统计

统计脚本：`scripts/action_verify.py`（只读，`/usr/bin/python3 -I -B scripts/action_verify.py`）。逐集序列和逐集计数在 `STATISTICS/action_stats.json → datasets.<split>.per_episode`。

### 3.1 总表

| split | 集 | 帧 | SAFE | FORWARD | LEFT | RIGHT | 段数 | 平均段长 | 中位段长 | L/R 反转 | 反转/100 对 | 有反转集 | 全 SAFE 集 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| t5-640 train | 75 | 7,922 | 156 (1.97%) | 5,541 (69.94%) | 1,065 (13.44%) | 1,160 (14.64%) | 2,282 | 3.47 | 2 | 209 | 2.66 | 60/75 | 0 |
| t5-640 val | 15 | 1,019 | 13 (1.28%) | 700 (68.69%) | 159 (15.60%) | 147 (14.43%) | 328 | 3.11 | 2 | 34 | 3.39 | 8/15 | 0 |
| t5-full train | 463 | 18,520 | 3,760 (20.30%) | 11,446 (61.80%) | 1,577 (8.52%) | 1,737 (9.38%) | 3,777 | 4.90 | 2 | 15 | 0.083 | 11/463 | 94 |
| t5-full val | 70 | 2,800 | 600 (21.43%) | 1,715 (61.25%) | 263 (9.39%) | 222 (7.93%) | 544 | 5.15 | 2 | 0 | 0.00 | 0/70 | 15 |

说明：
- `t5-640` 是 `exp-m3-retrain-20261202/s1_subgoal/collect_{train,val}` 的 640×640 重渲染（`batch_report.json`），不是独立原始数据；train/val 场景按几何组不重叠（train 3 个场景，val 全是 839992）。
- `t5-full` 的 94/463 train 与 15/70 val 是**整集 40 步全 SAFE**（safe-spawn 分支），共 4,360/21,320 帧；它们贡献了全部 SAFE 类，且没有任何 FORWARD/YAW。不是“失败”，但动作多样性为 0。
- `t5-full` 旧 schema 没有 `terminal_reason/completed/stopped_by_agent`，也**没有任何 `stop_requested` 正例**（0/18,520 train、0/2,800 val）。因此用当前 `train_direct_vln.py` 在 t5-full 上训练会因“没有 STOP 正例”无法定义 pos_weight（`L280-285`）；它不能替代含 59/13 个 STOP 正例的 t5-640。

### 3.2 连续段长度

| split | 段长 1 | 2 | 3 | 4–10 | 11–20 | 21–50 | 51+ | 最长 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| t5-640 train | 848 | 620 | 343 | 338 | 89 | 37 | 7 | 89 |
| t5-640 val | 125 | 88 | 45 | 54 | 14 | 2 | 0 | 24 |
| t5-full train | 1,187 | 1,135 | 234 | 758 | 369 | 94 | 0 | 40 |
| t5-full val | 190 | 132 | 27 | 125 | 55 | 15 | 0 | 40 |

按动作（段数/均值/中位/最长）：
- t5-640 train：SAFE 68 / 2.29 / 1 / 89；FORWARD 1,004 / 5.52 / 3 / 84；LEFT 575 / 1.85 / 2 / 10；RIGHT 635 / 1.83 / 2 / 10。
- t5-640 val：SAFE 13 / 1.00 / 1 / 1；FORWARD 142 / 4.93 / 3 / 24；LEFT 83 / 1.92 / 2 / 6；RIGHT 90 / 1.63 / 1 / 6。
- t5-full train：SAFE 94 / 40.0 / 40 / 40（整集）；FORWARD 1,851 / 6.18 / 3 / 19；LEFT 906 / 1.74 / 1 / 6；RIGHT 926 / 1.88 / 1 / 6。
- t5-full val：SAFE 15 / 40.0 / 40 / 40；FORWARD 266 / 6.45 / 6 / 19；LEFT 138 / 1.91 / 1 / 6；RIGHT 125 / 1.78 / 1 / 4。

观察：t5-640 的 FORWARD 段明显比 YAW 段长（均值 5.5 vs 1.8），说明教师多数时间是“直飞→短转→直飞”；但仍有 209 次 L/R 直接反转（占 2.66% 对）。t5-full 的 SAFE 段是整集 40 步（safe-spawn），L/R 直接反转极少（train 15 次，val 0）。

### 3.3 转移矩阵（行归一化）

t5-640 train（行=当前，列=下一；动作顺序 SAFE/FWD/LEFT/RIGHT）：

|  | SAFE | FWD | LEFT | RIGHT |
|---|---:|---:|---:|---:|
| SAFE | 0.926 | 0.011 | 0.032 | 0.032 |
| FWD | 0.010 | 0.820 | 0.081 | 0.088 |
| LEFT | 0.005 | 0.431 | 0.461 | 0.103 |
| RIGHT | 0.005 | 0.455 | 0.086 | 0.454 |

t5-640 val：FWD→LEFT 0.090、FWD→RIGHT 0.094；LEFT→FWD 0.411、LEFT→RIGHT 0.101；RIGHT→FWD 0.490、RIGHT→LEFT 0.122；SAFE 行全 0（val 没有非末步 SAFE）。

t5-full train：SAFE→SAFE 1.000（整集）；FWD→LEFT 0.079、FWD→RIGHT 0.080；LEFT→FWD 0.524、LEFT→RIGHT 0.006；RIGHT→FWD 0.473、RIGHT→LEFT 0.005。
t5-full val：FWD→LEFT 0.081、FWD→RIGHT 0.073；LEFT→FWD 0.466、LEFT→RIGHT 0.000；RIGHT→FWD 0.513、RIGHT→LEFT 0.000。

结论（观察）：`t5-640` 的教师 v5 braking 虽带转向滞回（`planner.py:25-27,378-408`），标签里仍保留 2.66%/3.39% 的 L/R 直接反转；`t5-full` 旧教师 v3 几乎不产生 L/R 直接反转（0.083%/0%）。两者不是同一教师/动力学/ hold，不能直接比较模型性能。

### 3.4 标签与动力学方向一致性

| split | YAW 标签符号检查 | 违规（排除反向接续） | 跳过反向接续 | FORWARD 标签数 | 前向投影 ≤0 | 其中上一动作是 YAW | 上一动作是 FORWARD 的投影 p50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| t5-640 train | 2,225 | 0 | 209 | 5,541 | 599 (10.81%) | 599/984 (60.9%) | 0.151 m |
| t5-640 val | 306 | 0 | 34 | 700 | 84 (12.00%) | 84/137 (61.3%) | 0.150 m |
| t5-full train | 3,314 | 0（跳过段内 1） | 15 | 11,446 | 0 (0%) | 0/1,482 | 0.272 m |
| t5-full val | 485 | 0 | 0 | 1,715 | 0 (0%) | 0/211 | 0.272 m |

解释（观察）：
- YAW_LEFT 的 dyaw 在四份数据中没有符号违规（除 t5-full train 一个“反向接续”被跳过的步）；方向标签本身是对的。
- `t5-640` 的 FORWARD 标签存在**过渡窗口不一致**：上一动作是 YAW 的 984 个 FORWARD 步中，599 步（60.9%）的前向位移 ≤0；其余 4,537 个“上一动作也是 FORWARD”的稳态步，0 步 ≤0（p50 0.151 m）。也就是说，`FORWARD` 标签在“刚转完向”的第一个窗口经常对应原地/后退式位置保持，而不是前飞。
- `t5-full` 的同类过渡窗口没有负前向（0/1,482），p50 0.131 m；稳态 p50 0.272 m。两者的 hold（0.5 vs 1.0）和动力学不同，不能直接归因于教师代码。

这条是“监督标签错误”假设的**局部支持**：不是随机错标，而是“标签名字与实际运动在过渡窗不一致”。它是否会诱发模型的左右振荡，尚未验证；本次模型恰好一个 FORWARD 都没输出，不能用它直接解释。

### 3.5 每集动作序列

`STATISTICS/action_stats.json` 的 `datasets.<split>.per_episode[*].sequence` 保留每集原始整数序列（0..3），例如：
- task73 模型 75 步：`322233223322332232332232332233223233222333223322332223332233222333223232323`
- 同路线专家 75 步：`331111111132233122331112222333333112222223311122211111111111121111111111110`
（S=0, F=1, L=2, R=3。）

---

## 4. task73 75 步逐步复核

目录：`/root/rivermind-data/uav_rgb/task73-v1-cfsitl-Yqw7XH/episode/sage3d_839992/tr_1_0/`；`vln_eval.json` 在上一级 `episode/`。

### 4.1 基本对齐

| 项 | 值 | 证据 |
|---|---|---|
| 步数 | 75 | actions/oracle/trace 均 75；`oracle` 75 个连续 0.5 s 窗口 |
| hold | 0.5 s | manifest `hold_s=0.5`；actions `sim_dt=0.5` |
| 相机 | 640×640，HFOV 60° | manifest camera；vln_eval camera |
| 动力学 | cf_sitl_v1:0f948460:lib31 | manifest / vln_eval |
| 指令 | “Please bring the book from the shelf over to the section illuminated by track lighting.” | episodes.jsonl / replay source |
| 目标 | (1.425, 4.645) m | manifest waypoint |
| stop mode | explicit，stop_on_request=true | manifest；`run_vln.py:663` |
| 起点 | (0.5447, 0.1923, 1.2543) m，yaw 33.44° | actions step0 pose_before |
| 终点 | (0.4316, 0.1772, 1.2125) m，yaw 47.09° | actions step74 pose_gt |
| 终止 | budget_exhausted（75/75） | manifest / episodes.jsonl |

起点与场景 spawn (0.575,0.195,1.2, yaw 34.99°) 的差异来自起飞段漂移；`collect_3dgs.py:468` 起飞后用实际位姿作为 episode 起点。

### 4.2 38/37/0/0 核对

| 来源 | SAFE | FORWARD | LEFT | RIGHT | switch | reversal |
|---|---:|---:|---:|---:|---:|---:|
| `actions.jsonl action_executed` | 0 | 0 | 38 | 37 | 40/74 | 40/74 |
| `actions.jsonl action_expert` | 0 | 0 | 38 | 37 | — | — |
| `direct_dino_trace.jsonl action_code` | 0 | 0 | 38 | 37 | 40/74 | 40/74 |
| replay carry（离线重算） | 0 | 0 | 38 | 37 | 40/74 | 40/74 |
| `episodes.jsonl` | safe_steps 0 | — | — | — | 40 | 40 |

`action_expert` 与 `action_executed` 在 75/75 行相同；这是 §2.6 的别名，不是独立专家。动作序列前半段以 2–3 步同向为主，后 7 步（68–74）变成逐 step 交替：`2,3,2,3,2,3,2`。

### 4.3 预测/选择/发送/执行/飞控确认

- **predicted**：原 trace 没有 logits；`action_name/action_code` 是适配器输出的 argmax 结果。replay 对同一批 75 帧 + 同一 checkpoint 重算，carry hidden 75/75 动作一致；logits argmax 与 action 全部一致。因此可以确认历史 predicted 就是 38/37/0/0。
- **selected**：`DirectDinoEpisodePolicy` 直接返回 `action_code`；本次 stop 全 false，没有深度避障/滞回改写。selected=predicted。
- **sent/executed**：`dyn.step` 收到同一 code；`actions.jsonl` 记录同一 code；SITL trace 的 action 每窗口 5/5 匹配（75/75），exec_state=3（ACTING）375/375；没有 action=-1（过期回 SAFE）样本；没有缺失窗口。
- **FC confirm**：只有 cf_sitl 进程内的执行器回报；没有 UART ACK 或独立飞控遥测。`trace.jsonl` 的 375 个样本是 `dynamics.py:278-285` 从 `cf_sitl_proc` `state` 里读的 `action` 字段，属于仿真执行器确认。
- **stop**：`stop_requested=false` 75/75；replay stop_max=0.0301（carry）/0.0591（reset16/reset_each），远低于 0.5 阈值；没有 STOP 意图。

### 4.4 时序、延迟、窗口

| 项 | 值 | 观察 |
|---|---|---|
| actions `rgb_ts`/`timestamp_ns` | 0, 0.5, …, 37.0 s | 与 `step×0.5 s` 完全一致（75/75） |
| oracle 窗口 | 75 × 0.5 s，首尾相接 | 0–0.5 s … 37.0–37.5 s；无空洞/重叠 |
| 图像与动作时序 | 每步 render → policy → dyn.step | `collect_3dgs.py:510-546`；图像是窗口起点、动作前的位姿，下一步图像在上一窗口结束后渲染 |
| 推理延迟 | p50 22.40 ms，p95 24.12 ms，max 678.43 ms | 仅第 0 步 >100 ms（CUDA 冷启动）；其余 20–25 ms |
| 推理墙钟 vs 仿真时钟 | 总计 2.327 s wall vs 37.5 s sim | 仿真时钟只在 `dyn.step` 内推进；推理不推进仿真，因此不存在“动作未完成就推理”的 wall-clock 重叠 |
| 动作窗口 | 0.5 s × 75 | 每个窗口固定；窗口内不重新决策 |
| 迟滞 | 无（direct_dino 路径） | `DirectDinoEpisodePolicy` 没有 `StudentAdapter` 的 `_hold_nominal_yaw`（`collect_3dgs.py:231-236`）或深度避障（`206-229`） |
| 图像重复 | 75/75 唯一（MD5） | 没有重复/过期帧 |
| 首帧 warmup | render 1275.7 ms、infer 678.4 ms | 只在 step 0；不影响动作窗口（仿真时钟未动） |

结论（观察）：没有发现“动作未完成即推理”“重复/过期图像”“缺失确认”的证据；direct_dino 的动作窗口是固定的 0.5 s，窗口内开环，窗口结束后才用新图像。

### 4.5 逐步摘要（关键步；完整 75 行在 JSON）

| step | action | yaw_before | dyaw | bearing_err | 朝目标? | disp_m | clearance | infer_ms |
|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 0 | 3 | 33.44 | −11.08 | +45.38 | 否 | 0.0012 | 0.316 | 678.4 |
| 1 | 2 | 22.36 | +5.03 | +56.44 | 是 | 0.0030 | 0.314 | 21.7 |
| 2 | 2 | 27.39 | +17.16 | +51.39 | 是 | 0.0058 | 0.3149 | 22.2 |
| 3 | 2 | 44.55 | +17.04 | +34.26 | 是 | 0.0041 | 0.3118 | 23.5 |
| 4 | 3 | 61.59 | −5.22 | +17.19 | 否 | 0.0078 | 0.3043 | 22.8 |
| 5 | 3 | 56.37 | −17.43 | +22.32 | 否 | 0.0018 | 0.3052 | 22.4 |
| 33 | 2 | 52.85 | +4.93 | +25.42 | 是 | 0.0062 | 0.2609 | 22.3 |
| 38 | 2 | 57.19 | +16.99 | +21.02 | 是 | 0.0093 | 0.2684 | 22.2 |
| 39 | 3 | 74.19 | −5.17 | +4.09 | 否 | 0.0199 | 0.2752 | 22.8 |
| 52 | 2 | 55.08 | +17.04 | +22.92 | 是 | 0.0018 | 0.2514 | 24.1 |
| 74 | 3 | 52.23 | −5.13 | +25.30 | 否 | 0.0080 | 0.2037 | 22.5 |

（bearing_err 为“目标方位 − 当前 yaw”的 wrap 值，正=目标在左；目标坐标只用于评估。）

---

## 5. 左右振荡分析

### 5.1 符号、连续段、反转间隔

- 每步 dyaw 的符号与动作 100% 一致：38 个 LEFT 全部 dyaw>0（均值 +10.71°），37 个 RIGHT 全部 dyaw<0（均值 −10.63°）。没有发现执行方向反转。
- 连续段 41 个，段长分布 `1:14, 2:20, 3:7`；平均 1.83 步，最大 3 步。40 个 L/R 反转 / 74 对 = 54.05%；反转间隔中位 2 步（1.0 s）。
- 后段加剧：最后 20 步 12 次 switch；68–74 步是逐 step 交替（3/2/3/2/3/2/3）。
- 与数据集对比：t5-640 train 标签 L/R 反转率 2.66%（209/7,847），val 3.39%（34/1,004）；模型 54.05%（40/74）约为标签的 16–20 倍。t5-full train 0.083%、val 0。该对比只说明闭环行为与训练分布不同，不能单独证明标签或模型哪一方“错”。
- `episodes.jsonl` 另记 `action_switches_per_m=72.92 m⁻¹`（40 次 switch / 0.5485 m 路径）。这个分母极小，只适合同集内比较，不能跨集比较难易。

### 5.2 漂移与几何

- 路径长度 0.5485 m（等于 75 个窗口位移之和）；净漂移 (−0.1131, −0.0151) m；平均每步位移 7.3 mm。动作全是 YAW，位置保持下的小漂移符合预期。
- 到目标距离 4.5389 m → 4.5769 m（净变远 0.038 m）；没有前进。
- clearance 0.3162 m → 0.2037 m（下降 0.1125 m）；最低 0.2037 m，未碰撞（75/75 collision=false）。如果继续原地振荡更久，净空继续下降会变成碰撞风险。
- yaw 均值 48.65°、标准差 11.31°；范围 22.36°–74.19°。即围绕约 49° 的均值做 ±11° 的极限环，而不是单向旋转。

### 5.3 与目标方位/距离的关系（评估口径）

- 75/75 步目标方位都在机头左侧：bearing error 最小 +4.09°（step 39，yaw 最大），最大 +56.44°（step 1）。
- 38 个 LEFT 全部使 bearing error 减小（朝目标方位）；37 个 RIGHT 全部使其增大（背离目标方位）。
- 目标距离从 4.5389 m 到 4.5769 m，没有接近。
- 这说明在该单集上，模型既不是“朝目标方位转”的简单控制器，也不是“保持目标在正前方”的控制器。但目标坐标不是模型输入，不能据此推断模型“知道目标在哪”；只能说它的行为与目标方位不一致。

### 5.4 同路线专家对照

| 指标 | 专家 tr_1_1 | 模型 tr_1_0（本次） |
|---|---:|---:|
| SAFE / FORWARD / LEFT / RIGHT | 1 / 41 / 18 / 15 | 0 / 0 / 38 / 37 |
| switch / 74 对 | 19 (25.7%) | 40 (54.1%) |
| L/R 反转 / 74 对 | 5 (6.8%) | 40 (54.1%) |
| 路径 | 6.7695 m | 0.5485 m |
| 终点距目标 | 0.8931 m | 4.5769 m |
| 终止 | agent_stop @ step 74 | budget_exhausted |
| 与模型同 step 动作一致 | — | 18/75（24.0%） |
| 专家 FORWARD 步被模型复现 | 41 | 0 |
| 专家 LEFT/RIGHT 步被模型复现 | 18 / 15 | 10 / 8 |

- 源/重渲染一致性：fixture proof 指向 `exp-m3-retrain-20261202/s1_subgoal/collect_val/sage3d_839992/tr_1_1`；该源 actions 与 `t5-640-batch/.../collect_val/sage3d_839992/tr_1_1/actions.jsonl` 的 75 行 `action_expert`、`action_executed`、`stop_requested` 全部相同（75/75，`source_vs_rerender` 见 `STATISTICS/action_stats.json`）。因此用 t5-640 val 的专家轨迹做对照是有据的。
- 第一步两边都是 RIGHT（专家 yaw 35.2→24.3，模型 33.4→22.4）；step 1 开始分叉：专家继续 RIGHT 到 yaw 7.2，模型改为 LEFT。
- 专家用同一 4 动作、同一 hold=0.5、同一 cf_sitl 动力学在 75 步内到达 0.893 m 并 STOP；这说明“动作粒度/执行接口/动力学”本身不足以阻止成功，不能单独当作振荡根因。
- 但这是**单集、开发集、且用于 v1 模型选择**的对照；不能外推为“模型在所有同路线都失败”或“专家在所有路线都成功”。

### 5.5 离线 replay 交叉核对（主 Agent 提供，本审计独立重算）

脚本：`/root/claude-code-backup-20261028/audit-2026-12-04-alvln/scripts/replay_task73_memory.py`；结果：`STATISTICS/task73_memory_replay.json`。本审计**没有重跑 GPU**，而是读取逐帧结果独立重算汇总、argmax、margin 和 mismatch：

| 模式 | 动作计数 (S/F/L/R) | switch | 与实际一致 | stop_max | FORWARD logit − 最佳 YAW 的 margin | top-2 margin 最小 | margin<0.05 步数 |
|---|---|---:|---:|---:|---|---:|---:|
| carry（复现闭环） | 0/0/38/37 | 40 | 75/75 | 0.0301 | −1.318 … −0.604 | 0.00103 | 8/75 |
| reset16（每 16 帧清 hidden） | 0/0/34/41 | 34 | 71/75 | 0.0591 | −1.332 … −0.604 | 0.00420 | 7/75 |
| reset_each（每帧清 hidden） | 0/0/28/47 | 28 | 65/75 | 0.0591 | −1.171 … −0.491 | 0.04240 | 1/75 |

独立核对结果：三种模式的存储汇总与重算全部一致；`argmax(logits)==action` 逐帧全部成立；checkpoint SHA 与 `0cea7cf6…` 一致；指令文本与 episodes.jsonl 一致。carry 的 FORWARD logit 最大值 0.626，始终低于最佳 yaw（margin ≤ −0.604），说明“无 FORWARD”不是阈值/argmax 边界问题，而是系统性偏好。

语言 replay（`scripts/replay_task73_language.py`，`STATISTICS/task73_language_replay.json`）：

| 指令 | S/F/L/R | switch | stop_max |
|---|---|---:|---:|
| 原始 | 0/0/38/37 | 40 | 0.0301 |
| “Go forward along the corridor.” | 0/0/30/45 | 28 | 0.0317 |
| “Turn left and move forward.” | 0/0/3/72 | 4 | 0.0514 |
| “Turn right and move forward.” | 0/0/0/75 | 0 | 0.0886 |
| “You have arrived. Stop now.” | 0/0/0/75 | 0 | 0.1620 |

本审计核对了：五个指令的计数和均为 75、FORWARD 均为 0、stop_max 均 <0.5；由于语言 JSON 没有逐帧行，switch/stop 无法独立重算，只能查内部一致性。

**重要限制**：replay 的 75 帧是**闭环模型自己产生的轨迹**；reset16/reset_each/换指令都是在这条固定轨迹上的 off-policy 干预，不是反事实闭环。它们能说明“在这条视觉序列上，单帧/16 帧重置仍不产生 FORWARD、仍会 L/R 摆动”，不能说明“如果闭环中重置 hidden 会怎样”。因此：
- 支持“记忆跨 75 步漂移不是该单集左右振荡的必要条件”；
- 不能证明“模型输出不稳”是唯一根因；
- 不能外推到总体。

### 5.6 关键帧图像检查（只记录观察，不把视觉判断当事实）

查看的文件（`Read`）：
- `/root/rivermind-data/uav_rgb/task73-v1-cfsitl-Yqw7XH/episode/sage3d_839992/tr_1_0/rgb_00000.png`
- 同目录 `rgb_00003.png`、`rgb_00038.png`、`rgb_00039.png`、`rgb_00074.png`
- 同目录 `views_key_00.png`、`views_key_03.png`
- 专家同路线 `/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/collect_val/sage3d_839992/tr_1_1/rgb_00000.png`、`rgb_00003.png`

观察（像素层面，不做语义断言）：
1. 模型 `rgb_00000.png` 与专家 `tr_1_1/rgb_00000.png` 是同一展厅墙面的两个壁龛：左侧壁龛有带框画/陶罐，右侧壁龛挂着一件织物；模型图整体略暗、机位/朝向略不同。没有发现“完全不同的渲染域”。两图 MD5 不同，逐像素 MAE≈15.2（0–255），符合机位/朝向和渲染差异，但这不是定量域对齐证明。
2. 模型 `rgb_00003.png`（yaw 44.6°）左半是红色墙面/转角，右半是右侧壁龛；专家 `rgb_00003.png`（yaw 6.4°）画面中央是两壁龛之间的开阔地面/通道。两者因动作不同而看向不同方向，不能直接比较“同一状态”。
3. 模型 `rgb_00039.png`（yaw 74.2°，本集最大）左半被近处红色墙/柱占据，右半仍是壁龛；`rgb_00074.png`（yaw 47.1°）也可见左侧红墙/柱。描述性观察：模型在最大左偏时，左侧近景遮挡占比明显增大；这是否触发随后的右转，未验证。
4. `views_key_00.png`（视频 0 s）叠加信息：pos (0.55, 0.19, 1.25)、GT goal 4.54 m +45°、yaw 33.4°、`YAW_RIGHT`；底部动作条橙蓝交替。
5. `views_key_03.png`（视频 37.5 s）叠加信息：pos (0.43, 0.18, 1.21)、GT goal 4.58 m +30°、yaw 47.1°、`YAW_RIGHT`、`NO STOP 4.6 m | budget_exhausted`；动作条持续橙蓝交替。这些叠加坐标与 actions/pose 一致，说明视频/轨迹没有错位；但它是诊断渲染，不是独立真值。

图像检查的结论只到“同一场景、起始视图接近、模型在最大左偏时左侧近景遮挡增大”；不据此判定模型“看到了墙所以右转”。

---

## 6. 假设证据矩阵（不预设根因）

| 假设 | 支持证据 | 反驳/限制 | 当前状态 |
|---|---|---|---|
| H1 动作粒度（4 动作、hold 0.5、17.19°/步、0.15 m/步） | 振荡幅度约 1 个动作步；41 段中 34 段长度 ≤2；模型无更细的转向；教师容差 12°≈0.7 步 | 专家用同一粒度/窗口/动力学 75 步到达 0.893 m；模型与专家同 step 一致 18/75，说明粒度不是唯一限制 | **弱贡献，非充分原因** |
| H2 监督标签错误 | t5-640 train 599/5,541（10.8%）FORWARD 标签前向位移 ≤0；全部发生在“上一动作是 YAW”的过渡窗（599/984=60.9%）；稳态 FORWARD 0/4,537；t5-640 val 84/700（12.0%）同类 | YAW 方向标签在排除反向接续后 0 违规（2,225/306/3,314/485 次检查；t5-full train 跳过段内有 1 例）；模型一个 FORWARD 都没输出，不是简单复读过渡标签；t5-full 同类过渡窗 0/1,482，无对应闭环模型 | **局部成立（过渡窗口径），因果未验证** |
| H3 历史输入不足 | 适配器只吃单帧 + hidden（`direct_dino_adapter.py:28,57-73`）；训练/验证每 16 帧清 hidden（`train_direct_vln.py:314-326,465-513`），闭环 carry 75 步；离线 memory 对照 carry_episode 571/1,019 vs reset16 543/1,019 | replay reset16 仍 0 FORWARD、34 switch；reset_each 仍 0 FORWARD、28 switch；说明 75 步 hidden 漂移不是该单集振荡的必要条件；显式多帧输入未测 | **不是必要条件；显式历史未验证** |
| H4 模型输出不稳 | 离线 val action acc 544/1,019=53.39%，macro-F1 0.3698；FORWARD recall 431/700=61.6%，262/700 被分成 yaw（106 L/156 R）；YAW_LEFT precision 53/195=27.2%，YAW_RIGHT 57/248=23.0%；replay top-2 margin<0.05 有 8/75，最小 0.001；switch 步 margin 中位 0.289 vs 保持步 0.409；换指令显著改变 L/R 比例 | carry 75/75 确定性复现；FORWARD logit 始终落后最佳 yaw ≥0.49（不是 tie）；近 tie 只占 8/75；“不稳”不等于随机 | **L/R 近 tie 有支持；与“无 FORWARD”是两件事** |
| H5 执行接口/动作窗口 | direct_dino 路径无 yaw 滞回、无深度避障（`StudentAdapter` 才有，`collect_3dgs.py:206-236`）；窗口固定 0.5 s；交替转向使平均 dyaw 10.7°<名义 17.19°；UART duration 950 ms 与仿真 0.5 s 不同 | action 2→+dyaw 38/38、action 3→−dyaw 37/37；SITL trace 75/75 窗口确认，0 个 action=-1；专家在同一接口成功；无缺失确认/过期帧 | **映射正确；接口不是 L/R 反转原因；滞回/窗口是待测杠杆** |
| H6 仿真动力学 | 位置保持漂移 0.5485 m/37.5 s，净漂移 0.113 m；clearance 下降 0.1125 m；yaw 加速 4.8 rad/s²，交替时首步只有 5–11° | 方向/符号全对；无 collision、无 dynamics_anomaly；专家同动力学到达 0.893 m；漂移不决定 L/R | **次要贡献；非主要根因** |
| H7 图像过期/时序错位 | — | 75/75 帧 MD5 唯一；时间戳精确 0.5 s；oracle 窗口连续；同步 render→policy→step；推理 p50 22 ms << 500 ms；首步 678 ms 也未推进仿真时钟 | **未发现证据，基本排除** |
| H8 训练目标/类别权重（补充） | v1 使用 inverse 类权重（`train_direct_vln.py:264-277`，`train_config.json`）：SAFE 3.0555、FORWARD 0.0860、LEFT 0.4476、RIGHT 0.4109；FORWARD 权重仅为 LEFT 的 0.19 倍、RIGHT 的 0.21 倍、SAFE 的 0.028 倍；离线 val FORWARD 预测 560 vs 支持 700（欠预测），262/700 被分到 yaw；replay 中 FORWARD 始终不是 argmax | 离线 FORWARD recall 仍有 61.6%，不是全局坍塌；v2 sqrt_inverse 提高 accuracy 但 macro-F1 下降；没有闭环对照 | **该单集“无 FORWARD”的强候选；因果未验证** |
| H9 语言/视觉条件（补充） | 换指令：forward 文本 30/45，left 文本 3/72，right 文本 0/75，stop 文本 0/75（stop_max 0.162）；FORWARD 恒 0；语言 check 记录 argmax 改变 12/50 | 语言 replay 是 off-policy、只有汇总；模型训练时每集一句指令；不能证明语义理解失败；stop 文本不触发 STOP 可能与阈值/训练正例少有关 | **可能影响 L/R 平衡；非唯一根因** |

---

## 7. 失败轨迹索引

文件：`failure_track_index.json`。

### 7.1 闭环失败（1 条）

- task73 `sage3d_839992/tr_1_0`，direct_dino v1，75 步，`terminal_reason=budget_exhausted`，`SR=0/1`，`NE=4.5769 m`，`collision=0/75`，`stopped=false`，`stop_rate=0/1`。
- 证据：actions 75、trace 75、SITL trace 375、vln_eval；选择偏差：collect_val 样本、参与 v1 模型选择、fixture 明示 “smoke only”。
- 缺失证据：原 trace 无 raw logits/stop prob；无真实飞控确认；单集。

### 7.2 采集终止（18/90 集，不是任务失败）

`t5-640-batch` 的 90 个采集集里，72 集以 `agent_stop` 结束，18 集不是：

| 类型 | 集数 | 分布 | 说明 |
|---|---:|---|---|
| collision | 6 | 全在 collect_train | 碰撞截断；最后一行 `collision=true`，`--drop-collision` 会丢该行 |
| budget_exhausted | 12 | train 10 + val 2 | 跑满预算未喊停；不一定是任务失败 |

逐集 key、步数、动作计数、collision 行、stop 正例在 `failure_track_index.json → collection_failures`。该索引明确区分“采集终止原因”和“任务失败”，不把 budget_exhausted 当作失败率。

### 7.3 动作退化集（不是失败）

- t5-full train：94/463 集、3,760 帧全 SAFE；val：15/70 集、600 帧全 SAFE。共 109/533 集、4,360/21,320 帧。动作多样性为 0，不能用于动作学习/评估。
- t5-full 旧 schema 没有 terminal_reason/completed/stopped_by_agent，也没有 STOP 正例；不把它列入失败轨迹。

---

## 8. 未确认点与最可能解释（按证据强度排序，不宣称唯一根因）

1. **无 FORWARD 的原因**（最强观察，因果未定）
   - 事实：replay carry/reset16/reset_each 三模式、5 种指令，FORWARD 均为 0/75；FORWARD logit 始终比最佳 yaw 低 0.49–1.33。
   - 候选：inverse 类权重把多数类 FORWARD 压到 0.086；该路线的视觉状态（壁龛/红墙）在训练中更多对应转向；语言条件没有把“前进”编码进来。离线 val 的 FORWARD recall 61.6% 说明不是全局坍塌，而是状态相关。
   - 需要：在同一 75 帧上做 logit 分解/注意力/遮挡实验；在多集上测 forward margin；闭环强制 FORWARD 干预。
2. **L/R 极限环的触发**（多种证据，未分离）
   - 事实：40/74 反转；8/75 步 top-2 margin <0.05；switch 步 margin 中位更低；最大左偏时左侧近景红墙占比增大；换指令改变 L/R 比例。
   - 候选：视觉近景（墙/柱）触发右转、离开后再次左转的视觉反馈环；L/R 近 tie 的噪声；语言/目标表示弱。replay reset 仍摆动，说明 per-frame 视觉策略已足以在这条轨迹上产生摆动，但 off-policy 不能证明闭环因果。
3. **过渡窗 FORWARD 标签**（局部事实，因果未定）
   - 599/5,541（10.8%）FORWARD 标签在上一动作是 YAW 的窗口前向位移 ≤0；稳态 FORWARD 0/4,537。需要重标/丢弃/加权消融才能判断影响。
4. **原始代码版本不可逐字复现**
   - trace 字段与当前 adapter 的 `_record_trace` 不一致；commit 晚于 run；run 使用未提交工作树。行为可由 replay 复现，但 trace writer/其他日志字段不可从 HEAD 复现。
5. **源 key 重映射**
   - 运行时 tr_1/0（instruction_index 0）vs fixture proof tr_1/1（source_instruction_index 1）；专家对照必须用 fixture proof，不能用 episodes.jsonl 的显示 key。
6. **没有真实飞控/UART 确认**
   - UART 是 placeholder；本次闭环走 cf_sitl_proc；trace 是仿真执行器回报。不能据此说“飞控已确认”。
7. **单集与选择偏差**
   - 1 个 episode、来自 collect_val、参与 v1 模型选择；不能估计总体 SR，也不能把该集的振荡外推为所有 direct-DINO 路线。

---

## 9. 后续可验证实验建议（未实施）

所有实验都只读/离线或另行授权；这里只给分母和指标。建议先冻结协议，再跑。

### E1. 冻结 v1 的多集闭环矩阵（不训练）

- 臂：baseline / hidden reset16 / 显式 yaw 滞回（沿用 `StudentAdapter` 的 0.03 margin 或固定 2 步锁存）/ 动作窗口 1.0 s（保持同一 CLI，显式记录）。
- 分母：预注册的 N 条路线 × 3 seeds；若用现有 val 15 条，则每臂 45 集（这是开发集，存在选择偏差）；若要无偏，先冻结一组未参与模型选择的新路线，再跑同样 45 集/臂。
- 指标：SR、OSR、SPL、NE、collision_rate、stop_rate（分母=集数）；forward_fraction（FORWARD 步/总步）；L/R reversal_rate（反转对/相邻对）；switch_per_m；段长中位；top-2 margin<0.05 的步占比；每集逐步 trace。
- 判定：预注册“baseline 与干预的 reversal_rate 差”及置信区间；单集不作为结论。

### E2. 同一 75 帧的离线动作头诊断

- 分母：75 帧 × 3 hidden 模式（已做）+ 15 条 val 路线的首 75 帧（若可离线取帧）。
- 指标：FORWARD logit − 最佳 yaw 的 margin 分布；FORWARD argmax 率；L/R top-2 margin 分布；遮挡红墙区域前后的 logit 变化。
- 目的：区分“视觉状态导致无 FORWARD”与“动作头全局偏置”。不需要仿真/飞控。

### E3. 训练目标消融（需训练授权）

- 分母：75 train / 15 val（与 v1 相同）；臂：inverse（v1）/ sqrt_inverse（v2）/ uniform / inverse 但 FORWARD 权重下限 0.2。
- 离线指标：action acc、macro-F1、per-class P/R/F1、FORWARD recall、STOP TP/FN/FP（分母 13 正例/1,006 负例）。
- 闭环指标：E1 的 45 集/臂；重点看 forward_fraction 和 reversal_rate。
- 注意：v1/v2 的 trainer SHA 不同，不能把 v2 当严格单变量；E3 必须固定同一 trainer SHA。

### E4. 标签口径消融（需训练授权）

- 分母：t5-640 train 5,541 个 FORWARD 标签；其中 599 个“上一动作是 YAW 且前向投影 ≤0”的过渡窗。
- 臂：原样 / 丢弃 599 / 改为“保持上一 YAW 动作” / 用实际 dyaw 重新标注为 LEFT/RIGHT。
- 指标：离线 per-class 混淆、FORWARD recall；闭环 E1 的 forward_fraction、reversal_rate、SR。
- 目的：验证 H2 的因果性；若四臂闭环无差异，则标签过渡不是主因。

### E5. 历史/记忆闭环消融

- 分母：N 路线 × 3 seeds；臂：单帧+carry hidden（v1）/ 16 帧 reset / 4 帧显式堆叠 / 4 帧堆叠+16 帧 reset。
- 指标：同 E1；另加 hidden norm、top-2 margin、动作熵。
- 注意：replay 已提示“reset 不消除摆动”，E5 要检验的是**闭环中**换历史是否改变动作分布，不是重复 off-policy。

### E6. 同状态教师诊断（不飞行）

- 用 `planner.OccAstarTeacher`（特权占据栅格 + waypoint）在模型 75 步的 pose_before 上离线出动作（只用于诊断，不作为模型输入）。
- 分母：75 步（单集）；扩展时 N 集 × 每集步数。
- 指标：教师动作分布、与模型动作一致率、教师是否在这些状态给 FORWARD、教师 goal-stop/plan_fail 次数。
- 目的：判断“模型状态是否本来就应该前进”，以及模型是否在教师会给 FORWARD 的状态下持续转向。

### E7. UART 固件在环验证（上真机前，需固件/硬件授权）

- 分母：4 动作 × 每动作 N 帧（建议 N=100）+ 心跳/TTL/duration 边界用例。
- 指标：编码/解码一致率、CRC 错误、seq 丢帧、ttl/duration 到期回 SAFE、action=-1 比例、上游超时 SAFE。
- 明确：placeholder 协议未验证，不能直接上真机；本审计未发任何 UART 帧。

---

## 10. 可复现命令与产物

### 10.1 复现

```bash
cd /root/claude-code-backup-20261028/audit-2026-12-04-alvln
/usr/bin/python3 -I -B scripts/action_verify.py
/usr/bin/python3 -I -B scripts/action_chain_draw.py
# 可选渲染预览
rsvg-convert -w 1680 -h 985 ACTION_CALLCHAIN.svg -o evidence/action/action_chain_preview.png
```

`scripts/action_verify.py` 只读：不导入仿真、不写原仓库、不打开串口；UART 部分只用 `tools/uart_action.py`/`uart_codec.py` 的纯函数。它不会读取 `t5-full-1155/test`。

### 10.2 产物

| 文件 | 内容 |
|---|---|
| `ACTION_ANALYSIS.md` | 本报告 |
| `ACTION_CALLCHAIN.svg` / `evidence/action/action_chain_preview.png` / `ACTION_CALLCHAIN.mmd` | 动作链路图（SVG/预览/Mermaid） |
| `STATISTICS/action_stats.json` | 枚举/UART 核对、四份数据统计、75 步逐步表、专家对照、replay 交叉核对 |
| `failure_track_index.json` | 1 条闭环失败 + 18 条采集终止 + 动作退化集 |
| `scripts/action_verify.py` | 可复现离线只读验证脚本 |
| `scripts/action_chain_draw.py` | 动作链路图生成脚本 |

### 10.3 关键代码行号索引

| 主题 | 位置 |
|---|---|
| 动作枚举 | `sim/3dgs/planner.py:20`；`sim/tools/teacher.py:20`；`proto/direct_vln.py:37`；`proto/direct_dino_adapter.py:11-13`；`sim/cf_sitl/include/cf_sitl.h:9-11`；`sim/cf_sitl/exec/executor.h:14`；`tools/uart_action.py:21` |
| 教师决策 | `sim/3dgs/planner.py:419-468`（braking 364-417；容差 50-56；滞回 378-408） |
| 采集/标签 | `sim/3dgs/collect_3dgs.py:530,541-542,546,573-606,657` |
| 训练标签 | `proto/train_direct_vln.py:207-225,264-277,314-326,350-371,465-513` |
| 模型输出 | `proto/direct_vln.py:301-302,312-330` |
| 适配器 | `proto/direct_dino_adapter.py:57-94,96-126` |
| 闭环策略 | `sim/3dgs/run_vln.py:112-126,624-625,652-663,1032` |
| 动作窗口/执行 | `sim/3dgs/dynamics.py:254-290`；`exec/executor.c:191-199` |
| 指标 | `sim/3dgs/vln.py:355-380,427`；`run_vln.py:1089-1140` |
| UART | `tools/uart_action.py:194-200,220-258,369-440`；`tools/uart_codec.py:193-198,269-302`；`config/uart_protocol.example.json` |

---

## 11. 单集边界声明

本报告中的 75 步振荡、专家对照、图像观察均来自 **1 个 episode**，且该 episode 来自 `collect_val`、被 fixture 标注为参与 v1 模型选择的开发样本。它只能证明“这 1 次 run 发生了什么”，不能估计 direct_dino 的总体成功率、不能证明振荡在所有路线/所有模型上存在、也不能把任一根因假设升级为结论。数据集统计是全量 split 的汇总，但 t5-640 是 m3-retrain 的重渲染，不是独立新增数据；t5-full 是旧 schema/旧教师，不能与 t5-640 直接合并比较。
