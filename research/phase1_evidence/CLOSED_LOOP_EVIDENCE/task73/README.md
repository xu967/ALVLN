# task73 单集闭环证据

> `$D=/root/rivermind-data/uav_rgb`。

- 路径：`$D/task73-v1-cfsitl-Yqw7XH`
- 类型：Direct DINO v1，CF-SITL，单集 75 步，explicit STOP。
- 选择偏差：路线来自 `collect_val`，参与过 v1 模型选择；只能当 smoke，不能估计 SR。
- 结果：LEFT 38/75、RIGHT 37/75、FORWARD 0、STOP 0；路径 0.5485 m；NE 4.5769 m；SR 0/1；budget_exhausted；无碰撞。

## 文件

| 文件 | 说明 |
|---|---|
| `actions.jsonl` | 原始逐步 action_expert/action_executed/stop_requested/pose_before/pose_gt/frame/时间戳 |
| `direct_dino_trace.jsonl` | 原始 decision 级 trace（step/action_name/action_code/stop_requested/latency/reason）；**无 raw logits** |
| `trace.jsonl` | CF-SITL 10 Hz 执行器回报（375 个样本） |
| `oracle.jsonl` | 动作后位姿与 action window |
| `episode_manifest.json` | 场景、相机、waypoint、停止模式、终态 |
| `episodes.jsonl`、`vln_eval.json` | 评测口径与结果 |
| `WORKLOG.md`、`run.log`、`DONE` | 运行记录；`DONE rc=0` 18:38:19 |
| `task73_step_table.csv` | **派生表**：每步 frame/帧 SHA/字节、动作、pose、stop、v1/d2 离线 STOP 概率、instruction |
| `VIDEO_INFO.json` | `views.mp4` 的 SHA/大小/元数据；视频本身未上传 |

## 连续图像/视频缺失

- 75 张 `rgb_*.png` 和 `views.mp4` 是本集连续视觉证据，但来自 SAGE/InteriorGS 场景，许可禁止再分发；**未上传**。
- 本地路径：`$D/task73.../episode/sage3d_839992/tr_1_0/rgb_00000.png ... rgb_00074.png`、`views.mp4`。
- `task73_step_table.csv` 保存每帧文件名、字节、SHA-256，网页端可核对帧身份；但不能看到像素。
- `views.mp4` SHA-256 `95662181a63c425de22023073aa67ac662c95b5e92a2b1066ab9db49d69ac9e0`，2,734,568 B；WORKLOG 记 390 帧、1280×720、10 fps。

## 读法

- 75 步全部 `stop_requested=false`；raw trace 没有 STOP 分数。
- `task73_step_table.csv` 的 `stop_prob_v1_offline`/`stop_prob_d2_offline` 是离线重放分数，不是原始 trace；v1 carry 75/75 复现实际动作，D2 为 LEFT 60/RIGHT 15。
- 不要把 `action_expert` 当教师标签：direct_dino 路径把它写成执行动作；同路线专家对照在 `STOP_EVIDENCE`/审计报告中。
