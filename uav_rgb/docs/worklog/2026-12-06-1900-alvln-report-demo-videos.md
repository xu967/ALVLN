# ALVLN 汇报演示视频：Ground Truth 回放与 Direct VLN v2 真实闭环

- 时间：2026-12-06 19:00
- 范围：`sage3d_839992` 开发集 episode `tr_1/1`、Direct VLN v2、3DGS/CF-SITL 录像、AI-Auto ALVLN 路径映射
- 结论：完成三段真实视频；Ground Truth 成功，Ours v2 闭环真实失败（提前 STOP），Baseline 使用 A* Teacher 特权上界并成功；OpenFly V2 NOT_RUN

## 做了什么

- 确认真正的 ALVLN 工程是 `/root/rivermind-data/claude-code-backup-20261028/code/uav_rgb`，不是上游 `/root/rivermind-data/uav_rgb/airvln-runtime-ubuntu/AirVLN`。
- 复用 `t5-640-batch-20261204-0205/collect_val/sage3d_839992/tr_1_1` 的 640×640 原始帧、原始专家动作和原始 trace，合成 Ground Truth 四格回放。`replay_report.json` 记录 75 步位姿偏差为 0、`faithful=true`，没有 A* 重规划。
- 用 v2 checkpoint 在隔离 fixture 上跑真实 Direct-DINO 闭环：22 步，11.0 s，路径 3.10 m，第 22 步 STOP，距目标 3.283 m，无碰撞。停止概率 0.586，停止瞬间动作 argmax 仍为 `FORWARD_SLOW`。
- 用项目现有 `sim/3dgs/video.py` 四格录像器重新合成两段视频，标题和结果明确标注；输出 H.264、yuv420p、2560×1440、10 fps。
- 生成 `results/manifest.json`、`results/metrics.json`、`results/SUMMARY.md`、`logs/*.log`、`status.json`、`run.sh`、`run.pid`，并打包 `/root/rivermind-data/uav_rgb/ALVLN_report_demo_20261206.zip`。
- 在 `sim/3dgs/run_vln.py` 的 Direct-DINO checkpoint 门禁中增加 v2 授权路径和 SHA-256 固定，保留单路线 fixture、640×640、grounder=none、显式 STOP、200 帧预算等全部检查；没有关闭 Hook 或权限机制。
- 修正 `/root/rivermind-data/ai-auto-config/config.json` 的 ALVLN root 为真正工程目录，`read_only_paths` 增加数据盘和 DINOv3 权重；重启监听进程，PID 1556674。
- 写工作日志、报告和 HTML；HTML 使用相对路径 `videos/demo/*.mp4`，无外部依赖。

## 没做什么

- 没有运行 OpenFly V2。官方代码/权重不在本机，本地 `openfly_v2` 是 AirSim 上的 CMA/Seq2Seq 旧线，场景、动作、任务都不同。第三段改用同场景 A* Teacher 特权上界，明确标注它不是 OpenFly V2，也没有生成 OpenFly V2 占位 MP4。
- 没有训练新模型，没有改数据、权重、飞控固件或算法。
- 没有跑多条路线。只选了一个允许的开发集 episode，不能给出总体 SR。
- 没有做真机飞行。当前全部结果来自 3DGS 渲染和 CF-SITL 固件在环。
- 没有在服务器上找到 V7 HTML。只有 exchange 中的 Draft 01 页面，报告在该版式上重写；如果本地有 V7，需要再合并。
- 没有把 MP4 或权重提交到 GitHub。
- 没有给 AI-Auto 的 ubuntu worker 增加写权限。真正工程目录是 root 所有，ubuntu 可读不可写；AI-Auto 的写任务仍可能因 OS 权限失败，本轮没有改项目属主或 ACL。

## 待确认

- 是否要把 Direct-DINO checkpoint 白名单的 v2 改动提交到 ALVLN Git。
- 是否要给 `ubuntu` 运行用户配置项目写权限或 ACL，让 AI-Auto 能直接执行写任务。
- 是否补跑 v1 或换 STOP 阈值做对照。当前 v2 的失败是真实结果，没有为了成功去调阈值。
- 是否把本地 V7 HTML 合入本报告。

## 验证到哪一步

| 项 | 结果 |
| --- | --- |
| `ffmpeg -v error -i ground_truth.mp4 -f null -` | 通过，完整解码，退出 0 |
| `ffmpeg -v error -i ours.mp4 -f null -` | 通过，完整解码，退出 0 |
| OpenCV 解码帧数 | ground_truth 390 帧；ours 125 帧 |
| `sim.3dgs.test_direct_integration` | 13/13 通过 |
| Ground Truth 回放忠实度 | 75/75 步，最大位置偏差 0.0 m，`faithful=true` |
| Ours 闭环指标 | SR 0/1，NE 3.283 m，stop_rate 1.0，collision_rate 0.0 |
| HTML 相对路径 | `ground_truth.mp4`、`ours.mp4` 存在；`baseline.mp4` 不存在且标 NOT_RUN |
| ZIP | 19 MB，包含 HTML、视频、日志、清单、脚本 |

## 风险与遗留

- 单条开发集样例，不能外推成功率；该 episode 参与过选模。
- v2 STOP 头在验证集 0/13 召回，本次却在 3.28 m 外以 0.586 概率触发，说明 STOP 头和动作头冲突。
- 动作准确率 67.12% 但 macro-F1 0.3301，SAFE_NEUTRAL 预测为 0，类别不平衡问题仍在。
- AI-Auto 的 ALVLN 映射已修正，但 ubuntu 无写权限；若要自动执行写任务，需要单独处理权限。
- 系统盘仍接近满，报告和视频全部放在数据盘。

## 更新 2026-12-06 20:00 · forest_e1 森林避障补充视频

### 做了什么
- 用项目现有 `sim/tools/scene_forest.py`、`scene_gen.py`、`eval_closed_loop.py --record-video` 生成 3 段 forest_e1 视频，Gazebo 随机圆柱森林，E1 MINI + CF-SITL，A* Teacher 特权避障。
- 跑法：`DISPLAY=:99 UAVRGB_RENDER_BACKEND=software`，Xvfb 软件渲染；每段 52–70 步，1.0 s 或 0.5 s 动作窗口，1280×720、10 fps。
- 结果：
  - sparse seed 7：60 步，无碰撞，60 步预算内未穿过 x=6.0 m 目标线，INCOMPLETE。
  - medium seed 3：52 步，路径 7.37 m，发生接触碰撞，COLLISION。
  - dense seed 1：52 步，路径 8.45 m，穿过目标线且无碰撞，SUCCESS，SPL 0.837。
- 视频、eval、日志和 `run_forest.sh` 已放入报告目录，HTML 增加“森林障碍绕行补充”一节。

### 没做什么
- 没有把 forest_e1 说成语言导航或 Direct VLN 结果；A* Teacher 读取真值障碍图，是特权控制。
- 没有使用 OpenFly V2 名称或权重。
- 没有重训，没有改 scene_forest / teacher / 仿真参数。

### 验证到哪一步
| 项 | 结果 |
| --- | --- |
| 三段 MP4 `ffmpeg -f null` | 全部退出 0 |
| forest_e1 视频编码 | H.264、yuv420p、1280×720、10 fps |
| medium / dense 仿真 | Gazebo + CF-SITL，Xvfb 软件渲染 |
| HTML 相对路径 | 3 个 `videos/forest/*.mp4` 存在 |

### 风险与遗留
- sparse 段没有穿过目标线，medium 段碰撞，只有 dense 成功；不能据此报森林总体成功率。
- A* Teacher 是特权上界，不是学习策略；forest_e1 与 SAGE 语言任务不能混表。
- 软件渲染每步约 3–4 s，三段合计约 10 分钟；未做并行。
