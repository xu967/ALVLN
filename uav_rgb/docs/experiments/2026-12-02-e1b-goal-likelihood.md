---
experiment: E1-b
date: 2026-12-02
status: complete
dataset: locator-dense/fresh
---

# E1-b 候选目标似然可分性

**裁决：整体配对 AUC 为 0.405（51/126，95% CI 0.269–0.548），低于预设门槛 0.600，砍掉以本探针的 CLIP 原型分数为证据的信念更新。**

## 结果

| 分层 | 回合 | 航线簇 | 帧 | 真目标胜出 | 配对 AUC（95% CI） | 真目标全场景 Top-1（95% CI） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 总体 | 43 | 27 | 126 | 51/126 | **0.405（0.269–0.548）** | 0/126（0.000–0.000） |
| 同类 | 26 | 15 | 78 | 28/78 | 0.359（0.188–0.538） | 0/78（0.000–0.000） |
| 异类 | 17 | 14 | 48 | 23/48 | 0.479（0.262–0.667） | 0/48（0.000–0.000） |
| 真值航点投影在画面内 | 22 | 16 | 40 | 20/40 | 0.500（0.256–0.750） | 0/40（0.000–0.000） |
| 真值航点投影在画面外 | 39 | 24 | 86 | 31/86 | 0.360（0.218–0.519） | 0/86（0.000–0.000） |

所有分层的平局数均为 0。每个配对来自同一帧，AUC 按用户指定口径取 `P(sim_true > sim_chosen)`，平局计作未胜出。Top-1 要求真目标在当前场景目标表里唯一最高。两指标均按帧计数。95% CI 用 `(scene, route_name)` 做百分位 bootstrap，10,000 次，随机种子 0，保留同航线跨种子重复和多帧的相关性。分层按各自出现的航线重采样，回合和航线可跨视野层出现。Top-1 的 bootstrap 区间因全零而退化，不能据此断言总体成功概率为零。画内样本的配对 AUC 正好为 0.500，且区间较宽。

## 样本与评分口径

- 从定位罗盘 `fresh` 三个种子的 180 集中读取首个可还原选中目标位置的 grounding trace，按 `closed_loop_report.py why` 的坐标还原方式，与真值航点算水平欧氏距离并筛选 `>1 m`。种子 0、1、2 分别保留 16、12、15 集，均闭环失败，精确等于 1 m 和归因缺失均为 0 集。类别以物体名去掉尾部 `_编号` 比对，多别名沿用 `same_class`。见 [closed_loop_report.py:108](<../../tools/closed_loop_report.py#L108>)、[closed_loop_report.py:126](<../../tools/closed_loop_report.py#L126>)。
- 每集尝试第 0、5、10 步，共请求 129 帧，实得 43、42、41 帧。种子 1 的 `sage3d_841012/tr_41_5` 缺第 5、10 步，种子 2 的 `sage3d_839992/tr_55_14` 缺第 10 步。保留两集的已有帧。真目标按真值航点坐标和名字匹配，选中目标按还原坐标和 trace 别名匹配。两者均要求最近的同名目标在 2 cm 内。
- 原型采用水平距离 ≤1.5 m 的所有库位姿。库缓存 token 与闭环帧均走原定位器的 `describe`，取 49 个 patch token 的均值并 L2 归一化。再对每个目标的库描述子求均值、归一化，与闭环帧做余弦。324 个目标都有图像原型，每目标 509–数千个位姿，文本回退为 0 个。若目标没有近位姿，脚本用目标名生成 CLIP 文本句向量，并将该场地所有候选与查询投影到同一个 512 维空间。见 [probe_goal_likelihood.py:72](<../../tools/probe_goal_likelihood.py#L72>)、[locator.py:53](<../../proto/locator.py#L53>)。
- 视野分层投影的是 manifest 中的真值**航点**。取首帧的初始机体四元数，后续帧按 `rgb_ts` 配对 SITL `trace.jsonl` 的姿态，动作前位置与 trace 位置校验在 1 µm 内。合成机体四元数、相机安装位置及俯仰，使用 manifest 的相机内参和渲染裁剪范围判定投影是否落入图幅。真值仅用于离线分层。见 [probe_goal_likelihood.py:113](<../../tools/probe_goal_likelihood.py#L113>)、[scene.py:396](<../../sim/3dgs/scene.py#L396>)。

| 场地 | 全候选原型 | 文本回退 | 用到的去重库位姿 | 评分帧 |
| --- | ---: | ---: | ---: | ---: |
| `sage3d_839992` | 82 | 0 | 31,532 | 53 |
| `sage3d_840139` | 108 | 0 | 57,693 | 30 |
| `sage3d_841012` | 60 | 0 | 21,164 | 22 |
| `sage3d_841150` | 74 | 0 | 25,658 | 21 |

## 复现与验证

以下命令在远端创建独立复现目录。省略 `--out` 时，默认写入正式结果路径，若已存在则退出。

```bash
cd /root/claude-code-backup-20261028/code/uav_rgb
D=/root/rivermind-data/uav_rgb
R=$(mktemp -d "$D/tmp/e1b/repro.XXXXXX")
CUDA_VISIBLE_DEVICES=GPU-4910bb04-2d00-ca81-f64a-2031568758ad \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  "$D/envs/vlm-venv/bin/python" -Bu tools/probe_goal_likelihood.py \
  --out "$R/goal_likelihood.json"
```

- 正式执行于 2026-12-02 07:38:14–07:38:32（UTC+08:00），PID/PGID `364678`，`setsid nohup` 启动并退出 `rc=0`。脚本计时 14.33 s，PyTorch CUDA 峰值分配 915.47 MiB。远端固定 RTX 2080 Ti、Python 3.12 环境、PyTorch `2.7.1+cu128`、transformers `5.23.0`。起跑前显存空闲 20,441 MiB。
- 只读复核重算了 126 帧的比分、总体计数和置信区间，均与 JSON 一致。用 CPU 上的真实 CLIP 投影头与两个合成原型测试了文本回退的维数和归一化。正式数据中的文本回退样本为零。
- 运行所用仓库 HEAD 为 `3094be8`，新增脚本的 SHA-256 为 `f4a0a4d0ac016315005553d0944c35ee0bddab8eb1a16cf197e5a9c9e3fd14f8`，本地镜像与远端一致。结果 SHA-256 为 `c5364b384a54c210f0896f9844cd707aca6ac466f1fee4508afd4caf40a0063d`。JSON 保存逐帧配对分数、投影坐标、原型来源和输入清单哈希。见 [结果 JSON](</root/rivermind-data/uav_rgb/tmp/e1b/goal_likelihood.json>)、[运行日志](</root/rivermind-data/uav_rgb/tmp/e1b/run.log>)、[完成标记](</root/rivermind-data/uav_rgb/tmp/e1b/DONE>)。

## 未覆盖项与局限

- 航点在视锥内只是几何代理。物体自身的像素级可见性、遮挡和朝向未核验。库原型包含近位姿的全部朝向，且邻近目标可共享库帧，分数混入场地背景信息。见 [probe_goal_likelihood.py:72](<../../tools/probe_goal_likelihood.py#L72>)、[probe_goal_likelihood.py:113](<../../tools/probe_goal_likelihood.py#L113>)。
- 回放仅覆盖四场景中原定位罗盘已选错的回合及其前 11 步，较短回合的缺帧未填补。只测了单帧排序，未校准概率，也未估计序贯后验或闭环成功率变化。见 [probe_goal_likelihood.py:47](<../../tools/probe_goal_likelihood.py#L47>)、[probe_goal_likelihood.py:183](<../../tools/probe_goal_likelihood.py#L183>)。
- 按任务约束未重训、未跑全仓门禁，未提交，也未改动定位器、仿真器或数据盘上的已有文件。两份仓库新增文件是探针和本记录。见 [check.sh](<../../tools/check.sh>)。
