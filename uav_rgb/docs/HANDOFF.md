# 交接：uav_rgb 无人机视觉语言导航

最后更新 2026-11-30。接手先读这一页，再读 [现行计划](PLAN_2026-11-29_language_student.md) 和 [progress.md](../progress.md)。
11 月 27 日之前的交接全文在 Git 历史里（`git show e868f94:docs/archive/HANDOFF-until-2026-11-27.md`），只作溯源。

## 1. 要做的事

一架约 100 g 的小四轴，机上小模型只看单目 RGB 和一句指令，飞到指令说的那个东西跟前，自己停下。
门槛在 [ROADMAP.md](ROADMAP.md) 阶段 3：SR ≥ 50%，正确指令比打乱指令的 SR 增益显著（p < 0.01）。

成功 = 没撞 + 自己喊停 + 停在目标 1 m 圈内。评测口径见 [EVAL_STANDARD.md](EVAL_STANDARD.md)，报数字前必读。

## 2. 现在走到哪

**报数口径**：2026-12-02 起，正式报数用 `final` 组（每场地第 71 条之后的 train 航线，见 [EVAL_STANDARD.md §5.7](EVAL_STANDARD.md)）。
`holdout` 组（第 56–70 条）11 月 30 日已经飞过，数字在下面，之后只作旧结果对照。
`fresh` 组（第 26–40 条）11 月 29 日旧库是 0.444，12 月 2 日换密集库（compass-v4）重跑是 0.500；两组都不要和 holdout 混表。

**11 月 30 日 holdout（没飞过的 60 条航线，三个种子，各 60 集；`$D/exp-locator-holdout-seed{0,1,2}-20261130/`）**：

| 环节 | SR | 说明 |
| --- | ---: | --- |
| 地图教师（A* + 真值位姿） | 0.928 | 任务本身的上界 |
| 学生 + 真值方位 | 0.622 | 方位来源能到的上限；与教师的差是学生自己撞墙 |
| 学生 + 定位给的方位，目标给真值 | 0.611 | 加密图像库之后，定位这一段与真值方位逐集配对 p = 0.86，已经不是瓶颈 |
| **学生 + 定位罗盘，按指令选目标** | **0.439**（0.417–0.483） | 逐集配对：选对目标的 45 集成功 29，选错的 15 集没有一集成功（种子 0） |
| 消融：不做航位推算 | 0.328 | 航位推算贡献 11 个点 |
| 学生，没有方位 | 0.000 | 下界 |
| 学生 + 方位网络（M4-0c，目标给真值 / 按指令选） | 0.306 / 0.228 | 离线「差一桶内」0.932 但闭环失败；「到达」召回只有 0.22（[M4-0c](experiments/2026-11-30-bearing-net-m4-0c.md)） |

**离门槛还差什么。** 从教师的 0.928 到 0.439 分三段：

1. 学生自己撞墙（0.928 → 0.622），集中在 841150（真值方位下 13/45，教师 38/45）。动作契约和重训，计划 M3。
2. 定位给的方位不如真值方位（0.622 → 0.611），已经很小；840139 加密图像库后不再集中在那里。
3. 新说法选错目标（0.611 → 0.439），这是现在最大的一段：错的约一半是同类物体，一句例句都没有的目标从来选不中。计划 M2-7 / D8。

**12 月 2 日 E2 停机/弃权三臂（开发集 94 集，三种子）**：`near09` 0.461/0.410/0.286、`hold2` 0.511/0.436/0.302、`abstain` 0.483/0.410/0.270，
基线 `locator` 0.500/0.436/0.302。三条零训练臂都没达到 +3 pp 或撞墙降 5 pp（`hold2` 只 +1.1 pp 且每米切换 2.73→3.73），不采纳；下一项是 E3 动作契约。

**12 月 2 日 M3 重训验收（E3 契约：前进 0.7 m/s²、偏航 4.8 rad/s²、转向反向迟滞 0.03，开发集三种子）**：
教师 0.883/0.923/0.810 → 0.861/0.744/0.667，真值方位 0.778/0.872/0.540 → 0.717/0.872/0.587，定位罗盘 0.500/0.436/0.302 → **0.444/0.436/0.254**。
教师退步全在停率、撞墙不变，说明「到点停住」被动作限幅拖慢；迟滞阈值 0.03 太小，每米切换几乎没降（2.727→2.702）。**当前参数不采纳**，
先回退契约做隔离（`forward_accel_mps2=0`、`yaw_accel_rps2=0`），再决定只保留哪一项或转 E4。记录 `experiments/2026-12-02-m3-retrain.md`，产物 `$D/exp-m3-dev-seed{0,1,2}-20261202/`。

**12 月 2 日密集库重跑（三组，种子 0/1/2，代码 `700200b`，[结果](results.md#2026-12-02-主表三组compass-v4-密集图像库)）**：
`fresh` 上定位罗盘 **0.500**（旧库 0.444）、目标给真值 0.689（旧 0.594）、撞墙率 0.233（旧 0.322）；
`seen_test` 0.436、`pairs` 0.492（两个都成功 0.283，McNemar 三个种子 p = 9.1e-13 / 2.3e-10 / 3.6e-12）。
教师/真值方位/没有方位三条臂与旧库那遍逐位相同，说明只有图像库变了。**fresh 是跟踪组，0.500 不能替代 holdout 的 0.439；正式报数等 `final`。**
逐集归因：fresh 的 90 个失败里 43 集选错目标（0 成功，60% 是同类物体）、47 集选对但学生没飞成；后者里撞墙 34/47（72%）、不停 9、停错 4，
  只有 5 集进过 1 m 圈（2026-12-02 复核）。定位误差中位 0.20 m。

指令在起作用：11 月 29 日 fresh 组的同起点任务对，三种子里给正确指令成功 34、29、33 个（各 80），换另一句后仍停在原目标的 2、1、1 个，
McNemar 三次都 p < 1e-8。ROADMAP 阶段 3 的两条门槛，「正确对打乱 p < 0.01」过了，「SR ≥ 0.50」差 6.1 个点（holdout）。

**上一版口径（fresh，11 月 29 日晚，`$D/exp-locator-fresh-seed{0,1,2}-20261129/`）**：教师 0.883、学生+真值方位 0.778、
定位（目标给真值）0.594、定位罗盘按指令选目标 0.444、没有方位 0.000。旧的 0.625 是在学生练过的航线、分类器背过的句子上量的，不要再引用。
11 月 24 日到 27 日那批带语言的闭环实验都建立在恒为「右」的 VLM 输出上，结论不能用。

学生 `text_dim=0`，没有读过一个词。语言由定位罗盘变成「方位桶 + 是否到达」两个量，经 3 字节条件送给学生。
**D7 已定（2026-12-02，用户授权自行决定）：短期走路线二**（地面站选目标 + 机上定位/查表）；M4-0c 的闭环结果说明路线一原样不可行。
端到端自有方案见 [执行计划 2026-12-02](PLAN_2026-12-02_next.md) §5。

## 3. 本轮的方法：测地方位场 + 定位罗盘

前提：场地预先扫描过（3DGS），有占据地图、目标表（名字和位置）和一份图像库。

**测地方位场**：对每个目标算一次全图最短路，场地里任何位姿都能查出「朝哪个方向走、还剩多远、到没到」。
定义与学生训练时用的 `vln.subgoal_bearing_bin` 相同，所以学生不用重训。

**定位罗盘**每一步做三件事，只用机载图像、指令和自己发出的动作：

| 步骤 | 文件 | 说明 |
| --- | --- | --- |
| 图像库 | `tools/make_compass_data.py` | 每个场地撒位姿渲染，每张图记着位姿。位姿数看场地大小：每个可撒点的格子（0.1 m 见方）3 个，不少于 24,000；产物 `$D/datasets/compass-v4/<场景>/` |
| 定位 | `proto/locator.py` 的 `Site.candidates`、`fuse`、`dead_reckon` | CLIP 特征检索最像的 5 张库图，用航位推算筛掉不连贯的；图像一侧没有要训练的参数 |
| 选目标 | `proto/locator.py` 的 `fit_goal_classifier`、`Site.pick_goal` | 指令句向量过线性分类器，分到目标表里的某一个；每个场地现训，约 1 秒。要认的句子如果在例句里，先拿掉它重训再分 |
| 查场 | `sim/3dgs/geodesic.py` | 在估计位姿处查方位桶；离目标 0.7 m 内报「到了」 |
| 闭环 | `sim/3dgs/run_vln.py --grounder locator --locator-data <图像库>` | 顶替 VLM 和隐式罗盘，给学生方位 |

它是 PyTorch 原型，在地面站跑，每步要一帧图像下行，不进机载 C++ 栈。上机怎么做是计划 M4。
隐式罗盘（`proto/compass.py`，`--grounder compass`）用同一份数据训练一个网络直接出方位，闭环不行，留着当对照。

**定位这一步可以换成位姿网络**（`proto/pose_net.py`，`run_vln --locator-pose-net '<目录>/{scene}/pose_net_w16.pt'`）：
每个场地用图像库训一个 32 万参数的小 CNN，一帧 128×96 的图像直接回归位姿，约 2 分钟。闭环里它和 CLIP 检索没有显著差别；4.5 万参数不行。
训好的权重在 `$D/exp-m4-0-pose-net-20261129/nets/<场景>/`。它还没进 `train.py` 的默认对照，也没移到 C++ 栈。

## 4. 目录

```
train.py              唯一实验入口：定位罗盘的建库 → 评测 → 闭环对照；机载学生的采集 → 打包 → 训练 → 闭环（配置区在文件顶部）
src/                  自研 C++/CUDA 训练与推理（uavrgb_train、uavrgb_infer）
sim/3dgs/             3DGS 闭环：场景、渲染、碰撞、规划与教师、任务与指标、录像
sim/cf_sitl/          E1 MINI 固件在环（CF-Drone 固件原样编入）
sim/tools/            学生适配、导航条件、动力学封装；其余是 Gazebo 柱阵线（待移出，见 §8）
tools/                打包（preprocess.py）、场景导入、场地图像库、同起点任务对、闭环对照出表（closed_loop_report.py）、check.sh、镜像脚本、串口占位协议
proto/                PyTorch 原型：定位罗盘 locator.py，对照用的隐式罗盘 compass.py，机上尺寸的位姿回归 pose_net.py（M4-0）
ui/studio.py          桌面工作台
docs/                 本页、计划、口径、规范、结果
```

11 月 29 日之前的 184 份历史文档已从工作区删掉，都在提交 `e868f94` 的 `docs/archive/` 下。代码注释和文档里提到的旧路径
（`docs/experiments/…`、`docs/worklog/…`、`docs/archive/…`）到那里找：`git show e868f94:docs/archive/<路径>`；
整个目录取回来用 `git checkout e868f94 -- docs/archive`。

## 5. 环境

数据根 `D=/root/rivermind-data/uav_rgb`。根分区只剩约 1.5 GB，任何产物都放数据盘；`/root/rivermind-fs` 的 inode 已满，只读。

| 东西 | 位置 |
| --- | --- |
| 显卡 | **只有一张** RTX 2080 Ti（22 GB），UUID `GPU-4910bb04-2d00-ca81-f64a-2031568758ad`；按 UUID 钉卡，以 `nvidia-smi -L` 为准。`train.py` 的 `UAVRGB_GPU`、`UAVRGB_GPU_TRAIN` 默认都指向它（2026-12-02 核对）。实例重启后 UUID 可能换，`--check` 会打印当前的 `nvidia-smi -L` 原文 |
| 共用 | 这张卡和 **12 个核**（`cpu.max = 1200000 100000`）和用户的另一个项目（`/root/rivermind-data/YOLOVOmodal_3871538535`）共用。它的进程一个都不许停。它的任务起跑前要卡上有足够的空闲显存，不够就干等（11 月 30 日看到的门槛：训练 11.5–12.5 GB、评测 5.5 GB）；我们同时跑 4 个闭环进程，别超过 14 GB（一个进程 0.8–2.2 GB）。卡挤的时候用 `UAVRGB_EVAL_GROUPS` 只飞一组任务 |
| 数据工具解释器 | `.venv-tools/bin/python`（numpy、Pillow、cv2），`train.py` 和 `tools/preprocess.py` 用它 |
| 渲染与闭环 | `$D/3dgs-venv/bin/python`（torch 2.7.1、gsplat 1.5.3） |
| CLIP、VLM、定位罗盘、闭环对照 | `$D/envs/vlm-venv/bin/python`（多了 transformers）；CLIP 权重在 `$D/baselines/clip-vit-base-patch32/` |
| C++ 构建 | `build/check/`（`tools/check.sh` 建的）；固件在环进程 `$D/tmp/build-cf-sitl/cf_sitl_proc` |
| 场景 | `$D/3dgs-scenes/sage3d_{839934,839992,840139,840865,841012,841150,841980}`（839934 是软链接，实体在 `$D/exp-vln-new-scenes-20261124/`） |
| 场地图像库 | `$D/datasets/compass-v4/`（`train.py` 的默认值）：位姿数按场地大小定，840139 是 78,000 个，839992 和 841150 按规则要 34,000 和 33,000 个（还没建，`train.py` 第一次跑时现做），另外 4 个场地 24,000 个，软链接到 v3。`compass-v3/` 是 7 个场地各 24,000 个的旧版（前 4 个软链接到 `compass-v2/`），11 月 29 日的闭环数都出自它。`compass-v1/` 更旧 |
| 同起点任务对 | `$D/datasets/same-start-pairs-v2/`：前 4 个场地各 10 对，起点取自第 26 条之后的航线。`v1/` 的起点是学生练过的前 10 条，只有 11 月 29 日傍晚之前的三遍用过 |
| 旧实验 | 11 月 17 日之前的 71 项（63 GB）在 `$D/trash-2026-11-29/`，只移动没有删，`MANIFEST.txt` 里有清单和恢复方法 |
| 现存最好的学生 | `$D/exp-s1-dagger-r2-cleanaug-20261123/train_r2_subgoal/model/ckpt_best.bin`（sha256 `513e95a7…`，checkpoint v9） |

场景划分：隐式罗盘在 839992、840139、841012、841150 上训练，840865、841980、839934 它没见过；定位罗盘不训练图像模型，7 个场地都只建库。840818 封存，最后只测一次。
学生 R2 的示范来自 840139、841012、841150 每个场地 train split 的前 25 条航线，DAgger 取其中前 15 条；839992 的前 15 条只用来选模。
**评测不能用这些航线**：闭环对照从每个场地的第 26 条取起（`run_vln --skip 25`，`train.py` 的 `STUDENT_ROUTES`）。

## 6. 常用命令

```bash
cd /root/claude-code-backup-20261028/code/uav_rgb && source env.sh
D=/root/rivermind-data/uav_rgb

# 提交前的门禁（约 6 分钟）：C++ 构建 + CTest + 固件在环 + 全部 Python 测试
CF_DRONE_DIR=../CF-Drone bash tools/check.sh

# 一键跑定位罗盘（默认模式）：建库（已有就跳过）→ 离线评测 → 六条臂 × 五组任务的闭环对照 → 按对汇总（含 McNemar）→ 录像页
.venv-tools/bin/python train.py --check                                   # 先看配置和预计耗时
UAVRGB_NAME=<目录名> .venv-tools/bin/python train.py                        # 结果在 <目录>/summary.json、pairs_score.txt、index.html
UAVRGB_EVAL_SEED=1 UAVRGB_NAME=<目录名> .venv-tools/bin/python train.py     # 换种子
UAVRGB_EVAL_GROUPS=final UAVRGB_NAME=<目录名> .venv-tools/bin/python train.py   # 只飞正式报数组（六条臂各 60 集，约 15 分钟）；只在方法定稿后飞一次
UAVRGB_COMPASS_CKPT=<compass.pt> UAVRGB_NAME=<目录名> .venv-tools/bin/python train.py   # 加跑隐式罗盘两条臂
# 几个种子的运行目录 -> 文档里的 Markdown 表；某一组的逐集归因（选对目标没有、定位差多少、怎么结束的）
.venv-tools/bin/python tools/closed_loop_report.py table $D/<目录 1> $D/<目录 2> $D/<目录 3>
.venv-tools/bin/python tools/closed_loop_report.py why $D/<目录>/locator/fresh --episodes
# 隐式罗盘的训练和离线评测；机载学生
UAVRGB_NAME=<目录名> .venv-tools/bin/python train.py compass
UAVRGB_NAME=<目录名> .venv-tools/bin/python train.py s1_subgoal
# M4-0：机上尺寸的小 CNN 从一帧图像回归位姿，一个场地三档大小约 8 分钟
$D/envs/vlm-venv/bin/python -m proto.pose_net --data $D/datasets/compass-v4 --scene <场景> --out <新目录>

# 单独跑某一步（train.py 里就是这些命令）
$D/3dgs-venv/bin/python tools/make_compass_data.py --scene <scene.json> --out $D/datasets/compass-v4/<场景> --poses 24000 --per-cell 3
$D/envs/vlm-venv/bin/python -m proto.compass features --data $D/datasets/compass-v4      # 给图像和指令缓存 CLIP 特征
$D/envs/vlm-venv/bin/python -m proto.locator eval --data $D/datasets/compass-v4 --scenes <a,b,c> --out <eval.json>

# 闭环一条臂：学生 + 定位罗盘（要用 vlm-venv 的解释器，它同时有 gsplat 和 transformers）
CUDA_VISIBLE_DEVICES=<GPU0 的 UUID> TORCH_EXTENSIONS_DIR=$D/torch-cache/extensions-sm75-20261109 \
CF_SITL_PROC=$D/tmp/build-cf-sitl/cf_sitl_proc UAV_RGB_BUILD_DIR=$PWD/build/check \
$D/envs/vlm-venv/bin/python -m sim.3dgs.run_vln --scene <scene.json> --policy student \
    --ckpt <学生权重> --grounder locator --locator-data $D/datasets/compass-v4 \
    --limit 10 --videos 3 --out <新目录>
```

各条对照臂的参数在 `train.py` 的 `_closed_loop_plan` 里，含义见 [EVAL_STANDARD.md §5.7](EVAL_STANDARD.md)。
录像里俯视图的斜十字是定位罗盘认为自己在的位置，空心圈是它选中的目标。

长任务用守护进程：`setsid nohup <命令> >> <out>/run.log 2>&1 < /dev/null &`，把 PID 写进 `<out>/run.pid`，
结束时写 `<out>/DONE`。停用 `kill -- -<PGID>`，不用 `pkill -f`。起跑后只做一次存活确认，把预计完成时刻写进 progress.md。

## 7. Git 与 GitHub

`uav_rgb/` 是本地独立仓库，没有 remote。GitHub 上的 `xu967/ALVLN` 把它作为 `uav_rgb/` 子目录。

```bash
git status --short && git diff --check        # 逐文件确认，不用 git add -A
git add <文件> && git commit                   # 前缀 fix / feat / docs / test / chore / refactor，一次一个主题
bash tools/git_mirror_alvln.sh                # 逐个提交重放到 ../ALVLN 并推送；PUSH=0 只提交不推
git -C ../ALVLN status --short --branch       # 应为 main...origin/main，没有领先
```

禁止强推；不提交数据、权重、日志。`../ALVLN` 是完整克隆，重新克隆要 12 分钟，别删。

## 8. 已知问题和没做完的

- **三个短板，丢 10–18 个点**（§2）：学生自己撞墙；定位给的方位不如真值方位；新说法选错目标。各集中在一个场地。
  第二条是 11 月 29 日晚换了评测航线才露出来的。撞墙之前给错方位的步明显多（实验记录「定位这一段为什么丢在 840139」）；
  840139 的图像库比别处稀 2–6 倍，加密之后这个场地的损失三组任务合计找回六成（67 集里的 42 集），没飞过的那一组是 20 集里的 9 集。之前写过「840139 的门和走道窄」，量过了，没有依据。
  「每格 3 个位姿」只在 840139 上验证过；839992、841150 按同一条规则加密，有没有用要看重跑的主表。
- **评测口径上的三个坑，都踩过**（[EVAL_STANDARD.md §5.7](EVAL_STANDARD.md)）：学生练过的航线不能进主表（`--skip 25`）；
  要认的句子不能进指令分类器的训练（`Site.pick_goal`）；调定位罗盘的参数只能用每个场地的前 10 条航线。
  每个场地的航线用到哪了：前 25 条学生练过；第 26–40 条是 `fresh` 组，结果看过多次；第 41–55 条给图像库加密的实验用了；
  第 56–70 条是 `holdout` 组，11 月 30 日已经飞过（0.439），**之后只作对照**；正式报数用 `final` 组（第 71 条之后，841012 只剩 71–87）。
  换一批航线，同一个场地、同一条臂能差 9 个点。
- **选目标要这个场地、这个目标的例句。** 有例句时新说法选对 0.70；一句例句都没有的目标从来不被选中（SAGE 的 Trajectory_Unseen 25 句全错）；
  只按名字匹配是 0.17–0.41。换文本特征、加距离先验、把名字或邻居物体当训练样本都试过，没用。
  前 5 名里有真目标 0.95，11 月 30 日让本地 4B 语言模型在里面重排，不如分类器自己（0.57–0.64 对 0.68）；句向量拼上语言模型的隐状态高 4 个点，没有接。
  **错的 58% 是选到同类的另一个物体**：目标那一类在场地里只有一处时选对 0.868，4 处以上 0.517（[M2-7 记录](experiments/2026-11-30-goal-selection-m2-7.md)）。
  句子没说清是哪一个，换模型解决不了。D8 已定（2026-12-02）：报数时单列「到了同类物体」这一行；起飞前人工点选前 3 候选留作后续 UI。
  `tools/closed_loop_report.py why` 已经按这个口径出数：holdout 种子 0 选错的 15 集里 7 集是同类物体（47%）。
- **定位罗盘在地面站跑**，每步一帧图像下行。航位推算的 `STEP_MOTION` 是 0.5 s 动作窗下测的；`run_vln --hold` 改过动作窗时，`Locator(hold_s=…)` 现在会按比例缩放（2026-12-02 修），但缩放是线性的、没有重标。换成位姿网络可以上机（§3），但图像库和训练图都是渲染的，真机图像上准不准没有量过。
- **三个种子飞的是同一批航线**，换的只是每条航线抽到的句子和仿真噪声。主表一组三个种子只差 1.7 个点；13 集和 21 集那两组能差 15 个点，几个点的差距不是结论。
  位姿网络的闭环数还只有种子 0。
- **从 `source env.sh` 过的终端和没 source 的终端起任务，以前会来回触发 gsplat 扩展重编**（约 5 分钟，六个进程抢着编）。
  `train.py` 已把子进程的 `CUDA_HOME` 钉死。自己写脚本直接起 `run_vln` 时也要 `export CUDA_HOME=/usr/local/cuda-12.8`。
- **Gazebo 柱阵线还在主线里**（约 1.7 万行）。用户已同意移出，但它和 3DGS 线共用几个模块，不能直接删：
  `sim/3dgs/eval_3dgs.py` 从 `sim/tools/eval_closed_loop.py` 取指标函数；`sim/tools/cf_sitl_exec.py` 依赖 `gz_io.py`；
  `sim/tools/split_manifest.py` 和 `tools/preprocess.py` 依赖 `scene_gen` / `campus` / `asset_campus` / `scene_forest` / `instruction`；
  `tools/test_uart_action.py` 读 `sim/tools/collect.py` 里的步周期常数；Studio 的 Gazebo 页。先把这几处解开，打标签，再删。
- **Studio 的 3DGS 评测入口不带指令**（`tools/train_student_with_video.py` → `sim.3dgs.eval_3dgs`），看到的是避障巡航。计划 M0-4 要加「语言飞行」页。
- **录像**：机载格每 0.5 s 才换一张，看着卡。跟拍机位落进墙里、状态栏不是人话这两条 11 月 29 日已修（`af9f82c`）。
- **抖动**：动作只有前进和原地转，转弯必须先停。用户已选定加两个弧线动作和加速度限幅，排在语言闭环之后（计划 M3）。
- **`train.py` 的学生阶段不是 R2-subgoal 的原样配方**。R2-subgoal 多一轮 DAgger、固定 8,375 步、打包用 `--vln-bearing-source subgoal`，
  命令在 [R2 记录](experiments/2026-11-23-s1-dagger-r2-fixed-updates.md)。等 M3 换动作契约、学生重训时再把配方并进入口。
- **本地仓库里还有 16 个 11 月 12 日前后的旧分支**（`p12-*`、`experiment/20261127-region-bearing`），共 217 个提交不在 main 上，也没推到 GitHub；
  数据盘上有两个 11 月 27 日的旧 worktree（`$D/exp-vln-fork-region-20261127/source`、`$D/exp-vln-shared-prefix-20261127/source`）。
  11 月 27 日的 fork 系列工具已经删了（`95bec2b`），这些分支和 worktree 删不删等用户定。
- 碰撞判定是占据代理，不是接触物理；没有真机数据。所有成功率都带这两个前提。
- C++ 单文件 280 行的上限有几个旧文件超了（`src/trainer.cpp` 805 行等），没有动。
