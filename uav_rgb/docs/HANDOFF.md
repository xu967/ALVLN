# 交接：uav_rgb 无人机视觉语言导航

最后更新 2026-11-29。接手先读这一页，再读 [现行计划](PLAN_2026-11-29_language_student.md) 和 [progress.md](../progress.md)。
11 月 27 日之前的交接全文在 Git 历史里（`git show e868f94:docs/archive/HANDOFF-until-2026-11-27.md`），只作溯源。

## 1. 要做的事

一架约 100 g 的小四轴，机上小模型只看单目 RGB 和一句指令，飞到指令说的那个东西跟前，自己停下。
门槛在 [ROADMAP.md](ROADMAP.md) 阶段 3：SR ≥ 50%，正确指令比打乱指令的 SR 增益显著（p < 0.01）。

成功 = 没撞 + 自己喊停 + 停在目标 1 m 圈内。评测口径见 [EVAL_STANDARD.md](EVAL_STANDARD.md)，报数字前必读。

## 2. 现在走到哪

| 环节 | 状态 | 证据 |
| --- | --- | --- |
| 地图教师（知道目标坐标和地图） | 9/10 | 上界 |
| 机载学生 R2-subgoal + 真值局部方位 | 7/10 | [R2 配方与对照](experiments/2026-11-23-s1-dagger-r2-fixed-updates.md) |
| 学生 + 零样本 VLM 方位 | 0/N | VLM 在 11-23 之后 95.9% 的回答是「右」，去偏后平均召回 0.39（随机 0.33） |
| 离机罗盘（离线，见过的场景、新位姿） | 三类召回 0.70，同图换指令整对正确 0.48 | [M1 第一轮](experiments/2026-11-29-compass-m1.md)；没见过的场景等于随机 |
| 学生 + 罗盘（闭环） | 在跑，见 progress.md | 计划 M2，`$D/exp-compass-m2-20261129/` |
| 语言直接进机载小模型 | 没做 | 计划 M4 |

学生 `text_dim=0`，没有读过一个词。语言现在由离机模块变成「方位桶 + 是否到达」两个量，经 3 字节条件送给学生。
11 月 24 日到 27 日那批带语言的闭环实验都建立在恒为「右」的 VLM 输出上，结论不能用。

## 3. 本轮的方法：测地方位监督

3DGS 场景有占据地图和每个目标的位置。对每个目标算一次全图最短路，随机撒位姿渲染图像，
一张图配场景里全部目标的指令，每句话都有自己的方向、是否到达、剩余路程。不用飞一步，模型不读指令就学不对。

| 步骤 | 文件 | 说明 |
| --- | --- | --- |
| 标签 | `sim/3dgs/geodesic.py` | 每个目标一次 Dijkstra；定义与闭环的 `vln.subgoal_bearing_bin` 相同 |
| 数据 | `tools/make_compass_data.py` | 撒位姿、渲染、打标签；产物在 `$D/datasets/compass-v1/<场景>/` |
| 模型 | `proto/compass.py` | 冻结 CLIP ViT-B/32 + 小 Transformer 头；`features` / `train` / `eval` 三个子命令 |
| 闭环 | `sim/3dgs/run_vln.py --grounder compass --compass-ckpt <权重>` | 罗盘每步只看机载图像，顶替 VLM |

罗盘是 PyTorch 原型，在地面站跑，不进机载 C++ 栈。它证明监督信号可学之后，再把语言蒸馏进机载小模型（计划 M4）。

## 4. 目录

```
train.py              唯一实验入口：机载学生的采集 → 打包 → 训练 → 闭环 → 录像（配置区在文件顶部）
src/                  自研 C++/CUDA 训练与推理（uavrgb_train、uavrgb_infer）
sim/3dgs/             3DGS 闭环：场景、渲染、碰撞、规划与教师、任务与指标、录像
sim/cf_sitl/          E1 MINI 固件在环（CF-Drone 固件原样编入）
sim/tools/            学生适配、导航条件、动力学封装；其余是 Gazebo 柱阵线（待移出，见 §8）
tools/                打包（preprocess.py）、场景导入、罗盘数据、check.sh、镜像脚本、串口占位协议
proto/                PyTorch 原型（罗盘）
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
| 显卡 | 两张 RTX 2080 Ti。GPU0 `GPU-b544b42e-…` 管仿真和渲染，GPU1 `GPU-e9d01956-…` 管训练和大模型；按 UUID 钉卡，以 `nvidia-smi -L` 为准 |
| 数据工具解释器 | `.venv-tools/bin/python`（numpy、Pillow、cv2），`train.py` 和 `tools/preprocess.py` 用它 |
| 渲染与闭环 | `$D/3dgs-venv/bin/python`（torch 2.7.1、gsplat 1.5.3） |
| CLIP、VLM、罗盘 | `$D/envs/vlm-venv/bin/python`（多了 transformers）；CLIP 权重在 `$D/baselines/clip-vit-base-patch32/` |
| C++ 构建 | `build/check/`（`tools/check.sh` 建的）；固件在环进程 `$D/tmp/build-cf-sitl/cf_sitl_proc` |
| 场景 | `$D/3dgs-scenes/sage3d_{839934,839992,840139,840865,841012,841150,841980}`（839934 是软链接，实体在 `$D/exp-vln-new-scenes-20261124/`） |
| 罗盘数据 | `$D/datasets/compass-v1/`（每个训练场景 8,000 个位姿）；`compass-v2/`（24,000 个，第二轮在做） |
| 旧实验 | 11 月 17 日之前的 74 项在 `$D/trash-2026-11-29/`，只移动没有删，`MANIFEST.txt` 里有清单和恢复方法 |
| 现存最好的学生 | `$D/exp-s1-dagger-r2-cleanaug-20261123/train_r2_subgoal/model/ckpt_best.bin`（sha256 `513e95a7…`，checkpoint v9） |

场景划分：罗盘在 839992、840139、841012、841150 上训练；840865、841980、839934 留作未见场景；840818 封存，最后只测一次。
学生 R2 的示范来自 840139、841012、841150，839992 的 train split 只用来选模。

## 6. 常用命令

```bash
cd /root/claude-code-backup-20261028/code/uav_rgb && source env.sh
D=/root/rivermind-data/uav_rgb

# 提交前的门禁（约 6 分钟）：C++ 构建 + CTest + 固件在环 + 全部 Python 测试
CF_DRONE_DIR=../CF-Drone bash tools/check.sh

# 一键跑罗盘（默认模式）：补数据 → 缓存特征 → 训练 → 离线评测；先看配置和预计耗时
.venv-tools/bin/python train.py --check
UAVRGB_NAME=<目录名> .venv-tools/bin/python train.py
# 机载学生
UAVRGB_NAME=<目录名> .venv-tools/bin/python train.py s1_subgoal

# 罗盘的四步也可以单独跑（train.py 里就是这四条命令）
$D/3dgs-venv/bin/python tools/make_compass_data.py --scene <scene.json> --out $D/datasets/compass-v1/<场景>
$D/envs/vlm-venv/bin/python -m proto.compass features --data $D/datasets/compass-v1
$D/envs/vlm-venv/bin/python -m proto.compass train --data $D/datasets/compass-v1 --out <run> --scenes <a,b,c,d> \
    --steps 12000 --batch 512 --lr 3e-4 --width 384 --layers 4 --seed 0
$D/envs/vlm-venv/bin/python -m proto.compass eval --data $D/datasets/compass-v1 --ckpt <run>/compass.pt \
    --seen <a,b,c,d> --unseen <e,f,g> --out <run>/eval.json

# 闭环一条臂：学生 + 罗盘（要用 vlm-venv 的解释器，它同时有 gsplat 和 transformers）
CUDA_VISIBLE_DEVICES=<GPU0 的 UUID> TORCH_EXTENSIONS_DIR=$D/torch-cache/extensions-sm75-20261109 \
CF_SITL_PROC=$D/tmp/build-cf-sitl/cf_sitl_proc UAV_RGB_BUILD_DIR=$PWD/build/check \
$D/envs/vlm-venv/bin/python -m sim.3dgs.run_vln --scene <scene.json> --policy student \
    --ckpt <学生权重> --grounder compass --compass-ckpt <run>/compass.pt \
    --compass-near-prob 0.9 --counterfactual correct --limit 10 --videos 3 --out <新目录>
```

六条臂一起跑的脚本在 `$D/exp-compass-m2-20261129/run.sh`（一次性脚本，还没有并进 `train.py`）。

对照臂只换几个参数：`--policy teacher --teacher-clearance braking`（上界）、`--policy student --g0-mode subgoal`（真值方位）、
`--grounder vlm`（零样本 VLM）、`--counterfactual swap|zero`（换指令、空指令）、`--grounder blind_unknown`（没有方位）。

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

- **Gazebo 柱阵线还在主线里**（约 1.7 万行）。用户已同意移出，但它和 3DGS 线共用几个模块，不能直接删：
  `sim/3dgs/eval_3dgs.py` 从 `sim/tools/eval_closed_loop.py` 取指标函数；`sim/tools/cf_sitl_exec.py` 依赖 `gz_io.py`；
  `sim/tools/split_manifest.py` 和 `tools/preprocess.py` 依赖 `scene_gen` / `campus` / `asset_campus` / `scene_forest` / `instruction`；
  `tools/test_uart_action.py` 读 `sim/tools/collect.py` 里的步周期常数；Studio 的 Gazebo 页。先把这几处解开，打标签，再删。
- **Studio 的 3DGS 评测入口不带指令**（`tools/train_student_with_video.py` → `sim.3dgs.eval_3dgs`），看到的是避障巡航。计划 M0-4 要加「语言飞行」页。
- **录像**：跟拍机位会落进墙里、机载格每 0.5 s 才换一张、状态栏不是人话。计划 M0-2。
- **抖动**：动作只有前进和原地转，转弯必须先停。用户已选定加两个弧线动作和加速度限幅，排在语言闭环之后（计划 M3）。
- **`train.py` 的学生阶段不是 R2-subgoal 的原样配方**。R2-subgoal 多一轮 DAgger、固定 8,375 步、打包用 `--vln-bearing-source subgoal`，
  命令在 [R2 记录](experiments/2026-11-23-s1-dagger-r2-fixed-updates.md)。等 M3 换动作契约、学生重训时再把配方并进入口。
- **11 月 27 日的 fork 系列工具**（`tools/*vln_fork*`、`design/verify/score_vln_shared_forks.py`、`label_vln_forks.py`、`probe_vln_waypoints.py`）
  已被测地方位标签取代。M2 判据通过后删。那次补采 58 秒就 `rc=1`，没有结果。
- 碰撞判定是占据代理，不是接触物理；没有真机数据。所有成功率都带这两个前提。
- C++ 单文件 280 行的上限有几个旧文件超了（`src/trainer.cpp` 805 行等），没有动。
