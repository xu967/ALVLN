# uav_rgb：微型无人机的视觉语言导航

一架约 100 g 的四轴，机上小模型只看单目 RGB 和一句指令，飞到指令说的那个东西跟前，自己停下。
模型在 3DGS 重建的室内场景里训练和评测，飞控是 CF-Drone 固件在环；训练与推理栈是自研 C++/CUDA。

## 先读哪里

1. [progress.md](progress.md)：最新进展、正在跑的实验、待办
2. [docs/HANDOFF.md](docs/HANDOFF.md)：现状、目录、环境、常用命令、已知问题
3. [docs/PLAN_2026-11-29_language_student.md](docs/PLAN_2026-11-29_language_student.md)：现行计划和里程碑
4. [docs/EVAL_STANDARD.md](docs/EVAL_STANDARD.md)：报任何数字前必读

## 现状（2026-11-29）

- 机载学生（45,789 个参数，双帧 RGB + 导航条件 + 独立 STOP 头）只管照着「目标在哪个方向、到没到」飞和避障。它自己不读指令。
- 指令由地面站的**定位罗盘**处理：在预先扫描的场地图像库里认出自己在哪，按指令从目标表里选出目标，查这个目标的**测地方位场**
  （每个目标一次全图最短路）得到方向。图像一侧不训练，换场地只要建库。
- 闭环（三个种子，学生没练过的 60 条航线，句子都是指令分类器没训练过的）：学生 + 定位罗盘 SR 0.444，学生 + 真值方位 0.778，教师 0.883。
  同起点换指令的配对检验三个种子都 p < 1e-8：飞去哪由指令决定。离 ROADMAP 的 0.50 还差 5.6 个点。
  零样本视觉语言模型和「一个网络直接从图像和指令读方位」的隐式罗盘都没走通（SR 0 和 0.275）。
- 定位这一步可以换成机上跑得动的小网络：32 万参数的 CNN 从一帧图像回归位姿，闭环里和地面站的 CLIP 检索没有显著差别
  （[M4-0 记录](docs/experiments/2026-11-29-pose-net-m4-0.md)）。
- 数字、归因和局限见 [定位罗盘实验记录](docs/experiments/2026-11-29-locator.md)；进度在 `progress.md`。
  11 月 29 日傍晚之前报的 0.625 是在学生练过的航线、分类器背过的句子上量的，不要再引用。

## 快速开始

```bash
cd /root/claude-code-backup-20261028/code/uav_rgb && source env.sh

CF_DRONE_DIR=../CF-Drone bash tools/check.sh         # 门禁：C++ 构建、CTest、固件在环、全部 Python 测试
.venv-tools/bin/python train.py --check              # 实验入口（默认跑定位罗盘的闭环对照）：看配置、依赖和预计耗时
```

建库、评测、闭环和各条对照臂的命令在 [HANDOFF §6](docs/HANDOFF.md#6-常用命令)。

数据集、权重和实验产物都在 `/root/rivermind-data/uav_rgb/`，不进仓库。固件源码 CF-Drone（e7f507f）在仓库旁边的 `../CF-Drone`。

## 目录

| 路径 | 内容 |
| --- | --- |
| `train.py` | 唯一实验入口，配置区在文件顶部 |
| `src/` | C++/CUDA 训练器与推理进程 |
| `sim/3dgs/` | 3DGS 闭环：渲染、碰撞、规划、任务与指标、录像 |
| `sim/cf_sitl/` | E1 MINI 固件在环 |
| `tools/` | 数据打包、场景导入、场地图像库、同起点任务对、闭环对照出表、门禁、GitHub 镜像脚本 |
| `proto/` | PyTorch 原型：定位罗盘 `locator.py`，对照用的隐式罗盘 `compass.py`，机上尺寸的位姿回归 `pose_net.py` |
| `ui/` | 桌面工作台 |
| `docs/` | 交接、计划、口径、规范、结果；11 月 29 日之前的历史文档在 Git 历史里（取法见 `docs/HANDOFF.md`） |

## 边界

模型只输出有限个带上限的高层动作和一个 STOP 意图，飞控保留否决权；仿真真值不进模型输入；数据按场景划分。详见 [CLAUDE.md](CLAUDE.md)。
目前全部结果来自仿真，碰撞判定是占据代理，没有真机数据。
