# uav_rgb：微型无人机的视觉语言导航

一架约 100 g 的四轴，机上小模型只看单目 RGB 和一句指令，飞到指令说的那个东西跟前，自己停下。
模型在 3DGS 重建的室内场景里训练和评测，飞控是 CF-Drone 固件在环；训练与推理栈是自研 C++/CUDA。

## 先读哪里

1. [progress.md](progress.md)：最新进展、正在跑的实验、待办
2. [docs/HANDOFF.md](docs/HANDOFF.md)：现状、目录、环境、常用命令、已知问题
3. [docs/PLAN_2026-11-29_language_student.md](docs/PLAN_2026-11-29_language_student.md)：现行计划和里程碑
4. [docs/EVAL_STANDARD.md](docs/EVAL_STANDARD.md)：报任何数字前必读

## 现状（2026-11-29）

- 机载学生（45,789 个参数，双帧 RGB + 导航条件 + 独立 STOP 头）拿到真值局部方位时闭环 7/10。它还没有读过指令。
- 零样本视觉语言模型给不出可用的方位：去掉输出偏置后三类平均召回 0.39，随机是 0.33。
- 本轮新做的是**测地方位监督**：对场景里每个目标算一次最短路，给随机位姿的图像批量打「同一张图、换一句指令、方向就不同」的标签，
  先训练一个离机罗盘顶替视觉语言模型，再把语言蒸馏进机载小模型。结果记在 `progress.md` 和 `docs/results.md`。

## 快速开始

```bash
cd /root/claude-code-backup-20261028/code/uav_rgb && source env.sh

CF_DRONE_DIR=../CF-Drone bash tools/check.sh         # 门禁：C++ 构建、CTest、固件在环、全部 Python 测试
.venv-tools/bin/python train.py --check              # 机载学生入口：看配置、依赖和预计耗时
```

罗盘的数据、训练、评测和闭环命令在 [HANDOFF §6](docs/HANDOFF.md#6-常用命令)。

数据集、权重和实验产物都在 `/root/rivermind-data/uav_rgb/`，不进仓库。固件源码 CF-Drone（e7f507f）在仓库旁边的 `../CF-Drone`。

## 目录

| 路径 | 内容 |
| --- | --- |
| `train.py` | 唯一实验入口，配置区在文件顶部 |
| `src/` | C++/CUDA 训练器与推理进程 |
| `sim/3dgs/` | 3DGS 闭环：渲染、碰撞、规划、任务与指标、录像 |
| `sim/cf_sitl/` | E1 MINI 固件在环 |
| `tools/` | 数据打包、场景导入、罗盘数据、门禁、GitHub 镜像脚本 |
| `proto/` | PyTorch 原型（离机罗盘） |
| `ui/` | 桌面工作台 |
| `docs/` | 交接、计划、口径、规范、结果；11 月 29 日之前的历史文档在 Git 历史里（取法见 `docs/HANDOFF.md`） |

## 边界

模型只输出有限个带上限的高层动作和一个 STOP 意图，飞控保留否决权；仿真真值不进模型输入；数据按场景划分。详见 [CLAUDE.md](CLAUDE.md)。
目前全部结果来自仿真，碰撞判定是占据代理，没有真机数据。
