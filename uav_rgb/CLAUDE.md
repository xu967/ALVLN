- 每次发布到 GitHub 都更新 [GITHUB_RELEASE_NOTES.md](GITHUB_RELEASE_NOTES.md)，新条目置顶，保留历史，不按日期另建提交说明。
# CLAUDE.md

给在这个仓库里干活的 AI 助手看的规则。现状和操作步骤在 [docs/HANDOFF.md](docs/HANDOFF.md)，这里只写边界和约定。

## 项目

微型四轴（约 100 g，LicheeRV Nano + ESP32）只靠单目 RGB 和一句指令飞到目标并停下。模型在 3DGS 仿真里训练，自研 C++/CUDA 栈。
新开会话先读 `progress.md`，再读 `docs/HANDOFF.md` 和 `docs/PLAN_2026-11-29_language_student.md`。文档和代码注释用中文。

## 不能越过的边界

- 机载模型只输出有限个带上限的高层动作（现在是 `SAFE_NEUTRAL`、`FORWARD_SLOW`、`YAW_LEFT`、`YAW_RIGHT` 四个）和一个 STOP 意图。
  绝不输出 PWM、电机转速或无保护的姿态指令；ESP32 飞控保留最终否决权。动作表要改（计划 M3）先在固件在环里验证失控保护。
- 交付的训练与推理栈是自写的 C++/CUDA（`src/`）。PyTorch 只出现在 `proto/`（原型探索）和 3DGS 渲染工具里，不进机载栈。
- 仿真真值（位置、障碍几何、深度、目标坐标）只用来生成教师标签、监督信号和场地的图像库，不进学生、罗盘或定位器运行时的输入。
- 数据按场景划分，不按帧随机拆。840818 封存，只在最后测一次。
- `CF-Drone/` 固件冻结，不改 `.ino`、PID、飞行模式。
- 不装也不升级 CUDA、驱动、内核、cuDNN、TensorRT、ROS 2。CUDA 只编 sm_75，CMake 里在 `project()` 之前强制：
  `set(CMAKE_CUDA_ARCHITECTURES 75 CACHE STRING "" FORCE)`。

## 机器

- 当前机器只有一张 RTX 2080 Ti（22 GB，UUID `GPU-4910bb04-2d00-ca81-f64a-2031568758ad`）。按 UUID 钉卡，以 `nvidia-smi -L` 为准：
  `train.py` 的 `UAVRGB_GPU` 和 `UAVRGB_GPU_TRAIN` 默认都指向它。实例一重启 UUID 就可能换，对不上时先问用户，或只改这两个默认值。
- 这张卡和 12 个核是和用户的另一个项目（`/root/rivermind-data/YOLOVOmodal_3871538535`）共用的。它的进程一个都不许停：
  停自己的任务只用自己记下的 PGID。起任务前看一眼 `nvidia-smi`，给它留出显存：它的任务起跑前要卡上有足够的空闲显存，
  不够就干等（11 月 30 日看到的门槛：训练 11.5–12.5 GB、评测 5.5 GB）。单卡时我们同时跑 4 个闭环进程，别超过 14 GB。
- cgroup 12 核（`cpu.max = 1200000 100000`；`nproc` 显示 88 不可信）。构建用 `--parallel 8`。
- 根分区只剩约 1.5 GB。数据集、权重、日志、构建目录、临时文件一律放 `/root/rivermind-data/uav_rgb/`（`$DATA_ROOT/uav_rgb`），不写 `/tmp`，不写进仓库。
- `/root/rivermind-fs` 的 inode 已满，只读。
- 本容器的 Gazebo 只能软件渲染（约 3 s/步），主线已经不用它。

## 做事的顺序

1. 动手前说清这次改哪些文件。先复现再改；改之前查所有调用方（包括用 `importlib` 导入的测试）。
2. 最小改动。不加没人要的抽象、开关、依赖；替换掉的旧实现当场删干净。细则见 [docs/ENGINEERING_RULES.md](docs/ENGINEERING_RULES.md)。
3. 改完跑 `CF_DRONE_DIR=../CF-Drone bash tools/check.sh`。提交前最好在干净导出上再跑一遍，工作区里没提交的文件会让测试假通过：
   `git archive HEAD | tar -x -C <数据盘目录>`，再 `ln -s $PWD/.venv-tools <数据盘目录>/.venv-tools`（解释器不在 Git 里，缺了它门禁秒退），
   然后在那个目录里跑同一条命令，`CF_DRONE_DIR` 写绝对路径。
4. 报数字前读 [docs/EVAL_STANDARD.md](docs/EVAL_STANDARD.md)。每个数带分母；没跑的写「未跑」。
5. 实验超过两分钟就用守护进程起（`setsid nohup … &`，写 `run.pid` 和 `DONE`），只确认一次存活，把预计完成时刻告诉用户，不轮询。
   停用 `kill -- -<PGID>`，不用 `pkill -f`。
6. 任务结束写 `docs/worklog/YYYY-MM-DD-HHMM-<名字>.md`（做了什么 / 没做什么及原因 / 验证到哪一步），更新 `progress.md`。

## Git

- 只有用户说了提交或推送才动 Git。不用 `git add -A`，逐文件确认。一次提交一个主题，前缀 `fix` / `feat` / `docs` / `test` / `chore` / `refactor`。
- 本仓库没有 remote。推 GitHub 用 `bash tools/git_mirror_alvln.sh`（在 `../ALVLN` 里逐个提交重放后推送）。不强推，不手工 rsync，不删 `../ALVLN`。
