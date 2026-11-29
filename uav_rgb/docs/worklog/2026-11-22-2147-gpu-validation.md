# GPU 恢复后的回归验证

- 时间：2026-11-22 21:47–21:50 CST
- GPU：NVIDIA GeForce RTX 2080 Ti，22,528 MiB
- 范围：CUDA trainer 冒烟与现有 `build/check` CTest

## 做了什么

- 并行核对 GPU 环境、论文实验放行条件与阶段 1 现有输入。RTX 2080 Ti 空闲，CUDA/Gazebo/Python 环境检查通过；没有相关训练或仿真进程运行。
- 单独运行 `ctest --test-dir build/check -R '^test_trainer$' --output-on-failure`，通过，耗时 `1.91` 秒。
- 串行运行 `ctest --test-dir build/check --output-on-failure`，`42/42` 通过，总耗时 `41.94` 秒。命令使用现有 `build/check` 构建产物，没有重编译。
- 更新 `docs/HANDOFF.md` 和 `progress.md`，区分测试通过与模型能力验收。

## 没做什么

- 没有训练新模型，也没有重复 11 月 21 日的 3DGS 闭环。该冻结实验已用相同权重、输入和两条路线验证学生在真值 A* 局部子目标、终点直线方位和黑屏三臂均为 `0/2`，累计 `420` 步没有前进；刹停教师 `2/2`。
- 教师帧回放显示，上一步右转会令模型在相同 RGB 条件下持续预测右转。当前没有对应的控制修复或新 checkpoint，重跑冻结门禁只会重复已知失败。
- 没有启动论文正式对照。阶段 1 仍未放行，先修复控制反馈并通过 CPU 回放，随后再决定所需的 GPU 闭环或训练。

## 验证结果

| 项目 | 结果 |
| --- | --- |
| RTX 2080 Ti | 可见；测试前空闲；测试后无活动训练/仿真进程 |
| CUDA 环境检查 | `tools/doctor.py --require-gpu --require-sim` 通过 |
| 单项 CUDA trainer | 通过，`1.87` 秒 |
| 现有 `build/check` 全量 CTest | `42/42` 通过，`41.94` 秒；未重编译 |
| 新训练/闭环 | 未启动，阶段 1 控制门槛仍失败 |

阶段 1 的冻结任务、指纹与失败结果见 `/root/rivermind-data/uav_rgb/exp-paper-local-control-20261121-6IY4LE/`。
