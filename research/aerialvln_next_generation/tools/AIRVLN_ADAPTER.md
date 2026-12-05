# AirVLN 适配器：资产、运行条件与阻塞证据

日期：2026-12-05。范围：官方 AirVLN/AirSim 场景与 `tools/airvln_adapter.py`。只读数据，未训练，未产生 benchmark 数字。

## 1. 资产状态

- 本地 25 个 Unreal 场景在 `/root/rivermind-data/uav_rgb/vendor/ENVs/env_{1..18,20..26}`，`downloads/AerialVLN` 下也有同套副本。
- 运行时目录 `/root/rivermind-data/uav_rgb/airvln-runtime-ubuntu/ENVs` 原来只有 17 个软链，缺 unseen 场景 `[6,7,9,13,15,18,21,24]`。
- 本次已补齐 8 个软链，当前 25 个 env 全部存在。该修改只动运行时目录，不动仓库或原始下载。

## 2. Python 环境

系统 Python 没有 `airsim`。已建独立 venv：

```bash
/root/rivermind-data/uav_rgb/envs/airvln-adapter
```

安装顺序（Python 3.11）：

```bash
python3 -m venv /root/rivermind-data/uav_rgb/envs/airvln-adapter
V=/root/rivermind-data/uav_rgb/envs/airvln-adapter/bin
$V/pip install numpy pillow msgpack-rpc-python msgpack-numpy
$V/pip install --no-build-isolation airsim==1.7.0
$V/pip install 'msgpack==0.6.2'
```

注意：

- `airsim==1.7.0` 的构建阶段会 import `msgpackrpc`，必须先装 `msgpack-rpc-python`，否则 metadata 生成失败。
- `msgpack` 1.x 删除了 `encoding` 参数，而 `msgpack-rpc-python 0.4.1` 仍在用；不 pin `msgpack==0.6.2` 时，`VehicleClient.confirmConnection()` 会报 `__init__() got an unexpected keyword argument 'encoding'`。
- 当前 venv 里 `numpy 2.4.6`、`msgpack 0.6.2`，`msgpack_numpy` 的 pack 测试通过；尚未做真实 AirSim 往返。

## 3. 运行阻塞（本机）

实测三种启动方式：

| 方式 | 结果 |
|---|---|
| root 直接启动 | UE4 拒绝 root：`Refusing to run with the root privileges` |
| ubuntu + Xvfb + `-RenderOffscreen -vulkan` | 启动到 `Drone_1`、`Resizing viewport` 后 `Signal 11` 段错误 |
| ubuntu + Xvfb + `-windowed -opengl` | 进程存活但 90–120 s 内不监听 `41451`，CPU 约 0.9%，挂起 |
| ubuntu + 无 Xvfb + `-RenderOffscreen -vulkan` | `Signal 11` 段错误 |
| ubuntu + Xvfb + llvmpipe GL4.5 + `-windowed -opengl -nocrashreporter -noexceptionhandler -ForceRes` | 120 s 仍不监听 `41451`；主进程 26 线程等待子进程，子进程单线程 poll，CPU <1% |

根因证据：

- `glxinfo -B` 在 Xvfb 下报告 llvmpipe、OpenGL core 4.5；`vulkaninfo --summary` 只列出 `llvmpipe (LLVM 20.1.2)`，没有 NVIDIA 设备。
- `/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.580.119.02` 是 0 字节；`/etc/vulkan/icd.d/nvidia_icd.json` 也是 0 字节。
- `nvidia-smi` 能看到 RTX 4080 SUPER，但容器没有可用的 NVIDIA GL/Vulkan 用户态库，只有内核驱动。
- 因此 UE4 4.27 要么落到 llvmpipe，软件 Vulkan 段错误；要么 OpenGL/Xvfb 挂起。不是场景资产或 Python 客户端的问题。

结论：**本机不能产出真实 AirVLN RGB 或官方闭环结果**。任何“本机已跑通 AerialVLN”的说法都不成立。

补充排查（2026-12-05 10:20–11:00）：

- 内核模块版本是 `595.99.02`（`/proc/driver/nvidia/version`），容器里能用的用户态库只有 `595.112.07`（从 Ubuntu noble pool 取的 `libnvidia-gl-595`）。
- 用 `595.112.07` 的 `libGLX_nvidia.so` 跑 `vulkaninfo`，loader 能加载 ICD，但 `vkCreateInstance` 失败；strace 显示驱动在打开任何 `/dev/nvidia*` 之前就退出了，符合用户态/内核版本不匹配的特征，而不是缺设备节点。
- 容器只映射了 `/dev/nvidia2`（PCI `82:00.0`），`/dev/nvidia0/1/3` 的 mknod 能建但 `open` 返回 `EPERM`（device cgroup 限制）；内核里对应 4 张 4080 SUPER。
- 软件 Vulkan（lavapipe，`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`）启动到 `Resizing viewport 1024x768` 后仍然 `Signal 11`。
- 精确匹配的 `libnvidia-gl-595_595.99.02` 已确认在 Launchpad 上存在（`libnvidia-gl-595_595.99.02-0ubuntu0.24.04.1_amd64.deb`，139,201,124 B），正在后台断点续传；NVIDIA 官方 `.run`（423,333,820 B）在同一网络只有约 14–30 KB/s，已放弃。
- CUDA 计算不受影响：`torch 2.5.1+cu124` 与 `torch 2.1.2+cu118` 都能识别 RTX 4080 SUPER 并完成矩阵乘；本文档的“不能”只指 UE4 渲染/GL/Vulkan。

## 4. 适配器行为

`tools/airvln_adapter.py` 有两个后端：

- `dry-run`：用官方 8 动作步长做运动学回放，不渲染。用于验证 episode 字段、动作数学、STOP/终止和评分链路。
- `airsim`：直接 `airsim.VehicleClient`，`simSetVehiclePose(ignore_collision=True, vehicle_name='Drone_1')` 后 `simGetImages(front_0, Scene, 224×224)`。需要已经运行的 Unreal 场景和 AirSim 端口。

`--policy replay` 用标注 `actions` 回放，不是模型；`--policy oracle` 用目标坐标，是诊断上界；`--policy random` 是随机基线。

## 5. dry-run 验证结果

对 AerialVLN-S 全部有标签 split 做 expert replay：

```bash
python3 -I tools/airvln_adapter.py --backend dry-run --split val_seen --policy replay --episodes 333 --score
python3 -I tools/airvln_adapter.py --backend dry-run --split val_unseen --policy replay --episodes 531 --score
```

结果：

| split | episodes | SR | OSR | NE | nDTW | SDTW |
|---|---:|---:|---:|---:|---:|---:|
| val_seen | 333 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 |
| val_unseen | 531 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 |

这证明 `reference_path`、`actions`、STOP 与动作步长在 S 上完全对齐，也验证了评分器和适配器的数据路径。它不是模型结果，不能当 benchmark。

## 6. 在可用 GPU/GL 主机上的运行方式

```bash
# 1. 启动一个场景（示例 env_1；需要可用的 NVIDIA GL/Vulkan 或官方支持的显示环境）
bash /root/rivermind-data/uav_rgb/vendor/ENVs/env_1/LinuxNoEditor/AirVLN.sh \
  -RenderOffscreen -NoSound -NoVSync -GraphicsAdapter=0 -vulkan \
  --settings /root/rivermind-data/uav_rgb/airvln-adapter/settings/env_1.json

# 2. 另开终端，确认 41451 在监听
ss -ltn | grep 41451

# 3. 用 AirSim 后端跑一集随机策略
/root/rivermind-data/uav_rgb/envs/airvln-adapter/bin/python \
  tools/airvln_adapter.py --backend airsim --split val_seen --policy random \
  --episodes 1 --port 41451 --out /tmp/airsim_pred.jsonl --score
```

## 7. 边界

- 适配器直接 set pose，不经过官方 `AirVLNENV` 的 batch/场景管理；正式 benchmark 仍应以官方 `AirVLNENV` 或作者评测服务器为准。
- `airsim` 后端的 collision 用 `simGetCollisionInfo`，官方用深度阈值；两者不是同一口径。正式报告要注明。
- 没有 depth 输入；正式复现需要按官方 `DepthPerspective/DepthVis` 逻辑补。
- 没有在 test 上运行；test 无 goals/actions，只能由官方服务器评分。
- 本机没有产出任何 AirSim RGB；`dry-run` 的 SR 1.0 是“专家回放能对齐标注”的契约验证，不是导航成功率。
