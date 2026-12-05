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

当时的结论是“本机不能产出真实 AirVLN RGB”。11:00 之后定位并修复了图形用户态，结论改为：**本机能跑真实 AirVLN/AirSim 闭环，但必须先满足两个条件：用户态库版本与内核完全一致，且启动时存在 X display**。

排查与修复（2026-12-05 10:20–11:12）：

- 内核模块版本是 `595.99.02`（`/proc/driver/nvidia/version`），容器里能用的用户态库只有 `595.112.07`（从 Ubuntu noble pool 取的 `libnvidia-gl-595`）。用它跑 `vulkaninfo`，loader 能加载 ICD，但 `vkCreateInstance` 失败。
- 精确版 `libnvidia-gl-595_595.99.02-0ubuntu0.24.04.1_amd64.deb`（139,201,124 B）在 Launchpad、Aliyun、NJU 都有；Aliyun 镜像实测约 28 MB/s，5 秒下完。之前慢是 Launchpad 限速，不是网络。
- 解包到 `/opt/nvidia595`（只读、不覆盖系统库），设置 `LD_LIBRARY_PATH=/opt/nvidia595/lib` 和 `VK_ICD_FILENAMES=/opt/nvidia595/usr/share/vulkan/icd.d/nvidia_icd.json`。
- **关键**：即使版本完全匹配，没有 `DISPLAY` 时 `vkCreateInstance` 仍然返回 `ERROR_INCOMPATIBLE_DRIVER`；用 `Xvfb :99` 提供 display 后，`vulkaninfo` 正常列出 RTX 4080 SUPER（driver 595.99.02，deviceUUID `d85c47ba-...`）。所以这个 ICD 初始化需要 X display，但渲染仍然可以 `-RenderOffscreen`。
- 容器只映射 `/dev/nvidia2`（PCI `82:00.0`），`/dev/nvidia0/1/3` 的 mknod 能建但 `open` 返回 `EPERM`；这不影响 Vulkan/UE4。
- 软件 Vulkan（lavapipe）仍不可用：启动到 `Resizing viewport 1024x768` 后 `Signal 11`。
- CUDA 计算一直可用：`torch 2.5.1+cu124` 与 `torch 2.1.2+cu118` 都能识别 RTX 4080 SUPER 并完成矩阵乘。

可复现的启动方式：

```bash
# 1. 以 ubuntu 用户启动一个 Xvfb（UE4 拒绝 root）
runuser -u ubuntu -- setsid nohup Xvfb :99 -screen 0 1280x720x24 -ac >/tmp/xvfb99.log 2>&1 &

# 2. 启动场景（env_N 对应 scene_id=N；见下）
runuser -u ubuntu -- env HOME=/home/ubuntu DISPLAY=:99 \
  LD_LIBRARY_PATH=/opt/nvidia595/lib \
  VK_ICD_FILENAMES=/opt/nvidia595/usr/share/vulkan/icd.d/nvidia_icd.json \
  VK_LOADER_LAYERS_DISABLE='*' \
  setsid nohup /root/rivermind-data/uav_rgb/vendor/ENVs/env_3/LinuxNoEditor/AirVLN.sh \
  -RenderOffscreen -NoSound -NoVSync -vulkan \
  --settings /root/rivermind-data/uav_rgb/airvln-adapter/settings/env_1.json \
  >/home/ubuntu/airvln-smoke/env3.log 2>&1 &

# 3. 等 41451 监听
ss -ltn | grep 41451
```

注意：

- `env_N` 与标注 `scene_id` 一一对应（用 GeoECPT `meta_json.scene_id` 与目录名核对过）。在 env_1 里跑 scene 3 的 episode，动作和位姿能对上，但画面是 scene 1 的，视觉实验无效。适配器新增 `--scene` 过滤，跑之前先确认场景匹配。
- `settings/env_1.json` 是通用设置（端口、224×224、FOV 90、ComputerVision），可以给任意 env 用；文件名只是沿用。
- 运行中的进程必须按 pid 杀；`pkill -f` 的模式会匹配到自己的 shell，本轮已经踩过两次。

## 4. 适配器行为

`tools/airvln_adapter.py` 有两个后端：

- `dry-run`：用官方 8 动作步长做运动学回放，不渲染。用于验证 episode 字段、动作数学、STOP/终止和评分链路。
- `airsim`：直接 `airsim.VehicleClient`，`simSetVehiclePose(ignore_collision=True, vehicle_name='Drone_1')` 后 `simGetImages(front_0, Scene, 224×224)`。需要已经运行的 Unreal 场景和 AirSim 端口。

`--policy replay` 用标注 `actions` 回放，不是模型；`--policy oracle` 用目标坐标，是诊断上界；`--policy random` 是随机基线；`--policy model` 加载 `tools/offline_baseline.py` 训练出的 CLIP + 因果 Transformer checkpoint，每步只用当前 RGB 和指令，输入不含深度、位姿、目标坐标或专家路径。

`--policy model` 需要同时有 torch 和 airsim 的 Python 环境；本机用 `/root/rivermind-data/uav_rgb/envs/airvln`（已补装 airsim 1.7.0 与 msgpack 0.6.2）。

`--swap-instruction` 只保留能找到“同起点、不同目标（≥10 m）”配对集的 episode，把配对集的指令喂给策略，并在预测里记录 `instruction_used`、`partner_goal`、`partner_ne_m`。它用于指令反事实，不能单独当模型结果；闭环对比必须先解决 12:25 发现的渲染噪声，见第 6 节。

`--save-frames` 把每一步的 RGB 存成 PNG，配合 `--policy replay` 得到固定动作序列。scene 3 的 29 集已保存 2,152 帧、157 MB，路径 `/root/rivermind-data/uav_rgb/airvln-smoke/frames_scene3`；`tools/frame_counterfactual.py` 在这些帧上做确定性指令反事实。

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

## 6. 真实 AirSim 结果（2026-12-05 11:08–11:15）

场景与 episode 的 scene_id 匹配后运行。`replay` 直接按标注动作逐步 `set pose`，不经过物理与碰撞求解。

| 场景 | 策略 | episodes | SR | OSR | NE | nDTW | 碰撞率 | 主动 STOP 率 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| scene 2 | replay | 45 | 1.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 |
| scene 3 | replay | 29 | 1.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 |
| scene 5 | replay | 46 | 1.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 |
| scene 8 | replay | 25 | 1.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 |
| scene 10 | replay | 81 | 1.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 |
| scene 12 | replay | 47 | 1.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 |
| scene 14 | replay | 31 | 1.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 |
| scene 17 | replay | 29 | 1.0 | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 |
| **合计** | replay | **333** | **1.0** | **1.0** | **0.0** | **1.0** | **0.0** | **1.0** |
| scene 3 | model（离线基线 checkpoint，12:04） | 29 | 0.0345 | 0.0345 | 65.1 | 0.196 | 0.0 | 1.0 |
| scene 3 | model（同指令重跑，12:25） | 29 | 0.0 | 0.0 | 60.6 | 0.226 | 0.0 | 0.931 |
| scene 3 | model（配对指令，12:25） | 16 | 0.0625 | 0.0625 | 47.9 | 0.218 | 0.0 | 1.0 |
| scene 3 | oracle（用目标坐标） | 3 | 1.0 | 1.0 | 1.60 | 0.224 | 0.0 | 0.333 |
| scene 3 | random | 2 | 0.0 | 0.0 | 78.9 | 0.233 | 0.0 | 0.0 |

解释：

- replay 在真实渲染场景里对全部 333 条 val_seen episode 逐场景复现到 goal，NE=0，说明 S 标注的动作、步长、NED 坐标、适配器和评分器一致。这是契约验证，不是模型能力。
- oracle 的 official SR 是 1.0，但只有 1/3 主动 STOP，其余靠 `max_steps` 结束；这正是官方 `is_end and distance<=20` 与论文“agent stops”口径的差别，不能把 official SR 当成任务完成率。
- random 在 40 步内偏离 79 m，SR 0，说明闭环确实在执行动作，而不是原地不动。
- model（冻结 CLIP + 因果 Transformer，离线 val_seen acc 0.4893）在 scene 3 的 29 集里 SR 1/29=0.0345，NE 65.1 m。动作分布：UP 24.5%、DOWN 24.6%、RIGHT 29.0%、LEFT 13.0%、FORWARD 7.7%、STOP 1.2%、MOVE_LEFT 0.04%。中位 81 步，29 集全部主动 STOP。离线准确率和闭环成功率之间存在断层：模型学到的是数据集动作先验和轨迹记忆，不是“看图像、读指令、走到目标”。这条数字是后续语言/记忆监督的起点，不是可交付策略。
- 碰撞率 0 不能说明策略安全：`simSetVehiclePose(ignore_collision=True)` 绕过了碰撞求解，官方 AirVLN 用的是深度阈值。
- 已用 `--policy replay --save-frames` 保存 scene 3 全部 29 集的 2,152 帧；专家回放 SR 1.0、NE 0。这批帧用于固定帧反事实，不再受渲染噪声影响。
- **单次闭环不可复现到动作级**：同一条 episode、同一条指令在 12:04 与 12:25 两次运行中，29 集只有 5 集动作完全一致，24 集不同，首次分歧在第 3–88 步（中位 21）。同一起点姿态的首帧 PNG 平均绝对差 0.575/255、最大 33、5,119 个像素差大于 2。渲染不是逐像素确定的，动作 argmax 在临界样本上会被翻转。
- 因此“配对指令”那一行不能当作模型使用语言的证据：16 集动作全部发生了分歧，但同指令重跑也会分歧；到配对目标更近只有 6/16（p=0.4545）。确定性证据来自固定帧反事实，见 `OFFLINE_BASELINE.md` 第 9 节。
- 以后比较两种指令或两个策略，必须重复多次，或者固定帧/固定动作序列做配对。单次运行之间的 SR 差异（例如 0.0345 与 0.0）不能解释为模型变化。
- 真实 RGB 已落盘：`/root/rivermind-data/uav_rgb/airvln-smoke/rgb_env3/*.png`，224×224，scene 3 的屋顶/天空画面与 scene 1 的海岸画面明显不同。
- 渲染器交叉验证：S val_seen scene 3 的 episode `39GAF6DQW...` 起点位姿与 GeoECPT 轨迹 `32TMVRKD...` 的 `poses[0]` 逐位一致；同位置渲染帧与 GeoECPT 第 0 帧的灰度 Pearson 0.9855、32×32 分块 0.9948。几何/相机/FOV 对齐，颜色与曝光不同。详见 `GEOECPT_REUSE_AUDIT.md` 第 15 节。

复现命令：

```bash
# 场景已启动并监听 41451 后
/root/rivermind-data/uav_rgb/envs/airvln-adapter/bin/python tools/airvln_adapter.py \
  --backend airsim --split val_seen --scene 3 --policy replay --episodes 200 \
  --port 41451 --max-steps 500 --save-rgb /tmp/rgb --score
```

## 7. 在其它主机上的运行方式

前提：内核模块版本与用户态 `libnvidia-gl-*` 完全一致，且有一个可用的 X display（Xvfb 即可）。

```bash
bash /path/to/env_N/LinuxNoEditor/AirVLN.sh \
  -RenderOffscreen -NoSound -NoVSync -vulkan \
  --settings /root/rivermind-data/uav_rgb/airvln-adapter/settings/env_1.json
```

## 8. 边界

- 适配器直接 set pose，不经过官方 `AirVLNENV` 的 batch/场景管理；正式 benchmark 仍应以官方 `AirVLNENV` 或作者评测服务器为准。
- `airsim` 后端的 collision 用 `simGetCollisionInfo`，官方用深度阈值；两者不是同一口径。正式报告要注明。
- 没有 depth 输入；正式复现需要按官方 `DepthPerspective/DepthVis` 逻辑补。
- 没有在 test 上运行；test 无 goals/actions，只能由官方服务器评分。
- 真实 AirSim 的 SR 1.0 来自专家动作回放，是“标注与模拟器一致”的契约验证，不是模型能力，也不能写成导航成功率。
- 目前跑过 val_seen 的全部 8 个场景、333 条 episode 的专家回放；val_unseen（531 集，场景 7/9/13/21/24）、test 和随机/模型的多集闭环未系统跑。
- 闭环结果对渲染噪声敏感：同一输入重跑会在动作级分歧。没有重复采样的单次 SR 不能用来比较策略或指令条件。
- 所有渲染都在 Xvfb + `-RenderOffscreen` 下完成，没有人工可视检查全帧序列，只抽查了首帧 PNG。
