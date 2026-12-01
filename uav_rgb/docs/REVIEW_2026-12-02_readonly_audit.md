# 只读审计 2026-12-02：无人机视觉语言导航（uav_rgb）

- 范围：`code/uav_rgb`（唯一开发主线）、`code/ALVLN`（GitHub 镜像）、`code/CF-Drone`（冻结固件）、`code/geoecpt_vln`（另一个工程）、数据盘 `/root/rivermind-data/uav_rgb`。
- 方式：只读代码与文档、读落盘实验结果、跑门禁与出表脚本。**未修改任何代码、未删除任何文件。**
- 时间：2026-12-02 01:10–02:00（北京时间）。机器：单卡 RTX 2080 Ti（见 §1.4）。

## 0. 一页结论

1. **项目是语言导航，但语言不在机载模型里。** 主线学生的输入只有「双帧 RGB + 上一动作 + 方位桶(0–8) + 是否到达」，`text_dim=0`（`docs/HANDOFF.md:45`、`exp-s1-dagger-r2-cleanaug-20261123/train_r2_subgoal/model/config.json`）。语言只在地面站 `proto/locator.py` 的「指令 → 目标」这一环起作用，之后被压成 1 个方位桶。
2. **仓库里其实有两条语言通道，互不连通**：Gazebo 线的 22 词模板 + C++ FiLM 文本分支（真进权重），和 3DGS 主线的 CLIP 句向量选目标（离机）。主线学生入口**结构性拒绝**文本模型（`sim/tools/student.py:106-111`），C++ 文本通道只有 9 token / 22 词，SAGE 句放不进去（`src/include/uavrgb/text.hpp:10-11`）。所以计划 M4「语言进机载小模型」在当前主线上不可达，除非先改接口。
3. **11 月 30 日两个实验已经跑完，结果没读、没进文档**（`DONE` 都是 rc=0）：
   - `holdout`（没飞过的 60 条航线，三个种子）：教师 0.928、学生+真值方位 0.622、定位罗盘（目标给真值）0.611、**定位罗盘按指令选目标 0.439**、不做航位推算 0.328、没有方位 0.000。离 ROADMAP 门槛 0.50 还差 6.1 个点。
   - **M4-0c 路线一（方位网络）闭环失败**：离线「差一桶内」0.932（比位姿网络+查表 0.898 好），闭环只有 0.306（目标给真值）/0.228（按指令选），逐集配对远差于定位罗盘（p=5e-13）。它的「到达」召回只有 0.22，停不下来。**单帧离线桶准确率不能预测闭环**，这是本轮最重要的方法学结论。
4. **环境已经变了，和所有文档不一致**：现在只有 1 张 RTX 2080 Ti（`GPU-4910bb04-…`），文档写两张（GPU0 `GPU-dbc6435f-…`、GPU1 `GPU-4910bb04-…`）。`train.py` 顶部默认值仍钉在不存在的那张卡上，`train.py --check` 直接退出（实测原文见 §10）。**任何人在改完 GPU 默认值之前都起不了实验。**
5. **评测证据已经烧掉**：`holdout`（每场地第 56–70 条）11 月 30 日飞过，之后不能再当「没看过」的证据；841012 只剩第 71–87 条（17 条）。下一轮改方法之前，必须先定新的报数组（第 71 条之后 + SAGE 测试航线 + 未见场景），否则新数字没有干净的分母。
6. **当前最大的一段损失是选目标，不是定位。** holdout 上：定位（目标给真值）0.611 对真值方位 0.622，逐集配对 p=0.86，定位这一段的损失在加密图像库之后已经不明显；而 0.611 → 0.439 是选目标，占剩余相对损失的 28%。选目标错误的 58% 是「同类的另一个物体」，44% 的开发句目标类在场地里有 4 处以上；一句例句都没有的目标从来选不中（Trajectory_Unseen 25 句全错）。
7. **学生自己撞墙仍是第二大损失**：holdout 841150 上，真值方位臂 13/45，教师 38/45；定位罗盘在该场地 15 集里 5 撞 7 不停。动作契约（前进/原地转互斥、每 0.5 s 重选、转弯必须先刹停）是抖动与撞墙共同的结构性原因，`PLAN` §4 的 M3 仍是正解。
8. **抖动的主因是动作契约，不是飞控 PID**：执行器前进是 0.3 m/s 阶跃，到 90% 要 0.61 s，比 0.5 s 动作窗还长；偏航时开位置保持会把残余前进拉回来；学生每个窗口 argmax、普通左右转没有驻留或反向迟滞（只有预测深度门限有）。现有仿真自检里倾角 RMS<2°、高度 RMS<0.1 m，说明仿真姿态本身不抖。固件/机械/录像层面无法从静态代码判定（真机无数据）。
9. **可视化有明显残留问题**（本轮抽了两帧录像关键帧）：跟拍机位仍会落进墙里（`841150/tr_63_5` 关键帧整格灰白）；机载格用 0.5 s 前的决策帧、320×240 放大后糊；状态栏仍是「pos/speed/yaw/pitch + Locator: goal AHEAD」这种工程字段；没有目标距离曲线；顶视图同时画真值目标、估计目标、估计位姿，两条距离数字并列，看的人分不清哪个是模型的belief。Studio 的 3DGS 评测入口仍不带指令（`tools/train_student_with_video.py:157`）。
10. **仓库与数据盘该收口**：`m4-0c` 分支 3 个提交未合并（`proto/bearing_net.py` 等只在 worktree）；15 个 `p12-*` 旧分支 + 1 个 experiment 分支（合计约 224 个提交）+ 2 个旧 worktree；`geoecpt_vln` 41 项未提交且它的 benchmark 在 stage3 就 rc=1 失败（SR 0–2.4%），数据盘占约 36 GB；`trash-2026-11-29` 63 GB；`downloads/AerialVLN` 39 GB。根盘只剩 1.4 GB。

---

## 1. 现在进行到哪一步

### 1.1 Git 与 GitHub

| 项 | 事实 | 证据 |
| --- | --- | --- |
| 主线工作区 | `main` = `38a8057`，工作区干净 | `git status --short` 空 |
| GitHub 镜像 | `xu967/ALVLN` 的 `origin/main` 与本地 main 一致（`git fetch` 后 `main...origin/main` 无领先） | `git -C ../ALVLN status --short --branch` |
| 镜像同步 | `ALVLN/uav_rgb/.mirror_src_commit` = `38a8057`，逐文件相同（只差 build/、.venv-tools/、__pycache__、logs） | `diff -rq` |
| M4-0c 代码 | 3 个提交：`e2c60cb` bearing_net.py、`6db9fd6` run_vln 开关、`2ec4832` 建库进程数 16→8；2026-12-02 已归档到 tag `archive/m4-0c-20261130`，worktree 与分支已删 | `git show archive/m4-0c-20261130` |
| 旧分支 | 15 个 `p12-*`（分支间有重叠，合计约 223 个提交不在 main 上）、`experiment/20261127-region-bearing`（+1）、`cursor/vln-language-goal-5fa5`（0，指针已并入 main） | `git rev-list --count main..<branch>` |
| worktree | 3 个额外：`$D/exp-vln-fork-region-20261127/source`（4503dcb）、`$D/exp-vln-shared-prefix-20261127/source`（detached 88b3e1c）、`$D/tmp/m4-0c-wt`（2ec4832） | `git worktree list` |
| 仓库规模 | 363 个跟踪文件，`docs/` 22 个、Python 140 个、C++/CUDA 148 个；`.git` 37 MB | `git ls-files` |

「查看 GitHub 上的 git diff」的结论：**GitHub 上的 main 已经等于本地 main，没有待推送的 diff**；真正的 diff 在本地未合并分支上（`m4-0c` 3 个提交 + 15 个 `p12-*` 与 1 个 experiment 分支，约 224 个提交）。`ALVLN` 只镜像了 main 和两个 experiment 分支，`m4-0c` 不在 GitHub 上。

### 1.2 11 月 30 日实验的最终状态（文档没记）

| 实验 | DONE | 结果文件 | 读数 |
| --- | --- | --- | --- |
| holdout 三组（代码 `bf4b090`） | `$D/exp-locator-holdout-20261130/DONE` rc=0 09:59:40 | `exp-locator-holdout-seed{0,1,2}-20261130/` | 见 §1.3 |
| M4-0c 离线 7 场地 | `$D/exp-m4-0c-bearing-net-20261130/DONE` rc=0 09:09:43 | `<scene>/bearing_net.json` | 方位网络 0.932、位姿网络 0.898、CLIP 0.931 |
| M4-0c 闭环权重训练 | 同目录 `nets/DONE` rc=0 09:18:06 | `nets/<scene>/bearing_net.*` | 4 个场地 |
| M4-0c 闭环（3 个种子） | 同目录 `closed_loop.DONE` rc=0 09:38:59 | `closed_loop/seed<k>/` | 见 §1.3 |
| 主表其余四组（按新库规则） | **未跑** | `$D/exp-locator-dense-20261130/` 只有 `run.sh`（写于 11-30 08:01） | — |

复现命令（本轮实跑）：
```bash
cd /root/claude-code-backup-20261028/code/uav_rgb
.venv-tools/bin/python tools/closed_loop_report.py table \
  /root/rivermind-data/uav_rgb/exp-locator-holdout-seed{0,1,2}-20261130
python3 /root/rivermind-data/uav_rgb/exp-m4-0c-bearing-net-20261130/closed_loop_table.py
python3 /root/rivermind-data/uav_rgb/exp-m4-0c-bearing-net-20261130/offline_table.py
```

### 1.3 新读到的数字

**holdout（前 4 场地第 56–70 条，3 个种子，各 60 集；`closed_loop_report table`）**

| 臂 | SR | 撞墙率 | 每米动作切换 |
| --- | ---: | ---: | ---: |
| 教师（A* + 真值位姿） | 0.928（0.883–0.950） | 0.022 | 2.55 |
| 学生 + 真值方位 | 0.622（0.583–0.667） | 0.183 | 3.21 |
| 定位罗盘（目标给真值） | 0.611（0.567–0.667） | 0.250 | 3.30 |
| **定位罗盘，按指令选目标** | **0.439（0.417–0.483）** | 0.222 | 3.37 |
| 不做航位推算 | 0.328（0.317–0.350） | 0.178 | 4.89 |
| 没有方位 | 0.000 | 0.033 | 11.97 |

逐集配对：真值方位 vs 定位（目标给真值）只有前者成功 17 / 只有后者 15，p=0.86；定位（目标给真值）vs 按指令选目标 31/0，p=9.3e-10。**定位这一段已经不是瓶颈，选目标才是。**

seed 0 的 60 集逐集归因（`tools/closed_loop_report.py why`）：成功 29；选对目标 45 集（其中成功 29），选错 15 集（成功 0）；定位误差中位数 0.20 m。分场地：839992 7/15、840139 11/15、841012 8/15、841150 3/15（5 撞、7 不停、选对 14/15）。**841150 的失败是学生飞不到/停不下，不是选错目标。**

**M4-0c 离线与闭环（同一份图像库、同一批留出位姿、目标给真值）**

| 场地 | CLIP 检索+查场 | 位姿网络+查场 | 方位网络（同样 6 目标） | 方位网络全目标 |
| --- | ---: | ---: | ---: | ---: |
| 7 场地平均 | 0.931 | 0.898 | 0.932 | 0.930 |

| 闭环臂（180 集） | SR | 撞墙率 |
| --- | ---: | ---: |
| 学生 + 真值方位 | 0.622 | 0.183 |
| 定位罗盘（目标给真值） | 0.611 | 0.250 |
| 方位网络（目标给真值） | 0.306 | 0.239 |
| 定位罗盘（按指令选） | 0.439 | 0.222 |
| 方位网络（按指令选） | 0.228 | 0.211 |

逐集配对：定位罗盘 vs 方位网络（目标给真值）60/5，p=4.9e-13；按指令选 41/3，p=1.6e-9。离线方位网络 7/7 场地更好，闭环反而差一半——**离线单帧指标与闭环脱节，可能是「每帧独立、没有跨帧滤波」，也可能是「到达召回 0.22 停不下来」；两者都要在下一轮分开验。**

### 1.4 环境漂移（高优先级）

```text
$ nvidia-smi -L
GPU 0: NVIDIA GeForce RTX 2080 Ti (UUID: GPU-4910bb04-2d00-ca81-f64a-2031568758ad)

$ nproc → 88；/sys/fs/cgroup/cpu.max → 1200000 100000（12 核配额）
$ free -g → 251 GB 总量；根盘 30G 已用 28G，剩 1.4G；数据盘 492G 剩 55G

$ .venv-tools/bin/python train.py --check
[train.py] UAVRGB_GPU='GPU-dbc6435f-4db3-f704-bd1d-3b40bff73a70' 不在本机（nvidia-smi -L 核对编号或 UUID）
```

对比文档：`CLAUDE.md:23-24`、`docs/HANDOFF.md:96-97`、`docs/PLAN_2026-11-29_language_student.md:458-471` 都写「两张 RTX 2080 Ti，GPU0 管仿真、GPU1 管训练」，显存配额「GPU0 ≤10 GB、GPU1 ≤6 GB」。现在只剩一张卡，且 cgroup 配额从文档里的 24 核变成 12 核（`nproc` 显示 88 不可信，CLAUDE.md:30 已提醒）。所有按「两张卡并行跑 6 个 run_vln」写的脚本（`UAVRGB_EVAL_WORKERS=6`，`train.py:48`）并行度和显存都要重新估。

### 1.5 文档与计划

- 现行计划：`docs/PLAN_2026-11-29_language_student.md`（502 行）。目标没变：SR ≥ 0.50，正确指令对换指令 McNemar p<0.01；方法分步 A（离机罗盘）→ 步 B（机载语言学生，D1：指令向量发上机 + FiLM）。执行到 M4-0c，D7 等用户拍板。
- 长期路线：`docs/ROADMAP.md`（阶段 0–4）。阶段 3 是语言导航门槛。
- 口径：`docs/EVAL_STANDARD.md`（543 行）。避障用 AvoidBench 七指标定义，语言闭环口径在 §5.7。
- 实验记录 6 份、worklog 7 份，最新的是 `docs/worklog/2026-11-30-0830-shared-gpus-small-tasks.md`。
- 进度：`progress.md` 顶部仍写「正在跑的实验」，但那四个实验 11-30 上午就结束了；`docs/results.md` 没有 holdout 和 M4-0c 闭环两节。**这就是接手时最容易踩的坑：照 progress.md 会以为还有实验在跑。**

---

## 2. 任务定位：语言指令的入口、表示与使用

### 2.1 两条互不连通的语言入口

| | 入口 A：Gazebo / CF-SITL（L1 四柱、campus） | 入口 B：3DGS SAGE VLN（当前主线） |
| --- | --- | --- |
| 生成 | `instruction.make_instruction(color, relation)`，模板句 | SAGE-3D 原始标注，`vln.episodes()` 的 `ep["text"]` |
| 形态 | 22 词闭集，9 token | 自由英文，词表 2,256，句长中位 14 词 |
| 表示 | `uint8` token id → C++ `text_emb[22, text_dim]` → FiLM 调制 conv | 冻结 CLIP ViT-B/32 → 1024 维句向量（末 token ‖ 全 token 均值） |
| 谁读 | 机载学生（`uavrgb_infer --text`），真进权重 | 地面站 `proto/locator.py`，不进机载 |
| 证据 | `sim/tools/instruction.py:28-40`、`src/include/uavrgb/text.hpp:10-11`、`src/model.cpp:226-255`、`src/infer.cpp:23-39` | `sim/3dgs/vln.py:171-185`、`proto/locator.py:70-76,85-101` |

### 2.2 主线（3DGS）的完整链路

```text
SAGE 句 ep["text"]                                     sim/3dgs/vln.py:185
 └ run_vln: supplied_text = ep["text"]                  sim/3dgs/run_vln.py:461
    └ Locator.start(scene, planner, instruction)        sim/3dgs/run_vln.py:212-214
       └ Site.pick_goal: CLIP 句向量 → 线性分类器 → 目标编号
          （若这句在例句里，先剔除重训，约 1 s）          proto/locator.py:158-168
          └ geodesic.goal_field(target) 全图 Dijkstra    proto/locator.py:208-209
    └ 每帧 Locator.__call__(rgb):                       proto/locator.py:223-241
       ├ 定位：CLIP 图像检索 TOP_K + 航位推算融合         locator.py:216-226, 104-129
       └ 查场：bearing_label → (方位桶, 到达, 剩余路程)   sim/3dgs/geodesic.py:80-94
    └ (bin, near) 经 StudentAdapter                       sim/3dgs/collect_3dgs.py:235-241
       └ student.act(prev, bearing, near)                 sim/tools/student.py:143-183
          └ 3 字节 payload → encode_vln_nav → 15 维 one-hot src/infer.cpp:84-92,101
             └ 4 动作 logits + 独立 STOP 概率              src/infer.cpp:111-140
```

机载学生看到的条件是 15 维 one-hot：`prev_action(4) | bearing_bin(9，8=未知) | near_goal(2)`（`src/include/uavrgb/vln_head.hpp:17-30`、`src/model.cpp:246-253`）。**没有文本、没有目标身份、没有坐标、没有距离/进度。**

### 2.3 判定：是否真的以语言为条件

分三层回答：

1. **机载权重层：不是。** 3DGS 入口构造学生时不传 `text_ids`（`sim/3dgs/run_vln.py:838`）；文本模型在 3DGS 入口会被硬拒（`sim/tools/student.py:106-111`）；3DGS manifest 没有顶层 `instruction` 键，`instructions.jsonl` 侧车永远不生成（`sim/3dgs/collect_3dgs.py:658-720`、`tools/preprocess.py:1853-1855`）；`train.py` 五个模式都不传 `--text-dim`。默认学生 ckpt 的 `config.json` 写 `text_dim: 0`。
2. **闭环行为层：是，但只在一个离散环节。** 语言唯一的作用点是「选哪个目标」；之后全是无语言的几何。最硬的证据是同起点任务对（`pairs`）：起点相同、目标圈不相交，不读指令的策略最多做对其中一个；三个种子上正确指令成功 48/50/45（各 80），换指令后仍停在原目标 0/0/0，p<1e-13（旧口径）。新口径 holdout 组没有 pairs，所以这个结论还没有在新口径上复述。
3. **Gazebo 层：是，而且场景故意做成不读指令必错一半**（两根柱同色、relation 由 seed 决定；`sim/tools/landmarks.py:84-128`）。这条线不是当前主线，但它是仓库里唯一「语言真进权重」的样板。

结论：**这确实是一个以语言为条件的导航系统，但条件化发生在离机选目标，不在机载策略。** 需求「机上小模型直接读指令」和当前实现不一致；计划 §3.3 步 B 想改的正是这一点。

---

## 3. 问题清单（按严重度）

| # | 级别 | 位置 | 问题 | 影响 | 建议 |
| --- | --- | --- | --- | --- | --- |
| 1 | P0 | `train.py:34`；`CLAUDE.md:23-24`；`docs/HANDOFF.md:96-97` | `UAVRGB_GPU` 默认钉在已不存在的 `GPU-dbc6435f-…`；机器只剩 `GPU-4910bb04-…`，`train.py --check` 直接退出 | 所有实验起不来；两张卡的分工/显存配额全部失效 | 先改默认值为现卡 UUID（或改成「按编号取第一张」+ 启动打印 UUID），同步 4 份文档；显存上限按单卡重定 |
| 2 | P0 | `docs/EVAL_STANDARD.md:501-509`；`$D/exp-locator-holdout-*` | `holdout`（第 56–70 条）已在 11-30 飞过；841012 只剩第 71–87 条 | 之后再改方法，用 holdout 报数就是「看过的证据」；分母不可用 | 下一轮开跑前先定「最终报数组」：第 71 条之后 + SAGE 测试航线 + 未见场景；冻结它并写进 EVAL_STANDARD |
| 3 | P0 | `$D/exp-locator-dense-20261130/`（只有 run.sh） | 按新库规则的完整主表没跑；现在没有任何一组「新的、完整的」五组任务表 | 文档里 0.439 只是 holdout 一组，fresh/seen_test/unseen/pairs 的最新数缺失 | 等卡与环境修好后先补跑四组（约 2 小时，6 进程）；或明确决定不跑并写进文档 |
| 4 | P0 | `git log main..m4-0c`；`$D/tmp/m4-0c-wt` | M4-0c 代码（`proto/bearing_net.py`、`run_vln --locator-bearing-net`、测试）只在分支/worktree，main 没有 | 主工作区跑不了这条臂；worktree 存在期间主工作区改动容易丢 | 已按 D7 路线二决定归档：tag `archive/m4-0c-20261130`，worktree 与分支已删（2026-12-02）；`2ec4832` 单独 cherry-pick 回 main |
| 5 | P0 | `progress.md` 顶部、`docs/results.md`、`docs/HANDOFF.md:15-46` | 文档停在「闭环在飞」，实际已完成；holdout 0.439 与 M4-0c 0.228/0.306 没进任何文档 | 接手人会按文档做错判断（例如以为 holdout 还没用） | 先把 §1.3 的数字写进 results.md / 实验记录 / HANDOFF，再谈下一步 |
| 6 | P0 | 根盘 `df -h /` = 96%（剩 1.4 GB）；`tools/check.sh` 构建目录在仓库内 `build/check` | 重编/新构建可能写满根盘，导致构建失败或仿真中途崩 | 实验随机失败，且难归因 | 构建目录按 CLAUDE.md 本意放数据盘（`UAV_RGB_BUILD_DIR`），或先清 `build/`（68 MB）与根盘缓存；别在根盘上建库/存视频 |
| 7 | P0 | M4-0c 记录 `/root/rivermind-data/uav_rgb/exp-m4-0c-bearing-net-20261130/` | 离线 0.932 但闭环 0.228/0.306，且「到达」召回 0.22；方向与文档预期相反 | D7 的推荐要改；「方位差一桶内」这个离线指标不能再当模型选择依据 | 把这条写进 results/HANDOFF；D7 改推荐路线二（地面站选目标 + 机上定位/查表），并把「停机召回」列为下一轮的必报指标 |
| 8 | P1 | `proto/locator.py:32-42,104-129`；`sim/3dgs/run_vln.py:722` | 航位推算写死 0.5 s 的 `STEP_MOTION`；`--hold` 改了不会传给 Locator | 非 0.5 s 动作窗下里程计无声错配，方位/定位误差变大且不可归因 | 把 hold 传进 `Locator`，`STEP_MOTION` 按时间比例缩放；加一条「hold≠0.5 时定位误差」小实验 |
| 9 | P1 | `tools/preprocess.py:814-822`；`sim/3dgs/planner.py:374`；`proto/locator.py:223-241` | 训练条件的 bearing/near 来自真值位姿+真值 waypoint，闭环来自定位器估计位姿 | SR 下降无法区分「学生视觉差」与「条件分布漂移」；也是学生撞墙解释不清的原因之一 | 训练侧注入定位器量级的方位噪声/偏差（或在 DAgger 里用定位器给方位）；把「条件来源」写进 meta 与报告 |
| 10 | P1 | `proto/locator.py:39`（0.7 m）vs `tools/scene_import_sage3d.py:63`（1.0 m）vs `tools/preprocess.py:822`（训练 near 半径） | 「到了」的半径训练端/闭环端/成功判据三处不一致；locator 臂用模型 STOP，VLM 臂旁路 STOP，M2-3 消融没做 | STOP 行为随方位来源变化，SR 不能跨臂归因 | 统一 `NEAR_RADIUS` 常量并留痕；补 M2-3「STOP 来源」消融（模型 STOP / locator near / 教师 near） |
| 11 | P1 | `tools/make_compass_data.py:59-73` | 目标表坐标取全部 VLN 航线（含评测航线）的 waypoint | 评测的「目标位置」不是独立语义建图，指标偏乐观；文档已自认 | 报告里标注；若要更硬，用 `interiorgs_labels` 单独建目标表并量位置误差 |
| 12 | P1 | `proto/locator.py:85-101,158-168`；M2-7 记录 | 选目标是每场景闭集线性分类；无例句目标选不中；58% 错误是同类歧义（4 处以上时选对 0.517） | 这是现在最大的一段损失（0.611→0.439） | 见 §8 的 D8 三选项与 §5 的方案：前 k 名多假设 + 主动消歧 + 单列「到了同类物体」 |
| 13 | P1 | `sim/tools/student.py:106-111`；`sim/3dgs/run_vln.py:838`；`tools/preprocess.py:1853-1855`；`src/include/uavrgb/text.hpp:10-11` | 主线学生入口结构性拒绝文本；C++ 文本通道只有 9 token/22 词 | 计划 M4「语言进机载」在主线上不可达；SAGE 自然语言放不进这条通道 | 要么改 3DGS 数据/入口（写 `instruction` 侧车 + 换文本编码接口），要么明确「语言只在离机」并改写计划目标 |
| 14 | P1 | `tools/train_student_with_video.py:157`；`ui/studio.py:2837` | Studio 的 3DGS 评测入口不带指令（`eval_3dgs`） | 从 Studio 看飞行必然看不出目的（M0-4 未做） | 加「语言飞行」页：输入指令 → `run_vln --grounder locator --instruction`（需先支持 locator 的 `--instruction` 自由演示） |
| 15 | P1 | `sim/3dgs/video.py:455,493-496,506-510,534-546` | 跟拍机位仍会进墙；ONBOARD 用 0.5 s 前的决策帧；标签距离写死；状态栏工程字段；无目标距离曲线；真值/估计混排 | 看录像的人读不出「它想干什么、离目标多远」 | 见 §4 的逐项修法 |
| 16 | P1 | `sim/3dgs/planner.py:352-417`；`sim/3dgs/collect_3dgs.py:204-226`；`sim/cf_sitl/exec/executor.c:182` | 前进与原地转互斥；学生每 0.5 s argmax，普通左右转无驻留/反向迟滞；执行器阶跃 0.61 s > 动作窗；偏航时位置保持拉回残余速度 | 走走停停（每米 3.37 次切换）、看起来抖、撞墙 | M3：加速度限幅 + 两个弧线动作；普通转向加置信差/最小驻留；把 hold 与航位推算统一 |
| 17 | P2 | `sim/tools/instruction.py:43`；`tools/preprocess.py:1226,1886-1895` | `parse_target_color` 零调用；`vln_instructions.jsonl`/meta `vln_instruction` 写了没人读；`--grounder lexical/phrase` 仓库里没有 catalog 生产者 | 死字段/死路径，容易误以为语言已入库 | 删或接上消费者；catalog 生产者要么补要么删这条臂 |
| 18 | P2 | 15 个 `p12-*` 分支（另 1 个 experiment 分支）+ 2 个旧 worktree + 1 stale branch | 约 223 个提交不在 main，也没推 GitHub | 认知负担；`git branch` 里真假难辨 | 打标签归档（如 `archive/p12-20261112`）后删分支/worktree；先 `git worktree remove` |
| 19 | P2 | `code/geoecpt_vln` | 41 项未提交；`benchmark_v1/DONE` 是 `rc=1`（stage3_eval_val_seen_117 失败），已跑出的 SR 0–2.4% | 另一个工程的半成品；数据盘占约 36 GB | 按 D5 归档：提交现状 → 打包 → 从工作目录移走；数据看是否保留 |
| 20 | P2 | `$D/trash-2026-11-29`（63 GB）、`$D/downloads`（39 GB）、`$D/datasets`（33 GB） | 未清 | 数据盘 55 GB 可用，再来两轮实验就紧张 | 逐项确认引用后删；AerialVLN 只在 geoecpt 归档后才可删 |
| 21 | P2 | 5 处 `__pycache__` 工作区残留；`build/` 68 MB 在根盘 | 卫生问题 | 无功能影响 | 删 `__pycache__`；构建目录换到数据盘 |
| 22 | P2 | `ui/studio.py` 180 KB 单文件 | Gazebo 页 + 3DGS 页 + 训练入口混在一起 | 改一个页面要读 4,600 行；D3 移出 Gazebo 线时难拆 | 先按页拆或至少把 Gazebo 页标记 legacy；不要顺手重写 |
| 23 | P2 | `sim/tools/collect.py:789,875-878`；`sim/3dgs/run_vln.py:452-455,506` | Gazebo 采集接受 `--student-cond vln-nav` 但从不计算 bearing/near（学生每步收到默认 8/0）；`--counterfactual swap` 与 `--locator-goal true` 组合没有参数校验 | 前者让 15 维学生静默退化成「未知方位」；后者让「飞的是本航线目标、按对方目标评分」两套指标错配 | 前者在 `collect.py` 里显式拒绝或补齐方位；后者在 `main()` 里禁止该组合 |
| 24 | P2 | `sim/3dgs/grounder.py:185,345`；`sim/3dgs/run_vln.py:796-798` | `--grounder lexical/phrase` 需要的 `uavrgb.vln_landmark_catalog.v1` 在仓库里没有生产者脚本、也没有样例 catalog；`train.py` 从不启用 | 计划 M0-1「已知地图 + 语言检索」基线事实上从未跑过 | 从 `interiorgs_labels` 补一个 catalog 生成脚本，或删掉这条臂 |

---

## 4. 可视化与 bug 排查结论

### 4.1 实际抽帧看到的东西

抽了 holdout seed0 两条录像关键帧（原图在 `$D/exp-locator-holdout-seed0-20261130/locator/holdout/sage3d_839992/tr_80_11/views_key_01.png` 与 `sage3d_841150/tr_63_5/views_key_01.png`，本审计复制到 `.audit-tmp/` 后已删）：

- 成功的 `839992/tr_80`：四格布局正常；左上 FOLLOW 能看到机体与场景；右上 TOP 有 1 m 格、占据、轨迹、真值目标红圈、估计目标粉圈与「told direction / believed goal」箭头；左下 ONBOARD 是 320×240 放大，糊；右下状态栏写 `pos (...) GT goal 11.43m -37deg / speed ... / Locator: goal AHEAD | 12.2 m to go / FORWARD_SLOW / Model FORWARD_SLOW -> executed FORWARD_SLOW`。
- 失败的 `841150/tr_63_5`：**左上 FOLLOW 整格是灰白墙面**，机位在墙里；粉圈（believed goal）与红圈（真值目标）相距很远；ONBOARD 几乎全白（贴墙）；状态栏 `Locator: goal AHEAD | 6.2 m to go` 与 `GT goal 5.34m` 并列。

### 4.2 逐项判断

| 项 | 结论 | 证据 |
| --- | --- | --- |
| 指令横幅 | 有，贴在 FOLLOW 格顶部；失败集也显示（空指令显示 `[empty instruction]`） | `sim/3dgs/video.py:294-302,418-419` |
| 顶视图意图 | 有轨迹、told direction 箭头、believed goal 空心圈、估计位姿斜十字、真值目标圈、最短路 | `video.py:247-273` |
| 跟拍机位进墙 | **仍在**：`_follow_back_m` 只检查机位与机体连线之间的占据，不检查相机背后/两侧；拉近立即生效但渲染姿态没有 roll/pitch 修正，窄处仍可能贴墙 | `video.py:363-370,488-497`；抽帧 `841150/tr_63_5` |
| 机载格 | 用「本动作窗起点的决策帧」，0.5 s 才换一张，video 10 fps → 看起来卡；320×240 上采样糊 | `video.py:506-510`；EVAL/PLAN 也承认 |
| 状态栏 | 仍是 `pos/speed/yaw/roll/pitch` 工程字段；`Locator: goal AHEAD` 只有一个词；真值距离（GT goal）与模型 believed 距离同时出现，读者分不清 | `video.py:534-546` |
| 目标距离曲线 | **没有**；底部只有动作时间线条 | `video.py:547-549`（`vl.panel` 里 segments） |
| 标签距离 | `FOLLOW back 1.1m up 0.3m` 写死 `FOLLOW_BACK_M`，实际机位被拉近后不更新 | `video.py:455` vs `493-496` |
| 真值/估计混排 | 顶视图与状态栏都用 `scene["waypoint"]` 画真值目标；believed goal 另画；评测视频里这是诊断信息，演示视频里会让「目的」看起来比实际清楚 | `video.py:212-231,525-530` |
| Studio 演示 | 「训练后自动录像」走 `eval_3dgs`，不带指令、没有目标（是避障巡航） | `tools/train_student_with_video.py:150-171` |
| 录像覆盖 | `--videos` 按场景前几集；`train.py` locator 模式默认只录部分集（我的失败样例 `tr_83_4` 就没有关键帧） | `sim/3dgs/run_vln.py:660-673`；`train.py:37` |

### 4.3 修复优先级（本轮不改）

1. **状态栏改成「人话」**：`目标：<类名> | 方向：左前 | 剩余 3.7 m | 依据：<指令片段>`；把真值距离单独标成 `GT` 且默认隐藏（`--show-gt` 才显示）。
2. **加目标距离曲线**：用 `grounding_trace.path_m` 或 believed 距离画一条 2 cm 高的 sparkline，失败集能一眼看出它是什么时候开始偏的。
3. **FOLLOW 机位做得更保守**：检查相机到机体的整段体积（含相机上下 0.15 m），或在窄处退化为「机体正后上方 0.6 m + 更广 FOV」；实在不行把 FOLLOW 换成第三人称固定机位。
4. **ONBOARD 补帧**：按 `rgb_000xx.png` 以 10 fps 重渲染（不是复用决策帧）；或明确标注「决策帧，每 0.5 s 更新」。
5. **Studio 加语言飞行页**（M0-4）：输入指令、选场景/起点、调 `run_vln`、播放四格视频。

---

## 5. 架构分析与优化方案

### 5.1 现状

```text
train.py（737 行，唯一实验入口）
├─ src/                    自研 C++/CUDA 训练 + 推理（uavrgb_train/uavrgb_infer，CTest 42 项）
├─ sim/3dgs/               3DGS 闭环：渲染/碰撞/规划/任务/指标/录像（run_vln 937 行、video 840 行）
├─ sim/cf_sitl/            CF-Drone 固件在环（仿真 tick 1 ms）
├─ sim/tools/              Gazebo 遗留线（约 17k 行）+ 学生适配/nav_cond/教师/深度
├─ proto/                  PyTorch 原型：locator、compass、pose_net（+ 分支上的 bearing_net）
├─ tools/                  打包/建库/任务对/出表/check.sh/串口协议/场景导入
└─ ui/studio.py            桌面工作台（180 KB）
```

数据流：3DGS 图像库（每场景 2.4–7.8 万张带位姿）→ 定位罗盘（CLIP 检索 + 航位推算 + 目标分类 + Dijkstra 方位场）→ 3 字节条件 → C++ 学生（45,789 参数）→ cf_sitl 执行器 → 3DGS 渲染。

### 5.2 问题

1. **两套真相**：主线是 3DGS，但仓库里同时保留完整 Gazebo 线（D3 已批准移出，P0-8 未做）；两者共用 `vln.py` 指标、`preprocess.py`、`cf_sitl_exec.py`、`nav_cond` 等模块，不能直接删。
2. **两套语言**：Gazebo 模板语言（真进权重，22 词/9 token）和 SAGE 自由语言（离机 CLIP）；主线没有把两者接起来的通道。
3. **两套定位**：地面站 CLIP 检索（proto，PyTorch）与机上小网络（pose_net/bearing_net，PyTorch 原型）都没有进 C++ 栈；M4-0b「位姿网络进默认对照」没做。
4. **按场景单独训练**：locator 的分类器和每个场景的图像库都是现场建的；换场地要重建库；目标表是闭集。
5. **评测入口与演示入口分离**：评测走 `train.py`，演示走 Studio（不带语言）；没有「一条命令给指令、飞、出视频」的路径。
6. **记录粒度**：一次 `train.py` 跑 30 个 `run_vln`，结果散在 5 个组 × 6–8 条臂 × 3 种子；`closed_loop_report.py` 是唯一出表工具，但没有「改了什么 → 哪张表」的版本关联（除了 `code_commit.txt`）。

### 5.3 优化建议（按顺序）

| 顺序 | 动作 | 收益 | 成本 |
| --- | --- | --- | --- |
| A1 | 先把「单卡 + 新 UUID + 12 核」写进 `train.py` 配置区与 4 份文档；`--check` 增加「UUID 不在本机时打印 `nvidia-smi -L` 并给出改法」 | 恢复可运行 | 0.5 h |
| A2 | 把构建目录与临时产物统一到 `$DATA_ROOT/uav_rgb/`（`UAV_RGB_BUILD_DIR`），根盘只留代码 | 防随机失败 | 1 h |
| A3 | 合并/归档 `m4-0c`，删 16 个旧分支（15 个 `p12-*` + 1 个 experiment）的 ref（先打 tag `archive/p12-20261112`），`git worktree remove` 两个旧 worktree | 仓库可读 | 1 h |
| B1 | Gazebo 线解耦三步：① 把 `eval_3dgs` 用到的指标函数复制/迁到 `sim/3dgs/metrics.py`；② `cf_sitl_exec` 不再依赖 `gz_io`；③ 把 `preprocess` 对 `scene_gen/campus/instruction` 的依赖改成局部 import 或迁到 `tools/legacy/` | 主线上少 17k 行 + 8k 行测试 | 2–3 天 |
| B2 | 学生接口改成「条件来源可插拔」：`StudentAdapter` 明确接收 `bearing_source`（真值/定位/网络），并把训练侧条件与评测侧条件对齐（噪声注入） | 归因清楚 | 1–2 天 |
| B3 | 目标表独立：从 `interiorgs_labels` 生成，不再用航线 waypoint | 去掉评测理想化 | 1 天 |
| C1 | Studio 加「语言飞行」页 + `run_vln --instruction` 支持 locator | 演示看得出目的 | 1–2 天 |
| C2 | 录像状态栏人话 + 距离曲线 + FOLLOW 保守机位 | 演示质量 | 1 天 |
| D1 | 机载语言接口（若 D7 选「语言进模型」）：3DGS manifest 写 `instruction`，句向量 32/64 维随条件发上机；C++ 条件通道从 9 token 扩到定长 float 向量（新 checkpoint 版本） | 满足原始需求 | 3–5 天 |

**不建议做的**：现在就把 locator 搬进 C++（C++ 栈没有 transformers/gsplat；地面站先跑通再谈）；现在就给每个目标单独训网络（M4-0c 证明不划算）；现在上 GRU（先解决条件分布与 STOP，再谈记忆）。

---

## 6. 飞行抖动分析

### 6.1 控制链

| 步 | 文件:行 | 频率/单位 | 说明 |
| --- | --- | --- | --- |
| 决策 | `train.py:387`、`sim/3dgs/run_vln.py:559,722` | 每窗 0.5 s（`--hold`） | 3DGS 先渲染→推理→再同步步进，计算期间仿真时钟静止 |
| 条件 | `sim/tools/student.py:143-183` | 每窗 3 字节 | prev_action、bearing(0–8)、near(0/1) |
| 动作 | `src/infer.cpp:111-140` | argmax 4 类 + 独立 sigmoid STOP | 无横移；无速率限制 |
| 执行器 | `sim/cf_sitl/exec/executor.c:182` | 1 ms tick | 前进=0.3 m/s 阶跃；偏航=0.6 rad/s + 位置保持 |
| 仿真 | `sim/3dgs/dynamics.py:254-301` | 1 ms 积分，10 Hz trace | `until_s = t + hold + 0.5 ms` |

### 6.2 抖动来源判定

| 候选 | 判定 | 证据 |
| --- | --- | --- |
| 高层动作切换（走走停停） | **主因（可判定）** | 前进与原地转互斥；学生每 0.5 s 重选；每米切换 holdout 教师 2.55、学生+真值 3.21、定位罗盘 3.37、无方位 11.97（`closed_loop_report table`）；执行器阶跃到 90% 要 0.61 s（selftest `scenario_actuator.cpp:80-150`） |
| 仿真时序/丢步 | 次要（可判定） | `collect_3dgs.py:489` 固定 tick 步进，等待时不推进仿真；每窗末 +0.5 ms 防末 tick 误进 SAFE；10 Hz trace 只能看 <5 Hz 分量 |
| 固件姿态环/滤波 | **无法从静态代码判定** | 固件冻结（CF-Drone e7f507f），自检里悬停倾角 RMS<2°、z RMS<0.1 m；没有真机高频日志 |
| 机械振动 | **无法判定** | 无真机 IMU 数据 |
| 定位误差反馈 | 次要（可判定） | 定位估计 0.20 m（holdout 每集中位）；方位桶边界、重定位会跳变；`--hold` 与 `STEP_MOTION` 错配会放大 |
| 录像观感 | 是「假抖动」 | ONBOARD 格 0.5 s 才换帧（`video.py:506-510`），看起来卡 |

### 6.3 现有度量与缺什么

- 已有：PS（`vln.py:104`，饱和在 0.97–0.99）、每米动作切换、左右直接反转、SAFE 比例；仿真自检阈值（`selftest_config.h:24-65`、`scenario_hover.cpp:19-44`、`scenario_actuator.cpp:80-150`）。
- 缺：抖动专用指标（角速度 RMS / 线加速度 / jerk / 频谱）、1 ms 级状态日志、真机日志。
- 建议先做的测量：同一个学生、同一条路线、同一种子，跑 `teacher`、`gt_bearing`、`locator` 三条臂；用 `cf_sitl_proc` 的 `step 1` 取 1 ms 状态，按 `quat` 相对旋转/Δt 算角速度，按 `vel` 差分算加速度，报 p50/p95 与动作切换前后 0.5 s 的过冲。**不要用 10 Hz trace 算高频抖动。**

### 6.4 可优化点

1. **M3 动作契约**（计划已列，用户已选定）：加速度限幅 ~0.6 m/s² + 两个弧线动作（0.3 m/s、±0.35 rad/s）。验收：每米切换 <1.2、地速 >0.27 m/s、SR 降 ≤2 个百分点、碰撞不升。
2. **普通转向加置信差/最小驻留**：现在只有预测深度门限有迟滞（`collect_3dgs.py:204-226`）；左右转可以加「概率差 <0.05 且上一步也是转 → 保持」。
3. **定位 hold 对齐**：`--hold` 传给 `Locator`，`STEP_MOTION` 按比例缩放。
4. **STOP 语义**：STOP 执行一窗 SAFE 后结束（`collect_3dgs.py:615`），评分只看末位置；「停了之后还在晃」用现有任务日志看不出来，需要单独量停止后 2 s 的姿态。

---

## 7. 目的性分析

### 7.1 结论

**统计上以语言为条件，视觉上目的性不足。** 前者有证据：同起点任务对 p<1e-13（旧口径）、选错目标的 180 集里没有一集成功（holdout seed0 的 15 个错选 0 成功）、换指令后停在原目标 0 次。后者也有证据：holdout SR 0.439，15/60 选错目标、7/15 在 841150 停不下来；从 Studio 的 3DGS 评测入口看，视频里根本没有指令。

### 7.2 「看不出目的」的原因（按影响排序）

1. **入口问题**：Studio/演示入口调用 `eval_3dgs`，无指令、无目标（`tools/train_student_with_video.py:157`）；`run_vln --instruction` 自由演示只支持 `--grounder vlm`，不支持 locator。看的人不知道「它在找什么」。
2. **可视化问题**：状态栏是工程字段；没有「目标类别 + 方向 + 剩余距离」的人话；真值距离和估计距离并列；没有距离曲线（§4.2）。
3. **行为问题**：走走停停（每米 3.37 次切换）+ 原地转；失败集里 15 集选了别的目标（会停在同类物体旁），7 集在 841150 根本不停。看起来像在乱撞。
4. **方法问题**：语言只在起飞前选一次目标，飞行中没有任何语言痕迹；观众看到的只是一个朝方向桶飞的反应式控制器。
5. **数据问题**：SAGE 的搬运/因果句式（「把枕头放到…」）对无人机不成立；PLAN §3.1 说主表只用三种导航句式，但闭环里五种句式按航线轮换（实验记录也自认）。

### 7.3 建议

- 演示视频必须带指令横幅 + `目标：<类名>` + `剩余距离` 曲线 + 「它现在认为目标在哪」的圈；
- 失败集要能一键筛出「选错目标 / 撞 / 不停 / 停错」四类（`closed_loop_report why` 已有数据，补到 index.html）；
- 演示默认只选三种导航句式，搬运类单列（PLAN M0-3 未做）。

---

## 8. 算法对比：做到哪了

### 8.1 已完成

| 类别 | 做了什么 | 结果/位置 |
| --- | --- | --- |
| 避障小模型 | PULP-DroNet、DroNet、TrailNet、DA2 + 规则，在未合并分支 `p12-bl2…bl5` | 不带语言；分支未合并 |
| 定位组件 | Grounding DINO Tiny、CLIP、九宫格提示，冻结帧上比过 | 实验记录「试过、没有用的」 |
| 开源 VLN 线 | OpenFly Seq2Seq/CMA 本地训 100 条路线，资产已清理 | 代码成了死代码（PLAN §2.8） |
| 隐式罗盘 | 冻结 CLIP + 760 万参数头，闭环 0.275 | 对照臂，默认关闭 |
| 位姿网络 | 32 万参数，离线 0.33 m/2.7°，闭环与 CLIP 检索 p=0.22 | `proto/pose_net.py` |
| 方位网络 | 33 万参数，离线 0.932，闭环 0.306/0.228 | 分支 `m4-0c`，新读 |

### 8.2 没做

- **同协议 VLN 闭环对比**（M5-2）：NaVid/NaVILA 没有接进我们的闭环；没有同一批任务、同一动力学、同一停止规则的公开方法行。
- SAGE-Bench 官方协议：没有用它的 944 条测试集/35 场景；我们的 0.439 与它的 0.12–0.46 不可同表（文档已写）。
- CSR/ICP：`sim/3dgs/vln.py` 没有实现（只有 SR/OSR/SPL/nDTW/SDTW/PS/撞墙/喊停/切换）。
- AvoidBench 的 PO/AGV/MP：`d_min` 未实现（EVAL_STANDARD §6 自认）。

### 8.3 公开指标清单（可直接用）

| 指标 | 定义/来源 | 我们实现了吗 |
| --- | --- | --- |
| SR | 成功集/总集；成功=没撞+自己停+距目标≤1 m | 是（`vln.py:425-448`） |
| OSR | 途中进过目标圈的比例 | 是 |
| NE | 终点到目标距离（m） | 是 |
| SPL | `success × d_min / max(path, d_min)` | 是 |
| nDTW / SDTW | 参考路径对齐 | 是（`vln.py:89-101`） |
| PS | SAGE-Bench Path Smoothness：`1 − mean(min(|Δθ|/π,1))` | 是，但饱和（0.97–0.99），不建议用于排序 |
| CSR / ICP | SAGE-Bench 的连续性指标 | **否**（需要读 SAGE-Bench 定义后实现） |
| 撞墙率 / 喊停率 | 自定 | 是 |
| 每米动作切换 | 自定，比 PS 有区分度 | 是 |
| AvoidBench PO/EO/AGV/MP | 定义在 EVAL_STANDARD §1.2 | 部分（EO 未实现；PO/AGV/MP 缺 d_min） |

**建议的对比对象与数据集（待用户拍板）**：

- 对比对象：① NaVILA / NaVid 零样本 + 域内微调（M5-2，同协议接进来）；② CMA / Seq2Seq（SAGE-Bench 的弱基线，重实现便宜）；③ 地图类方法 GaussNav / GS-PRM / LagMemo / VLMaps（只比「已知地图 + 语言选目标」，可以按组件比）；④ 我们的定位罗盘、M4-0c 方位网络、真值方位、教师（内部分层）。
- 数据集：SAGE-3D 的 7 个场景（预先扫描；840818 封存，只测一次）；SAGE 官方测试航线；未见场景 840865/841980/839934；若要比 AerialVLN，用 `geoecpt_vln` 的 25 场景（但那是另一个动力学/动作空间，不能同表）。
- 待补充：接哪个公开方法、用官方 split 还是自建 split、算力预算（NaVILA fp16 ~17 GB，单卡 22 GB 放得下但要独占）。

---

## 9. 可删除清单（本轮只列，不删）

### 9.1 死代码 / 未接上的接口

| 文件/位置 | 判断依据 | 建议 |
| --- | --- | --- |
| `tools/usdc_to_ply.py` | 全仓无生产调用（只有自己的测试/说明） | 删或移到 `tools/legacy/` |
| `sim/tools/instruction.py:43-46` `parse_target_color` | 生产端零调用 | 删 |
| `tools/preprocess.py:1226` meta `vln_instruction`；`:1886-1895` `vln_instructions.jsonl` | 写了没人读（C++/proto 都不读） | 删，或接到 locator 的输入上 |
| `sim/3dgs/grounder.py` 的 `LexicalGrounder`/`RelationPhraseGrounder`（`--grounder lexical/phrase`） | 仓库里没有 catalog 生产者，`train.py` 从不启用；M0-1 未勾选 | 补 catalog 脚本，或删这条臂 |
| Gazebo 线：`sim/tools/{collect,collect_parallel,eval_closed_loop,scene_gen,scene_course,scene_forest,campus,asset_campus,import_asset,build_demo_assets,record_views,view_layout}.py` + 对应测试 + `sim/worlds/*.sdf` + `sim/assets/` | D3 已批准移出主线（用户 11-29 回复「D3、D4、D5 开始执行」）；`HANDOFF.md:188-191` 列了 5 处耦合 | 先解耦再删（P0-8），不要直接 rm |
| `tools/preprocess_testlib.py` | 仅测试用 | 跟测试一起留或一起删 |

### 9.2 测试脚本

| 类别 | 数量 | 说明 |
| --- | --- | --- |
| Gazebo 线测试 | `sim/tools/test_*.py` 35 个（其中一部分是 3DGS/共享模块的测试，不能整目录删） | 与 9.1 同一批，随主线移出 |
| 正常保留 | `src/tests/*.cpp` 42 项、`sim/cf_sitl/tests`、`sim/3dgs/test_*.py`、`proto/test_*.py`、`tools/test_*.py`（3DGS 相关）、`ui/test_studio.py` | 门禁在用，保留 |
| 无主测试 | `tools/test_train_student_with_video.py` 等 | 保留（门禁里跑） |

> 说明：仓库测试 115 个文件，`tools/check.sh` 2026-12-02 01:19 跑通（rc=0），所以不能按「看起来没用」删；要删必须先跑一遍门禁。

### 9.3 实验日志与结果（数据盘，需用户确认）

| 路径 | 大小 | 建议 |
| --- | ---: | --- |
| `$D/trash-2026-11-29/` | 63 GB | D4 批准删除，但先确认 `MANIFEST.txt` 里没有还要用的东西 |
| `$D/downloads/AerialVLN/` | 39 GB | 只在 `geoecpt_vln` 归档后才可删 |
| `$D/geoecpt_vln/features_r50_bert_strat20` | 25 GB | 另一个工程；归档则删 |
| `$D/geoecpt_vln/compact_rgbd` | 6.5 GB | 同上 |
| `$D/geoecpt_vln/dagger_m15_strat20` | 4.2 GB | 同上 |
| `$D/exp-compass-m2-20261129/` | 9.2 GB | 隐式罗盘已判失败，只留 summary/命令 |
| `$D/exp-locator-fresh-seed{0,1,2}-20261129/` | 各 8 GB | 旧口径结果，留 summary/vln_eval/录像页；逐步帧可删 |
| `$D/exp-locator-full-seed0-20261129.failed-oom-1644/` | 未测 | 失败实验，逐集帧删、日志留（11-29 已删过 6 GB，可能还有残留） |
| `$D/__pycache__`、仓库内 5 处 `__pycache__` | <10 MB | 删 |
| `build/`（仓库根） | 68 MB | 移到数据盘或删（`check.sh` 会重建） |

### 9.4 废弃 md

| 文件 | 建议 |
| --- | --- |
| `docs/HANDOFF_3DGS_20261105.md` | 历史交接，移 `docs/archive/` 或删（Git 里有） |
| `docs/DATASET_3DGS_SELF_CAPTURE.md` | 自采 3DGS 的步骤，仍可能有用；若确定不自采再归档 |
| `docs/worklog/2026-11-29-*`（5 份） | 两周内，保留 |
| `docs/uart_action.md` | 真机串口协议，保留（仍被 `tools/uart_*` 引用） |
| `docs/ROADMAP.md`、`PLAN_2026-11-29`、`EVAL_STANDARD.md`、`ENGINEERING_RULES.md`、`results.md` | 活文档，保留 |
| `code/TinyAerialVLN.md`（63 KB，11-04 审计） | 历史整理，归档 |

---

## 10. 验证记录（本轮实际跑过）

| 命令 | 结果 |
| --- | --- |
| `nvidia-smi -L` | 只有 `GPU 0: RTX 2080 Ti (GPU-4910bb04-…)` |
| `.venv-tools/bin/python train.py --check` | **失败**：`UAVRGB_GPU='GPU-dbc6435f-…' 不在本机` |
| `CF_DRONE_DIR=../CF-Drone bash tools/check.sh`（守护进程，日志 `$D/tmp/check-20261202/check.log`） | **PASS，rc=0，01:19:54**；C++ CTest 42/42、cf_sitl 9/9 + 自检 33 项 0 失败、`sim/3dgs` 与 proto 18 个文件通过、`ui/test_studio.py` 55 项通过 |
| `tools/closed_loop_report.py table $D/exp-locator-holdout-seed{0,1,2}-20261130` | 见 §1.3 |
| `tools/closed_loop_report.py why $D/exp-locator-holdout-seed0-20261130/locator/holdout --episodes` | 60 集成功 29；选对 45 全成功、选错 15 全失败；定位误差中位 0.20 m；各场地结束方式见 §1.3 |
| `python3 $D/exp-m4-0c-bearing-net-20261130/offline_table.py` | 7 场地平均：CLIP 0.931、位姿网络 0.898、方位网络 0.932/0.930 |
| `python3 $D/exp-m4-0c-bearing-net-20261130/closed_loop_table.py` | 见 §1.3（方位网络 0.306/0.228，配对 p=5e-13/1.6e-9） |
| `git -C ../ALVLN fetch && git status --short --branch` | `main...origin/main`（无领先）；`ALVLN/uav_rgb` 与本地逐文件相同 |
| 录像抽帧 | 2 张关键帧，结论见 §4 |

没跑的：训练、3DGS 闭环重跑、VLM、真机。原因：本轮只读；GPU 虽空但任何 `train.py`/`run_vln` 都受 #1 阻断，且重跑会烧掉 holdout 证据。

---

## 11. 待补充 / 无法判断

1. **是否允许跑训练/仿真、可用的运行环境**：本轮只做了门禁（CPU+C++ 构建）与只读出表；没有起 3DGS 闭环。下一轮要跑，需先修 GPU 默认值。
2. **真机抖动**：没有真机 IMU/飞控日志，无法区分固件姿态环、机械振动与高层动作切换。需要一次「无桨台架 + 系绳悬停 + 前进/转向阶跃」的高频日志。
3. **目标表位置误差**：`make_compass_data` 用航线 waypoint 当目标坐标；真实语义建图误差没有量过。
4. **真机图像 vs 渲染图像库**：没有量过；检索定位在真机上准不准未知。
5. **公开对比**：接哪个公开方法、用哪个 split、算力预算，待用户拍板（§8.3）。
6. **D7 / D8 / 主表是否重跑 / 旧分支与数据盘清理**：都需要用户拍板（计划 §8）。
7. **`geoecpt_vln` 的 41 项未提交改动是谁的**：不是本轮产生的，没动；归档前要确认归属。
