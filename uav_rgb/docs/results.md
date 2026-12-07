# uav_rgb 验证与实验结果

本文件只记录真实跑出的命令、输出与指标，并与 `docs/worklog/` 的过程记录分开；追加不覆盖。

## 2026-12-07 端到端 CLIP-448 + 长时序因果 Transformer（DirectVLN）同超参消融与闭环对照

针对旧版端到端 `DirectVLN`（DINOv3 + 75 句自建词表 + 单查询注意力 + 16 帧清零 GRU）存在的语言盲区、长程摆头失稳、远距小目标漏检与停机困难四类失效模式，在完全锁定训练超参（`seed=0, batch_size=8, steps_per_epoch=25, epochs=16, patience=6, lr=2e-4, weight_decay=0.01, grad_clip=1.0, action_weighting=nav_balanced, select_metric=combined`）的前提下并行执行单因素递进消融与 6 进程 `3DGS + CF-SITL` 闭环评测（严格遵守 `final` 封存航线零触碰）。运行时输入仅为单目 `640x640` RGB 与自然语言指令，不读取深度、真值位姿、离线图像检索库或两阶段控制器。

复现命令：

```bash
PY=/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python
env -u PYTHONHOME -u PYTHONPATH -u LD_LIBRARY_PATH $PY proto/train_direct_vln.py \
  --mode parallel_ablation \
  --arms E0_dino_gru16,E8a_clip448_joint_fusion_traj,E8b_clip448_joint_grounded_vln,E8c_clip448_joint_grounded_tau050 \
  --feature-cache /root/rivermind-data/uav_rgb/cache/direct-vln-feats-v1 \
  --out /root/rivermind-data/uav_rgb/exp-direct-clip-tf-ablation-v5-20261207
env -u PYTHONHOME -u PYTHONPATH -u LD_LIBRARY_PATH $PY tools/eval_direct_vln_suite.py \
  --suite-dir /root/rivermind-data/uav_rgb/exp-direct-clip-tf-ablation-v5-20261207 \
  --out /root/rivermind-data/uav_rgb/exp-direct-clip-tf-closedloop-v5-20261207 \
  --workers 6 --with-counterfactuals
```

### 1. 离线验证集（`collect_val`：未见公寓 `sage3d_839992` 15 集 / 1019 帧）单因素归因

| 实验臂 | 视觉与文本表征 | 时序与监督机制 | 动作宏 F1 | STOP AUC | STOP PR-AUC | 换指令动作翻转率 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `E0_dino_gru16` | DINOv3-640 + 75句自建词表（26.8% `<unk>`） | 16帧清零 GRU + 固定 `0.50` 门限 | 0.278 | 0.727 | 0.030 | 0.050 |
| `E1_clip224_gru16` | 冻结 CLIP-224（`7x7`）+ 64 词 BPE | 16帧清零 GRU | 0.257 | 0.457 | 0.013 | 0.050 |
| `E2_clip224_causal_tf` | 冻结 CLIP-224（`7x7`）+ 64 词 BPE | 4层全轨迹因果 ALiBi Transformer | 0.250 | 0.686 | 0.031 | 0.312 |
| `E3_clip448_causal_tf` | 扩展输入 CLIP-448（`14x14=196` 补丁 + MaskCLIP） | 4层因果 ALiBi Transformer | 0.257 | 0.699 | 0.122 | 0.000 |
| `E4_clip448_causal_tf_auxstop` | CLIP-448 + 相机射线几何编码 | 4层因果 ALiBi + 稠密方位/逼近度监督 | 0.301 | 0.682 | 0.058 | 0.362 |
| `E6b_clip448_deepfusion_posegraph` | CLIP-448 + 双层跨模态查询 | 4层因果 ALiBi + DAgger + 多房间位姿图 | 0.248 | **0.764** | 0.140 | 0.050 |
| `E8b/E8c_joint_grounded` | CLIP-448 + **4层全词元图文联合自注意力** | 4层因果 ALiBi + DAgger + **连续米级向量/同位姿双目标预对齐** | **0.339** | 0.704 | **0.161** | **0.463** |

### 2. `3DGS + CF-SITL` 物理闭环多基准结果

| 实验臂（纯端到端 `direct_dino`） | `val_unseen_apt` (15) SR / OSR / SPL / CR | `fresh_unseen_routes` (15) SR / OSR / nDTW / NE | `sage_test_unseen` (13) SR / OSR / SPL / NE | `same_start_pairs` (12) 原任务SR / OSR / CR | `pairs_20` (40集/20对) 原任务SR / 正确vs误停 / NE |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `E0_dino_gru16`（旧基线） | 0.067 / 0.400 / 0.043 / 0.33 | 0.000 / 0.133 / 0.207 / 6.23m | 0.077 / 0.154 / 0.062 / 7.14m | 0.000 / 0.083 / 0.58 | 0.000 / 0 vs 2 / 6.15m |
| `E6b_clip448_deepfusion_posegraph` | 0.133 / 0.400 / 0.113 / 0.47 | **0.133** / 0.200 / 0.285 / 5.42m | 0.077 / 0.154 / 0.070 / 6.78m | 0.000 / 0.000 / **0.08** | 未跑 |
| `E8a_clip448_joint_fusion_traj`（零 839992 样本） | 0.267 / 0.267 / 0.205 / **0.07** | 0.067 / 0.133 / 0.259 / 5.52m | 0.077 / 0.077 / 0.045 / 6.68m | 0.167 / 0.083 / **0.00** | 0.100 / 2 vs 2 / 6.25m |
| `E8b_clip448_joint_grounded_vln`（`tau=0.72` 高精停机） | 0.133 / **0.400** / 0.109 / 0.33 | 0.067 / 0.133 / 0.342 / 4.12m | 0.077 / **0.308** / 0.072 / 6.28m | **0.333** / **0.333** / 0.33 | **0.250** / **5 vs 0** / **4.08m** |
| **`E8c / E8b_v5_tau050`（标准 `tau=0.50` 零调参停机）** | **0.333** / **0.400** / **0.258** / 0.13 | 0.067 / 0.133 / **0.351** / **4.05m** | **0.154** / **0.308** / **0.149** / **6.06m** | 0.167 / 0.250 / 0.25 | 0.150 / 3 vs 0 / **3.97m** |
| 对照：`E8c` 空指令反事实（`--counterfactual zero`） | 0.000 / 0.200 / 0.000 / 0.07 | 0.000 / 0.067 / 0.261 / 5.93m | – | – | – |

关键验证事实：
- **未见公寓与历史顽疾突破**：标准 `tau=0.50` 下 `val_unseen_apt` 成功率由 `0.067` 提升至 **`0.333`（`5.0x`）**，`SPL` 由 `0.043` 提升至 **`0.258`（`6.0x`）**，碰撞率由 `0.33` 降至 **`0.13`**；置零指令后 `SR` 回落至 `0.000`，形成 `+33.3 pp` 纯语言驱动增益。2026-11-21 文档记录的历史失败航线 `sage3d_839992/ti_0/0` 以末距 **`0.43 m`**、**`SPL = 0.934`** 自主停机成功。
- **语言驱动与停机精确率**：`5600` 步 GPU 向量化米级连续几何与同位姿双目标预对齐将离线同图异目标动作准确率由随机水平 `0.303` 推升至 **`0.838`**，双目标全对率由 `0.000` 升至 **`0.444`**；在 `pairs_20`（20 对 / 40 集）上原任务成功率由 `0.000` 升至 **`0.250`**（`5` 次正确到停、`0` 次误停异目标，导航误差由 `6.15m` 降至 `3.97m–4.08m`），在 `same_start_pairs` 与 `sage_test_unseen` 上 `tau=0.72` 的闭环早停次数由基线的 `5/12` 与 `6/13` 降至 **`0`**。
- 原始产物目录：`/root/rivermind-data/uav_rgb/exp-direct-clip-tf-ablation-v{2,4,5}-20261207/` 与 `/root/rivermind-data/uav_rgb/exp-direct-clip-tf-closedloop-v{2,4,5}-20261207/`。

## 2026-12-02 M3 重训验收：E3 动作契约全线退步

E3 契约（前进 0.7 m/s²、偏航 4.8 rad/s²、普通转向反向迟滞 0.03）下重采 90 集教师示范、45 集 DAgger、重训学生，在开发集 `fresh + seen_test + unseen` 上跑 `teacher`/`gt_bearing`/`locator` 三臂三种子。
产物 `$D/exp-m3-dev-seed{0,1,2}-20261202/`，对照同航线旧学生 `$D/exp-e2-seed{0,1,2}-20261202/`。

| 臂 | fresh (60) | seen_test (13) | unseen (21) |
| --- | ---: | ---: | ---: |
| 教师旧 → 新 | 0.883 → 0.861 | 0.923 → 0.744 | 0.810 → 0.667 |
| 真值方位旧 → 新 | 0.778 → 0.717 | 0.872 → 0.872 | 0.540 → 0.587 |
| 定位罗盘旧 → 新 | 0.500 → 0.444 | 0.436 → 0.436 | 0.302 → 0.254 |

- **教师也退步**，且掉落全在停率（fresh 0.933→0.878、seen_test 0.974→0.769、unseen 0.825→0.683），撞墙率不变。
- 迟滞阈值 0.03 太小：locator 每米切换 fresh 2.727→2.702、seen_test 2.288→3.102、unseen 2.672→2.917，等于没生效。
- 结论：当前参数不采纳；下一步先回退契约确认教师回到旧值，再决定只保留哪一项或转 E4。详见 `docs/experiments/2026-12-02-m3-retrain.md`。

## 2026-12-02 E2 停机/弃权三臂（开发集，三种子）

零训练、零接口改动的三条臂：`locator_near09`（停机半径 0.9 m）、`locator_hold2`（连续两步到达才停）、`locator_abstain`（先验差 <0.25 整集弃权）。
开发集 `fresh + seen_test + unseen`（94 集/臂），种子 0/1/2，9 条臂 × 3 组；`closed_loop_report.py table` 出表，代码在 `c5cd4ca`，产物 `$D/exp-e2-seed{0,1,2}-20261202/`。

| 臂 | fresh (60) | seen_test (13) | unseen (21) | 每米切换（fresh） |
| --- | ---: | ---: | ---: | ---: |
| 学生 + 定位罗盘（基线） | **0.500（0.483–0.533）** | **0.436（0.385–0.538）** | **0.302（0.238–0.381）** | 2.73 |
| 停机半径 0.9 m | 0.461（0.433–0.500） | 0.410（0.308–0.538） | 0.286（0.238–0.381） | 2.71 |
| 连续两步到达才停 | 0.511（0.483–0.550） | 0.436（0.385–0.538） | 0.302（0.238–0.381） | 3.73 |
| 先验差小则弃权 | 0.483（0.450–0.517） | 0.410（0.308–0.538） | 0.270（0.190–0.333） | 3.15 |

- 三条臂**都没有达到**「SR ≥ +3 pp 或撞墙率降 ≥5 pp」：`near09` 三组全面下降；`abstain` 三组全面下降；
  `hold2` 只在 fresh +1.1 pp，但每米切换 2.73→3.73、unseen 5.90（基线 2.67），撞墙率不变。**全部不采纳。**
- fresh/seen_test 与 12-02 主表那遍逐位相同（0.500 / 0.436），说明基线臂仍可复现。
- 读法：零训练的停机/弃权参数救不回那 47 集「选对没飞成」；按架构师复核，那一组 72% 是撞墙，下一项是 E3（动作契约 + 并一次重训）。

## 2026-12-02 主表三组（compass-v4 密集图像库）

12 月 2 日 02:10–03:57 跑完，种子 0/1/2，每种子 36–37 分钟（单卡 4 进程），`DONE` 全部 rc=0，18 个 `vln_eval.json`/种子。
代码 `700200b`；图像库 `compass-v4`（840139 78,000、839992 34,000、841150 33,000、841012 24,000）。只飞了 `fresh`、`seen_test`、`pairs` 三组，**`final` 没飞**。

```bash
.venv-tools/bin/python tools/closed_loop_report.py table \
  /root/rivermind-data/uav_rgb/exp-locator-dense-seed{0,1,2}-20261130
```

| 臂 | fresh：第 26–40 条 (60) | seen_test (13) | pairs (80) | 任务对两个都成功 |
| --- | ---: | ---: | ---: | ---: |
| 教师（A* + 真值位姿） | 0.883（0.817–0.917） | 0.923（0.923–0.923） | 0.908（0.875–0.950） | 0.825（0.750–0.900） |
| 学生 + 真值方位 | 0.778（0.750–0.817） | 0.872（0.769–0.923） | 0.763（0.750–0.775） | 0.592（0.550–0.650） |
| **学生 + 定位罗盘** | **0.500（0.483–0.533）** | 0.436（0.385–0.538） | 0.492（0.438–0.525） | 0.283（0.250–0.325） |
| 消融：目标给真值，只靠定位 | 0.689（0.633–0.767） | 0.872（0.846–0.923） | 0.683（0.637–0.713） | 0.525（0.500–0.575） |
| 消融：不做航位推算 | 0.394（0.367–0.433） | 0.308（0.308–0.308） | 0.321（0.300–0.338） | 0.133（0.100–0.175） |
| 学生，没有方位 | 0.000 | 0.000 | 0.000 | 0.000 |

撞墙率（fresh / seen_test / pairs）：定位罗盘 0.233 / 0.179 / 0.183（11 月 29 日旧库同组是 0.322 / 0.231 / 0.279）；
每米动作切换：定位罗盘 2.73 / 2.29 / 2.92（旧库 3.37 / 未比 / 未比）。

同起点任务对 McNemar（`pairs_score.txt`，每种子 40 对 / 80 个任务）：定位罗盘给正确指令成功 42、35、41 个，
换另一句后仍停在原目标的 1、2、2 个，p = 9.1e-13 / 2.3e-10 / 3.6e-12。语言因果仍然成立。

离线（`locator_eval.json` 的 mean）：定位误差中位 **0.277 m**（旧库 0.31 m），1 m 内 0.932，方位差一桶内 0.939，
留出句子选目标 0.720。图像库加密对定位这一段的收益在离线也成立。

**读法**：

- 教师、真值方位、没有方位三条臂与 11 月 29 日旧库那遍**逐位相同**（0.883 / 0.778 / 0.000），说明三遍是同一套任务、同一学生，只有图像库变了。
- 图像库加密让定位罗盘在 **fresh** 上从 0.444 到 0.500、目标给真值从 0.594 到 0.689、撞墙率 0.322→0.233。
  **fresh 是跟踪组**（疏密就是看着它定的），0.500 不能替代 holdout 的 0.439 当门槛结论；正式报数等 `final`。
- `seen_test` 的定位罗盘仍是 0.436，这一段没被图像库加密改善；它主要卡在 Trajectory_Unseen（没有例句的目标选不中）和学生撞墙。
- 逐集归因（`why`，三种子 180 集）：成功 90；**选错目标 43 集（0 成功，其中 26 集是同类物体，占 60%）**、
  选对目标但学生没飞成 47 集。新的 fresh 亏损一半是选目标、一半是学生自己，定位误差中位 0.20 m 已经不是瓶颈。
- 47 集的结局再细分（2026-12-02 架构师只读复核 `exp-locator-dense-seed{0,1,2}-20261130/locator/fresh`）：**撞墙 34（72%）、不停 9、停错 4**；
  47 集里只有 **5 集**进过 1 m 圈。成功集停下时真距中位 0.65–0.70 m（p90 0.74–0.84），对着 1.0 m 成功半径还有约 0.3 m 没用。
  所以「到达召回 0.22 是停不下来的直接证据」不成立：低召回的主要原因是**很少真的到那儿**，不是判据坏了；停机校准这条支线的天花板约 +2.8 pp。
- 三遍单卡 4 进程用了墙钟 02:10→03:57（1 小时 47 分）；种子 elapsed 合计 1 小时 49 分 48 秒（含离线评测与建库检查）。比按两张卡估的 47 分钟慢，比 3–4 小时的保守估计快。

## 2026-11-30 holdout（没飞过的航线）与 M4-0c 闭环：当前要报的数

11 月 30 日 09:09–09:59 跑完，之前文档一直写「在飞」。代码 `bf4b090`（holdout）、分支 `m4-0c`（方位网络）。
前 4 个场地（839992、840139、841012、841150）每场地第 56–70 条 train 航线，三个种子，每条臂 180 集；飞的句子指令分类器都没训练过。

```bash
.venv-tools/bin/python tools/closed_loop_report.py table \
  /root/rivermind-data/uav_rgb/exp-locator-holdout-seed{0,1,2}-20261130
python3 /root/rivermind-data/uav_rgb/exp-m4-0c-bearing-net-20261130/closed_loop_table.py
```

| 臂 | SR | 撞墙率 | 每米动作切换 |
| --- | ---: | ---: | ---: |
| 教师（A* + 真值位姿） | 0.928（0.883–0.950） | 0.022 | 2.55 |
| 学生 + 真值方位 | 0.622（0.583–0.667） | 0.183 | 3.21 |
| 定位罗盘（CLIP 检索 + 航位推算 + 查场），目标给真值 | 0.611（0.567–0.667） | 0.250 | 3.30 |
| **定位罗盘，按指令选目标** | **0.439（0.417–0.483）** | 0.222 | 3.37 |
| 定位罗盘不做航位推算，按指令选目标 | 0.328（0.317–0.350） | 0.178 | 4.89 |
| 学生，没有方位 | 0.000 | 0.033 | 11.97 |
| 方位网络（33 万参数），目标给真值 | 0.306 | 0.239 | – |
| 方位网络，按指令选目标 | 0.228 | 0.211 | – |

逐集配对（McNemar）：真值方位 vs 定位（目标给真值）17/15，p = 0.86；定位（目标给真值）vs 按指令选目标 31/0，p = 9.3e-10；
定位罗盘 vs 方位网络（目标给真值）60/5，p = 4.9e-13；按指令选 41/3，p = 1.6e-9。
seed 0 的 60 集归因（`closed_loop_report.py why`）：成功 29；选对目标 45 集（成功 29），选错 15 集（成功 0）；定位误差中位 0.20 m。

**读法**：定位这一段在加密图像库之后已经不是瓶颈；最大的一段是选目标（0.611 → 0.439）。M4-0c 的离线 0.932 不预测闭环 0.228，
「到达」召回只有 0.22 是最直接的原因之一，每帧独立、没有跨帧滤波是另一个候选。850 行的离线表见下一节。

## 2026-11-30 上午 M4-0c：方位网络（路线一），离线

小 CNN 看一帧 128×96 的图像，目标编号过嵌入表用 FiLM 调制后两级卷积，直接出方位桶（`proto/bearing_net.py`，33 万参数）。
每个场地单独训练 60 轮（2–4 分钟），图像库（compass-v3，每场地 24,000 张）和留出位姿与 M4-0 的位姿网络相同。
测试位姿（每场地 2,400 个）上方位桶与真值差一桶以内的比例，`python3 $D/exp-m4-0c-bearing-net-20261130/offline_table.py`：

| 场地 | CLIP 检索 + 查场（地面站） | 位姿网络 + 查场（32 万参数） | 方位网络，同样 6 个目标 | 方位网络，全部目标 | 方位网络方位全对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 839992 | 0.939 | 0.926 | 0.942 | 0.941 | 0.632 |
| 840139 | 0.899 | 0.829 | 0.897 | 0.891 | 0.628 |
| 841012 | 0.925 | 0.892 | 0.925 | 0.921 | 0.622 |
| 841150 | 0.921 | 0.856 | 0.915 | 0.913 | 0.615 |
| 840865 | 0.946 | 0.929 | 0.952 | 0.952 | 0.687 |
| 841980 | 0.963 | 0.952 | 0.967 | 0.967 | 0.721 |
| 839934 | 0.925 | 0.903 | 0.923 | 0.923 | 0.596 |
| 7 个场地平均 | 0.931 | 0.898 | 0.932 | 0.930 | 0.643 |

前两列出自下面「M4-0」一节的那次运行。闭环结果见本文最上面一节：方位网络 0.306（目标给真值）/0.228（按指令选），比定位罗盘差一半。
读法和局限见 [M4-0c 记录](experiments/2026-11-30-bearing-net-m4-0c.md)。
原始输出：`/root/rivermind-data/uav_rgb/exp-m4-0c-bearing-net-20261130/`（`run.sh`、`run.log`、`<场景>/bearing_net.json`、`closed_loop/`）。

## 2026-11-30 上午 选目标的重排（M2-7），离线

指令分类器的前 5 名里有真目标 0.94，第一名只有 0.68。量了让本地 4B 语言模型（UAV-PUR-4B，只喂文字）帮忙有没有用。
6 个有例句的场地，开发句（train split 里下标 `%10 == 3`）1,196 句；做选择题的几行每 3 句抽 1 句，399 句。
选对 = 选中的目标离真目标不超过 1 m。读法和没做的见 [M2-7 记录](experiments/2026-11-30-goal-selection-m2-7.md)。

| 做法 | 开发句 | 选对目标 |
| --- | ---: | ---: |
| 分类器，CLIP 句向量（现用） | 1,196 | 0.680 |
| 分类器，句向量换成语言模型最后一层的隐状态 | 1,196 | 0.695 |
| 分类器，两种句向量拼起来 | 1,196 | 0.721 |
| 语言模型在前 5 名里做选择题：名字、周围的物体、2 句例句 | 399 | 0.632（分类器在这 399 句上 0.677） |
| 同上，名字带编号，4 句例句 | 399 | 0.644 |
| 同上，名字带编号，不给例句 | 399 | 0.574 |
| 选择题的分数和分类器的分数加权（轮流留出一个场地挑权重），三种给法依次 | 399 | 0.699 / 0.712 / 0.692 |

现用的分类器在 1,196 句上：选对 813，选成同类的另一个物体 222，选成别的类 130，选成指令里「从哪儿拿」的那一类 31。
真目标那一类在场地目标表里只有一处的 280 句选对 0.868，2–3 处的 384 句 0.768，4 处以上的 532 句 0.517。
每个目标的例句按 1/8、1/4、1/2、3/4、全部取用（全部是平均 21 句）：CLIP 句向量 0.485 / 0.577 / 0.640 / 0.677 / 0.680，
两种句向量拼起来 0.486 / 0.585 / 0.671 / 0.709 / 0.721。

原始输出：`/root/rivermind-data/uav_rgb/exp-m2-7-rerank-20261130/`（`v*.json`、`v*.log`、`combine.log`、`embed_score.log`、`error_kinds.log`、`learning_curve.log`；
脚本 `rerank_probe.py`、`combine.py`、`embed_probe.py`、`error_kinds.py`、`learning_curve.py`）。

## 2026-11-30 840139 的图像库加密（24,000 → 78,000 张）

下一节的表里，定位那一段的损失集中在 840139（95 → 46 集）。它的可飞面积是别处的 2–6 倍，图像库却同样 24,000 张，每个可撒点的格子 0.92 张。
只给它重建一份 78,000 张的库（每格 3.0 张），别的都不动，只飞这一个场地。11 月 29 日 23:35 起跑，30 日 00:33 跑完，代码 `ac8eccf`。
设计、逐步对比和读法见 [实验记录](experiments/2026-11-29-locator.md#840139-的图像库加密)。

三个种子合计，成功 / 集数 = SR（撞墙率）。`python3 $D/exp-dense-library-20261129/table.py`：

| 谁给方位 | 第 41–55 条航线（没飞过） | 第 26–40 条航线（主表那一组） | 同起点任务对 |
| --- | ---: | ---: | ---: |
| 真值方位 | 35/45 = 0.778（0.067） | 39/45 = 0.867（0.111） | 50/60 = 0.833（0.100） |
| 定位，目标给真值，旧库 | 15/45 = 0.333（0.556） | 16/45 = 0.356（0.600） | 26/60 = 0.433（0.483） |
| 定位，目标给真值，新库 | 24/45 = 0.533（0.311） | 30/45 = 0.667（0.289） | 45/60 = 0.750（0.200） |
| 定位罗盘按指令选目标，旧库 | 10/45 = 0.222（0.511） | 12/45 = 0.267（0.667） | 22/60 = 0.367（0.500） |
| 定位罗盘按指令选目标，新库 | 16/45 = 0.356（0.244） | 22/45 = 0.489（0.311） | 37/60 = 0.617（0.200） |

新库对旧库逐集配对（只有旧库成功 / 只有新库成功，McNemar 精确检验，`mechanism.py`）：目标给真值在三组上是 2 / 11（p = 0.022）、
0 / 14（p = 1.2e-4）、3 / 22（p = 1.6e-4），合计 5 / 47；按指令选目标是 1 / 7（p = 0.07）、0 / 10、3 / 18，合计 4 / 35。
离线的单帧检索：位置误差中位 0.49 m → 0.35 m，1 m 以内 0.775 → 0.872。闭环里位置误差超过 1 m 的步 2.5% → 0.4%，方位差两桶以上的步 5.2% → 2.5%。
32 万参数的位姿网络在新库上重训：0.66 m → 0.41 m，过了 M4-0 的门槛。

把下一节主表里 840139 的集换成新库飞出来的（单场地重飞与四场地一起飞逐集相同）：主表一组定位罗盘 80/180 → 90/180 = 0.500，
目标给真值 107/180 → 121/180 = 0.672；任务对上 96/240 → 111/240、136/240 → 155/240。
这一组的结果在决定加密之前看过，0.500 不当结论。入口已经改成按场地大小定位姿数（每格 3 个，不少于 24,000），
闭环对照加了一组没飞过的航线（第 56–70 条）；按这个口径的主表还没跑。

原始输出：`/root/rivermind-data/uav_rgb/exp-dense-library-20261129/`（`run.sh`、`fly.sh`、`stages.log`、`locator_eval_v4.json`、
`closed_loop/<组>/<臂>/seed<k>/vln_eval.json`、`pose_net_v4/pose_net.json`）；新库在 `datasets/compass-v4/sage3d_840139/`。

## 2026-11-29 晚 定位罗盘：改过口径的闭环对照（三个种子）

审核之后口径改了两处（[EVAL_STANDARD.md §5.7](EVAL_STANDARD.md)）：飞的句子不进指令分类器的训练；主表一组换成学生没练过的航线
（每场地第 26–40 条 train 航线），任务对的起点也避开前 25 条。同一个学生（R2-subgoal），代码 `a919927`，图像库 `compass-v3`，
种子 0、1、2 各一遍（19:59、20:37、21:13 跑完），六条臂 × 四组任务，6 个进程每遍 36–39 分钟。
归因和判据见 [实验记录](experiments/2026-11-29-locator.md#新口径的结果)。

SR，三个种子的均值（最小–最大），括号里是每个种子的集数。`tools/closed_loop_report.py table $D/exp-locator-fresh-seed{0,1,2}-20261129`：

| 臂 | 前 4 个场地，学生没练过的航线 (60) | 前 4 个场地，SAGE 测试航线 (13) | 后 3 个场地 (21) | 同起点任务对 (80) | 任务对两个都成功 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 教师（A* + 真值位姿） | 0.883（0.817–0.917） | 0.923（0.923–0.923） | 0.810（0.762–0.905） | 0.908（0.875–0.950） | 0.825（0.750–0.900） |
| 学生 + 真值方位 | 0.778（0.750–0.817） | 0.872（0.769–0.923） | 0.540（0.476–0.619） | 0.763（0.750–0.775） | 0.592（0.550–0.650） |
| **学生 + 定位罗盘** | **0.444（0.433–0.450）** | 0.436（0.385–0.538） | 0.302（0.238–0.381） | 0.400（0.362–0.425） | 0.200（0.150–0.225） |
| 消融：目标给真值，只靠定位 | 0.594（0.583–0.600） | 0.795（0.769–0.846） | 0.429（0.429–0.429） | 0.567（0.525–0.600） | 0.375（0.325–0.400） |
| 消融：不做航位推算 | 0.339（0.317–0.367） | 0.308（0.231–0.385） | 0.254（0.190–0.333） | 0.221（0.200–0.237） | 0.067（0.025–0.100） |
| 学生，没有方位 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

撞墙率（均值）：定位罗盘 0.322 / 0.231 / 0.444 / 0.279，真值方位臂 0.139 / 0.077 / 0.397 / 0.125。
同起点任务对的 McNemar 检验（各遍的 `pairs_score.txt`）：三个种子里定位罗盘给正确指令成功 34、29、33 个任务（各 80 个），
从同一个起点改给另一句指令后仍停在原目标的 2、1、1 个，p = 4.7e-10、7.5e-9、4.1e-9。
`closed_loop_report.py why`：主表一组三个种子选对目标 44、48、45 句（各 60 句），选错的 43 集没有一集成功。

逐场地，四组任务、三个种子合计，成功 / 集数（`$D/exp-review-20261129/probes/endings.py`）：

| 场地 | 教师 | 学生 + 真值方位 | 目标给真值，只靠定位 | 学生 + 定位罗盘 |
| --- | ---: | ---: | ---: | ---: |
| 839992 | 109/120 | 110/120 | 106/120 | 59/120 |
| 840139 | 112/114 | 95/114 | 46/114 | 35/114 |
| 841012 | 105/120 | 96/120 | 81/120 | 68/120 |
| 841150 | 87/105 | 56/105 | 41/105 | 31/105 |
| 840865 | 16/24 | 9/24 | 8/24 | 6/24 |
| 841980 | 15/15 | 7/15 | 5/15 | 3/15 |
| 839934 | 20/24 | 18/24 | 14/24 | 10/24 |

三段损失各集中在一个场地：学生自己撞墙在 841150（87 → 56），定位在 840139（95 → 46），选目标在 839992（106 → 59）。

原始输出：`/root/rivermind-data/uav_rgb/exp-locator-fresh-seed{0,1,2}-20261129/`（各有 `summary.json`、`pairs_score.txt`、各臂的 `vln_eval.json`、
录像页 `index.html`，每遍 70 段录像在 `videos/`）。复现：`UAVRGB_EVAL_SEED=<种子> UAVRGB_NAME=<新目录名> .venv-tools/bin/python train.py`。

## 2026-11-29 晚 M4-0：机上尺寸的位姿网络

`proto/pose_net.py`，每个场地单独训练，输入一帧 128×96 的图像，输出 (x, y, 朝向)。留出的 2,400 个测试位姿，7 个场地平均：

| 做法 | 位置误差中位 | 朝向误差中位 | 查出的方位差一桶内 | 过门槛（≤ 0.5 m 且 ≤ 10°）的场地 |
| --- | ---: | ---: | ---: | ---: |
| CLIP 检索（地面站，`locator_eval.json`） | 0.31 m | 5.1° | 0.931 | – |
| 位姿网络，4.5 万参数 | 0.66 m | 5.3° | 0.803 | 2/7 |
| 位姿网络，32 万参数 | 0.33 m | 2.7° | 0.898 | 6/7 |

闭环（定位罗盘的定位一步换成位姿网络，目标给真值，种子 0，与上一节同一批任务）：

| 定位用什么 | 学生没练过的航线 (60) | 后 3 个场地 (21) | 同起点任务对 (80) |
| --- | ---: | ---: | ---: |
| 真值位姿 | 0.750 | 0.476 | 0.762 |
| CLIP 检索，地面站 | 0.600 | 0.429 | 0.575 |
| 位姿网络，32 万参数 | 0.550 | 0.476 | 0.500 |
| 位姿网络，4.5 万参数 | 未跑 | 0.143 | 未跑 |

161 集逐集配对：CLIP 检索对位姿网络 32 万参数，只有前者成功 20 集、只有后者成功 12 集，McNemar p = 0.22；真值方位对两种定位都是 p < 0.001。
逐场地的表和读法见 [M4-0 记录](experiments/2026-11-29-pose-net-m4-0.md)。原始输出：`/root/rivermind-data/uav_rgb/exp-m4-0-pose-net-20261129/`
（`nets/<场景>/pose_net.json` 和权重、`closed_loop/<臂>/<组>/vln_eval.json`、`offline_table.md`）。

## 2026-11-29 定位罗盘：语言闭环对照（审核之前的口径）

**这一节的数偏高，引用请用上一节。** 审核发现：主表一组（每场地前 10 条 train 航线）是学生练过的航线；飞的句子九成是指令分类器训练过的
（训练过的句子选对目标 0.999，没训练过的 0.70）；空指令臂与没有方位的臂逐格相同。详见 [实验记录的审核一节](experiments/2026-11-29-locator.md#11-月-29-日晚的审核)。

三个种子，SR 均值（最小–最大），`tools/closed_loop_report.py table $D/exp-locator-full-seed{0,1,2}-20261129`：

| 臂 | 前 4 个场地，学生练过的航线 (40) | 前 4 个场地，SAGE 测试航线 (13) | 后 3 个场地 (21) | 同起点任务对 (80) | 任务对两个都成功 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 教师（A* + 真值位姿） | 0.892（0.875–0.925） | 0.923（0.923–0.923） | 0.810（0.762–0.905） | 0.879（0.838–0.900） | 0.783（0.700–0.850） |
| 学生 + 真值方位 | 0.700（0.650–0.750） | 0.872（0.769–0.923） | 0.540（0.476–0.619） | 0.713（0.688–0.750） | 0.575（0.525–0.600） |
| **学生 + 定位罗盘** | 0.642（0.625–0.675） | 0.436（0.385–0.538） | 0.381（0.333–0.429） | 0.596（0.562–0.625） | 0.467（0.425–0.500） |
| 消融：目标给真值，只靠定位 | 0.642（0.625–0.675） | 0.795（0.769–0.846） | 0.429（0.429–0.429） | 0.600（0.562–0.625） | 0.467（0.425–0.500） |
| 消融：不做航位推算 | 0.367（0.350–0.400） | 0.308（0.231–0.385） | 0.286（0.238–0.333） | 0.329（0.312–0.362） | 0.192（0.175–0.200） |
| 学生，没有方位（空指令臂与它逐格相同） | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

同起点任务对上的 McNemar 检验（`make_same_start_pairs.py score`）：定位罗盘臂三个种子里，给正确指令成功 48、50、45 个任务（各 80 个），
从同一个起点改给另一句指令后仍停在原目标的是 0 个，p < 1e-13。句子是分类器背过的，这个 p 值同样偏乐观。

下面是种子 0 那一遍当时的记录，原样保留。

同一个机载学生（R2-subgoal，一行没改），只换「谁告诉它目标在哪」。七条臂 × 四组任务由 `train.py` 的默认模式一次跑出，
代码 `74bd7a5`，图像库 `compass-v3`（7 个场地各 24,000 个位姿），6 个进程 44 分钟。方法、归因、消融和局限见 [实验记录](experiments/2026-11-29-locator.md)，
口径见 [EVAL_STANDARD.md §5.7](EVAL_STANDARD.md)。

SR（括号里是集数；最后一列是同起点换目标的 40 对任务里两个都成功的比例）：

| 臂 | 见过的场地，训练句 (40) | 见过的场地，新句子 (13) | 后 3 个场地 (21) | 同起点任务对 (80) | 两个都成功 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 教师（A* + 真值位姿） | 0.875 | 0.923 | 0.762 | 0.838 | 0.700 |
| 学生 + 真值方位 | 0.650 | 0.923 | 0.476 | 0.688 | 0.525 |
| **学生 + 定位罗盘** | **0.625** | **0.538** | **0.429** | **0.600** | **0.475** |
| 消融：目标给真值，只靠定位 | 0.625 | 0.769 | 0.429 | 0.613 | 0.475 |
| 消融：不做航位推算 | 0.350 | 0.385 | 0.333 | 0.362 | 0.200 |
| 学生 + 定位罗盘，空指令 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 学生，没有方位 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 学生 + 隐式罗盘，第二轮（M2 那批，图像库 compass-v2） | 0.275 | 0.308 | 0.000 | 0.188 | 0.075 |

定位罗盘的撞墙率 0.200 / 0.154 / 0.429 / 0.338，真值方位臂 0.225 / 0.077 / 0.429 / 0.175。
离线（`locator_eval.json`，7 个场地，每 10 个位姿留 1 个不进库）：定位误差中位 0.31 m，朝向 5.1°，方位差一桶内 0.931，留出句子选对目标 0.720。

教师、真值方位、无方位三条臂共 382 集与 M2 那次运行逐集相同（终点距离差 0.000 m）。种子 1、2 在跑，跑完在这一节下面补三个种子的表。
原始输出：`/root/rivermind-data/uav_rgb/exp-locator-full-seed0-20261129/`（`summary.json`、`pairs_score.txt`、各臂的 `vln_eval.json`、录像页 `index.html`）。
复现：`UAVRGB_EVAL_WORKERS=6 UAVRGB_NAME=<新目录名> .venv-tools/bin/python train.py`。

## 2026-11-29 离机罗盘 M1 第一轮（测地方位监督）

冻结 CLIP ViT-B/32 加 760 万参数的头，在 4 个 SAGE 场景各 8,000 个随机位姿上训练 12,000 步（批 512，28 分钟）。
每层每场景 20,000 个样本，场景平均。命令、数据和逐项说明见 [实验文档](experiments/2026-11-29-compass-m1.md)。

| 层 | 方位桶正确 | 三类平均召回 | 同图换指令整对正确 | 指令置零的三类召回 |
| --- | ---: | ---: | ---: | ---: |
| 训练拟合 | 0.867 | 0.916 | 0.690 | 0.752 |
| 起点未见 | 0.510 | 0.702 | 0.484 | 0.581 |
| 指令未见 | 0.460 | 0.655 | 0.353 | 0.574 |
| 终点未见 | 0.402 | 0.589 | 0.173 | 0.575 |
| 场景未见（3 个场景） | 0.172 | 0.357 | 0.032 | 0.362 |

三类随机是 0.333；不读指令的模型在「同图换指令」上是 0。到达判断在起点未见层：门限 0.5 时精确率 0.30、召回 0.67；门限 0.9 时 0.55、0.20。
放行判据（三类召回 ≥ 0.70 且整对正确 ≥ 0.50）差一点没过。原始输出：`/root/rivermind-data/uav_rgb/exp-compass-m1-20261129/w384_l4/eval.json`。

## 2026-11-18 23:05 中文自由指令 3DGS 闭环烟测

- 场景：`sage3d_840865`，真实 `cf_sitl` 动力学，RTX 2080 Ti。
- 指令：`请飞过前方的门洞，进入下一个房间，找到沙发并在附近悬停。`
- 命令：

  ```bash
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /root/rivermind-data/uav_rgb/3dgs-venv/bin/python -m sim.3dgs.run_vln \
    --policy reactive --grounder vlm \
    --scene /root/rivermind-data/uav_rgb/3dgs-scenes/sage3d_840865/scene.json \
    --instruction '请飞过前方的门洞，进入下一个房间，找到沙发并在附近悬停。' \
    --spawn 6.625 -0.935 1.201 --manual-steps 12 --videos 1 --hold 0.5 \
    --out /root/rivermind-data/uav_rgb/tmp/vln-manual-demo-20261118
  ```

| 项目 | 实测 |
| --- | ---: |
| 退出/墙钟 | `rc=0` / `137.6 s` |
| 指令/语言链路 | 已进入 VLM，6 次调用，p50 `752.36 ms`，p95 `1041.64 ms` |
| 路径位移 | `0.3499 m`，12 步 |
| 停止/碰撞 | 未停止，未碰撞，`budget_exhausted` |
| VLN 指标 | `success/oracle_success/ne/spl/ndtw/sdtw = null`，范围 `manual_unscored` |
| 控制抖动 | 11 次动作切换，9 次左右反转，6 次 `YAW_LEFT`、5 次 `YAW_RIGHT`、1 次 `FORWARD_SLOW` |
| 画面质量 | 首帧 `rgb_std=14.434`、`lapvar=30.6`，低于项目阈值 60；相邻帧 LapVar 在 `0.4–296.6` 间大幅波动 |

首帧是大面积近乎均匀的墙面纹理，不是黑帧。VLM trace 在第 2–10 步多次返回 `bearing_bin=7`、`goal_mode=subgoal`，置信度 `0.4911–0.5689`，但当前动作在左右偏航之间来回切换，未获得向门洞前进的稳定阶段。这个结果证明自由语言入口、VLM 调用、决策 RGB 落盘、无 waypoint 视频和未评分结果标签能够闭环运行，同时暴露出场景视角覆盖/相机对齐与控制抖动仍未解决。它不支持把失败直接归因于数据集，也不支持宣称 VLN 成功。

- 原始产物：[vln_eval.json](/root/rivermind-data/uav_rgb/tmp/vln-manual-demo-20261118/vln_eval.json)、[grounding_trace.jsonl](/root/rivermind-data/uav_rgb/tmp/vln-manual-demo-20261118/sage3d_840865/manual_0/grounding_trace.jsonl)、[views.mp4](/root/rivermind-data/uav_rgb/tmp/vln-manual-demo-20261118/sage3d_840865/manual_0/views.mp4)。
- 修复视频标签后用 mock renderer 重新合成：[views_final.mp4](/root/rivermind-data/uav_rgb/tmp/vln-manual-demo-20261118/sage3d_840865/manual_0/views_final.mp4)，75 帧、10 FPS，标题显示 `reactive`，手动模式不绘制 waypoint 真值目标。

### 起点朝向与动作仲裁诊断

在同一 xyz、同一 PLY、320×240/60°相机和相同渲染参数下只改变 yaw，四向静态 GPU 渲染的 LapVar 如下。

| yaw | RGB 标准差 | LapVar | 观察 |
| ---: | ---: | ---: | --- |
| 0° | 20.1 | 1.6 | 浴室浅色面，低纹理 |
| 90° | 16.5 | 131.5 | 浴室/淋浴间结构 |
| 180° | 21.3 | 18.2 | 近处浅色墙面和墙角 |
| 270° | 54.8 | 1110.0 | 沙发、窗帘、窗户纹理清晰 |

姿态用 `viewmat_from_quat` 生成的 SITL 相机矩阵与 `viewmat_from_pose` 的 180°矩阵最大元素差为 0。首帧的浅色画面来自这个起点朝向的真实场景视角，未发现视频编码或全局颜色映射导致的白屏。默认 `tt_1` 起点与烟测位置相同，但该路线的原始指令是从浴室拿毛巾到沙发，与本次中文自由指令要求“前方门洞”并不对应。相机导入目前没有验证起点朝向下目标门洞可见性。

随后用当前代码在同一位置跑 4 步短诊断，原始动作日志现在包含 proposed 与 intervention。

| step | proposed | 实际动作 | 覆盖原因 | yaw 前深度最小值 L/C/R |
| ---: | --- | --- | --- | --- |
| 0 | FORWARD | YAW_LEFT | depth_avoidance | 2.779 / 0.297 / 0.222 m |
| 1 | FORWARD | FORWARD | 无 | 3.070 / 2.799 / 0.278 m |
| 2 | YAW_RIGHT | YAW_RIGHT | 无 | 2.905 / 2.483 / 0.228 m |
| 3 | FORWARD | YAW_LEFT | depth_avoidance | 2.553 / 0.295 / 0.290 m |

深度值按已保存 SITL 位姿和相机外参重新渲染，并按控制器相同的中央图像高度/三分区计算。现有证据表明这组短时左右反转是深度安全覆盖与墙面视角共同产生，VLM 指令方向本身没有左右交替；还没有证据显示电机或硬件独立反向。自由模式因此新增 `--spawn-yaw-deg`，方便按门洞和目标可见方向指定机头朝向。下一次测试应使用人工核准的起点与朝向，再判断避障滞回是否需要修改。

- 当前代码 4 步诊断：[episodes.jsonl](/root/rivermind-data/uav_rgb/tmp/vln-manual-diagnostic-20261118/episodes.jsonl)、[actions.jsonl](/root/rivermind-data/uav_rgb/tmp/vln-manual-diagnostic-20261118/sage3d_840865/manual_0/actions.jsonl)。
- 四向静态帧：[yaw 0°](/root/rivermind-data/uav_rgb/tmp/vln-manual-demo-20261118/yaw_probe/yaw_0.png)、[yaw 90°](/root/rivermind-data/uav_rgb/tmp/vln-manual-demo-20261118/yaw_probe/yaw_90.png)、[yaw 180°](/root/rivermind-data/uav_rgb/tmp/vln-manual-demo-20261118/yaw_probe/yaw_180.png)、[yaw 270°](/root/rivermind-data/uav_rgb/tmp/vln-manual-demo-20261118/yaw_probe/yaw_270.png)。

再用 270° 运行真实短闭环时，第一步即被碰撞代理判为碰撞，终止位置 `(6.640,-0.909,1.255)`，净空 `0.139 m`。名义 spawn `(6.625,-0.935,1.201)` 本身未碰撞，但其水平净空仅 `0.167 m`；飞行器起飞漂移后进入碰撞体。自由演示原先对 v1 碰撞代理只检查名义点是否碰撞，没有应用 `body_radius + spawn_drift_margin`。现已补上净空门禁，避免先启动仿真后才在第一动作报告碰撞。该起点在 180° 和 270° 下都应重新选位，不应因静态图清晰就直接飞。

- 270° 首帧更清晰但已碰撞的短跑：[episode_manifest.json](/root/rivermind-data/uav_rgb/tmp/vln-manual-yaw270-20261118/sage3d_840865/manual_0/episode_manifest.json)、[actions.jsonl](/root/rivermind-data/uav_rgb/tmp/vln-manual-yaw270-20261118/sage3d_840865/manual_0/actions.jsonl)。

## 2026-10-29 19:00 归因分析：数据集问题还是训练问题（CPU）

- 环境：GPU 模式已确认；本条纯统计 + 源码审读，不占 GPU。
- 数据：`/tmp/ds200` 200 条 episode；模型指标取自 30 epoch 训练结果。

### 一、训练链路是有效的（三条证据）

| 证据 | 数字 |
| --- | --- |
| image-free 先验基线 vs 模型（test，N=400 / 375） | 0.8300 → **0.9733** |
| 先验基线错误分解 | step 0–2：N=60 错 **28**；step 3–19：N=340 错 **40** |
| 模型 test 总错误 | **10** |

先验在早期步（真需要看画面的步）错 28 个、全程错 68 个，模型只错 10 个。
**先验错的地方模型基本都改对了**，说明它在读图像，不是在读步号。

另外 `test_overfit`（16 个合成样本 200 步 → 训练准确率 >95%）通过，
gradcheck、CPU/CUDA 对拍、16/16 CTest 全绿 —— 梯度与优化器正确。

### 二、训练侧的确定缺陷（真实存在，但不是本次结果的原因）

| 编号 | 缺陷 | 证据 | 影响 |
| --- | --- | --- | --- |
| T1 | 只保存最后一个 epoch，没有最优 checkpoint 选择 | `src/trainer.cpp:253` 每 epoch 覆盖 | dev acc 峰值 0.9784@ep27，交付的是 0.9757@ep30，白丢 0.27 pt |
| T2 | `auto` 类别权重在 `n_c=1` 时退化 | 权重 `[745.25, 0.339, 1.827, 1.982]`，Σw=2980.3 | 单个 SAFE 样本占 **25%** 的 loss |
| T3 | 过拟合无任何抑制 | train_ce 0.029 vs dev_ce 0.083 | 无 weight decay / dropout / 增强 / LR 衰减 |
| T4 | 无早停 | 同上 | 与 T1 叠加 |

### 三、数据集侧的缺陷

| 编号 | 缺陷 | 证据 |
| --- | --- | --- |
| D1 | 从未进入障碍场 | 0/200 穿场，终点 x 中位数 1.109 m vs 场地 1.5–5.0 m |
| D2 | 动作序列退化 | 200 条 episode 只有 79 种序列 |
| D3 | 有效样本量远小于 4000 | 200 条独立轨迹，test 只有 20 条 |
| D4 | SAFE 类实际不存在 | train 1 / val 0 / test 0 |
| D5 | 场景族只有 1 个 | `family_holdout=false` |
| D6 | 3 组几何跨 split | 见 18:20 条目 |
| D7 | **三个固定彩色地标** | 红/绿/蓝 1 m 立方体固定在 (3,0)/(3,1.5)/(3,−1.5)，200/200 场景不变；且 **200/200 场景都有柱子陷在地标内部**（每个场景 3–4 根）。`validate_pillars` 只检查柱间缝隙与边界，不检查地标 |

D7 补充：地标 z∈[0.5,1.5]，巡航高度 2.3 m，**不阻挡飞行**。所以它不解释模型表现，
但它是场景噪声源，也是历史上 teacher 深度带被填满导致 SAFE_NEUTRAL 卡死的原因。

### 结论

**主要矛盾在数据集（D1 为根因，D2–D7 是其衍生物或独立污染）。训练链路本身有效。**

T1/T2 必须在采集新数据之前修掉，否则新一轮实验仍会被「交付的是过拟合末轮」
和「单样本占 25% loss」污染，届时无法把失败归因到数据或模型。



- 环境：GPU 模式已确认，本条纯 CPU 统计，不占 GPU。
- 数据：`/tmp/ds200` 全部 200 条 episode、4000 步、200 个 `oracle.jsonl`。
- 命令：`python3 -I` 内联统计（读 `oracle.jsonl` / `actions.jsonl` / `rgb_*.png`）。

**终点位置 vs 柱子场深度**

| 项 | 值 |
| --- | --- |
| 柱子场 x 范围 | 1.5 – 5.0 m（纵深 3.5 m） |
| 终点 x 分位 | p10 0.79 / p25 0.95 / **p50 1.11** / p75 1.28 / p90 1.37 / max 2.05 |
| x ≥ 1.30（首排柱前表面） | 42 / 200 |
| x ≥ 1.50（首排柱中心） | 6 / 200 |
| **x ≥ 5.00（穿场）** | **0 / 200** |
| 实飞 `d_trav` | 1.124 – 3.476 m，中位数 1.713 m |

**每步仿真时间增量**（`oracle.jsonl` timestamp 差，3800 个样本）

| 项 | 值 |
| --- | --- |
| 中位数 | **0.420 s** |
| 均值 / min / max | 0.434 / 0.160 / 0.880 s |

`--hold 1.0` 是墙钟窗口，8 路并行下 RTF≈0.42，所以每步只推进 0.42 s 仿真时间；
`SPEED_FWD=0.3 m/s` → 每步 0.126 m → 20 步约 1.7 m。**要从 x=0 到 x=5.0 需 40 步纯前进。**

**动作序列退化**

| 项 | 值 |
| --- | --- |
| 不同动作序列数 | **79** / 200 条 episode |
| 最常见序列 | `L L L` + `F`×17，14 条 |
| 前 5 名序列覆盖 | 55 / 200 |

**不看图的基线**

全部 4000 步上：全预测 FORWARD 0.7520；只按 step 序号取众数 **0.8127**。

在 test split 上（N=400，未过滤碰撞步；用 train 的逐 step 众数预测）：

| 预测方式 | test 准确率 |
| --- | --- |
| 全预测 FORWARD | 0.7600 |
| **只按 step 序号取众数，完全不用图像** | **0.8300** |
| 模型 | 0.9733 |

结论：图像带来的真实增量是 **14.3 个百分点**（0.8300 → 0.9733），不是 22。
数据集的物理前提不成立——它不是避障数据集，是「起飞后转向 3 次再直飞 1 米」的数据集。



- 环境：GPU 模式已确认（RTX 2080 Ti），但本条全部是 CPU/Python 计算，不占 GPU。
- 几何 = `scene_gen.sample_pillars(seed)` 的 x/y/z/size，按坐标排序后取 sha256 前 16 位；
  排除 scene_id / seed / 文件名 / 注释。
- 命令：`python3 sim/tools/split_manifest.py --verify <collection_manifest.json>`

| 数据集 / seed 范围 | seed 数 | 不同几何 | 跨 split 几何组 | 旧策略 |
| --- | ---: | ---: | ---: | --- |
| `/tmp/ds200`（实际训练的 200 条） | 200 | 192 | **3** | `scene_id % 10` |
| seed 0..1999（HANDOFF 记录值复算） | 2000 | 1124 | **241** | `scene_id % 10` |
| seed 1000..1199（新策略） | 200 | 192 | **0** | 几何组 hash |

`/tmp/ds200` 的三组泄漏（真实出现在已训练数据里）：

```
8ba41c6d30fc1277  train↔test   seeds=[1023, 1069]
4bfb34754ed02c52  train↔val    seeds=[1024, 1188]
e71bf144dce144d9  train↔test   seeds=[1192, 1129]
```

`--verify` 对旧数据 exit=1，对新策略 exit=0（3 条冒烟 episode，split 与目录、episode manifest 三处一致）。

新策略在 1000..1199 上的分配：train 157 组 / val 17 组 / test 18 组，重复 seed 8 个。

结论：几何泄漏真实存在，但 200 条时只占 1.5%（8/200），**解释不了 test 准确率 0.9733**；
真正的病是场景族只有 1 个（`family_holdout=false`），200 条全是同一蛇形车道模板。
泄漏随扩量变严重（2000 seed 是 241 组），所以分组必须在扩量前做。

## 2026-10-28 23:29 监控台增量读取基准（CPU）

- 环境：Ubuntu 24.04 容器，96 核；GPU 模式已确认（RTX 2080 Ti），但本基准只测 Python 解析，不占 GPU。
- 数据：合成 `metrics.jsonl`，200,000 行、14.6 MiB，每行一个 `train_step` 事件；非真实训练产物。
- 对照：旧实现每次刷新全文件读取 + 全量 `json.loads`；新实现首次只读末尾 1 MiB，之后按字节偏移读新增行。
- 命令：`python3` 内联脚本，`sys.path.insert(0, 'ui')`，调用 `monitor.tail_events`；`full_old` 为旧逻辑复刻。

| 项 | 第 1 次 | 第 2 次 | 第 3 次 |
| --- | ---: | ---: | ---: |
| 旧实现全量重读 | 1.042 s | 1.015 s | 1.010 s |
| 新实现首次打开（末 1 MiB） | 0.068 s | 0.066 s | 0.067 s |
| 新实现无新数据 tick | 0.149 ms | 0.036 ms | 0.029 ms |
| 新实现 +1 事件 tick | 0.053 ms（1 条，step=200000） | — | — |

结论：首次打开约快 15 倍；训练长跑时每 5 s 的 tick 从约 1 s 降到亚毫秒级，且不再阻塞 Tk 主线程。旧实现下 200k 行日志每 5 s 卡顿约 1 s；1M 行时按实测线性外推约 5 s/次，会持续卡死 UI。

## 2026-10-28 23:27 监控台 GUI 动态验证（DISPLAY=:20）

- 环境：GPU 模式；Tk 8.6；Xorg 软件 GL 桌面 `:20`；`python3` = conda 3.11.15（另有系统 3.12.3 + python3-tk 验证通过）。
- 测试：`ui/test_monitor.py`（48 项）与内联 live 脚本。

| 项 | 真实输出 |
| --- | --- |
| `DISPLAY=:20 python3 ui/test_monitor.py` | `test_monitor: 48 项通过`，EXIT=0 |
| `env -u DISPLAY python3 ui/test_monitor.py` | `test_monitor: 31 项通过，1 项跳过`，EXIT=0（无显示时跳过 GUI） |
| `DISPLAY=:20 /usr/bin/python3 ui/test_monitor.py` | `test_monitor: 48 项通过`，EXIT=0（系统 3.12.3 + python3-tk） |
| live：启动后 | 4 events / 8 rows |
| live：追加 1 条 event + 1 行 results.csv 后（500 ms 刷新） | 5 events / 9 rows；status `9 epochs · 5 事件 · 数据 1s 前 · 刷新 23:26:51` |
| live：暂停后追加 1 条 | 仍 5 events（暂停生效） |
| live：继续后（500 ms 刷新） | 6 events；`LIVE_GUI_OK` |
| `./launch_ui.sh --run-dir demo --refresh 1`（XFCE 会话 PATH，`timeout 6`） | EXIT=124（6 s 时仍在运行，超时终止）；stderr 为空 |
| 截图 | `ui/evidence/monitor_demo.png`（980×660，真实窗口抓取） |

修复前已复现的失败（旧代码真实输出）：

| 输入 | 旧行为 |
| --- | --- |
| `results.csv` 中 epoch 为空 | `TypeError: '<' not supported between instances of 'int' and 'NoneType'` at `_line_chart` |
| `metrics.jsonl` 含 `[1,2,3]` | `AttributeError: 'list' object has no attribute 'get'` in `fmt_event` |
| `metrics.jsonl` 含非 UTF-8 字节 | `UnicodeDecodeError: 'utf-8' codec can't decode byte 0xff` |
| 200k 行 / 14.6 MiB 日志 | 每次刷新约 1.0–1.1 s（旧 `load_events`） |

## 2026-10-28 23:19 环境回归（GPU 模式）

- 环境：`nvidia-smi -L` → `GPU 0: NVIDIA GeForce RTX 2080 Ti`；CUDA 12.8；驱动 580.119.02。
- 命令与真实输出：

| 命令 | 结果 |
| --- | --- |
| `cmake --build src/build` | `ninja: no work to do.`（已是最新） |
| `ctest --test-dir src/build --output-on-failure` | `100% tests passed, 0 tests failed out of 6`（1.13 s） |
| `experiments/cuda_smoke/build/cuda_smoke` | `RESULT: PASS`，max abs error 0，kernel 0.0328 ms |
| `cuobjdump -lelf build/cuda_smoke` | 仅 `sm_75` |
| `python3 sim/tools/teacher.py` | 6/6 通过，EXIT=0 |
| `python3-tk` 安装后 `/usr/bin/python3 -c 'import tkinter'` | 3.12.3 Tk 8.6 |

## 2026-10-28 23:23 环境发现（未完成项）

- 旧 web 监控进程仍在运行：`python3 .../ui/server.py --port 8799`，PID 133198，已运行 2h41m，监听 `127.0.0.1:8799`，`/api/v1/health` 返回 `{"status":"ok","service":"uavrgb-monitor",...}`。`ui/server.py` 文件已删除，进程为历史残留。
- 尝试 `kill -TERM 133198` 被权限分类器拒绝（未获用户授权终止该进程）；未自行绕过。需要用户执行 `kill 133198` 或重启会话清理。该进程不影响本地 Tk 监控台，但会继续占用 8799 端口。

## 更新 2026-10-28 23:30（最终回归）

- 监控自检新增 `csv.Error 保留已解析行` 与 `GUI 缩放后曲线重画` 两项：`DISPLAY=:20 python3 ui/test_monitor.py` → **50 项通过**，EXIT=0；无显示 → **37 项通过、1 项跳过**，EXIT=0。
- 畸形输入 6 s 压力：临时 run-dir 同时含空 epoch、非 UTF-8 字节、非 object JSON、孤立代理字符；`DISPLAY=:20 timeout 6 python3 ui/monitor.py --run-dir <dir> --refresh 1` → EXIT=124（6 s 时仍运行），stderr 为空。
- 最终环境回归（并行会话在审核期间新增了 `test_nn_cuda`）：
  - `ctest --test-dir src/build` → **7/7 通过**（1.56 s；会话开始为 6/6）
  - `cuda_smoke` → `RESULT: PASS`，avg kernel 0.0457 ms，仅 sm_75
  - `teacher.py` → 6/6 通过；`gz sdf -p` → EXIT=0；`py_compile`（ui + sim tools）→ OK
- 残留：PID 133198 仍在 `127.0.0.1:8799`；未获授权终止。Gazebo 审核进程已清理（`pgrep -af 'gz sim'` 无输出）。

## 2026-10-29 00:25 监控台审核修复回归（本地 Tk）

- 环境：本机 Xorg `:20`，Tk 8.6；conda Python 3.11.15 与系统 Python 3.12.3 都跑。
- 命令与真实输出：

| 命令 | 结果 |
| --- | --- |
| `DISPLAY=:20 python3 ui/test_monitor.py` | `test_monitor: 60 项通过`，EXIT=0 |
| `env -u DISPLAY python3 ui/test_monitor.py` | `42 项通过，1 项跳过`（GUI 无显示），EXIT=0 |
| `DISPLAY=:20 /usr/bin/python3 ui/test_monitor.py` | 60 项通过，EXIT=0；`Tk 8.6` |
| `env -u DISPLAY ./ui/launch_ui.sh` | `launch_ui.sh: 没有 DISPLAY；请在 XFCE 桌面会话（X11）里运行`，EXIT=1 |
| `DISPLAY=:20 timeout 5 ./ui/launch_ui.sh --run-dir demo` | EXIT=124（5 s 时仍在运行），无 traceback |

修复对照（真实测得的旧行为 → 新行为）：

| 项 | 旧 | 新 |
| --- | --- | --- |
| 同 inode 写回更大文件 | 316 B/4 事件 → 594 B/6 事件，`tail_events` 返回 2 条、`reset=False`，旧事件不清 | 首 64 字节指纹变化 → `reset=True`，6 条全读；测试覆盖 |
| 文件删除 | `([], False)`，界面保留旧事件 | `([], True)`，清空并显示“等待 metrics.jsonl” |
| `load_events(limit=0)` | 返回全部 | 返回空 |
| 单 epoch 曲线 | x 轴伪造 `1, 2` 两个刻度 | 只画 `1` 一个真实刻度 |
| 表格重建 | 选中行丢失 | 按 epoch 恢复选中行；滚动位置 Tk 保留 |
| 不可解码路径 | `realpath`/Tk 抛 `UnicodeEncodeError` | 显示为 `?`，不崩溃 |
| 无 DISPLAY 启动 | Tk traceback，桌面无提示 | 启动脚本直接报错退出 |

## 2026-10-29 00:20 仿真采集审核修复（takeoff / out-dir / 接触 / 深度）

- 环境：GPU 模式；Gazebo Harmonic 8.15，`DISPLAY=:20` 软件 GL，server-only；`Z_TARGET=2.1`。
- 命令：`gz sim -s -r sim/worlds/uav_rgb.sdf` → `collect.py --steps 10 --hold 0.5 --out /tmp/uavrgb_review_ep --scene-id 1 --seed 42`。

| 项 | 真实输出 |
| --- | --- |
| 起飞 | `起飞完成: z=2.20 m`（旧实现 2.5 s wall 只到 z≈1.15，10 步里 7 步 SAFE_NEUTRAL） |
| 10 步 | `写入 10/10 步`，`COLLECT_RC=0`；动作 `[1,1,1,1,1,1,1,1,2,1]`（8×FORWARD、1×YAW_LEFT、1×FORWARD），无 SAFE_NEUTRAL |
| z 高度 | step 0 `2.636 m`（起飞零速后有过冲），step 9 `2.314 m`；不再卡在低空 |
| `action_wall` | 0.47–0.59 s（`--hold 0.5`） |
| `depth_rgb_gap_ns` | 168–308 ms（深度/RGB 仍是两次独立读取，已落盘，未同帧） |
| `actions.jsonl` 字段 | `depth_ts` / `depth_rgb_gap_ns` / `action_start_ns` 均在 |
| manifest | `camera_verified/physics_verified/episode_executed = true/true/true`，`error=null` |
| 非空 `--out` | `collect.py: error: --out /tmp/uavrgb_review_ep 不是空目录；请换新目录（或先清空）`，EXIT=2 |
| world 未复位 | 第二次采集起飞前 `z=2.30 m` → `RuntimeError: world 未复位…`；manifest 三项 validity 全 false，EXIT=1 |
| 残留 | `pgrep -af 'gz sim|ruby'` 无输出；测试目录 `/tmp/uavrgb_review_ep*` 为本次临时产物 |

- 纯函数自检：`python3 sim/tools/test_collect.py` → **13 项通过**；`python3 sim/tools/test_save_frame.py` → **PASS（10 项）**；`python3 sim/tools/teacher.py` → **22/22 通过**（并行会话新增卡死用例）；`py_compile` 与 `gz sdf -p` 均 EXIT=0。
- 说明：`teacher.py` 的 `turn_dist=1.5/emergency=0.8` 是并行会话的改动，不在本次 collect 修改内；两边的实跑是同一版 `collect.py`。

## 2026-10-29 00:50 本地训练控制台（Tk）+ DEMO trainer

- 环境：`DISPLAY=:20`，Tk 8.6；conda Python 3.11.15；系统 Python 3.12.3。
- 自检：

| 命令 | 结果 |
| --- | --- |
| `DISPLAY=:20 python3 ui/test_monitor.py` | **85 项通过**，EXIT=0 |
| `env -u DISPLAY python3 ui/test_monitor.py` | 56 项通过，1 项跳过，EXIT=0 |
| `python3 ui/test_trainer_demo.py` | 89 项通过，EXIT=0 |

- 控制台内真实启动默认 DEMO trainer（不是直接跑 CLI）：
  - 3 epoch / 10 steps：`rows=3 events=35 demo_lines=11 rc=0`，状态“训练完成 rc=0”；run 目录 `logs/runs/20261029-004013-demo`，包含 `metrics.jsonl`、`results.csv`、`train.log`、`train_command.txt`、`train_config.json`。
  - 10 epoch / 100 steps：`rows=10 events=112 demo_lines=32 rc=0`。
  - 假 trainer：启动 → running；停止 → `已停止 rc=0`；崩溃 rc=3 → 自动切到“训练输出”页。
- 截图：`ui/evidence/monitor_control.png`（980×660，真实窗口，DEMO 运行中）。
- 说明：DEMO 的 loss/accuracy 是 `seed` 驱动的**模拟值**，不代表任何模型效果；真实 C++/CUDA trainer 尚未接入，只有控制层与 `--config` 合同。

## 2026-10-29 12:45 训练控制审核修复回归

- 环境：`DISPLAY=:20`，Tk 8.6；conda Python 3.11.15。

| 命令 | 结果 |
| --- | --- |
| `DISPLAY=:20 python3 ui/test_monitor.py` | **89 项通过**，EXIT=0 |
| `env -u DISPLAY python3 ui/test_monitor.py` | 55 项通过，1 项跳过，EXIT=0 |
| `python3 ui/test_trainer_demo.py` | 89 项通过，EXIT=0 |
| `python3 -m py_compile ui/monitor.py ui/trainer_demo.py ui/test_monitor.py` | OK |

修复对照（均为真实窗口内实跑）：

| 场景 | 修复前 | 修复后 |
| --- | --- | --- |
| 命令写错后改好重试同一目录 | `启动失败: No such file...` → 目录留下 `train.log`, `train_command.txt`, `train_config.json` → 重试报 `运行目录不是空目录` | 失败后目录为空（`[]`），同目录重试进入 `running` 并 `rc=0` |
| 选中已跑完的 run 目录 | `train.log` 2122 B，「训练输出」0 字符 | 1887 字符，首行 `[DEMO] 模拟训练（非真实训练）开始，run_dir=...` |
| 一次训练结束后再点开始 | 输入框仍是刚用过的目录 → 必报「不是空目录」 | 自动换新默认目录（实测 `20261029-124456-demo`） |
| 死代码 | `prepare_train_log` 只在空目录（`train.log` 必然不存在）上调用，永不触发 | 已删函数、`TRAIN_LOG_CAP` 与对应自检（净减 13 行） |

## 2026-10-29 21:40 监控台二审修复回归

- 环境：`DISPLAY=:20`，Tk 8.6；系统 Python 3.12.3。

| 命令 | 结果 |
| --- | --- |
| `DISPLAY=:20 python3 ui/test_monitor.py` | **94 项通过**，EXIT=0 |
| `env -u DISPLAY python3 ui/test_monitor.py` | 57 项通过，1 项跳过，EXIT=0 |
| `python3 ui/test_trainer_demo.py` | 89 项通过，EXIT=0 |
| `python3 -m py_compile ui/monitor.py ui/trainer_demo.py ui/test_monitor.py` | OK |

修复对照（真实窗口内实跑，1 epoch / 1 step 的 DEMO）：

| 场景 | 修复前 | 修复后 |
| --- | --- | --- |
| 快跑（同整秒内起停）结束后再点开始 | 默认目录仍是 `20261029-211951-demo` → `启动失败: 运行目录不是空目录` | 默认变成 `20261029-213653-2-demo`（不存在），再点直接 `运行中 pid=...`，`rc=0` |
| 186 KB 中文 `train.log`（6000 行）分 3 tick 读 | 块边界切在行中间，出现半行与 `�` | 2000 行（视图上限）全部是完整行，`含替换符: False` |
| 写盘中途失败留下的 `train_config.json.tmp` | 不在回滚名单 → 重试报「不是空目录」 | 回滚后目录为空（自检里用假 `write_train_config` 制造该文件） |

## 2026-10-29 21:55 best-checkpoint 回归

- 环境：GPU 模式（RTX 2080 Ti，sm_75）；CUDA 12.8；合成数据集走 GPU 训练器。

| 命令 | 结果 |
| --- | --- |
| `cmake --build build/check --parallel 8` | 成功，无 warning 输出 |
| `ctest --test-dir build/check --output-on-failure` | **18/18 passed**，99.04 s |
| `./build/check/test_trainer` | `best dev macro_f1=0.136364 state=0.136364`，`RESULT: PASS` |
| 同一测试末轮 | dev macro_f1=0.0294（若交付末轮，会比峰值差 4.6 倍） |
| checkpoint v2 兼容 | 由 v3 原地降级后读回：参数逐位一致、`best_macro_f1=-1` |

- 新增产物：`<run_dir>/ckpt_best.bin`；checkpoint 版本 2 → 3（新增 `best_macro_f1`）。
- 未验证：真实采集数据、跨版本续训、磁盘满。

## 2026-10-29 22:00 数据完整性修复回归

- 环境：GPU 模式；本组为纯 Python/预处理测试，未启动 Gazebo。

| 命令 | 结果 |
| --- | --- |
| `python3 sim/tools/test_split_manifest.py` | 9 tests OK（含 seed 337/3651 同 gid 同 split） |
| `python3 sim/tools/test_collect.py` | 14 项通过（含 pose 停更 fail-closed） |
| `python3 sim/tools/teacher.py` | 全部通过（含全堵且 base 堵 → SAFE_NEUTRAL） |
| `python3 -m py_compile`（collect/preprocess/split_manifest/teacher/tests） | OK |
| 同 gid 跨 train/val → `tools/preprocess.py` | rc=1，`几何组 g_same 同时出现在 split=train 与 val`，不产 dataset |
| 无 gid 的合成 episode → preprocess | rc=0，`dataset.uavr` 634630 B |

修复前复现：`seed 337` y=`-0.0` → gid `e8c96d776cd0ba5c` → test；
`seed 3651` y=`0.0` → gid `cc45e868b6e1e474` → train，物理布局相同。
`salt` 已从 `uavrgb.geom.v1` 升到 `v2`，v1 数据不得与 v2 混用。

## 2026-10-29 22:05 真实训练接入（界面里跑 uavrgb_train）

- 环境：`DISPLAY=:20`，Tk 8.6；真实 trainer `src/build/uavrgb_train`（18:03 构建）；数据集 `/tmp/bench_ds.uavr`（29 MB，448 样本）。

| 项 | 实测 |
| --- | --- |
| 界面启动真实训练（3 epoch / batch 64） | `运行中 pid=619634` → `训练完成 rc=0`；表格 3 行、事件 26 条 |
| 启动瞬间 run 目录 | `[]`（RunOwner 空目录要求） |
| run 目录产物 | `ckpt.bin` / `config.json` / `metrics.jsonl` / `results.csv`，无 train.log |
| `<run>.monitor/` | `train.log` / `train_command.txt` / `train_config.json` |
| 跑 4 s 后点停止 | `已停止 rc=-2`；已完成产物保留，无半截文件 |
| 命令行 resume 1 epoch | `rc=0`；`results.csv` 4 行（epoch 1–4）、事件 36 条，监控台正常解析 |
| `env -u DISPLAY python3 ui/test_monitor.py` | 63 项通过，1 项跳过，EXIT=0 |
| `DISPLAY=:20 python3 ui/test_monitor.py` | **102 项通过**，EXIT=0 |
| `python3 ui/test_trainer_demo.py` | 89 项通过，EXIT=0 |

说明：这次接的是真实 `uavrgb_train`（`ui/trainer_native.py` 把 `uavrgb.train.v1` 转成 CLI 后 execv），不再依赖 DEMO。

## 2026-10-29 22:03 监控台真实训练封装 + 新训练器（best-checkpoint）联调

- 环境：GPU 模式（RTX 2080 Ti）；合成数据集（3 episode，train/val）。
- 链路：`ui/trainer_native.py`（`uavrgb.train.v1` → CLI）→ `build/check/uavrgb_train`（含 RunOwner + best-checkpoint）。

| 项 | 真实输出 |
| --- | --- |
| 命令 | `UAVRGB_TRAIN_BIN=build/check/uavrgb_train python3 ui/trainer_native.py --config cfg.json` |
| 退出码 | `rc=0` |
| 训练 | `完成：10 样本，0.5 s`，`dev acc=0.2000 macro_f1=0.0833` |
| 产物 | `ckpt.bin ckpt_best.bin config.json metrics.jsonl results.csv` |
| results.csv | 表头 + 1 行（epoch 1） |
| best 事件 | `{"event":"status","message":"best checkpoint: epoch 1 macro_f1=0.0833333333"}` |

- 说明：合成数据只有 1 个 epoch，best 必然等于末轮；该测试验证的是封装/目录/best 落盘链路，
  不是模型效果。

## 2026-10-29 22:15 C++/CUDA 静默失败修复回归

- 环境：GPU 模式（RTX 2080 Ti）；`build/check` 全新编译，0 warning。

| 场景 | 修复前 | 修复后（真实输出） |
| --- | --- | --- |
| `--class-weights 0,1,0,1 --batch 1` | 训练中途 `Σw=0` 中止 | `训练失败: --class-weights 给训练集存在的类 0 设了 0 权重…`，rc=1 |
| `results.csv` → `/dev/full`，`--resume` | exit 0，0 字节 | `训练失败: trainer: 写 results.csv 失败（磁盘满/IO 错误）`，rc=1 |
| `--lr 1e38` | exit 0，CSV 出现 `null`，坏模型成 best | `--lr 必须是 0<lr<=1 的有限数（当前 1e+38）`，rc=2 |
| 含 NaN 参数的 checkpoint | 静默加载 | `checkpoint: param[0]: 含非有限值` |
| `relu_forward/backward(NaN)` | 返回 0 | CPU/CUDA 都返回 NaN（新增 2 项断言） |
| `global_grad_norm` 含 NaN | CPU 1.0 / CUDA NaN | 两边都抛 `runtime_error` |

聚焦测试：`ctest -R 'test_nn_cuda|test_class_weights_train|test_trainer|test_overfit'`
→ 全过（90.86 s）。全量结果见下一条。

最终全量（2026-10-29 22:12，`bash tools/check.sh`）：**EXIT=0**，CTest **18/18** 95.56 s，
`test_monitor` 102、`test_trainer_demo` 89、`test_collect` 14、`test_split_manifest` 9、
teacher/scene_gen/gz_io 全过；`uavrgb_train` 仅 `sm_75`；编译无 warning。

## 2026-10-30 05:00 T2 数据闸门 / T3 端到端放行

- 环境：GPU 模式（RTX 2080 Ti）；`DISPLAY=:20`；4 实例并发仿真。
- 数据：`$DATA_ROOT/uav_rgb/t2-v3c-044240`，52 集 / 2080 步，40 步/集、`hold=1.0`。

| 项 | 真实输出 |
| --- | --- |
| 采集 | 52/52 集成功，0 碰撞步，17.9 min；safe 出生 11 集（train 6 / val 2 / test 3） |
| audit | 11 项全 PASS；`transition_lag` 164 过渡中位 44%（阈值 20%）；`label_recompute` 0/2080 不一致 |
| 打包 | `ds/dataset.uavr` 119,829,229 B（train 1560 / val 240 / test 280） |
| 训练 10 轮 | 294.9 s；dev acc 0.5417；`ckpt_best` = epoch 7（dev macro_f1 0.4973） |
| eval-only best（test） | acc 0.7286 / macro_f1 0.5859 / bal_acc 0.6807；recall `[1.000 0.504 0.278 0.941]` |
| 多数类先验（test） | acc 0.4464 / macro_f1 0.1543 / bal_acc 0.2500 |
| L2 `bash tools/check.sh` | EXIT=0，CTest 20/20，Python 自测全过 |
| 闭环冒烟（新权重 3 集，seed 23/25/36） | SR=0、3/3 撞柱；max_x 3.38/3.39/3.66；FORWARD 52 / LEFT 5 / RIGHT 7 / **SAFE 0**；p50 6.86 ms（warm 61） |

## 2026-10-30 06:00 审核修复回归

| 项 | 真实输出 |
| --- | --- |
| T1 当前 teacher 复跑（20 test seed，40 步） | 20/20 过线、0 碰撞；`label_recompute` 0/800；吞吐 1.52 步/s（525 s） |
| T2 重审（修复后 audit） | 11 项全 PASS；`class_share` 新增 split 内缺席检查后仍 PASS |
| T2 `traverse_rate --min-rate 0.9` | 41/41 task 集 100%（safe 出生 11 集自动剔除） |
| Python 自测 | teacher/scene_gen/test_spawn/test_audit_dataset/test_traverse_rate 全过 |

## 2026-11-21 单目局控配对闭环与 VLM 冻结帧验证

真实 RTX 2080 Ti（22,528 MiB）、3DGS CUDA 渲染和 Crazyflie 固件在环 `cf_sitl_v1:1bc8fedf:lib31`。选历史失败的 `sage3d_839992/ti_0/0` 与 `sage3d_841980/ts_0/0`。两条路线分别固定 73、67 步预算，四组各用对应任务完全一致的实际起飞位姿、种子 0、动作窗口 0.5 秒、目标半径 1 m 和显式 STOP。学生组均加载 11 月 17 日 G3 的同一三带池化 DAgger 最佳权重。名义起点、实际命令、二进制与场景指纹分别见 `tasks.json`、`run.log`、`inputs.sha256`。 [实验目录](/root/rivermind-data/uav_rgb/exp-paper-local-control-20261121-6IY4LE) [完整命令日志](/root/rivermind-data/uav_rgb/exp-paper-local-control-20261121-6IY4LE/run.log)

| 组别 | 自主成功 | 进圈 | 碰撞 | 异常 | 前进/总步 | 平均末距（m） | SPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 学生 + 真值 A* 局部子目标 | 0/2 | 0/2 | 0/2 | 0/2 | 0/140 | 4.136 | 0 |
| 学生 + 真值终点直线方位 | 0/2 | 0/2 | 0/2 | 0/2 | 0/140 | 4.166 | 0 |
| 黑屏学生 + 真值 A* 局部子目标 | 0/2 | 0/2 | 0/2 | 0/2 | 0/140 | 4.136 | 0 |
| 刹停教师 | 2/2 | 2/2 | 0/2 | 0/2 | 61/104 | 0.884 | 0.890 |

A* 实图和黑屏两组每步都是右转，终止均为预算耗尽。所有学生组合计 420 步，深度避障覆盖和显式 STOP 都为 0 次。教师终点距目标分别 0.777 m、0.990 m。四组墙钟分别 222.8、83.9、78.6、58.8 秒。首次启动因将 `--teacher-clearance braking` 放在公共参数中返回 `rc=2`，修正参数后实际运行 `rc=0`，21:17:01 完成。8 段 MP4 全部独立解码，共 2740 帧。 [机器汇总](/root/rivermind-data/uav_rgb/exp-paper-local-control-20261121-6IY4LE/comparison.json) [同路线视频对比](/root/rivermind-data/uav_rgb/exp-paper-local-control-20261121-6IY4LE/index.html)

**教师帧回放。** 对同一权重依次输入两条教师轨迹的相同 RGB 双帧、上一步真实执行动作和真实近目标标志，配对比较已记录的教师局部方位与重新计算的真值终点直线方位。104 帧中 70 帧方位桶变化，只有 1 帧的最高分动作变化。逐条是 `ti_0` 改方位 17/50、动作 0/50，`ts_0` 改方位 53/54、动作 1/54。首帧固定图像遍历 4 个上一动作和 9 个方位桶。两个首帧设上一动作为右转时均 9/9 继续右转，设为左转时均 9/9 继续左转，设为前进时均 8/9 继续前进。训练侧车中右转后的专家标签仍有相当数量的前进样本（R0 为 441/882，DAgger 为 615/1511）。两条路线的证据定位到学生自回馈转向循环。 [逐帧概率和输入](/root/rivermind-data/uav_rgb/exp-paper-local-control-20261121-6IY4LE/teacher_frame_replay.json) [训练标签转移](/root/rivermind-data/uav_rgb/exp-paper-local-control-20261121-6IY4LE/train_action_transitions.json)

**VLM 固定帧。** 使用原 UAV-PUR-4B、相同模型输入尺寸 288×192、最多 12 个新 token，每条提示重置历史。同一 `840865/tr_66_0/rgb_00020.png` 同时可见窗和沙发，导航点距离分别约 4.47 m 和 0.51 m。远窗原始输出为 `["C","F",0,"window"]`。两种沙发措辞均输出 `["L","F",0.0,"sofa"]`。旧解析把小数零整条回退为搜索，修复后用原始响应回放，恢复左侧方位和终点语义，近目标仍为 0。另用只见近处柜墙的第 40 帧，模型仍输出 `["C","F",0.0,"sofa"]`，表明最终目标可见性也会误判。冻结帧实验分别用时 92.88 秒、18.67 秒，首轮含 87.31 秒冷启动。 [原始输出与修复后回放](/root/rivermind-data/uav_rgb/exp-paper-local-control-20261121-6IY4LE/vlm_parse_replay.json)

这组样本用于定位局控与视觉语义问题。语言闭环的通过条件仍是同起点换目标后走向正确分岔并在相应实例前停止。当前权重首先需要通过有真值局部子目标的控制实验。

## 2026-11-23 上一动作 dropout 诊断训练与阶段 1 复测

训练沿用 11 月 17 日 R1 的 DAgger 数据、初始化 seed `20261117` 和全部原有训练超参数，仅加入训练期 `--prev-action-dropout 0.2`。25 epoch 完成于 GPU 0，用时 `208.9 s`，样本 `267,700`，吞吐 `1,281.4/s`。最佳权重为 epoch 3，dev macro-F1 `0.663187`，低于 dropout=0 控制 `0.667299`；末轮 macro-F1 `0.6185`。该训练保留了已知 RGB shift 与 depth 标签不同步的 `augment=all`，因此是诊断，不是论文结果。

在两条已有教师轨迹共 104 帧上，以相同双帧、bearing、near_goal 输入分别比较上一真实执行动作和 `SAFE_NEUTRAL`。受上一动作改变而翻转 argmax 的帧从 dropout=0 的 `81/104` 降为 dropout=0.2 的 `38/104`，按 104 帧加权的平均概率 L1 从 `0.7528` 降为 `0.3817`；专家动作匹配为 `69/104` 和 `68/104`。这表明动作输入敏感度下降，但没有说明闭环控制更可靠。

随后用新权重按原门禁配置在两个冻结路线串行运行三个学生臂。所有 arm 的场景、split、seed `0`、hold `0.5`、explicit STOP 和动作预算保持一致，结果如下。每臂 `n=2`，无 runner error。

| 学生臂 | SR | OSR | 碰撞 | STOP | NE (m) | nDTW | 行为 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 真值 A* 局部子目标 | 0/2 | 0/2 | 2/2 | 0/2 | 2.268 | 0.4244 | 两条路线均只输出 FORWARD_SLOW，第 24 步和第 8 步碰撞 |
| 真值终点直线方位 | 0/2 | 0/2 | 2/2 | 0/2 | 2.268 | 0.4244 | 与局部子目标臂动作序列相同 |
| 黑屏 + 真值 A* 局部子目标 | 0/2 | 0/2 | 2/2 | 0/2 | 2.268 | 0.4244 | 与可见图像两臂动作序列相同 |

旧 dropout=0 checkpoint 在对应三臂曾始终右转、没有前进且无碰撞。新 checkpoint 不再右转循环，但三个设置均退化成持续前进并碰撞，所以阶段 1 仍不放行。新实验目录保存 `teacher_frame_replay.json`、`gate-20261123/run.log`、逐集 trace、`vln_eval.json` 和六段 MP4。视频文件已生成，但本次环境没有 `ffprobe`，未独立解码校验。
