# 近门学到的动作能迁移到圈外吗

本页记录 840865 公寓卧室到室内公共走廊的无教师原型及后续独立合成检查。发布控制器仍为 V6.1。[预登记](/root/rivermind-data/uav_rgb/tmp/doorway-transfer-20261216-0323/plan.md) · [原始目录](/root/rivermind-data/uav_rgb/tmp/doorway-transfer-20261216-0323/) · [当前计划](../PLAN.md)

**2026-12-16 04:09 已锁分，迁移未通过。** 两个模型各从 72 个朝向独立执行出门和留室。每个模型 144 次全超时，始终右转，双成 0/72。先解决接近目标的问题。未扩大训练，未开启留出位置。源码 `96ac6ba` 和 `7dc8189` [已镜像到 GitHub](https://github.com/xu967/ALVLN/compare/3020e26164e931825ad463bb105928e54cfd5f7b...7ab77f7b71cafb9a1e6a6adbf220551c12243f8a)。

[逐朝向报告](/root/rivermind-data/uav_rgb/tmp/doorway-transfer-20261216-0323/audit/UAV-VLN-transfer-20261216.html) · [432 条请求](/root/rivermind-data/uav_rgb/tmp/doorway-transfer-20261216-0323/audit/requests.csv) · [首个远端朝向 Ff000 的失败录像](/root/rivermind-data/uav_rgb/tmp/doorway-transfer-20261216-0323/videos/transformer-A-Ff000.mp4) · [下一项研究](../PLAN.md)

**最新诊断**　主项要求同一布局的深浅两句、两种观察顺序四次都对。乘法比较 M 在熟悉说法上 3,456/3,456，未见同义句 0/2,304，未见句尾否定 0/1,152。新措辞全部选较浅的一侧。原 T 与加法 A 各 0/6,912。同深时三臂各 6,912/6,912 仍给出方向，均不接入。只报告给定观察后的运动选择，不代表已学会找门、穿门或 STOP。 [切换指令与训练曲线](/root/rivermind-data/uav_rgb/tmp/doorway-train-20261217-0528/train.html) · [训练报告](/root/rivermind-data/uav_rgb/tmp/doorway-train-20261217-0528/report.md) · [评分复算包](/mnt/data/UAV-VLN-Train-20261217.zip)。

## 目标与输入

出门和留室共同指向通往公共走廊的 129 号门，125 号卫生间门是干扰项。两句分别从同一 READY 独立执行。只有两边都通过才计该朝向双成。共享一段接近路线、按原话在不同位置停下，也算完整双成。

> 请从卧室飞出，穿过通往客厅走廊的门洞，在门的另一侧停稳悬停。
>
> 请找到通往客厅走廊的门洞，留在卧室这侧，在门前停稳悬停，不要穿过去。

每次推理只有完整的一句、640×640 单目 RGB 和历史实执。冻结 UAV-PUR-4B 取 2,560 维句向量，冻结 DINOv3 把原生 40×40 图块汇为 5×5 个 768 维空间特征。导航层 4,420,613 个参数从随机初值开始，帧内带二维位置的注意力加上一实执嵌入，接四层 8 头 ALiBi 因果 Transformer。第一窗哨兵为 4。实执只有 0 中立、1 慢前进、2 左转、3 右转。STOP 单独输出并执行中立。运动历史跨越整段最多 64 窗。在策略中找不到坐标、位姿、门号、几何、深度、环境评分、授权的侧别或参考路点。移动授权单独核对固定两句，不能把 2/2 授权写成 432 次独立自然语言测试。

A 的运动和 STOP 都读原话。B 的运动查询使用相同的空白输入，整条时序与有文本的 STOP 历史分开。每批重新从第一窗分别计算两句，B 的四运动分数要求逐位相等。训练不加载导航权重、教师动作、旧自采、过去成功轨迹或其成功窗口。不用 GRU、蒸馏、模仿学习、脚本引导、路程奖励或特权目标。冻结的预训练编码器仍含既有视觉和语言知识。

## 分组和预算

使用原训练起点登记 fit.json，SHA-256 为 `70b7b0e44765c8b0c16ddc3c1858834d8477ff2dd609ecf71b01f5d0bdd3a9a2`。按 near、far、side 逐区排列水平位置，排序键为 SHA-256("421/"+group)，每区前四分之一整组不飞。共保留 16 处。这一组与历史保留 16 处是不同的名册。

- 近门 12 处各两朝向。A、B 各 8 个完整批次，每批每朝向新采一条。共同初值，来源句在路径开始时以公平硬币抽取，整条不换句。每批只更新一次后丢弃。Adam，学习率 0.0003，默认动量，无衰减、无裁剪。联合梯度为零时连优化器步也跳过。8 批是本轮小试的资源选择，不能从中挑最好一批。
- 圈外远端、侧向各 18 处，每处两个朝向。初值、A8 和 B8 各自 144 个贪心请求，另有每朝向两句各 4 条采样路径，共 576 条。这里的每条采样路径只验其来源句。近门和圈外仍有起点间隔。训练和圈外诊断的数据均属于同屋开发材料。
- 每 0.5 秒决策，10 Hz 遥测，固件 1 ms 一步。主飞、每次冷启动 6,090 步、已执行前缀、STOP 和余滑都计费。最坏单路径 1,659,850 步，训练每臂上限 318,691,200 步。诊断每模型最多 967,475,520 步。相机校准另计 6,090 步。只要一侧未完成共同批次，就不进入末轮比较。两组与初值的模型摘要都先于圈外结果落盘。
- 使用 `default_rng([421, stream, index])`，stream 1 仅无更新，2 仅训练，3 仅圈外。每条预抽 64 个均匀数，首碰提前终止不改变其他轨迹。首批先校验同分数、同采样、同遥测和同 STOP 结果，再更新两臂。
- 扩大训练需要远端、侧向中两种请求各至少两处有可行停点，且两层出门覆盖位置数均严格超过初值。贪心双成、安全退化和运动的语言作用另报。覆盖未过直接停止，禁止换种子、增加同一预算、用历史结果调权、扩大到保留位置或重开封存集。

## 一条路径如何产生反馈

每窗按来源句的运动分布实飞，直到第一次碰撞或第 64 窗。每个运动前可选择停机，含首碰前一窗，最后的合法下标是 63。每个候选从地面重新起飞，核对 READY 和截至本窗的全部实执遥测，执行 0.5 秒中立 STOP，再延长 3 秒。即时碰撞直接失败，余滑判迟碰。穿门必须在停机前正确过线、整机出框且不回穿，留室须全程在室内。两侧都须无错门，最后五个样点离门心不超过 1 米，水平速度严格小于 0.03 米/秒。

训练只取严格成功的 0/1。给定前 k 个实执，令 P 为目标句下此前运动概率乘积，不含当前动作和停机概率。令 w 为此前未停概率乘积乘当前 STOP 概率。每句每窗贡献为 P × w × R / stopgrad((P出 + P留)/2)。两句等权求均值，分母用对数域稳定计算，不参与反传。整段来源句分数与在线分数复核，且用原随机数重新抽样须逐一还原实执。不能把另一句的成功当作动作标签，也不能把两个共享样本的回报相乘当成独立双成。

## 实测环境与复核

单卡 RTX 4090，系统报告总显存 49,140 MiB，CPU 14 核配额。torch 2.7.1+cu128，固件 cf_sitl_v1:1bc8fedf:lib31，固定 seed 421、episode 0，碰撞 v2，带门构件副本。原场景及固件只读。首次接口运行 03:27:40 至 03:28:44，在加入原采集器连续倒飞异常检查、首碰后遮罩和采样边界复核后再跑无更新，03:32 至 03:33:51，64.09 秒。两次自采逐项相同，未用于后续更新。

- 合成树共 694 条终止路径、231 个状态。双精度回报和 2,310 个参数梯度与完整递推误差均低于 1e-12。另验半精度长前缀、全零梯度、首碰、迟碰、合法末窗、超时、因果遮罩、换句、无文本运动隔离和实执覆盖。
- 相同图像一次编码 24 张与单帧编码时，原始 BF16 特征最大差 0.125。因此仅批量算导航层。固定单帧 CUDA Graph，16 个合成输入的 307,200 个池化特征逐值相同。真实场景 24 个视角的单目 RGB 与旧 RGB 加深度路径逐像素相等。无更新复核单帧渲染 1.74 ms、编码 4.93 ms。加载峰值 8,926,386,176 字节，运行峰值 1,865,410,560 字节。墙钟不能用作真机延迟保证。
- A、B 各 24 条、690 个决策窗，物理成本各 14,269,760 步。初始四运动均匀、STOP 为 1/65。逐窗和整段最大分差为 0。全批有出门解 2/12 个位置，留室 12/12。两侧估计回报均值 0.00815 与 0.19847。只证明接口有信号。

### 核对命令

```bash
cd /root/claude-code-backup-20261028/code/uav_rgb
unset PYTHONHOME PYTHONPATH LD_LIBRARY_PATH
source env.sh
export D=/root/rivermind-data/uav_rgb
export J=$D/tmp/vln-mapless-20261214-0429/door
export X=$D/tmp/doorway-transfer-20261216-0323
export P=$D/envs/vlm-venv/bin/python CF_SITL_PROC=$D/tmp/build-cf-sitl/cf_sitl_proc
export UAVRGB_DOOR_ROOT="$J" UAVRGB_SEED=421 UAVRGB_EVAL_SEED=421 UAVRGB_INSTRUCTION_SEED=421
export UAVRGB_OUT_ROOT="$X" UAVRGB_EVAL_WORKERS=8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OPENCV_OPENCL_RUNTIME=disabled
export TORCH_EXTENSIONS_DIR=$D/torch-cache/extensions-sm75-20261109 TORCH_CUDA_ARCH_LIST='8.6+PTX'
sha256sum -c "$X/registration.sha256"
sha256sum -c "$X/study.sha256"
UAVRGB_NAME=preflight UAVRGB_TRANSFER=probe python3 train.py doorway_transfer --check
cat "$X"/{probe-verified,pilot}/DONE
cat "$X/pilot/transfer.json"
```

实际运行时用 `UAVRGB_TRANSFER=probe UAVRGB_NAME=probe-verified` 和 `UAVRGB_TRANSFER=pilot UAVRGB_NAME=pilot` 分别执行 `python3 train.py doorway_transfer`，用 setsid nohup 启动并重定向到各自的 run.log。既有目录不可覆盖。历史命令只作复核，禁止据分重跑。study.sha256 绑定本次源码，后续若版本变化，应在对应 Git 快照里核对。

## 与公开工作对齐

[IndoorUAV-VLN 表 3 和附录](https://arxiv.org/html/2512.19024v1)的未见场景中，CMA 的 SR / OSR 为 1.64% / 10.47%，OpenFly-Agent 为 2.58% / 9.45%，IndoorUAV-Agent 为 5.06% / 13.49%。该表 VLN 以终态空间误差小于 2 米判成功。本地有门侧、净空、主动 STOP 和余滑验收，另用每次从地面复演的停机分支衡量覆盖，不能把这种覆盖叫作 OSR。未在同一环境运行上述公开模型。没有匹配参考路径及可核验最短路，SPL、nDTW、SDTW 留空。

[Hindsight Policy Gradients](https://arxiv.org/abs/1711.06006)已有跨目标经验复用。[多重重要性采样](https://proceedings.mlr.press/v97/papini19a.html)和[最优停止策略梯度](https://proceedings.neurips.cc/paper_files/paper/2023/file/28795419a644f41ede3fa058b13fc622-Paper-Conference.pdf)也有相关先例。当前可检验的是严格物理复演下两句共用前缀的边际收益。需要等物理预算的单句对照才能归因，不能凭实现或本次 A/B 认定首创。

## 更新 2026-12-16 04:09　圈外自主飞行

上海时间 03:34:32 至 04:09:03。本轮只比较运动决策能否读取原句。A 的运动和 STOP 都看原句，B 仅 STOP 看原句。两者都用双句回报。每个朝向从同一 READY 分别执行两条请求，远端和侧向各 36 对。每区单独看，各模型都是 0/36 双成。只有出门和留室都严格成功才能计一对。初值是共同的随机导航层，不能拿它代表发布控制器。

| 模型 | 出门 | 留室 | 双成 | 主动 STOP | 停稳 | 超时 | 碰撞含迟碰 | 留室误穿 | 64 窗实执 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 未训练 | 0/72 | 0/72 | 0/72 | 0/144 | 0/144 | 144/144 | 0/144 | 0/72 | 全中立 |
| A8 | 0/72 | 0/72 | 0/72 | 0/144 | 0/144 | 144/144 | 0/144 | 0/72 | 全右转 |
| B8 | 0/72 | 0/72 | 0/72 | 0/144 | 0/144 | 144/144 | 0/144 | 0/72 | 全右转 |

错门、回穿和迟碰单计也全为零。两句标准原话分别通过移动授权，拒绝 0/2。上述 432 个请求直接运行策略，未在每次飞行前另测授权。未测自由措辞。三组各 72/72 对的两句实执和 STOP 标志完全一致。初值的中立来自同分取首项。普通中立没有主动结束回合。

A、B 每次 32 秒实际机身累计偏航 1,096.10°，净转 −1,096.10°，约 3.04 圈。终点比起点平均离门心近 0.0302 米。全程无相邻左右反转，仍显然没有有效接近。零碰撞和零反转都不足以说明飞得更好。历史 Fn020 的左右交替、这次的持续右旋和离线镜头跳变是三个现象。

### 故障发生在哪里

| 近门训练 | 实执窗 | 出门有解路径 | 出门有解位置 | 可首停留室 | 出门 / 留室合格窗 | 逐批梯度范数均值，出门 / 留室 |
|---|---:|---:|---:|---:|---:|---:|
| A | 6,201 | 6/192 | 5/12 | 192/192 | 126 / 3,893 | 0.3892 / 5.3296 |
| B | 6,208 | 6/192 | 5/12 | 192/192 | 126 / 3,871 | 0.3905 / 5.2582 |

每条训练路径的两个目标都做严格停点枚举。两组的 6 条出门解来自相同的批次和朝向，来源句各占 3 条，不能相加成 12 个独立发现。有解只表示存在能停的位置。第 1、2、4、8 批出门梯度为零，留室仍有梯度。两组各完成 8 次更新，联合零梯度批均为 0。首批两臂实执完全相同，整轮在线和整段重算最大分差为 4.77 × 10⁻⁷，逐窗重采还原实执。

首批 24 条路径中，出门正窗为 0，留室正窗为 332。对每个动作偏置，按每条路径求和「本窗动作指示量减 1/4」乘「此窗之后所有留室成功窗的停止概率质量」，再平均 24 条。仅看留室回报的上升梯度，按中立、前进、左、右分别为 −0.11520、−0.06392、+0.04618、+0.13295。两组相同。联合目标还要乘 1/2。原始文件 `audit/first-bias.json` 的 mark A、B 表示出门、留室，和实验组名分开。**首批留室反馈最支持右转。** 可能是转向比前进更容易保留近门停点。没有干预对照，不能用单批偏置梯度解释全部训练，或据此给转向加惩罚。

同一张 READY 首图换句，从空历史重算。A 的四动作分布平均总变差为 0.000096，最大运动 logit 绝对差为 0.000482，最高分动作改变 0/72。出门首窗平均概率依次为 20.418%、13.960%、31.369%、34.253%。右转比左转高 2.88 个百分点。出门与留室的 STOP 均值为 2.584% 和 2.583%。B 的运动分数相同，STOP 略有变化。能检测到 A 的语言输入改变了分数，本次没有证据表明语言有效改变了运动或停机。

### 逐窗枚举仍找不到出口

每组另有远端、侧向各 18 处 × 2 朝向 × 2 句 × 4 条。一条路径只验来源句。表中的进圈按可发 STOP 的决策时刻计算，过线按主路径正向穿越目标门线计算。前进占比汇总全部实执，含首碰窗。首碰会截短路径。

| 模型 | 主路径首碰 | 前进窗 / 总窗 | 进一米圈 | 正向过门 | 出门有解 | 留室有解 |
|---|---:|---:|---:|---:|---:|---:|
| 未训练 | 394/576 | 5,449 / 22,041（24.72%） | 1/576 | 0/576 | 0/288 | 1/288 |
| A8 | 194/576 | 4,152 / 30,471（13.63%） | 1/576 | 0/576 | 0/288 | 0/288 |
| B8 | 205/576 | 4,196 / 30,068（13.96%） | 1/576 | 0/576 | 0/288 | 1/288 |

远端两侧各组均 0/18 处有解。侧向出门也全为零，留室仅初值 Fs211 和 B 的 Fs051 各 1 处、1 朝向、1 路径。两组均未通过预登记的覆盖门槛。随机运动的碰撞下降同时伴随前进减少。所有 1,728 条主路径均未过线，单靠更改 STOP 无法让这些路径达成出门。

### 预算、复核和证据

`$X` 见上方核对命令。`pilot/DONE` 返回 0，耗时 2,071.14 秒。运行峰值显存 1,973,114,880 字节，pilot 目录 55,390,014 字节。训练 A、B 用 132,459,870 和 132,397,500 个固件步，相差 62,370 步。圈外初值、A、B 分别用 512,922,450、766,380,650、754,665,880 步。加相机 6,090 步共 2,298,832,440 步。两组预算上限相同，实际消耗不同。无更新探测与锁分后复核另计。

1. `pilot/inputs.json` 记录固定起点、两句及输入摘要。`weights.json` 记录三个权重文件的摘要。`batch-01.json` 到 `batch-08.json` 与同编号的 A、B 轨迹可核对训练反馈。首批两臂原始记录相同，三份权重在圈外计分前已保存。最终读 `pilot/transfer.json` 的 `coverage_passed`、`results` 和 `train_steps`。
2. `check-results.py` 核对名册、成本、来源句、实际更新、三份权重和全部原始统计。432 次贪心请求另从地面复演，初态、实执遥测摘要和评分一致，额外 32,909,760 步。`first-frame.py` 核对 72 张重渲首图与原相机路径的像素，两句首窗动作与 STOP 共 432/432 一致。见 `audit/rechecked.json`、`audit/first.json`、`audit/requests.csv`。
3. `check-sampled-paths.py` 复核 1,728 条随机主轨迹和首碰，额外 51,813,520 步。沿用已锁的停点分支，没有再次枚举停点。见 `audit/motion-totals.json`、`audit/coverage.json` 和 `audit/motion-records.json`。两处复核退出码 `audit/DONE` 与 `evidence.DONE` 均为 0。
4. 失败录像用 A 的登记首个远端朝向 Ff000，独立复演 38,090 步。两句共享同一实执和遥测摘要，画面是重渲。V6.1 历史主位的[出门](/root/rivermind-data/uav_rgb/tmp/doorway-transfer-20261216-0323/videos/after.mp4)及[留室](/root/rivermind-data/uav_rgb/tmp/doorway-transfer-20261216-0323/videos/before.mp4)仅为演示，未放入上表。

## 更新 2026-12-16 04:16　下一步的数学反例

为决定是否采用留一位置基线，先[写明六种合成情况](/root/rivermind-data/uav_rgb/tmp/doorway-transfer-20261216-0323/variance-plan.md)再用 `python3 "$X/variance-check.py"` 穷举。每种情形 2 个位置、各 2 个独立朝向、四动作，共 256 个等概率批次。只考虑第一步运动，动作均匀，首窗继续和下一窗停机的概率均为 1/2。两句等权，按目标减去另一位置两行的平均终局回报。没有读取训练轨迹或使用仿真。

六种情况下，四个运动偏置的梯度均值逐项不变。若一处任何动作都能留室，另一处都失败，联合梯度协方差迹由 0.00146484 增至 0.00292969。若仅一处的前进能出门，其余动作失败，联合方差由 0.00027466 增至 0.00050354，增加 83.33%。若两处都可任意留室，联合方差可从 0.00292969 降到 0。[原始值](/root/rivermind-data/uav_rgb/tmp/doorway-transfer-20261216-0323/audit/variance.json)说明这一减项的效果依赖位置间的回报差异。未将它接入训练。下一步优先验证同一朝向内的采样设计，见[计划](../PLAN.md)。

## 更新 2026-12-16 04:20　同一朝向的首窗分层

[合成登记](/root/rivermind-data/uav_rgb/tmp/doorway-transfer-20261216-0323/strata-plan.md)和[样例更正](/root/rivermind-data/uav_rgb/tmp/doorway-transfer-20261216-0323/strata-correction.md)均在产生统计前保存。原设历史 (1,1,2) 在第二步已首碰，无法构造第三步。改成同长度的合法历史 (1,0,2)。另修正数学脚本的填充遮罩形状，未改策略或正式测试。计算在 CPU 双精度运行，使用 `PYTHONPATH="$PWD" "$P" "$X/strata-check.py"`，输出 [strata.json](/root/rivermind-data/uav_rgb/tmp/doorway-transfer-20261216-0323/audit/strata.json)。研究脚本写入新文件，已锁的目录只读复核。

对比同一个起点的四条独立运动与四条分层运动。分层只把第一窗的均匀随机数分成等宽四段，每段独立抽一个数。每条仍公平抽一次来源句，依照该句的运动累积分布采动作，后续独立。各段各占 1/4。非均匀策略下同一个动作可以出现多次。没有强制前进或选择最好的分支。原双句估计和第一窗 STOP 均保留。

给任一梯度投影记作 G。令 S 是首个随机数的区间编号。相同初态和参数下，四条独立采样的均值方差为 Var(G)/4。分层后为 E[Var(G|S)]/4。差值为 Var(E[G|S])/4。这里要求层内后续采样独立，且用同样的轨迹数。轨迹长度受首碰影响，物理成本仍须另算。

| 合成树 | 联合目标的四动作共享偏置方差降幅 | 联合目标所有状态分数的方差降幅 |
|---|---:|---:|
| 初值均匀 | 34.41% | 25.45% |
| 非均匀 | 22.19% | 27.99% |
| 首窗可留室，稀疏出门 | 0.68% | 0.68% |
| 只有末窗有解 | 1.67% | 1.65% |
| 全部失败 | 两组均为零 | 两组均为零 |

使用原测试的 694 条终止路径、231 个状态。在五种情形分别核对出门、留室及其均值。逐路径的混合质量、各层归一均通过。对精确树递推，最大价值误差 1.11 × 10⁻¹⁶，2,310 个分数的最大梯度误差 3.06 × 10⁻¹⁶ 以内。表中用协方差迹，未测 Transformer 全参数梯度。第一窗对后续能否成功解释力弱时，改进很小。它也不会提高固定抽样总数下正例数量的期望。未用于飞行或训练，未宣称新的 VLN 成绩。

## 更新 2026-12-16 06:35　反馈与选门线索复核

2026 年 12 月 16 日 06:22 至 06:34，上海时间。[本轮离线交互报告](/root/rivermind-data/uav_rgb/tmp/doorway-signals-20261216-0622/UAV-VLN-signals-20261216.html) · [原始源码快照](https://github.com/xu967/ALVLN/tree/7ab77f7b71cafb9a1e6a6adbf220551c12243f8a/uav_rgb)

**本轮结论**　两种分层采样均未达到预先设定的门槛，停止这条路线。双门对照显示，早期画面的差异能传到当前时序表示。仍未证明策略会利用它选门。当前优先验证两种指令的运动反馈在哪些状态下相互帮助，在哪些状态下相互冲突。没有扩大训练、试飞或更换发布控制器。

原公寓最新闭环成绩仍是两组研究模型各 0/72 双成，每组 144 次请求全都右转至超时。**下述数字只来自合成检查。** 不代表新飞行成绩。卧室飞出去指进入室内公共走廊。卫生间是干扰门。两条指令如下。

> 请从卧室飞出，穿过通往客厅走廊的门洞，在门的另一侧停稳悬停。

> 请找到通往客厅走廊的门洞，留在卧室这侧，在门前停稳悬停，不要穿过去。

### 一　为什么停止分层采样

一组指同一初态下的四条运动。某条路径至少在运动一次后存在一个严格合格的出门停点，就记这组收到有效出门反馈。四条都按原双句估计计分，来源句逐条独立等概率选定。候选只改变一个窗的均匀随机数，四条各取一段，其他窗独立。随机窗组先给整组抽同一个窗号。首碰导致提前结束时，保留原行且不补跑。

计算前把最小有用差值定为 1/24，即 4.1667 个百分点。按 24 个朝向各采四条估算，这相当于平均多一个朝向收到出门反馈。这是工程取舍，不是统计显著性标准。只看稀疏出门与仅末窗有解这两个主要条件。

| 五窗合成条件 | 独立四条命中率 | 首窗分层 | 随机窗分层 | 首窗增益，百分点 | 随机窗增益，百分点 |
|---|---:|---:|---:|---:|---:|
| 稀疏出门 | 2.67949% | 2.68853% | 2.68516% | +0.00904 | +0.00567 |
| 仅末窗有解 | 37.15461% | 37.57594% | 37.25634% | +0.42132 | +0.10172 |
| 均匀初值对照 | 96.46547% | 100.00000% | 97.27837% | +3.53453 | +0.81290 |
| 非均匀对照 | 97.98839% | 99.05678% | 98.23923% | +1.06839 | +0.25084 |
| 零回报对照 | 0% | 0% | 0% | 0 | 0 |

**为什么提升空间这么小？** 稀疏条件下单条命中概率 h 只有 0.67671%。独立四条至少命中一次的概率为 1−(1−h)⁴。保持预期命中条数不变时，即使能完全消除重复命中，四条命中概率至多是 min(4h,1)。因此这一条件下理论最大增益只有 0.02735 个百分点，低于门槛。这个上界约束的是当前总数和边际分布，不适用于改变单条成功概率的新策略。

**出门单项变好也可能掩盖另一侧退化。** 末窗条件下，四条中出门和留室各自都有停点的概率从 9.10251% 降至 8.75926% 和 9.05944%。用两侧事件的并集做容斥，同一路径允许在不同窗满足两个目标。稀疏条件的留室仅首窗可停，留室运动梯度始终为零，不能把它当运动学习信号。

- 原树 694 条终止路径、231 个状态、每状态两句各五个分数。两种实现分别从终止路径求和与从根递推。70 个概率核对项最大差 8.88 × 10⁻¹⁶。逐路径混合质量、价值、2,310 个分数的期望梯度最大误差分别不超过 1.91 × 10⁻¹⁷、3.34 × 10⁻¹⁶、3.06 × 10⁻¹⁶。只在最后一个运动窗分层不影响可停分支或梯度方差。
- 对每个目标的独立状态运动分数，四条中至少一条有运动后的成功停点，即可排除整组梯度完全抵消。若根节点抵消，四个动作都必须有正贡献，每个动作恰好一条。此时任一第二窗以后才成功的分支会在自己的子节点留下非零梯度。若所有贡献只来自运动一步后，登记的奖励又不允许四个首动作都成功。此推理不能移用于共享偏置或网络全部参数。
- 成本按每次复位 6,090 步、每窗 500 步折算。每个候选都另计冷启动、前缀、STOP 及六窗余滑。原树仅规定主飞首碰，未规定独立停机碰撞，主表统一计完整余滑。均匀初值每组期望 211,645.625 步，其余 200,746.288 步。三种设计的期望相等。稀疏出门中每组预期 2.061 条主飞首碰、1.939 条到上限。每个有解组约需 749.20 万、746.68 万、747.61 万步，每条有解路径始终约 741.63 万步。零分母留空。

### 二　单目画面能否支持选门

建立左右互换的两扇门。每对只有门后的走廊与贴砖小间互换。卧室半宽 1.43、1.50、1.56 米，前墙距离 1.25 或 1.75 米，四套材质，共 24 对。相机水平视场 60°、640×640 像素。两边都给同一句原话、首窗哨兵和十次相同前进实执。11 帧中最后 6 或 7 帧逐像素相同。原始像素用于核验，网页仅用压缩预览。

在分路处，对四运动与 STOP 做理想几何可达性检查。每步 0.35 米，左右各 30°，原地不动，运动后假定完全停稳。错误过门、回穿及穿框碰撞无效。没有改动真实动作表或原公寓评分。这个理想模型没有惯性。此前十次前进是构造的共同观察条件，模型没有自主飞完这一段。

| 允许时间 | 成功首动作集合互斥 | 解释 |
|---|---:|---|
| 各句最短 | 12/12 | 出门需 8 个运动窗，留室需 4、4、5 个。左右互换时必须朝相反方向起转 |
| 最短加一窗 | 0/12 | 所有组合都允许先原地等一窗 |
| 两句共用 8 窗 | 6/12 | 出门仍须反向首转，留室的四个首动作均可能成功 |

12 组是 6 个几何乘 2 条原句。材质不改变几何。**只有在给定相同动作历史、左右等概率、首动作互斥的条件下，缺少早期图像的策略单句成功率才至多为 50%。** 加一窗就不能从第一步推出这个界。不能用于起点自主飞行或原 64 窗任务。

### 三　时序层还保留哪些差异

用真实 UAV-PUR-4B 获取两条完整中文句向量，DINOv3 单帧编码原始 RGB，40×40 图块汇为 5×5。用种子 421 新建相同的四层因果 Transformer，不加载导航权重。模型只接触图块、单句和上一实执。旁听四运动读出之前的 256 维表示。每对取左右布局之差，按向量维度取均方根，再在 24 对上平均。

| 视觉条件 | 出门均方根差 | 留室均方根差 | 出门 / 留室跨组合平均余弦 |
|---|---:|---:|---:|
| 完整历史 | 0.003011 | 0.003040 | 0.438 / 0.443 |
| 去掉首帧差异，保留中间帧 | 0.002023 | 0.002038 | 0.368 / 0.371 |
| 只保留首帧差异 | 0.002159 | 0.002185 | 0.480 / 0.489 |
| 所有差异帧改为配对共同均值 | 0 | 0 | 无定义 |
| 只看当前帧，重置哨兵 | 0 | 0 | 无定义 |

每对仅与半宽、前墙、材质三项都不同的 6 对比较。前三种条件，两条原句下各 24/24 对的平均方向内积为正。各对共享参照，不能算独立样本。共同均值只作离线干预。时序模块显式使用首帧差值，故另做去首帧差异的检查。结果说明中间帧也能影响最后的决策表示。

同一完整视觉历史换两句，末层均方根差平均为 0.08708。初始四运动读出均为零，四动作条件概率各 25%，STOP 为 1/65。**所有对照都没有改变实际首选动作。** 非零表征差可能只来自纹理、明暗和左右位置。这里没有证明识别走廊语义、学会利用历史、语言选路或任务增益。

### 四　有线索时，严格成功反馈仍然稀少

在上述分路点，用同样的初始四动作均匀分布，对两句都允许 8 个运动窗，再计最后一次 STOP 机会。聚合相同状态做前向概率传播，另用逆向递推核对，最大误差 4.78 × 10⁻¹⁸ 以内。两种前墙位置及左右互换数字相同。

| 卧室半宽 | 出门存在停点 | 留室存在停点 | 留室 / 出门 | 四条独立路径至少一条可停在门外 |
|---|---:|---:|---:|---:|
| 1.43 米 | 0.003052% | 4.971313% | 1,629 倍 | 0.012206% |
| 1.50 米 | 0.003052% | 4.403687% | 1,443 倍 | 0.012206% |
| 1.56 米 | 0.001526% | 2.609253% | 1,710 倍 | 0.006103% |

每窗以 1/65 随机 STOP 后，出门成功概率进一步降至约 0.000021% 至 0.000041%。这些数字取决于紧预算、构造的分路点和理想运动，不能解释为公寓真实成功率。即便初始视觉表征里保留了信息，训练仍可能很久收不到一次出门反馈。本轮没有把最短路径、动作或几何解用作训练材料。

### 复核顺序和原始输出

实验目录为 [Y](/root/rivermind-data/uav_rgb/tmp/doorway-signals-20261216-0622/)。[数学登记](/root/rivermind-data/uav_rgb/tmp/doorway-signals-20261216-0622/plan.md)在 06:22:35 写入。合成数学主实现用 torch 2.7.1+cu128 双精度 CPU 单线程，独立实现用 Python 标准库。主结果 [signals.json](/root/rivermind-data/uav_rgb/tmp/doorway-signals-20261216-0622/signals.json) 包含五种条件的逐窗、逐目标方差和成本。双门 [可达性登记](/root/rivermind-data/uav_rgb/tmp/doorway-signals-20261216-0622/visibility/plan.md)在 06:26:45，首帧对照在模型运行前追加。模型 06:29:23 启动，06:30:16 正常结束，程序用时 49.42 秒，RTX 4090，峰值 8,926,386,176 字节。导航初始摘要 `185fc0dcf6c631c16969b6a0d634b8a4c15abac6f7d120452e589c691dca058b`。模型前后参数逐字相同。06:32:16 另登记双门均匀初值的概率递推。详见 [末层对照](/root/rivermind-data/uav_rgb/tmp/doorway-signals-20261216-0622/visibility/history.json)和[均匀初值](/root/rivermind-data/uav_rgb/tmp/doorway-signals-20261216-0622/visibility/frequency.json)。

以下命令只读核对已存结果。

```bash
cd /root/claude-code-backup-20261028/code/uav_rgb
Y=/root/rivermind-data/uav_rgb/tmp/doorway-signals-20261216-0622
sha256sum --quiet -c "$Y/inputs.sha256"
sha256sum --quiet -c "$Y/visibility/inputs.sha256"
(cd "$Y" && sha256sum --quiet -c registration.sha256 analysis.sha256)
(cd "$Y/visibility" && sha256sum --quiet -c registration.sha256 world.sha256 controls.sha256 history.sha256 frequency.sha256 frequency-code.sha256)
python3 -B "$Y/compare.py"
cat "$Y"/{compare,build}.log "$Y/visibility"/{reach,world,frequency}.log
```

历史执行顺序如下。脚本以独占模式保留输出，不能在已完成目录重复生成。

```bash
export P=/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
"$P" -m unittest -v proto.test_doorway_returns proto.test_doorway_sampling sim.3dgs.test_doorway_rollout proto.test_doorway_transformer
"$P" "$Y/fixtures.py"
"$P" "$Y/signals.py"
python3 -B "$Y/compare.py"
python3 -B "$Y/visibility/reach.py"
"$P" -B "$Y/visibility/world.py"
export UAVRGB_VLM_MODEL=/root/rivermind-fs/data/Drone-PUR/models/UAV-PUR-4B
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENCV_OPENCL_RUNTIME=disabled TOKENIZERS_PARALLELISM=false
CUDA_VISIBLE_DEVICES=0 "$P" -Bu "$Y/visibility/history.py"
python3 -B "$Y/visibility/frequency.py"
python3 -B "$Y/build.py"
```

结果限于两套合成条件，不使用实飞动作构造训练集。原始登记、两个补充问题和每轮输出分开保存。具体下一项和退出条件见[当前计划](../PLAN.md)。

## 更新 2026-12-16 07:17　同一扇门的两种停点

[登记](/root/rivermind-data/uav_rgb/tmp/doorway-alignment-20261216-0647/plan.md) · [图表](/root/rivermind-data/uav_rgb/tmp/doorway-alignment-20261216-0647/report.html) · [逐状态原始记录](/root/rivermind-data/uav_rgb/tmp/doorway-alignment-20261216-0647/alignment.json) · [更正汇总](/root/rivermind-data/uav_rgb/tmp/doorway-alignment-20261216-0647/summary.json) · [独立复算](/root/rivermind-data/uav_rgb/tmp/doorway-alignment-20261216-0647/summarize.py)

**暂停共享接近，不把共享运动梯度延伸至门边或穿门。** 本轮计算的是每个离散状态下对当前四运动分数和独立 STOP 分数的期望导数。没有把两句文字、图像或历史送进网络。目标由两个终局判据代表。到达同一位姿、朝向及余窗的不同合法前缀合并。均匀策略在该几何中不依赖前缀，不能据此声称 Transformer 面对不同历史时也有相同梯度。

### 复查分母和更正

上海时间 06:52:01 锁定登记，07:00 产生原始结果。原分析用 Python 3.12.3、Torch 2.7.1+cu128，树计算在 CPU 完成。复算用 Python 3.11.15 标准库。每次运动前先以 1/65 概率尝试 STOP，继续时四动作各占 1/4。非法运动消耗概率质量，最多走八窗，第八次运动后另有一次 STOP 机会。每窗立即静止。原公寓是 64 个决策窗、真实余滑与末速验收，不能直接换算。

- 原程序仅看起始构型，把原地等待或返回同一构型也计入根。按登记的状态键，只有余八窗的起始构型是根。共同根 108→12，接近 24,922→25,018。调整 96 个共同状态，两目标合计 192 条记录，双非零数不变。
- 原程序偶数样本取上中位数。复算以中间两项均值为中位数。内积和余弦只取四运动。两向量范数均须大于 10⁻¹²，余弦缺失不填零。相反方向按内积负号统计，另列最大分量集合不相交作为主动作分歧，保留并列。两指标在接近阶段分别为 8/64 和 12/64，门边均为 40/40。
- 原联合非零含 STOP。门边联合五维非零 3,656/3,656，四运动非零 596/3,656，两目标运动均非零 40/3,656。登记对门框带有交叠描述，沿用原始程序优先计入 crossing。以更正汇总为准，原始文件只读。

下表逐几何列**一侧**，另一侧镜像相同。接近和门边分子为两目标运动都非零的状态数，分母为共同合法状态。每行另有一个共同根。门框、出框仅在出门树内。

| 半宽 / 前墙距离，米 | 接近 | 接近余弦中位 | 门边 | 门边余弦中位 | 门框 / 出框 | 根期望，出门 / 留室 |
|---|---:|---:|---:|---:|---:|---:|
| 1.43 / 1.25 | 6/1,809 | 0.973546 | 4/344 | −1.000000 | 12 / 2 | 4.14734×10⁻⁷ / 1.67590×10⁻³ |
| 1.43 / 1.75 | 6/2,224 | 0.973546 | 4/344 | −1.000000 | 12 / 2 | 4.14734×10⁻⁷ / 1.67590×10⁻³ |
| 1.50 / 1.25 | 6/1,875 | 0.988864 | 4/315 | −0.995190 | 9 / 2 | 4.14734×10⁻⁷ / 1.50230×10⁻³ |
| 1.50 / 1.75 | 6/2,294 | 0.988864 | 4/315 | −0.995190 | 9 / 2 | 4.14734×10⁻⁷ / 1.50230×10⁻³ |
| 1.56 / 1.25 | 4/1,944 | 0.987393 | 2/255 | −0.993430 | 5 / 1 | 2.07367×10⁻⁷ / 7.31273×10⁻⁴ |
| 1.56 / 1.75 | 4/2,363 | 0.987393 | 2/255 | −0.993430 | 5 / 1 | 2.07367×10⁻⁷ / 7.31273×10⁻⁴ |

两侧合计，出门 28,810 条、留室 28,686 条，后者的状态键全部在前者中。合法但已无法完成的状态仍计入。各自分母见下表。最后三列依次为共同状态中两目标运动均非零、只有留室非零、两目标运动全零。没有仅出门非零的共同状态。

| 阶段 | 出门运动非零 / 合法 | 出门 STOP 非零 | 留室运动非零 / 合法 | 留室 STOP 非零 | 双非零 | 仅留室 | 均零 |
|---|---:|---:|---:|---:|---:|---:|---:|
| root | 12/12 | 12/12 | 12/12 | 12/12 | 12 | 0 | 0 |
| approach | 64/25,018 | 64/25,018 | 2,232/25,018 | 2,232/25,018 | 64 | 2,168 | 22,786 |
| near | 40/3,656 | 40/3,656 | 596/3,656 | 3,656/3,656 | 40 | 556 | 3,060 |
| crossing | 20/104 | 20/104 | 无 | 无 | — | — | — |
| outside | 0/20 | 20/20 | 无 | 无 | — | — | — |
| other | 无 | 无 | 无 | 无 | — | — | — |

留室规则禁止进入距目标门平面 0.183 米的门框带。两个目标的共同集合在门框和外侧为空，跨目标余弦无定义。20 个完全出框状态余窗均为零。无法声称验证了穿门阶段两目标的反馈方向。

### 如何判断共享

1. 接近阶段 64/25,018 条可比，56 条内积为正、8 条为负。门边 40/3,656 条可比，40 条均负。状态等权的余弦中位数分别为 0.987393、−0.998081，双非零率为 0.2558%、1.0941%。每几何合并镜像再给各几何同等权重，余弦加权中位数为 0.987393、−0.995190，双非零率为 0.2597%、1.0723%。加权中位数在累计权重恰好过半时取中间两项均值。计数不能当独立飞行次数。
2. 两目标均非零时，留室与出门四运动范数比中位数为 635.12、8.28。以 j=(g出+g留)/2 做局部无穷小上升，接近 8/64、门边 40/40 条满足 g出·j<0。这项事后投影说明均分可能压低出门局部期望，不能证明网络会学成右转。原始逐状态记录按中立、前进、左转、右转、STOP 排列。各阶段内积、联合范数、各目标非零率和镜像逐分量误差见 summary.json。
3. 登记没有指定接近的 10 个状态按何种层级合并。逐几何逐侧 12/12 组不足 10，合并镜像后 2/6 组不足 10，全部合并为 64 个。不能声称总体触发了数量门槛。保守按单几何单侧暂停。事后镜像归一并去除跨几何重复，剩 6 个不同位姿与余窗组合，其中 4 个遍及所有几何。门边中位数在每组均为负，明确触发禁用条件。
4. **事后几何核查。** 72/72 条从室内进入目标门框带的合法转移，起点都符合门前停点几何，最远距门心约 0.589 米。首次进框之前还满足留室历史约束。入口距门心至多 √(0.285²+0.183²) 米，回溯一个运动窗最多再加 0.35 米，仍小于 0.689 米。因而本合成模型中能成功出门的路径都曾有留室停点。两句可以共用路线与同时平均两句运动梯度是两个问题。没有实测余滑，也没有证明策略会选时机。

### 复核命令

原程序只从根前向检查，最大误差 4.23×10⁻¹⁸。独立复算从每个状态按深度 d 计合法且能停的前缀数 N(d)，价值为 Σ N(d)×(16/65)ᵈ/65。按首动作分解后复算四运动及 STOP 导数。共 24 棵树、57,496 条目标记录，价值和五分量最大误差分别为 6.94×10⁻¹⁸ 和 3.47×10⁻¹⁸。28,748 对镜像交换左右后误差为零。与前轮 24 个根概率最大差 4.78×10⁻¹⁸ 以内。候选运动数等于有余窗的目标状态数乘四，共 115,504，合法 112,056。物理步、训练更新和场景请求均为零。

```bash
Z=/root/rivermind-data/uav_rgb/tmp/doorway-alignment-20261216-0647
(cd "$Z" && sha256sum --quiet -c registration.sha256 inputs.sha256 analyze.sha256)
(cd "$Z" && python3 -I summarize.py | cmp - summary.json)
cd /root/claude-code-backup-20261028/code/uav_rgb
P=/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD" \
  "$P" -B -m unittest -v proto.test_doorway_returns proto.test_doorway_sampling sim.3dgs.test_doorway_rollout proto.test_doorway_transformer
```

本机同解释器逐字节核验，跨平台优先用完整解压包的 `python3 -I recheck.py`。原 analyze.py 已在独立临时目录用 vlm-venv 复跑，结果摘要与原件一致。勿在原目录重跑独占写入入口。[32 项 CPU 单测](/root/rivermind-data/uav_rgb/tmp/doorway-alignment-20261216-0647/cpu-tests.log)通过。后续仅有[评测设计建议](../PLAN.md)，没有训练作业。

## 更新 2026-12-16 07:52　只看时钟和实执能解释多少停机机会

[分窗图表](/root/rivermind-data/uav_rgb/tmp/doorway-clock-20261216-0727/report.html) · [时钟登记](/root/rivermind-data/uav_rgb/tmp/doorway-clock-20261216-0727/plan.md) · [动作历史登记](/root/rivermind-data/uav_rgb/tmp/doorway-clock-20261216-0727/history-plan.md) · [图像分组登记](/root/rivermind-data/uav_rgb/tmp/doorway-clock-20261216-0727/visual-plan.md)

从合成双门的分路处开始，每窗独立等概率选择中立、前进、左转、右转之一，运动后立即静止。在第 0 至 8 窗的九个时刻可以停机。每句共 6 种几何 × 2 个镜像侧 × 4⁸ 个运动后缀，计 786,432 份。每次非法运动之后该目标不再成功，仍保留其质量和此前的合法停点。两句合计分母 1,572,864。以下各值只比较在相同运动分布下何时停机。

| 可用信息 | 出门 | 留室 | 两句合计 |
| --- | ---: | ---: | ---: |
| 同一个固定时刻 C | 20 | 30,328 | 30,348 |
| 按意图各选一个固定时刻 L | 20 | 30,328 | 30,348 |
| 已知意图，前进达到指定次数就停，最迟末窗停 | 20 | 30,696 | 30,716 |
| 已知意图和全部已执行动作 A | 20 | 31,408 | 31,428 |
| 预知整条路径的可停时刻 H | 20 | 31,416 | 31,436 |

先对 12 个布局等权汇总，再挑固定时刻。统一时钟、出门时钟和留室时钟的唯一最优值都是第 8 窗。20 份出门有解结果都曾能更早留室，末窗停会错过这些门前机会。前进计数只测试登记的规则族，不能视为所有计数策略的最优值。A 在每个共同实执前缀上比较立即停机的成功质量和继续后四种运动的总质量，不能预看未来。H 按整条路径是否至少有过一个停点计数，多窗命中只计一次。

**原话的贡献。** 让两句共享同一个停机决定，先合并目标再递推，得到无句意上界 U 为 31,408。A 比 U 多 20 份，折合 0.001272 个百分点。该差值假定能完美区分两种意图，不评测模型能否读懂中文。两句的计数相加不能推算从起点分别自主执行的双成率。

**画面的贡献。** 保留实执，只允许按分路帧或截至分路处的 11 帧 RGB 摘要分组，分路后的图像不可用。四种材质共 48 个条件，每句原分母 3,145,728。分路帧有 8 类，留室上界 125,632。完整历史有 48 类，留室上界 125,664。除以四对齐原分母后是 31,408 和 31,416。单独知道半宽或完整布局也能达到 31,416，仅知前墙距离或目标门左右仍为 31,408。出门均为 20。已知布局的因果上界在本题恰好等于 H。精确像素可以标识布局，额外的 8 份留室机会不能证明模型利用了视觉，更不能说明模型会向门运动。

**复核。** 在下列目录运行标准库脚本。前向计数和反向递推核对 12 个布局及旧版随机停机期望。动作历史另展开 87,381 个前缀，不合并相同状态。图像各组也用两种实现交叉检查。

```bash
cd /root/rivermind-data/uav_rgb/tmp/doorway-clock-20261216-0727
sha256sum --quiet -c registration.sha256 inputs.sha256 history.sha256 visual.sha256
python3 -I -B analyze.py | cmp - clock.json
python3 -I -B verify.py
python3 -I -B history.py | cmp - history.json
python3 -I -B blind_verify.py
python3 -I -B visual.py | cmp - visual.json
```

没有训练、调用场景、加载模型或查看封存数据。本轮没有新增导航成绩。后续只在相同实执和窗号下检查是否必须依据画面或指令作不同决定，详见[计划](../PLAN.md)。

## 更新 2026-12-16 08:05　停止时机和下一步选择要分开检验

### 是否存在同一句、同一窗、同一实执下的强制停与继续

[07:51 登记](/root/rivermind-data/uav_rgb/tmp/doorway-fork-20261216-0750/plan.md)和[逐窗结果](/root/rivermind-data/uav_rgb/tmp/doorway-fork-20261216-0750/result.json)保留四种运动、独立 STOP、每窗静止和原有几何。t=0 至 7 有选择，t=8 只剩 STOP。每窗对 12 个布局构造 66 个无序对，比较相同的 4ᵗ 个运动前缀。换句则在同一布局单独比较。严格冲突要求一边立刻停优于任何继续，另一边继续优于停。另算四动作均匀时继续的期望，和双方都必须继续时运动可行集合是否相交。后两列均为附加诊断。

| 对照 | 全部组合 | 共同合法 | 共同有解 | 自主严格停与继续冲突 | 随机运动定时冲突 | 都须继续且运动互斥 |
|---|---:|---:|---:|---:|---:|---:|
| 出门换布局 | 1,441,770 | 1,383,102 | 336 | 0 | 0 | 36 |
| 留室换布局 | 1,441,770 | 1,382,924 | 59,880 | 0 | 32 | 852 |
| 同布局换指令 | 262,140 | 254,632 | 116 | 0 | 20 | 0 |

**按登记停止。** 在末窗之前，能立刻停就能原地等一窗再停。即使画面不同，也没有任何一边必须此刻停。随机运动才会因无法控制下一动作而承担额外风险。留室的 32 个随机定时冲突都在 t=6，16 个只改半宽，16 个同时改半宽和前墙。它们是配对数，与时钟核对中的 8 份质量分母不同。附加项不能补救主检验。

出门的 36 个运动互斥组合全在分路时，6 个只换走廊左右。留室 852 个分布在 t=2、3、4，分别为 36、512、304 个。相同材质下，纯左右互换的分路末帧完全相同，之前的历史可区分。没有生成分路以后的新画面。八窗紧预算的必要性不能外推到多一窗或公寓的 64 窗。

### 同一画面和动作历史下是否需要听指令

[07:52 登记](/root/rivermind-data/uav_rgb/tmp/doorway-choices-20261216-0752/plan.md)另查一边能立即停、另一边必须继续时，四种运动加 STOP 的成功选择有无交集。双方都还有解的 116 组里，76 组两句都不能立即停。余下 40 组仅留室可当场停。t=5 的 20 组都有共同选择，t=6 的 20 组全部无交集。后者在 49,152 个该窗原始组合中只有 20 个，跨布局去重仅 4 个位姿。留室可以等候，不能据此要求无人机必须立即 STOP。固定留室句换布局时只有一边可停的 5,128 组都有交集。固定出门句时该子集为空，比例无定义。[逐窗及去重数](/root/rivermind-data/uav_rgb/tmp/doorway-choices-20261216-0752/result.json)

### 两个固定时钟能否完成同路演示

[07:57 事后核查](/root/rivermind-data/uav_rgb/tmp/doorway-paired-clock-20261216-0757/plan.md)先说明已知结果和预期，再在相同运动后缀上计算 9 × 9 个留室、出门停机时刻组合。两句各自在假想停点结束。按时间顺序计两句都能成功的共同质量，不把边际概率相乘。统一时刻均为零。留室 5 或 6 配出门 8 各覆盖 20/20 份共同有解质量，其他 79 对时刻均为零。保留全分母仅 20/786,432，约 0.002543%。[逐布局与合并矩阵](/root/rivermind-data/uav_rgb/tmp/doorway-paired-clock-20261216-0757/result.json)

单句计数和最大时两句都选 8，同路配对计数最大却要分时停。只要先挑能出门的路线再演示两个停点，就可能把时钟伪装成视觉判断。实际上线仍要两句分别从 READY 自主出发。窗口组合不是独立飞行样本，不能由该矩阵推算双成。

### 读出反例和复核

[08:01 登记](/root/rivermind-data/uav_rgb/tmp/doorway-readout-20261216-0801/plan.md)仅检查镜像平均的提议。两路都给 (0, 0, 0, 1)，左右换回再平均为 (0, 0, 0.5, 0.5)。贪心同分均选左。[有限枚举](/root/rivermind-data/uav_rgb/tmp/doorway-readout-20261216-0801/result.json)共 6,561 对构造分数。4,108 对最高分唯一，贪心均满足镜像互换。2,453 对同分，其中 293 对不满足。两种排列的 13,122 行已调用主仓 commands 核验，STOP 分数 −1 和 0 均与构造预期相符。[接口复核命令](/root/rivermind-data/uav_rgb/tmp/doorway-readout-20261216-0801/README.md)和[回执](/root/rivermind-data/uav_rgb/tmp/doorway-readout-20261216-0801/project.log)。这项结果不能估计现实同分比例，不能据此改贪心规则或把右旋归因于硬件。

以下只用 CPU，Python 3.11.15 与项目 3.12.3，除主仓 commands 测试外仅用标准库。每项保留原登记和输入指纹，未输出动作序列或用于监督的状态表。

```bash
set -eo pipefail
cd /root/rivermind-data/uav_rgb/tmp
(cd doorway-clock-20261216-0727 && python3 -IB verify-clock.py)
(cd doorway-fork-20261216-0750 && sha256sum --quiet -c SHA256SUMS && python3 -IB analyze.py | cmp - result.json && python3 -IB verify.py)
(cd doorway-choices-20261216-0752 && sha256sum --quiet -c registration.sha256 inputs.sha256 results.sha256 && python3 -IB analyze.py | cmp - result.json && python3 -IB verify.py)
(cd doorway-paired-clock-20261216-0757 && sha256sum --quiet -c registration.sha256 inputs.sha256 results.sha256 && python3 -IB paired.py | cmp - result.json)
(cd doorway-readout-20261216-0801 && sha256sum --quiet -c registration.sha256 results.sha256 && python3 -IB check.py | cmp - result.json)
```

[完整包](/mnt/data/UAV-VLN-clock-evidence-20261216.zip)解压后使用根目录的 `python3 -I -B recheck.py`。复算数学结果并核对前两轮包。旧测试与项目 commands 只保留回执，离线不调用主仓。后续方案、公开先例和验收边界见[计划](../PLAN.md)。

## 更新 2026-12-16 09:44　真实 RGB 镜像与转后前进

[交互报告](/root/rivermind-data/uav_rgb/tmp/doorway-material-20261216-0917/report.html) · [分母与复算](/root/rivermind-data/uav_rgb/tmp/doorway-material-20261216-0917/result.md) · [离线包](/mnt/data/UAV-VLN-material-20261216.zip) · [预登记](/root/rivermind-data/uav_rgb/tmp/doorway-material-20261216-0917/plan.md) · [判据补充](/root/rivermind-data/uav_rgb/tmp/doorway-material-20261216-0917/interpretation.md) · [原始逐窗分数](/root/rivermind-data/uav_rgb/tmp/doorway-material-20261216-0917/scores.json)

09:20:38 上海时间登记。seed 421，episode 0。CPU 至 09:23:42 核验原题 528 帧、新题 48 段和 168 个理想几何条件。转两次后 8/12 个条件即可前进，正确三转对准后必须前进。错误三转后已无解，仅作对照。两种旧固定色对新题逐帧与整段均分对 0/24，反向亮度仍可分对 12/24。不能证明语义。09:26:24 至 09:28:05，RTX 4090，PyTorch 2.7.1+cu128，97.78 秒，峰值 8,926,386,176 字节。原型导航、4B 句向量与 DINOv3 单帧视觉均冻结。三路共 2,034 次独立编码，6,912 行。原始执行命令为仓外目录的 `bash cpu.sh` 与 `bash gpu.sh`，已结束，不要重跑。见 [CPU 日志](/root/rivermind-data/uav_rgb/tmp/doorway-material-20261216-0917/cpu.log)和 [GPU 日志](/root/rivermind-data/uav_rgb/tmp/doorway-material-20261216-0917/gpu.log)。

| 新题出门 | A8 | B8 | 登记标准 |
|---|---:|---:|---|
| 原路、重复各自分路右转 | 48/48 | 48/48 | 对照 |
| 镜像两向均对，未设分差 | 10/24 | 9/24 | 仅描述 |
| 镜像两侧均对且前二分差均大于 1e−5 | 0/24 | 0/24 | 至少 18/24，严格优于两个对照 |
| 四材质全稳健 | 0/6 | 0/6 | 至少 4/6 |
| 固定结构只换 AB 与 BA 后改动作 | 5/12 | 8/12 | 至多 2/12 |
| 正确门和错误门各自三转后前进 | 0/48 | 0/48 | 正确门稳健前进至少 36 次且多于错门 |
| 全用末帧，双侧选对 | 0/24 | 0/24 | 应为 0 |

分路镜像 A 左 38 右 10，精确同分 1，非零近同分 43。B 左 35 右 13，精确同分 0，非零近同分 22。留室分路左、右次数相同，不按必转评分。初值四运动同分，始终中立。全量已存行没有 STOP。每模型每句镜像平均在 48 段 × 两侧 × 三个角度共 288 次均选实执反方向。固定画面仅交换转向实执，决定改 288/288。固定实执互换门后空间，改 0/144 对。每种读出完整历史换句均改 0/336 次。两句找同一扇门，尚未验证语言决定最终停在哪侧。材质、角度和两句为重复条件。无自主轨迹，不作飞行或硬件结论。

从保存的分数复算三种读出共 20,736 项，与记录动作完全相同。另有逐窗与整段累计 15/162,432 次离散决定不同，均发生在 A，未定位具体行。最大绝对分数误差 4.76837e−7，计入最有利扰动 A 至多 0/24、B 至多 1/24 可能达到稳健分差。详见 [独立主项](/root/rivermind-data/uav_rgb/tmp/doorway-material-20261216-0917/verified.json) 与 [对照及误差界](/root/rivermind-data/uav_rgb/tmp/doorway-material-20261216-0917/analysis.json)。

09:38:04 [另行登记](/root/rivermind-data/uav_rgb/tmp/doorway-material-20261216-0917/support-plan.md)复查训练信号。每组首个可出门停窗前有转向后马上前进的路径 6/6，至少连续三次同向转后马上前进仅各 1/6。两组相同首批出门回报为零。主仓自动微分与解析复核首批共享运动偏置的回报导数，按中立、前进、左、右为 −0.05760、−0.03196、+0.02309、+0.06647。核对原记录的留室回报误差小于 1e−6。仅为首批单层局部信号，不能还原其余七批或归因右旋。[摘要](/root/rivermind-data/uav_rgb/tmp/doorway-material-20261216-0917/support.json)

```bash
set -eo pipefail
R=/root/claude-code-backup-20261028/code/uav_rgb
X=/root/rivermind-data/uav_rgb/tmp/doorway-material-20261216-0917
P=/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python
T=/root/rivermind-data/uav_rgb/tmp/doorway-transfer-20261216-0323/pilot
(cd "$R" && sha256sum --quiet -c "$X/source.sha256")
(cd "$T" && sha256sum --quiet -c "$X/training.sha256")
cd "$X"
python3 -I -B recheck.py
"$P" -IB verify.py | cmp - verified.json
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$R" "$P" -B support.py "$T" | cmp - support-counts.json
```

只有原工作区的最后一项才调用主仓回报函数。离线复算使用包内匿名计数。两组均未达到准入要求，按登记停止候选，无新增公寓结果。

## 更新 2026-12-16 09:48　首批逐位置核查

[09:46:16 登记](/root/rivermind-data/uav_rgb/tmp/doorway-material-20261216-0917/position-plan.md) · [逐位置复算](/root/rivermind-data/uav_rgb/tmp/doorway-material-20261216-0917/positions.json)。两组相同首批只计一次。12 处各两朝向，7 处右减左为正，10 处左右均值减前进为正。逐一剔除后两项各 12/12 为正，范围 +0.02244 至 +0.05609、+0.05823 至 +0.08858。全批、12 个单组、12 个剔除组的四偏置导数与主仓双精度自动微分最大绝对差 1.11e−16。仅排除单个位置移除导致首批符号改变。沿用上节变量，在实验目录执行下列命令。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$R" "$P" -B positions.py "$T" | cmp - position-counts.json
"$P" -B positions.py | cmp - positions.json
```

## 更新 2026-12-16 11:20　停止能力、双句目标与独立路径

[实验报告](/root/rivermind-data/uav_rgb/tmp/doorway-stop-20261216-1105/result.md) · [离线包](/mnt/data/UAV-VLN-stop-20261216.zip) · [GitHub 清理提交](https://github.com/xu967/ALVLN/commit/37b1b9b887499a45598e422b501ba5f97a05fb86)

CPU 单线程，PyTorch 2.7.1+cu128、SciPy 1.18.1、NumPy 2.5.4，固定 seed 421、episode 0。10:59:10 基线、11:06:53 停止能力、11:09:36 线性约束、11:11:36 双句对数、11:15:18 偏差与 11:17:15 独立乘积逐项登记。追加研究均在知道上一项结果后独立锁定。完整分母、时间、环境和边界见[报告](/root/rivermind-data/uav_rgb/tmp/doorway-stop-20261216-1105/result.md)。原小试 STOP 上界见[推导](/mnt/data/UAV-VLN-stop-bound-review-20261216.md)。

- [前缀基线](/root/rivermind-data/uav_rgb/tmp/doorway-stop-20261216-1105/baseline/results.json)五题各 694 个叶。固定 0.1 的方差 13 升 2 降，精确继续价值 11 降 4 平，后者需已知完整子树。漏算首碰动作的反例偏差 +0.009375。
- [停止能力](/root/rivermind-data/uav_rgb/tmp/doorway-stop-20261216-1105/results.json)1、8、16 倍残差在单状态正控的 STOP 概率为 2.83%、62.23%、99.06%。原算术平均 12 种组合检查均为 0/4。[线性预算](/root/rivermind-data/uav_rgb/tmp/doorway-stop-20261216-1105/bounds.json)中两种融合在 16 倍下存在正间隔解。
- [同输入换目标](/root/rivermind-data/uav_rgb/tmp/doorway-stop-20261216-1105/paired.json)两种融合在 16 倍下的对数平均为 15/15，追加顺序 9/9，全空 0/2 误停。仅 6 个训练已见符号输入，不是视觉泛化。留室句错过门前后，在门外加法仍给 +2.301，乘法给 −2.613。正常首停已经结束，单列诊断。
- [逐路径偏差](/root/rivermind-data/uav_rgb/tmp/doorway-stop-20261216-1105/bias.json)有 11/15 项超过 1e−10，非均匀题出门余弦 −0.8953。[自动微分](/root/rivermind-data/uav_rgb/tmp/doorway-stop-20261216-1105/crosscheck.log)最大差 9.16e−16。[独立乘积](/root/rivermind-data/uav_rgb/tmp/doorway-stop-20261216-1105/independent.json)五题各 694² 对，期望与梯度误差小于 1e−11。相同成本的对称交叉比固定次序方差降低约一半，但稀疏题仅 1.34884% 非零，停止单独替换。无新飞行或视觉模型训练。

```bash
set -eo pipefail
export PYTHONPATH=/root/claude-code-backup-20261028/code/uav_rgb
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python
cd /root/rivermind-data/uav_rgb/tmp/doorway-stop-20261216-1105
python3 -IB recheck.py
"$P" -B stop_check.py | cmp - results.json
"$P" -B bounds.py | cmp - bounds.json
"$P" -B paired.py | cmp - paired.json
"$P" -B crosscheck.py | cmp - crosscheck.log
"$P" -B independent.py | cmp - independent.json
```

## 更新 2026-12-16 13:08　固定联合目标与跨门中文条件读出

[交互页](/root/rivermind-data/uav_rgb/tmp/doorway-joint-20261216-1236/report.html) · [完整核对](/root/rivermind-data/uav_rgb/tmp/doorway-joint-20261216-1236/result.md) · [离线复核包](/mnt/data/UAV-VLN-joint-20261216.zip)

**数学复核。** 12:37:40 登记，固定 seed 421、episode 0，CPU 单线程 float64。主计算从每个历史节点用主仓 prefix_returns 与自动微分得到两句各自的回报和运动偏置梯度，含首碰窗，按两路径独立概率全枚举。每题 231 节点、694 叶、481,636 有序对。独立复核用 11×11 单路径边际矩和树后序求值。组合 C=(E+S)/4+P/2。按梯度单位方向走 0.01，uniform 与 unequal 的出门和 last 的留室相对 M 退化。稀疏题虽然所有样本回报均非零，出门实际运动梯度非零仅 1.348841%，未达 4.166667%。两种单列遮罩均保留方向。[首轮归约](/root/rivermind-data/uav_rgb/tmp/doorway-joint-20261216-1236/initial-reduction/note.md)的派生相对噪声尾差超容差。保留初次输出并按坐标成对求和，最终[交叉复核](/root/rivermind-data/uav_rgb/tmp/doorway-joint-20261216-1236/comparison.log)的相对噪声最大误差 1.14e−13，梯度 1.39e−17，协方差 1.74e−18，未改变系数和门槛。

**独立中文实验。** 12:52:53 [注册](/root/rivermind-data/uav_rgb/tmp/doorway-joint-20261216-1236/rgb-plan.md)，12:52:59 [相机登记](/root/rivermind-data/uav_rgb/tmp/doorway-joint-20261216-1236/rgb/camera-plan.md)。原始合成 RGB 54 个位置，44 张不同图。全部 22,118,400 个像素求交交叉核验。12:55:51 至 12:56:23，RTX 4090，冻结 4B、DINOv3、初值与 A8/B8，28.07 秒，峰值 9,103,687,168 字节。[原始分数](/root/rivermind-data/uav_rgb/tmp/doorway-joint-20261216-1236/sentences.json)及[复核](/root/rivermind-data/uav_rgb/tmp/doorway-joint-20261216-1236/readout.json)。三模型 648 个决定逐窗与整段完全一致。旧缓存复用拒绝 9/9。四条中文获准导航，原地保持、超范围均零步。两模型各 216/216 右转，门外和门前分差按正确方向反转为每种措辞各 0/2。新出门句另起进程单独读入，三组各 54 个位置与批量结果精确相同。原地保持单独读入仍零步。GPU 初次调用为仓外 `bash gpu.sh`，结果已存在，不要覆盖。以下仅核对已有记录和 CPU 枚举。

```bash
set -eo pipefail
export PYTHONPATH=/root/claude-code-backup-20261028/code/uav_rgb
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python
cd /root/rivermind-data/uav_rgb/tmp/doorway-joint-20261216-1236
python3 -IB recheck.py
"$P" -B enumerate_pairs.py | cmp - results.json
```

## 更新 2026-12-16 13:34　同末帧历史对照

[同画面对照页](/root/rivermind-data/uav_rgb/tmp/doorway-history-20261216-1318/report.html) · [历史实验](/root/rivermind-data/uav_rgb/tmp/doorway-history-20261216-1318/result.md) · [原始复核](/mnt/data/UAV-VLN-history-20261216.zip) · [几何登记](/root/rivermind-data/uav_rgb/tmp/doorway-history-20261216-1318/rgb/camera-plan.md) · [模型分数](/root/rivermind-data/uav_rgb/tmp/doorway-history-20261216-1318/history.json) · [独立复核](/root/rivermind-data/uav_rgb/tmp/doorway-history-20261216-1318/verification.json)

13:19 登记模型检查，首版相机的登记命令未完成，另行抽查发现材质不可见，保留 initial/ 失败证据。13:24 修订登记把 A/B 放到固定世界左右表面，13:26:04 完成 108 帧独立射线核验。近/远同材质 k=5..8 逐像素相同，k=7 分别在门外 0.27 米和门内 0.33 米。13:26:50 启动冻结 GPU，13:27:27 正常结束，独特 RGB 92，四句授权，初值、A8、B8 均运行。

每模型每句 4 种材质 × 7 组历史，共 28 段。A8、B8 各自的自然组 432 个位置全右转，交换历史 288 个位置全右转，复制历史 288 个位置全右转。k=7 近/远门侧 STOP 正确反转 A8/B8 原句和新句均 0/4 材质。逐窗与整段最大误差 A8 2.98e−7、B8 2.38e−7，离散决定无变化，初值全中立。A8/B8 最大 STOP 概率约 2.596%/2.670%。只换中段画面时首层当前输入 entry 相同，末端 motion、halt 输入有差异，ZZ1=ZZ2 完全一致。结果只证明历史进入时序表示，不能宣称语义理解或导航成功。

### 13:45　分层复核与右转分差

[事前登记](/root/rivermind-data/uav_rgb/tmp/doorway-history-20261216-1318/plan.md) · [原始读出](/root/rivermind-data/uav_rgb/tmp/doorway-history-20261216-1318/history.json) · [偏移复算](/root/rivermind-data/uav_rgb/tmp/doorway-history-20261216-1318/order.json) · [线性分解](/root/rivermind-data/uav_rgb/tmp/doorway-history-20261216-1318/motion.json)

RTX 4090，程序 32.58 秒，峰值 8,926,375,936 字节。四句每句 28 段 × 9 窗，三份模型共 3,024 个位置，含 1,296 个自然位置。只换中段时，A8 和 B8 各 32/32 次首层当前输入相同，末层 STOP 头输入的平均距离分别为 0.09496、0.13319。STOP 分数差绝对值大于 1e−5 各 32/32，动作改变各 0/32。未训练初值同样有表示变化，但零初始化输出完全相同。

固定同一句，在第七步近门相对远门的 STOP 分数差两模型各 16/16 为正。换句话应改变门侧偏好，实际未达到。13:41:43 登记四项相消对照，对出门减留室的分数差再做门外减门内，加入最有利的四倍重算误差后，两模型各 0/8 能超过 2e−5。13:43:24 登记线性头分解。仅 k=7、8 保存了输入向量，各 96 个自然条件，重建最大误差低于 1.90e−7。右转第二名均为左转，固定偏置贡献最多 A8 0.273%、B8 0.286%。移除四项固定偏置后各 96/96 仍右转。冻结权重仅用于分析，未保存新网络。

```bash
set -eo pipefail
cd /root/rivermind-data/uav_rgb/tmp/doorway-history-20261216-1318
python3 -IB recheck.py
P=/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python
"$P" -IB history_verify.py | cmp - verification.json
"$P" -IB motion.py ../doorway-transfer-20261216-0323/pilot | cmp - head-checks.json
python3 -IB motion.py | cmp - motion.json
```

最后两项需在原机运行。独立包仅带逐项分解，不带任何权重。GPU 原命令为仓外 `bash run.sh`，已执行且锁分，不覆盖重跑。

## 更新 2026-12-16 18:17　末次动作、相机与冻结模块对照

[交互对照](/root/rivermind-data/uav_rgb/tmp/doorway-action-20261216-1753/report.html) · [实验报告](/root/rivermind-data/uav_rgb/tmp/doorway-action-20261216-1753/result.md) · [离线复核包](/mnt/data/UAV-VLN-action-20261216.zip) · [主登记](/root/rivermind-data/uav_rgb/tmp/doorway-action-20261216-1753/plan.md) · [相机验收](/root/rivermind-data/uav_rgb/tmp/doorway-action-20261216-1753/camera/camera-result.md) · [原条件分解](/root/rivermind-data/uav_rgb/tmp/doorway-action-20261216-1753/factors/result.md)

17:55:35 登记原 96 格自然向量分解，五因素正交分量经两种算法交叉复核。17:56:07 相机登记，96 个末图位置含 64 个不同原始 RGB，前进与中立分别 24/24 复现原图。17:59:57 登记主试验，18:02:03 至 18:02:50 单卡 RTX 4090，程序用时 44.23 秒，峰值 8,926,375,936 字节。固定 seed 421、episode 0，前缀和末图共编码 132 张独特图。每次只读一句，四条移动指令单独执行读出，原地保持和超范围零步。

每臂 96 块 × 16 格，含 384 个对角和 1,152 个非对角干预。A8、B8 全选右，初值全中立。每臂固定图只换码和固定码只换图各 0/2,304 对改动作。前进条件与原轮分数最大差 2.99e−7，含重复前缀的 39,168 个决定逐窗与整段一致。最高 STOP 概率 2.66%、2.71%。第七步前进、第八步中立、左转、右转有合法门侧对照，两臂各 0/32 翻转。[原始读出](/root/rivermind-data/uav_rgb/tmp/doorway-action-20261216-1753/scores.json)及[独立核查](/root/rivermind-data/uav_rgb/tmp/doorway-action-20261216-1753/independent.json)。

18:05:34 在掌握前述结果后单独登记 [模块对照](/root/rivermind-data/uav_rgb/tmp/doorway-action-20261216-1753/swap-plan.md)。18:06:45 至 18:07:33 完成，程序用时 44.65 秒，峰值同上。每臂 32 种组合、384 个相符条件。固定末轮输出头，其他组全初始时右转 A 271/384、B 276/384。包含末轮图文融合或末轮四时序块的 24 种组合均全右，另外八种都同时出现左右。120 顺序与子集公式最大差 2.78e−17。18:16:14 登记并用 [原分数](/root/rivermind-data/uav_rgb/tmp/doorway-action-20261216-1753/swap.json)核对 [分差下界](/root/rivermind-data/uav_rgb/tmp/doorway-action-20261216-1753/gap.json)。每臂 12,288/12,288 项弱转向均高于强非转向。相同输入重复使用，非独立样本。没有自主停机、飞行或训练成绩。

```bash
set -eo pipefail
cd /root/rivermind-data/uav_rgb/tmp/doorway-action-20261216-1753
python3 -IB recheck.py
python3 -IB analyze.py | cmp - analysis.json
python3 -IB verify.py | cmp - independent.json
python3 -IB swap_verify.py | cmp - swap_verified.json
```

原始 GPU 命令为仓外 `bash run.sh` 和 `bash run-swap.sh`。两份输出均已锁分，不覆盖。相机重绘只在新临时目录进行，见 camera/camera-result.md。

## 更新 2026-12-16 19:22　拆开转向与左右方向的学习信号

[交互页](/root/rivermind-data/uav_rgb/tmp/doorway-gradient-20261216-1849/report.html) · [详细报告](/root/rivermind-data/uav_rgb/tmp/doorway-gradient-20261216-1849/result.md) · [离线复核包](/mnt/data/UAV-VLN-gradient-20261216.zip)

先登记 [7 组树](/root/rivermind-data/uav_rgb/tmp/doorway-gradient-20261216-1849/plan.md)，再分步登记[原首批](/root/rivermind-data/uav_rgb/tmp/doorway-gradient-20261216-1849/first-plan.md)、[按位置敏感性](/root/rivermind-data/uav_rgb/tmp/doorway-gradient-20261216-1849/groups-plan.md)和[当窗预测减项](/root/rivermind-data/uav_rgb/tmp/doorway-gradient-20261216-1849/baseline-plan.md)。后两项属于看到首批后的追加分析。只核查原公开输入，seed 421、episode 0。CPU 单线程，float64。原始小试 A、B 的第一批相同，按 12 位置 × 2 朝向 × 2 句平均一次。最大化原目标，T=(g左+g右)/2−g前进、D=g右−g左、Z=gSTOP。

| 停窗分组 | 出门合格窗 | 留室合格窗 | T | D | Z |
| --- | ---: | ---: | ---: | ---: | ---: |
| 各路径首次合格 | 0 | 24 | 0 | 0 | +0.007574 |
| 后续合格 | 0 | 308 | +0.076744 | +0.043387 | +0.073005 |
| 总计 | 0 | 332 | +0.076744 | +0.043387 | +0.080579 |

首停均在 k=0。24 条中 T 正、负、零分别 20、3、1，D 为 12、11、1。9:48 的留一位置范围复现。新增完整组合中，任意去掉两个位置，66/66 组两项仍为正。每位置取一个朝向，4,096 种组合的 T 均正，D 有 400 种为负。因各组合彼此重叠，不能解释为成功概率。合成树每题 231 个节点、694 条叶路径，按两句整条来源的混合概率加权。稀疏树中，非零运动概率仅 0.677%，全部来自 k=3。固定特征的解析反例表明权重投影可抵消偏置，首批偏置无法独自解释八批后动作。

当窗可停预测下一窗的固定减项在全部状态的期望为零，STOP 梯度不变。均匀树 T、D 方差分别下降 4.66%、2.68%，非均匀树上升 36.68%、0.56%。仅首窗成功时两项均从零增加，9 个条件有 5 个至少一项变差。按预登记停止。未训练或新增公寓飞行，不影响原锁分与发布。

### 复算本次诊断

包内 `python3 -IB recheck.py` 只需标准库。下列原机命令在新建临时目录输出核验文件。需要保留原 pilot 与项目环境，禁止以实验结果覆盖原数据。

```bash
cd /root/claude-code-backup-20261028/code/uav_rgb
R=$PWD
D=/root/rivermind-data/uav_rgb
G=/root/rivermind-data/uav_rgb/tmp/doorway-gradient-20261216-1849
P=$D/envs/vlm-venv/bin/python
T=$D/tmp/doorway-transfer-20261216-0323/pilot
sha256sum --quiet -c "$G/source.sha256"
tmp=$(mktemp -d "$D/tmp/gradient-recheck.XXXXXXXX")
unzip -q /mnt/data/UAV-VLN-gradient-20261216.zip -d "$tmp"
cd "$tmp"
python3 -IB recheck.py
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 PYTHONPATH="$R:$tmp"
"$P" -B autograd_check.py
"$P" -B first.py "$T" > first-new.json
"$P" -B groups.py "$T" > groups-new.json
"$P" -B baseline_autograd.py
cmp first-new.json first.json
cmp groups-new.json groups.json
```

树的 2,520 项最大误差 9.99×10⁻¹⁶，首批逐窗最大 3.05×10⁻¹⁶，方差候选 324 项最大 2.78×10⁻¹⁶。全部低于 1×10⁻¹¹。原始文件指纹和逐项结果在[本机实验目录](/root/rivermind-data/uav_rgb/tmp/doorway-gradient-20261216-1849/)。

## 更新 2026-12-16 22:04　坐标变化与双句停机对照

[交互报告](/root/rivermind-data/uav_rgb/tmp/doorway-feature-20261216-1938/report.html) · [完整分析](/root/rivermind-data/uav_rgb/tmp/doorway-feature-20261216-1938/result.md) · [离线复核包](/mnt/data/UAV-VLN-feature-20261216.zip)

先登记[固定表示](/root/rivermind-data/uav_rgb/tmp/doorway-feature-20261216-1938/plan.md)，观察结果后依次登记[等幅坐标](/root/rivermind-data/uav_rgb/tmp/doorway-feature-20261216-1938/dense-plan.md)、[后续价值](/root/rivermind-data/uav_rgb/tmp/doorway-feature-20261216-1938/effect-plan.md)、[原题支持](/root/rivermind-data/uav_rgb/tmp/doorway-feature-20261216-1938/support-plan.md)和[双句四窗题](/root/rivermind-data/uav_rgb/tmp/doorway-feature-20261216-1938/paired-plan.md)。均为 CPU float64 数学实验，seed 421、episode 0。未读取公寓轨迹、真实模型权重或保留数据。

- 7 棵冻结树每题 231 节点、694 叶、两句。固定观察特征共用、仅依赖历史、历史两句相反、仅按句正交、仅按句相反共五种，均比较稀疏和稠密坐标。70 个输出头的 951,496 项数值最大误差 1.78×10⁻¹⁵。仅两题初值与真实初始分数一致，其他题基于冻结残差。
- 固定各分量绝对值 1/16，32 次置换每次 462 行。均匀树历史正交、两句相反时，Adam 首选改变 7,072/14,784 项，339 次提高继续价值、374 次降低、6,359 次相等。普通上升与整行归一均不改变首选，前进和主动停机也均为 0/14,784。未接入训练。396 个整树复算最大误差 8.88×10⁻¹⁶。
- 原均匀树在不能当下停且前进严格最优的节点，出门 6/231、留室 13/231，交集 0/231。单独构造四窗甲乙题，每题 256 路径，甲留室与出门的合格历史分别为 F 和 FF，乙为 FF 和 FFF。对比步号、步号与句子、观察与句子相加、三者联合四组。每组需要前进时均 8/8 前进，只有联合项能在相同 FF 历史下使出门减留室的 STOP 分差反号。Adam 首步为 +0.000300 与 −0.000597，普通梯度方向相同。每组两种更新均为合格位置主动 STOP 0/4、双成 0/2。640 项数值核对最大误差 2.17×10⁻¹⁹。题号只是合成观察可辨性的对照，没有证据表明真实图像可提供同等信息。

原机只读复核命令如下。离线包可直接执行 `python3 -IB recheck.py`。

```bash
cd /root/claude-code-backup-20261028/code/uav_rgb
H=/root/rivermind-data/uav_rgb/tmp/doorway-feature-20261216-1938
sha256sum --quiet -c "$H/source.sha256"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 PYTHONPATH="$PWD"
P=/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python
cd "$H"
python3 -IB recheck.py
"$P" -B verify.py
"$P" -B dense_verify.py
"$P" -B paired_verify.py
```

## 更新 2026-12-16 22:39　相同末帧的图文交互与 STOP 读出界

[同帧交互页](/root/rivermind-data/uav_rgb/tmp/doorway-interaction-20261216-2221/report.html) · [详细分析](/root/rivermind-data/uav_rgb/tmp/doorway-interaction-20261216-2221/result.md) · [离线包](/mnt/data/UAV-VLN-interaction-20261216.zip)

先登记[已有数据与缺失层](/root/rivermind-data/uav_rgb/tmp/doorway-interaction-20261216-2221/plan.md)，再依次追加[归一化分解](/root/rivermind-data/uav_rgb/tmp/doorway-interaction-20261216-2221/norm-plan.md)和[读出几何界](/root/rivermind-data/uav_rgb/tmp/doorway-interaction-20261216-2221/bound-plan.md)。原合成相机的 108 个位置、92 张独特 RGB，4 句移动中文，28 路历史各 9 帧。三组冻结模型 initial/A8/B8 使用 seed 421、episode 0，RTX 4090 重放 39.31 秒，峰值 8,926,375,936 字节。与原始记录逐一比对，图文特征距离、首末层已保存向量、逐窗和全段分数分别最大差 0，3,024 个位置的决定一致。未在公寓飞行。

主项每个模型 4 套材质 × 2 组措辞 × 2 条自然历史 × 2 句，合计 8 个四元组、32 行。k=7 时 NN 在门外 0.27 米，FF 在卧室内 0.33 米。两者末帧相同。k=8 的 FF 处于门框附近，不作主项。NF、FN、ZZ 和无门分别是人为交换、复制及场景对照。

- 仅换中段，入口交互为零，第一个块输出两组均 8/8 有交互。末端按句差异响应与共享历史响应长度比的中位数为 0.345% 和 0.362%。A8 原句、改写均偏出门，B8 原句偏留室、改写偏出门。反号均 0/8，运动均 32/32 右，实际停机均 0/32。
- 用 γ、β 与真实第 4 块输出重建末端 LayerNorm，分数最大误差 1.89×10⁻⁷。共同尺度下 16 组交互投影已全部处于近零带。没有根据删除归一化。矩阵内积的凸组合与投影界显示，等长度头的最大共同相对裕量 A8 约 1.5522×10⁻⁵，B8 约 2.2400×10⁻⁵。原偏置下所有输入的 STOP 分数上界分别为 −3.582741 和 −3.563558。没有建立或采用新头。
- 离线包可复核 48 个含初值和附加窗的四元组、336 个层级结果、运动分差和读出界。未打包模型权重。原机复算时使用已经保存的层输出，避免重复启动模型或覆盖原始输入。

```bash
cd /root/claude-code-backup-20261028/code/uav_rgb
export I=/root/rivermind-data/uav_rgb/tmp/doorway-interaction-20261216-2221
export U=/root/rivermind-data/uav_rgb/tmp/doorway-history-20261216-1318
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P=/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python
sha256sum --quiet -c "$U/source.sha256"
(cd "$U" && sha256sum --quiet -c "$I/inputs.sha256")
cd "$I"
sha256sum --quiet -c SHA256SUMS extracted.sha256
python3 -IB recheck.py
python3 -IB analyze.py | cmp metrics.json -
"$P" -IB norm.py | cmp norm.json -
"$P" -IB bounds.py | cmp bounds.json -
```

## 更新 2026-12-17 00:31　四窗停机、实执历史与有限采样

[交互实验](/root/rivermind-data/uav_rgb/tmp/doorway-timing-20261217-0014/report.html) · [完整报告](/root/rivermind-data/uav_rgb/tmp/doorway-timing-20261217-0014/result.md) · [离线包](/mnt/data/UAV-VLN-timing-20261217.zip)

依次登记[参数与基线](/root/rivermind-data/uav_rgb/tmp/doorway-timing-20261217-0014/plan.md)、[条件概率更新](/root/rivermind-data/uav_rgb/tmp/doorway-timing-20261217-0014/candidate-plan.md)和[有限采样](/root/rivermind-data/uav_rgb/tmp/doorway-timing-20261217-0014/finite-plan.md)。CPU 单线程、双精度、seed 421、episode 0。每个阶段独立登记，有限采样在完整树结果已知后追加。两题四窗固定 N/F/L/R，甲出门 FF、留室 F，乙出门 FFF、留室 FF。每个前缀先决定停机。只在终局合格时给 1。没有读取图文权重、旧飞行或保留数据。

- 以 1e−5 的严格正负余量衡量，联合单位特征满足 4 个目标和 8 个继续条件所需的最小最大坐标位移为 2.079447，原 Adam 八步上界 0.00242619。只用步号或步号加句子存在同输入冲突。相加表示虽可满足 12 个必要窗，过窗不误停与必要条件不能同时满足。误停分母扩到所有历史时，原四种表示均有冲突。
- 原八步 Adam 联合特征在必要位置前进 8/8，停机 0/4，双成 0/2。新的表格概率规则每批按成功质量更新 1/4，完整枚举时只按步号 0/2，步号与句子 1/2，联合观察 2/2，联合加完整实执 2/2。后两组期望均为 0.769987，错误历史上达到 STOP 阈值的数量从 96/336 降到 0/336。完整实执组在全零题无更新，同停、起点可停、首碰三组各 1/1 双成。
- 有限采样甲乙各 12 路 × 8 轮。四句正反馈批数依次 8、8、2、7。乙出门到 FFF 后 STOP 为 44.6154%，改选中立，超时。必要前进 8/8，主动停机 3/4，双成 1/2。理想独立抽样的两对全成概率为 87.4984%，只完成一对 12.4940%，不能替代本次实测。仅适用唯一合格前缀且两句嵌套的符号题。
- 对原基线核对 544 个数组，最大差小于 9.20×10⁻¹⁷。完整枚举对照 95,472 个路径与句子组合，最大差小于 8.89×10⁻¹⁵。主仓复查固定 192 条路径与 768 个运动，独立分布复核上限 2.23×10⁻¹⁶。没有真实飞行或系统性能提升结论。

原机可直接执行以下命令。离线包无需安装依赖即可运行 `recheck.py`，重新生成 Adam 结果需要主仓、PyTorch 和 SciPy。

```bash
cd /root/claude-code-backup-20261028/code/uav_rgb
export R=$PWD S=/root/rivermind-data/uav_rgb/tmp/doorway-timing-20261217-0014
export H="$S" PYTHONPATH="$R:$S" CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python
sha256sum --quiet -c "$S/source.sha256"
cd "$S"
sha256sum --quiet -c SHA256SUMS prior.sha256
python3 -IB recheck.py
"$P" -IB bounds.py | cmp bounds.json -
"$P" -B baseline.py | cmp baseline.json -
"$P" -B enumerate_check.py --torch
"$P" -B verify_finite.py
```

## 更新 2026-12-17 00:57　多停点、偏离恢复和首帧记忆

[逐轮交互页](/root/rivermind-data/uav_rgb/tmp/doorway-recovery-20261217-0034/report.html) · [完整结果](/root/rivermind-data/uav_rgb/tmp/doorway-recovery-20261217-0034/result.md) · [离线包](/mnt/data/UAV-VLN-recovery-20261217.zip)

[主登记](/root/rivermind-data/uav_rgb/tmp/doorway-recovery-20261217-0034/plan.md)在看到本轮结果之前锁定 7 组，后续再登记[记忆与同路径比较](/root/rivermind-data/uav_rgb/tmp/doorway-recovery-20261217-0034/memory-plan.md)。CPU 单线程双精度，固定 seed 421、episode 0 和上轮来源句、动作随机数。无公寓试飞或训练。原始文件 [runs.json](/root/rivermind-data/uav_rgb/tmp/doorway-recovery-20261217-0034/runs.json)、[memory.json](/root/rivermind-data/uav_rgb/tmp/doorway-recovery-20261217-0034/memory.json) 保留全部组和每轮结果。题目观察为人工符号。

| 第八轮，当前观察、句子和实执 | 完整树双成 | 有限双成 | 有限错误前缀触发 STOP |
| --- | ---: | ---: | ---: |
| 原甲乙 | 2/2 | 1/2 | 0/336 |
| 多停点 | 2/2 | 2/2 | 0/332 |
| 偏离后可恢复 | 2/2 | 2/2 | 0/52 |
| 错过后无解 | 2/2 | 2/2 | 0/336 |
| 仅首帧可辨 | 2/2 | 2/2 | 4/336 |
| 首帧也相同 | 1/2 | 1/2 | 4/336 |
| 无合格停窗 | 无合格对 | 无合格对 | 0/340 |

从根自主时 0/4 自行选择首步中立，恢复诊断单独固定首步为中立。仅当前观察与句子在完整及有限条件下均 0/4，错误均为早停。再加实执历史为完整 4/4、有限 3/4。甲出门的 NFF 只有第 5 和 8 批各 1 条，合格窗 STOP 44.6154%，中立超时。恢复组八轮完整枚举每方法 736 条路径、2,592 个有效运动窗；有限 192 条路径，加实执后是 513 窗。其他六组单方法完整 4,096 路、16,384 窗，有限 192 路、768 窗。不同实际代价不作为效能排名。

固定同一批路径、按真实来源句混合前缀修正概率，最大比值 18.4412。只在首帧显示方向时，保留完整观察与实执，错转分支的误停从 4/4 降到 0/4，全部转为超时。陌生观察 12/12 查询回到初值。原甲乙回归在抽样条件下仍 1/2 双成。不能把条件恢复、多次可停和根起自主合并。主实验及追加实验各 778,899 和 1,293,480 项数值核对，最大差 1.14×10⁻¹⁴ 以内。

```bash
cd /root/claude-code-backup-20261028/code/uav_rgb
export R=$PWD V=/root/rivermind-data/uav_rgb/tmp/doorway-recovery-20261217-0034
export S=/root/rivermind-data/uav_rgb/tmp/doorway-timing-20261217-0014
export PYTHONPATH="$V:$R" CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python
sha256sum --quiet -c "$V/source.sha256"
(cd "$S" && sha256sum --quiet -c "$V/prior.sha256")
cd "$V"
sha256sum --quiet -c SHA256SUMS
python3 -IB recheck.py
"$P" -B verify.py
"$P" -B verify_memory.py
```

## 更新 2026-12-17 03:38　固定预算下的配对采样与恢复覆盖

[逐轮对照](/root/rivermind-data/uav_rgb/tmp/doorway-sampling-20261217-0246/report.html) · [实验报告](/root/rivermind-data/uav_rgb/tmp/doorway-sampling-20261217-0246/result.md) · [离线包](/mnt/data/UAV-VLN-sampling-20261217.zip)

[单批上界](/root/rivermind-data/uav_rgb/tmp/doorway-sampling-20261217-0246/plan.md)后登记[同前缀半周错位](/root/rivermind-data/uav_rgb/tmp/doorway-sampling-20261217-0246/pair-plan.md)。结果已知后追加[条件分布诊断](/root/rivermind-data/uav_rgb/tmp/doorway-sampling-20261217-0246/diagnosis-plan.md)、[固定策略重放](/root/rivermind-data/uav_rgb/tmp/doorway-sampling-20261217-0246/cross-plan.md)和[八轮上限](/root/rivermind-data/uav_rgb/tmp/doorway-sampling-20261217-0246/ceiling-plan.md)。CPU 双精度，seed 421、episode 0。复用上轮所有随机数，来源句独立且中途不切换。只改同题两条路径在此前实执相同且均未吸收时的随机数相关性。每题 12 条、两题共 24 条，八轮。所有判据按末轮执行。

- 单个三步前缀初始命中 1/64。每批 12 条至少一次，独立 17.2197%，六对独立耦合上限 17.3448%，任意相关上限 18.75%。命中按运动前缀算；终局成功另乘此前存活和本窗停止概率。
- [全部结果](/root/rivermind-data/uav_rgb/tmp/doorway-sampling-20261217-0246/results.json)中原甲乙从 1/2 升至 2/2，多窗仍 2/2。恢复从根两组各 4/4，实际都没有选择中立起步。指定偏离后独立 3/4，配对 0/4，后者四条全部超时。恢复题采样首碰 163/192 → 168/192，有效运动窗 513 → 496。其余每组每臂 192 条和 768 窗。不接入模型。
- [冻结重放](/root/rivermind-data/uav_rgb/tmp/doorway-sampling-20261217-0246/cross.json)中固定独立组每轮的表，换抽样后甲乙 NFF 合计 7 → 6 条；固定配对组每轮的表则为 3 → 0 条。实际独立与配对分别为 7 条、0 条。不得由单种子推出配对必然退化。
- 原甲乙两对全成概率独立 87.4984%、配对 89.2525%。单看原乙出门，至少三批支持的概率配对 89.2783%，六对独立上限 89.3045%。[上限推导](/root/rivermind-data/uav_rgb/tmp/doorway-sampling-20261217-0246/ceiling.json)只给恢复分支的乐观界，直接路径也会争夺概率。没有运行新增种子。
- 两路边际按 896 张联合路径表核对。总计 1,081,024 个数值最大误差 1.14×10⁻¹⁴ 以内。两种独立八轮递推差 1.11×10⁻¹⁶。七组独立基线复现。

```bash
cd /root/claude-code-backup-20261028/code/uav_rgb
export R=$PWD C=/root/rivermind-data/uav_rgb/tmp/doorway-sampling-20261217-0246
export V=/root/rivermind-data/uav_rgb/tmp/doorway-recovery-20261217-0034
export PYTHONPATH="$C:$R" CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python
sha256sum --quiet -c "$C/source.sha256"
(cd "$V" && sha256sum --quiet -c "$C/prior.sha256")
cd "$C"
sha256sum --quiet -c SHA256SUMS
python3 -IB recheck.py
"$P" -B check.py
```

## 更新 2026-12-17 04:15　圈外接近量、两目标梯度与大模型离线对照

[逐帧对照](/root/rivermind-data/uav_rgb/tmp/doorway-contrast-20261217-0358/report.html) · [方法与证据](/root/rivermind-data/uav_rgb/tmp/doorway-contrast-20261217-0358/report.md) · [离线包](/mnt/data/UAV-VLN-Astra-20261217.zip)

03:58:39 登记，04:04:08 锁定首轮转录。事后首帧规则亦为 12/12 后，04:08:04 新登记 8 次换帧，04:09:55 锁定转录。工作区 `gpt-6.3-astra` 默认低推理，逐题独立上下文。非单独计费 API，无服务端版本快照或可比时延。首轮单步意图 12/12，已误穿留室 4 项无解另报。更换首帧后 8/8 动作和侧别与中段来源的自然读出相同。A8、B8 冻结重读均 0/12，换帧仍全部右转。材质属于重复条件。第 7 帧之后未执行任何动作。

只读旧开发记录。每臂 6/192 路出门有解，192/192 路留室首窗可停。第 1、2、4、8 批出门梯度为零，第 3 批联合上升方向对出门有利，第 5、6、7 批不利。联合方向不等于实际 Adam 位移。与初值在 36 处各 16 路配对，A8、B8 各 34/36 处最大接近量下降，平均差 −0.198、−0.192 米，新增首碰 24/576、25/576。旧贪心 0/72 双成不变。

原图与数字均可离线核查。首次导入时错误地将主路步数与含复演的总步数比较，现已按原计费分别验证 1728/1728。首次输出重定向提前创建空比较文件，改为先输出新文件再与已存结果比较。未改历史文件或分数。

```bash
cd /root/rivermind-data/uav_rgb/tmp/doorway-contrast-20261217-0358
sha256sum --quiet -c SHA256SUMS
python3 -IB recheck.py | cmp - results.json
python3 -IB swaps.py | cmp - swaps.json
/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python -IB verify_images.py
```

## 更新 2026-12-17 04:40　原生图文、时序自监督和停止读出并行

[交互页](/root/rivermind-data/uav_rgb/tmp/doorway-parallel-20261217-0424/report.html) · [全部对照](/root/rivermind-data/uav_rgb/tmp/doorway-parallel-20261217-0424/report.md) · [离线包](/mnt/data/UAV-VLN-ABC-20261217.zip)

同一批 24 段六帧观察中，UAV-PUR-4B 原生五选一按颜色选门 48/48。换回走廊门两条原话，朝目标转 10/48，留室句 24 次全停。用门后宽窄和深浅明确区分时，48 次全右。只证明颜色与语言可对应。没有新的公寓闭环分数。

B 的未见几何四帧换序判断从 44/64 对到 64/64 对，简单 DINO 距离规则亦满分。另训运动头后两组各 24/48，均全右。C 的附加停止统计在已见符号主项从 0/2 到 2/2，换未知符号 0/2，观察混淆出现 4/336 误停。两组联合 Adam 实际步在小树完整枚举中均 48/48 提高出门期望，47/48 增幅小于仅更新出门。未证实公寓中的因果。

04:25:10–04:37:24，独立分支并行与预登记追加。UAV-PUR-4B 原生图文使用 BF16、SDPA、RTX 4090，门侧 56 次主生成与 32 次单独询问，分路二选一 144 次，五选一颜色 144 次，走廊原话和几何 96 次。模型用原生图像 token，每张 400 个。门侧主项 56/56 多一个分隔符，严格格式均失败。事后容忍一个分隔符后 16/16 选停，可解项 8/12。原话出门 10/24 朝目标转，留室 0/24。六帧按颜色指令的推理中位数 521 ms，36/48 超过半秒。未给出真实飞行性能推断。

时序预训练 80 段合成图，几何与材质分开，跨划分 0 张重复。B 只训分类头和更新视觉时序层各 32 步。另有独立 24 段拟合、24 段测试，每轮 24 个单步请求，八批后只评末轮。C 用 CPU 七组四窗符号题，区分实际 Adam 与附加统计读出。每个对照的精确命令、预测、时刻与独立验证均保存在新目录，输入摘要已冻结。

```bash
cd /root/rivermind-data/uav_rgb/tmp/doorway-parallel-20261217-0424
sha256sum --quiet -c SHA256SUMS
python3 -IB verify_bundle.py
python3 -IB verify_transfer.py
```

## 更新 2026-12-17 05:17　正前不可辨与反向指令检查

[逐题交互](/root/rivermind-data/uav_rgb/tmp/doorway-angle-20261217-0459/report.html) · [实验分析](/root/rivermind-data/uav_rgb/tmp/doorway-angle-20261217-0459/report.md) · [含原图的复算包](/mnt/data/UAV-VLN-Angle-20261217.zip)

旧相机只朝正前方时，等宽异深的 8 对布局在四个机位完全相同。正对两门后，原始 RGB 的墙地交界线能分辨 16/16。冻结 4B 直接选动作时，先提左侧就全选左，先提右侧就全选右，去图仍能复现。新六组几何里，先选图再按实执还原方向，选深 22/24，选浅 0/24，同图两句均对 0/24，全等误指 4/12。方案未通过，不接入。

给定图像和观察动作，不让模型执行转向。两次重排左右观察顺序，只有两次都对应相同机身方向才给出决定，其他情况保留分母。原始出门句转向合成走廊代理 8/12，留室句 0/12。只是单步意图，不代表真实走廊语义、探索或停稳。

05:02:04–05:05:13 主项 766 次，05:07:29–05:09:20 顺序和双图追加 340 次，05:10:52–05:12:50 新六组确认 384 次。合计 1,490 次，含重复对照。单卡 4090，BF16、SDPA，原生 UAV-PUR-4B，贪心全词表首 token。原始四组和新六组独特图像 72、84 张，无交集。先选图的相反目标合计 22/48，双序一致覆盖 42/48，其中 20 次要求选浅却指向更深。主项和确认均未达到接入条件。详细口径、控制与失败回执见实验分析。

```bash
cd /root/rivermind-data/uav_rgb/tmp/doorway-angle-20261217-0459
sha256sum --quiet -c SHA256SUMS
python3 -IB recheck.py
/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python -IB pixels.py | cmp - rgb.json
```

## 更新 2026-12-17 05:38　反向选门训练完成

[切换指令与训练曲线](/root/rivermind-data/uav_rgb/tmp/doorway-train-20261217-0528/train.html) · [训练报告](/root/rivermind-data/uav_rgb/tmp/doorway-train-20261217-0528/report.md) · [评分复算包](/mnt/data/UAV-VLN-Train-20261217.zip)

本轮用户要求启动训练，已在独立合成分叉任务完成三臂各 192 次真实 GPU 更新，每臂 18,432 次单步抽样。24 个训练几何与 12 个开发几何的 900 张原图无重复。DINOv3 和 UAV-PUR-4B 冻结。按提供的转向观察次序还原左右，只取所采动作的终局反馈，未用教师或蒸馏。

主项要求同一布局的深浅两句、两种观察顺序四次都对。乘法比较 M 在熟悉说法上 3,456/3,456，未见同义句 0/2,304，未见句尾否定 0/1,152。新措辞全部选较浅的一侧。原 T 与加法 A 各 0/6,912。同深时三臂各 6,912/6,912 仍给出方向，均不接入。只报告给定观察后的运动选择，不代表已学会找门、穿门或 STOP。

05:29:57–05:32:08 特征提取，05:32:09–05:32:21 首次训练，05:32:45 首次评估完成。给定的三帧观察次序标记与 T 的上一动作错位，另行记录后按四帧对齐。05:33:52–05:34:10 同种子、同批次复训并复核。A/M 的权重摘要与预测全部相同。两次 T 均全右。实际运行使用 GPU 0、seed 421、episode 0、Adam 0.0003。原机保留 `stage.sh`、`aligned/launch.sh` 和训练、评测记录。重新复算用以下命令，禁止覆盖已锁记录。

```bash
cd /root/rivermind-data/uav_rgb/tmp/doorway-train-20261217-0528
sha256sum --quiet -c SHA256SUMS
python3 -IB score.py | cmp - metrics.json
python3 -B verify_data.py | cmp - data-audit.json
```

## 更新 2026-12-17 08:12　0549 冻结诊断与 0752 双臂验收

**0752 双臂验收未通过。** [报告](/root/rivermind-data/uav_rgb/tmp/doorway-syntax-20261217-0752/report.md) · [登记](/root/rivermind-data/uav_rgb/tmp/doorway-syntax-20261217-0752/plan.md)。M0（原 3 对）与 M1（12 对扩展句法）均 M，同初值、24 训练几何、96×192 批、Adam 0.0003、seed 421、episode 0、同观察/采样随机流，各 192 次更新、18,432 次抽样；M0 末轮与原 aligned M 一致。主项 M0 1,470/4,608、M1 1,493/4,608；大差均 1,024/3,072，很小差 446/1,536 vs 469/1,536；M1 相对 M0 新增 32 丢 9、疑问两对 4/1,536、换句仍同侧 3,063/4,608。中性句允许任选，明确指向不等于违令，只报指向率（规则明确指向 M0 1,024/6,144、M1 4,096/6,144）；同深规则均 100% 未决。仅合成给定观察选路，失败保留，不改 V6.1，不飞行、不接入。

**勘误与审查后诊断**：原登记大/很小差组数 4,096/512 算错，实际 3,072/1,536，大差 1.557–1.8662 m；2,304 校准布局全在训练几何/特征内，属训练分位数，非独立校准；训练与评估都有句首/中/尾否定，仅算未见原句，非整语法族留出；双序 logits 完全相同由左右对齐保证，非独立证据。审查后冻结末轮补充诊断（CPU 复算，未改原始数据）：M1 全 12 对 23,040/27,648、新增 9 对 16,128/20,736（原 fit 仅老 3 对），句 17/25 各 0/2,304（16/24 各 2,304/2,304），最后 32 批仅 7/128、1/128 获奖；首/末 32 批正确动作平均概率句 17 为 22.17%→6.48%、句 25 为 22.13%→1.62%。loss 乘法使零奖样本当步直接梯度为零是事实（整批仍有非零梯度），是否导致两句退化才是假设；先查训练内反向句失败，不先归因泛化，不重训。

**0549 冻结诊断**（与 0752 分开）：[登记](/root/rivermind-data/uav_rgb/tmp/doorway-phrasing-20261217-0549/plan.md) / [分析](/root/rivermind-data/uav_rgb/tmp/doorway-phrasing-20261217-0549/audit/analysis.json)。冻结旧 M、DINOv3、4B 的只读诊断，无训练/无梯度更新；其新句、中性句和新房间只作历史复核，不作训练源或新验证集。

源码提交 `de5c54e`（树 `d12d8fd`）已镜像到 GitHub `9f57c9f` 并在线核验；实验与本地文档未入源码镜像。旧 holdout 已运行、旧 final 有借句暴露，均默认排除，不能作独立验证或待报封存数据。下轮只计划独立校准、整语法族留出、任选与明确要求暂不选分开，禁止飞行或再训练；见 [PLAN](../PLAN.md#本轮后续工作)。

## 更新 2026-12-17 09:00:26　0835 四组单步停/前进诊断

[0835 报告](/root/rivermind-data/uav_rgb/tmp/doorway-decision-20261217-0835/report.md) · [登记](/root/rivermind-data/uav_rgb/tmp/doorway-decision-20261217-0835/plan.md)。四组 R/A/B/C 各 192 次更新、每批 96 项共 192 批、Adam 0.0003、seed 421、episode 0，同批同序共享行 ID/均匀流；R/B/C 初值一致（a3def3d2…），A 加宽到 128 使用同种子不同初值（7a76b282…）；C 仅将回报 r 换为 r−0.5。R/A/B 全预测前进；C 训练拟合与熟句×新几何均 24/24，未见新句×新几何 8/24（三对 0/8、8/8、0/8，仅前置否定对通过，16 个错误全为门前留室误前进），旧措辞×新几何 4/8；passed+留室无解单列不计成功；去句/去图控制五项全对均 0/24。独立 CPU 复算 3,648 个动作逐个一致，登记/日志/评分/审计通过，模型暂不通过。仅合成单步二选一诊断，不称飞行或导航成功。下一步候选为相同条件下 C 对 B+C，先控制奖励再判断联合表示；仅写计划，禁止新训练、原场景、飞行、改源码、改原始实验目录、Git 提交或推送。
