# 当前交接 · 2026-12-17

## 会话分工 · 2026-12-17

WorkBuddy（牛马）负责代码修改、测试与启动训练；Codex 负责计划、进度核对、审查变更与验收。执行单见 `/mnt/data/UAV-VLN-WorkBuddy-plan-20261217.md`。工作仅限本项目与指定数据目录，保留原有未提交工作；本轮源码提交经用户授权完成：主仓 `de5c54e`（树 `d12d8fd`）→ GitHub `9f57c9f`，本地文档仍未提交。

## 先确认任务

840865 公寓卧室的公共走廊出口。每次只给一条中文指令，从相同 READY 独立飞行。出门要完整过门并在走廊侧停稳，留室要在卧室侧门前停稳。卫生间门是干扰项。门编号、位姿、地图、渲染深度、评分与参考航线不得进入策略。

[正式入口和授权](experiments/2026-12-14-doorway.md#复现条件与判定)使用发布版 V6.1。无教师研究从 `train.py doorway_transfer` 进入，默认 probe 也会飞。现在只读已有结果，不启动原试验。`--student` 仅用于历史复现。不要恢复 GRU、教师示范或蒸馏。

## 当前状态

### 2026-12-17　0835 四组单步停/前进诊断验收未通过

[0835 报告](/root/rivermind-data/uav_rgb/tmp/doorway-decision-20261217-0835/report.md) · [登记](/root/rivermind-data/uav_rgb/tmp/doorway-decision-20261217-0835/plan.md)。四组 R/A/B/C 各 192 次更新；R/B/C 初值一致（a3def3d2…），A 加宽到 128 使用同种子不同初值（7a76b282…）；仅合成离线四帧历史二选一诊断，不改动作表、不称导航成功。R/A/B 全预测前进；C 只改回报为 r−0.5，训练与熟句×新几何均 24/24，未见新句×新几何 8/24（三对 0/8、8/8、0/8，仅前置否定对通过，16 个错误全为门前留室误前进），旧措辞 4/8；无解 passed+留室单列；去句/去图控制五项全对均 0/24。独立 CPU 复算 3,648 动作逐个一致，日志/评分/审计通过，模型暂不通过。

下一步候选：相同条件下 C 对 B+C，先控制奖励再判断联合表示；仅写计划，不做新训练、原场景、飞行、源码或原始实验目录修改、Git 提交或推送。

### 2026-12-17　0752 双臂扩展句法验收未通过（0549 冻结诊断分开）

[0752 报告](/root/rivermind-data/uav_rgb/tmp/doorway-syntax-20261217-0752/report.md) · [原始登记](/root/rivermind-data/uav_rgb/tmp/doorway-syntax-20261217-0752/plan.md)。M0（原 3 对）与 M1（12 对扩展句法）都用 M，同初值、同 24 训练几何、96×192 批、Adam 0.0003、seed 421、episode 0、同观察与采样随机流，各 192 次更新/18,432 次抽样；M0 末轮摘要与原 aligned M 一致。新 8 几何 200 张图与新句与前轮材料无交集。仅合成给定观察选路，不改 V6.1、不飞行、不接入。

主项（同布局同句对两句两序四次全对）：M0 `1,470/4,608`（0.3190），M1 `1,493/4,608`（0.3240）；大差 `1,024/3,072` 两臂相同，很小差 M0 `446/1,536`、M1 `469/1,536`；两臂单句准确率约 0.65。同深规则均 9,216/9,216 未决；中性句允许任选，明确指向不等于违令，规则明确指向 M0 `1,024/6,144`、M1 `4,096/6,144`（只报指向率，不评价谁更差）。失败保留，不接入。

**勘误与补充**：原登记组数 `4,096/512` 算错，实际 `3,072/1,536`；大差范围 `1.557–1.8662 m`。2,304 校准布局全部由训练几何/特征构成，属训练分位数，不是独立校准；训练与评估都有句首/中/尾否定，仅算未见原句，非整语法族留出；双序 logits 完全相同由左右对齐保证，非独立证据。独立核对：M1 新增 32 丢 9、疑问两对 `4/1,536`、换句仍同侧 `3,063/4,608`。审查后冻结末轮补充诊断（CPU 复算，未改原始数据）：M1 全 12 对 `23,040/27,648`、新增 9 对 `16,128/20,736`（原 fit 仅老 3 对），句 17/25 各 `0/2,304`（16/24 各 `2,304/2,304`），最后 32 批仅 `7/128`、`1/128` 获奖；首/末 32 批正确动作平均概率句 17 为 22.17%→6.48%、句 25 为 22.13%→1.62%。loss 乘法使零奖样本当步直接梯度为零是事实（整批仍有非零梯度，192 步最小梯度范数 >0.23）；零奖采样是否导致两句退化才是假设。优先排查训练内反向句失败，不先归因泛化，无需重训。

**0549 冻结诊断**（独立记录，无训练/无梯度更新，冻结旧 M、DINOv3、4B）：见 [plan](/root/rivermind-data/uav_rgb/tmp/doorway-phrasing-20261217-0549/plan.md) 与 [analysis](/root/rivermind-data/uav_rgb/tmp/doorway-phrasing-20261217-0549/audit/analysis.json)；其 12 对新句、4 中性句和 8 个新房间只作历史复核，不作 0752 训练源或新验证集。0528 的 T/A/M 三臂训练另列如下。

### 此前 0528 三臂（保留）

[切换指令与训练曲线](/root/rivermind-data/uav_rgb/tmp/doorway-train-20261217-0528/train.html) · [训练报告](/root/rivermind-data/uav_rgb/tmp/doorway-train-20261217-0528/report.md) · [评分复算包](/mnt/data/UAV-VLN-Train-20261217.zip)

2026-12-17 在独立合成分叉任务完成三臂各 192 次真实 GPU 更新，每臂 18,432 次单步抽样。24 个训练几何与 12 个开发几何的 900 张原图无重复。DINOv3 和 UAV-PUR-4B 冻结。按提供的转向观察次序还原左右，只取所采动作的终局反馈，未用教师或蒸馏。

主项要求同一布局的深浅两句、两种观察顺序四次都对。乘法比较 M 在熟悉说法上 3,456/3,456，未见同义句 0/2,304，未见句尾否定 0/1,152。新措辞全部选较浅的一侧。原 T 与加法 A 各 0/6,912。同深时三臂各 6,912/6,912 仍给出方向，均不接入。只报告给定观察后的运动选择，不代表已学会找门、穿门或 STOP。

最终采用四帧对齐协议。检查点在 [aligned/run](/root/rivermind-data/uav_rgb/tmp/doorway-train-20261217-0528/aligned/run/)，分别为 `T.pt`、`A.pt`、`M.pt`。首次三帧结果仅留作对照。不能把 M 当成原版 Transformer 加载。只保存了末轮参数，没有可直接续训的优化器状态。无后台作业。参见[下一项](PLAN.md#本轮后续工作)。

### 之前的证据

[之前的单步试验与梯度复算](/root/rivermind-data/uav_rgb/tmp/doorway-contrast-20261217-0358/report.md)记录了 192 条近门路径中仅 6 条有出门停点、192 条首窗即可留室。原机保存的三范数不能还原逐批 Adam 位移。

1. [原始迁移报告](/root/rivermind-data/uav_rgb/tmp/doorway-transfer-20261216-0323/audit/UAV-VLN-transfer-20261216.html)和[失败录像](/root/rivermind-data/uav_rgb/tmp/doorway-transfer-20261216-0323/videos/transformer-A-Ff000.mp4)。A 的运动与 STOP 均看句子，B 只有 STOP 看句子。两组圈外各 0/72 双成，144/144 次全右至超时，主动 STOP、停稳、碰撞含迟碰各 0/144，留室误穿 0/72。每次 64 窗约转 3.04 圈。两条标准句另测授权，拒绝 0/2。
2. [同末帧对照](/root/rivermind-data/uav_rgb/tmp/doorway-history-20261216-1318/report.html)与[末动作对照](/root/rivermind-data/uav_rgb/tmp/doorway-action-20261216-1753/report.html)显示图文和实执会改变分数，仍没有按门侧稳定改变决策。保留末轮头的模块替换共 24,576 项，两种转向均超过前进和中立。跟随镜头平滑、实执反转和机身累计偏航要分开读。
3. [首批偏置与停窗](/root/rivermind-data/uav_rgb/tmp/doorway-gradient-20261216-1849/result.md)和[合成读出对照](/root/rivermind-data/uav_rgb/tmp/doorway-feature-20261216-1938/result.md)已经完成。初始八步 STOP 上界 2.841%，不要通过降低阈值或加固定偏移掩盖失败。
4. 冻结语句、单目特征和同样的实执历史，补采了当前图文融合及四个时序块。主项固定 k=7、NN 与 FF。第一个块入口已有首帧差分，只有中段的独立交互从第一个块输出开始出现。A8、B8 的 8 组相对分差均未按门侧正确反转，且各 32/32 行右转。绝对 STOP 在固定表示、当前偏置与等长读出下各 0/32 可达。
5. [四窗基线](/root/rivermind-data/uav_rgb/tmp/doorway-timing-20261217-0014/result.md)与[恢复和首帧](/root/rivermind-data/uav_rgb/tmp/doorway-recovery-20261217-0034/result.md)已复核。固定步号、句子与实执时，保留早期观察能减少部分误停，但未知输入仍回到初值。误停变成超时也算失败。
6. [上一轮配对](/root/rivermind-data/uav_rgb/tmp/doorway-sampling-20261217-0246/result.md)只改同批采样相关性，原七组独立基线全部复现。原乙出门 FFF 多一批命中，恢复题 NFF 两题共从 7 条变成 0 条，给定偏离后 4 条全超时。不要改配对顺序、随机种子、系数或回灌成功路径。当前没有待恢复作业，见[下一步](PLAN.md#本轮后续工作)。

## 复核顺序

原机按下列步骤执行。解压包里只需前两项复算，原图审计依赖原机另存的图像。NumPy 和 Pillow 使用已有环境。

```bash
cd /root/rivermind-data/uav_rgb/tmp/doorway-train-20261217-0528
sha256sum --quiet -c SHA256SUMS
python3 -IB score.py | cmp - metrics.json
python3 -B verify_data.py | cmp - data-audit.json
```

[上轮相机与顺序对照](/root/rivermind-data/uav_rgb/tmp/doorway-angle-20261217-0459/report.md)发现先选图能挑出较深的门，反向指令却失败。仍须单独检验未见中文和同深时的误指。不得回灌开发回答。

## 代码入口

- [位置、来源句和实执](../proto/doorway_sampling.py) → [图文和时序](../proto/doorway_transformer.py) → [双句终局回报](../proto/doorway_returns.py) → [每批一次更新](../proto/doorway_transfer.py)。
- [物理复演与余滑](../sim/3dgs/doorway_rollout.py)和[评测](../proto/doorway_coverage.py)独立于策略。正式入口的 `requests.json`、`vln_eval.json` 和退出码都要看。拒绝和执行失败保留分母。
- [新中文离线读出](/root/rivermind-data/uav_rgb/tmp/doorway-joint-20261216-1236/offline_sentence.py)只读取单句、图块和实执，不能指挥飞行。历史回放、接管和自主成绩分别统计。

## 不得复用

seed 421，episode 0。当前只用已开放的合成小树。保护原公寓、旧首次确认 32 处、留出 16 处、封存口语 64 句、已锁分的新措辞 32 对、840818 和其他既有封存/锁定数据。旧 `holdout` 已运行，旧 `final` 有借句暴露，二者默认排除，不能作为独立验证或待报复数（见 [EVAL_STANDARD](EVAL_STANDARD.md)）。不能把评测轨迹或分数送回训练。详见[工程规范](ENGINEERING_RULES.md)、[实验口径](EVAL_STANDARD.md)和[本轮记录](worklog/2026-12-16-0320-doorway-transfer.md)。

## 历史索引

12 月 8 日的[已建库分层方案](PLAN_2026-12-08_hierarchical_grounder.md)与[12 月 13 日基线复核](worklog/2026-12-13-2041-vln-protocol.md)仅用于追溯。查阅已移除的旧计划、工具和实验记录可在本仓执行以下只读命令。

```bash
git show 0d617bc:docs/PLAN_2026-11-29_language_student.md
git show 4747cde:docs/experiments/2026-12-02-e1-decision.md
git show 0d617bc:tools/probe_topk_coverage.py
git show 0d617bc:tools/probe_goal_likelihood.py
git show 0d617bc:sim/cf_sitl/gz/README.md
git show e868f94:docs/archive/experiments/2026-10-29-teacher-traverse-ablations.md
```
