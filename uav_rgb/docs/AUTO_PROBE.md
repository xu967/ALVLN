# 实验完成后自动接手的探针

用途：起了长实验之后，不用一直守着。实验写完 `DONE`，AI 被定时消息叫醒，读结果、写文档、按计划继续下一项。
2026-12-02 第一次落地（主表三组，03:57 完成后人工接手；探针工具当天补上）。

## 1. 为什么是「定时唤醒 + 只读探针」而不是常驻轮询

- 守护进程只能保证实验自己在跑，叫不醒 AI。能叫醒 AI 的只有会话的定时消息（`schedule_create`）。
- 轮询太贵。按 ETA 排**一次性唤醒**，醒了先看 `DONE`：没完成就再排一次 +20–30 分钟，完成就接手。一次实验通常只醒 1–3 次。
- 探针本身只读：`tools/experiment_probe.py`，不启动、不杀进程、不改实验目录（除了 AI 自己写的 `AI_HANDLED` 标记）。

## 2. 工具

```bash
cd /root/claude-code-backup-20261028/code/uav_rgb
D=/root/rivermind-data/uav_rgb

# 一个实验目录的摘要（JSON）：DONE 的 rc/时间、各臂各组的报告数
.venv-tools/bin/python tools/experiment_probe.py status $D/exp-xxx

# 阻塞到 DONE 出现（也可用 setsid nohup 起成守护进程，给不看会话的场景用）
.venv-tools/bin/python tools/experiment_probe.py wait $D/exp-xxx --timeout-min 360

# 找「DONE 比基线新、还没标 AI_HANDLED」的实验目录；定时消息里就用这条
.venv-tools/bin/python tools/experiment_probe.py new --since $D/.auto_probe_since

# 自检（临时目录，不碰真实数据）
.venv-tools/bin/python tools/experiment_probe.py --self-check
```

`new` 的规则：只看数据根下一层和种子层；父目录有 `DONE` 时只报父目录；目录或任一上级有 `AI_HANDLED` 就跳过；
`DONE` 的 mtime 比基线文件旧的不报。

## 3. 标准流程（起实验时一次做完）

```bash
D=/root/rivermind-data/uav_rgb
# ① 起跑前打基线，之后只认新写出的 DONE
touch $D/.auto_probe_since
# ② 守护进程起实验（写 run.pid；完成时写 DONE）
# ③ 记下实验目录、预计完成时刻（按样本/吞吐算，不猜）
```

然后建**一次性**定时消息（`schedule_create`），时间和写法：

```
DTSTART;TZID=Asia/Shanghai:20261202T072000
RRULE:FREQ=DAILY;COUNT=1
```

提示词模板（把 `<实验目录>`、`<ETA>`、`<下一项>` 换掉）：

> 自动探针：`<实验目录>` 预计 `<ETA>` 完成。
> 1) 先跑 `cd /root/claude-code-backup-20261028/code/uav_rgb && .venv-tools/bin/python tools/experiment_probe.py new --since /root/rivermind-data/uav_rgb/.auto_probe_since`。
> 2) 输出为空：只回一行「探针：<实验> 未完成」，并**再排一个一次性唤醒**（当前时间 +20 分钟），不要做别的。
> 3) 输出里有种子目录但同实验父目录还没有 `DONE`：回一行「父目录未完成，等下一次」，同样再排 +20 分钟。
> 4) 输出非空且 `rc=0`：出表（`tools/closed_loop_report.py table …`），写进 `docs/results.md`、`docs/HANDOFF.md` §2、`progress.md`，
>    按 `docs/PLAN_2026-12-02_next.md` 的下一项继续干活；提交并 `bash tools/git_mirror_alvln.sh` 推送。
> 5) 输出 `rc≠0`：只写失败摘要到 `docs/worklog/`（命令、日志末尾、rc），**不重跑**。
> 6) 每个处理过的目录写一个 `AI_HANDLED`（时间 + 结论），避免重复触发。
> 纪律：不飞 `final` 组；不用 `pkill`；不修改正在被实验导入的代码（`sim/`、`proto/`、`train.py`）。

## 4. 幂等与防重复

- `AI_HANDLED` 写在**被处理的那个实验目录**里；`new` 会跳过它和它的所有上级/下级。
- 父目录与种子目录都有 `DONE` 时只报父目录；种子的 `DONE` 比父目录先写，所以第一次唤醒可能只看到种子目录，这时等下一次，别拿半套结果写文档。
- 基线文件 `$D/.auto_probe_since` 只在起新实验前重打；不要在实验中途重打，否则完成事件会被漏掉。
- 定时消息在会话忙时会排队，只会投递「最近一次错过的时间点」，不会堆一长串。

## 5. 取消与变体

- 查看/取消：`schedule_list` 找到标题「自动探针…」的任务，`schedule_edit` 用 `action=delete` 删掉。
- ETA 不确定（例如要等别的项目让卡）：改成 `FREQ=MINUTELY;INTERVAL=30` 的循环，`UNTIL` 设到最大等待时刻，
  提示词同 §3，但「未完成」不重排（循环自己会再来）。
- 需要跨会话：`target=new_once`（每次唤醒开同一个新会话）或 `new`（每次新会话）。上下文会丢，验证类实验建议留 `this_session`。

## 6. 第一次用的时候踩到的坑

- 2026-12-02 的 `new` 第一次跑时基线文件还没建，把数据根下全部历史 `DONE` 都报了出来。先 `touch` 基线再排定时消息。
- 父目录 `DONE` 最后才写，种子目录先写；只看「有 DONE 就干活」会把半套表当完整结果。
- `experiment_probe.py` 只读；写 `AI_HANDLED` 是接手方（AI）的职责，写在提示词里，不要指望探针自己写。
- `train.py --check` 的预计耗时 2026-12-02 按单卡 4 进程重新标定（0.11 分钟/集）；改并行度或动作窗后先重标，别拿旧 ETA 排唤醒。

## 2026-12-02 失效记录：调度窗口要盖过实验完成时间

`exp-m3-retrain-20261202` 10:17 启动、11:19 完成，旧任务 `schedule-f7619052` 的 `UNTIL` 是 10:20，最后一次投递时实验还没结束，之后任务 `ended`，没有任何提醒。
手动跑 `experiment_probe.py new` 能立即报出该目录，说明脚本没坏。

规则：

- `UNTIL` 至少写到「预计完成时间 + 2 个投递间隔」；长实验按实测最坏情况再加一天。
- 每次起实验后重设任务，不要沿用上一轮任务的窗口。
- 探针的 prompt 要包含这一轮实验的目录名和验收命令，否则提醒来了也不会处理新实验。

## 2026-12-02 15:45 补充

- 处理完一个实验目录后，先写 `<目录>/AI_HANDLED`（时间 + 一句话结论），再 `touch $D/.auto_probe_since`。前者是主幂等依据，后者防止扫描窗口无限回溯。
- 定时任务的 `prompt` 不要写死某一阶段的目录名；每起新一轮实验就更新成当轮的目录和验收命令，否则提醒来了也处理不了。
- 回执缺失是「探针没起作用」的主要观感来源：处理完要在对话里显式说「探针已接手 <目录>，结果 <一句话>」。
