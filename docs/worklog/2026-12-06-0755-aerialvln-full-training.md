# A 线：全量数据规模对照与官方 3 seed 训练

- 时间：2026-12-06 07:55
- 范围：`tools/{offline_baseline.py,run_full_scales.sh,run_full_official.sh,prepare_full_dataset.sh}`、`/root/rivermind-data/uav_rgb/alvln-{scale-*,official-seed*}`
- 结论：完成离线部分。val_seen 随数据量单调上升，val_unseen 基本持平；官方全量在 val_seen 的 0.966 是共享轨迹记忆，disjoint 子集 0.727，val_unseen 0.411。

## 做了什么

- 在 3,735 条新渲染轨迹上建 internal 与 official 两套 index：
  - official：10,101 train / 333 val_seen / 531 val_unseen。
  - internal：8,190 train + 1,380 dev，排除与 val 共享的轨迹。
- 建 10/25/50/100% 嵌套子集，dev 固定 1,380 条 / 596 轨迹。
- 四臂数据规模对照，40 epoch，单 seed，按 internal_dev 前 400 条选模；最终在全量 val_seen/val_unseen 上评估。
- 官方口径 3 seed（20261205/06/07），train 10,101，固定 40 epoch，不用 val 选模，best.pt 取最后一轮。
- 两套评估都报告共享与 disjoint 子集。

## 没做什么

- 规模曲线只有单 seed，没有三个种子的方差。
- 没有做固定 optimizer step 的对照。
- 没有在 test 上评估。
- 闭环只跑了官方 seed 20261205 的 scene 13 与 scene 10，运行中。
- 官方训练的每轮 val_seen 指标受 293 条共享轨迹影响，只用于日志，不用于选模。

## 验证到哪一步

数据规模（internal，单 seed）：

| 数据 | train 条数 | val_seen acc | val_seen F1 | val_unseen acc | val_unseen F1 |
|---|---:|---:|---:|---:|---:|
| 10% | 792 | 0.4644 | 0.2648 | 0.4378 | 0.2039 |
| 25% | 2,007 | 0.4787 | 0.2867 | 0.4329 | 0.2125 |
| 50% | 4,071 | 0.5342 | 0.3793 | 0.3917 | 0.2178 |
| 100% | 8,190 | 0.5904 | 0.4501 | 0.3990 | 0.2269 |

官方 3 seed：

| split | 条数 | acc 均值 | F1 均值 | 三次 acc |
|---|---:|---:|---:|---|
| val_seen | 333 | 0.9658 | 0.9605 | 0.9661 / 0.9656 / 0.9657 |
| val_seen disjoint | 28 | 0.7272 | 0.6949 | 0.7264 / 0.7303 / 0.7249 |
| val_unseen | 531 | 0.4109 | 0.2308 | 0.4140 / 0.4058 / 0.4130 |

## 过程中发现并修复的问题

- 训练进程没有继承 `MAX_FRAMES=520`，514 步轨迹让位置编码越界（scale-100 崩过一次）。
- 官方 index 的 531 条共享轨迹缺文本特征，训练静默只用了 9,570 条；已单独为 official 抽 10,965 条文本特征。
- 7 个进程各自默认开 88 个 torch 线程，collate 从 0.1 秒变 1.2 秒；限 2 线程后恢复到 19–60 秒/epoch。
- 每轮在 1,380 条 dev 上评估太重，改成前 400 条选模，最终仍全量评估。

## 风险与遗留

- val_seen 的 0.966 不能当作泛化；共享轨迹比例 293/320。报告必须同时给 disjoint 28 条。
- val_unseen acc 0.411 与 internal 100% 的 0.399 接近，说明数据量没有解决未见场景。
- STOP precision 在 val_unseen 只有 0.16，意味着大量错误停止。
- 离线单步准确率不是导航成功率，闭环结果待补。

## 下一步

- 补官方模型的 scene 13 / scene 10 闭环，与 F 线的旧模型对照。
- 跑 B 线全量输入消融与分叉帧评估。
- 规模曲线补第二个 seed 或固定 step 对照。
