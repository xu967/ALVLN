# 证据核验记录

核验日期：2026-12-05。核验对象：`research/phase1_evidence`（上传前本地副本）。只读，不训练、不改数据。

## 独立复核（2026-12-05）

独立复核 Agent 对上传前快照（commit `67d82b9`，100 文件）和最终工作树（101 文件）做了逐文件 SHA/原目录比对，结论 **PASS，无数据完整性阻断项**。复核指出的文档/来源问题已在最终版修复：task73/tool 的 MANIFEST source 路径、v1/D2 trainer 快照缺失说明、D2 汇总/逐帧 AUC 两口径、VERIFICATION 计数、D2 watcher rc127 注记。

## PASS

| 项 | 方法 | 结果 |
|---|---|---|
| MANIFEST 完整性 | `TOOLS/verify_manifest.py` 逐文件重算 SHA-256/字节 | **101/101 文件通过** |
| v1 指标 | 直接读取 `direct_v1/val_metrics.json` | 544/1,019 = 0.5338567；STOP TP=0/13、FP=2/1,006、AUC=0.7230463 |
| v2 指标 | 直接读取 `direct_v2/val_metrics.json` | 684/1,019 = 0.6712463；STOP TP=0/13、FP=5/1,006、AUC=0.7069124 |
| memory | 直接读取 `memory_ablation/results.json` | reset16 543/1,019、carry 571/1,019；STOP 两臂均 0/13 |
| D2 | `stopselect_d2/run_summary.json` + `val_metrics.json` | best epoch=2；529/1,019 = 0.5191364；macro-F1 .3034313；STOP AUC .7438446、TP=0/13、FP=5/1,006 |
| STOP 13 | `STOP_EVIDENCE/stop13_val.csv` | 恰好 13 行，`stop_true=1` 13/13；含 distance/v1 reset16/carry score/instruction |
| STOP 72 | `STOP_EVIDENCE/stop_positive_samples.jsonl` | 72 行；train 59 / val 13 |
| 可见性 | `STOP_EVIDENCE/stop_visibility_72.json` | 26/72 完全在 FOV 外；train 21/59、val 5/13；3 个无同类标签 |
| D2 AUC 两口径 | `val_metrics.json` / `d2_probe.json` | 0.7438446 / 0.7436152（差 0.00023） |
| 探针 | `STOP_EVIDENCE/probe_results.json` | band holdout AUC .6090；group CV .5490；paired holdout .5917；paired CV .5728 |
| task73 行数 | `actions.jsonl` / `direct_dino_trace.jsonl` / `task73_step_table.csv` | 均 75 行 |
| task73 动作 | 表内 `action_executed` 计数 | LEFT 38、RIGHT 37、FWD 0、STOP 0 |
| task73 帧 SHA | 抽查 step 0/37/74 的本地 PNG | 3/3 与表内 SHA-256 一致 |
| 视频元数据 | `VIDEO_INFO.json` 对本地 views.mp4 | bytes 2,734,568；SHA `95662181…` 一致 |
| 许可证边界 | 扫描证据包扩展名/文件 | 0 PNG/JPG/MP4/PT/BIN；无 SAGE 图像/视频/权重 |
| 链接 | 扫描所有 md 相对链接 | 0 个缺失 |

## 不能验证/限制

- 没有对全部 75 张 task73 图像做像素审阅；只核对了 3 张 SHA 和帧索引。图像本身未上传。
- 没有上传 v1/v2 原始逐帧预测（原实验未保存）；v1 的 memory per_step 是额外离线评估。
- v2 `run.log` 原目录缺失；没有伪造。
- D2 的 `DONE rc=127` 是 watcher 写的等待码，不是训练失败；训练完成的依据是 `run_summary.json`/`val_metrics.json`/`curves.jsonl`。生成该 DONE 的 watcher 脚本未入包，rc 机制只能标 UNCERTAIN。
- 13 个 val 正例和 D2 val 参与过 v1 模型选择；不是独立测试。
- 没有完整 `tools/check.sh`；本包是证据交接，不是新的训练/闭环验收。

## 结论

**材料可作为网页端 AI 独立读取和复核的第一阶段证据包；STOP 失败的原因仍未确认，不能预设为数据集、记忆、损失、结构或阈值中的某一项。**
