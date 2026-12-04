# HANDOVER：给网页端 AI

## 1. 先读什么

1. 本文件 → `EXPERIMENT_STATUS.md`
2. `STOP_EVIDENCE/README.md` + `STOP_EVIDENCE/stop13_val.csv`
3. `CLOSED_LOOP_EVIDENCE/task73/README.md` + `task73_step_table.csv`
4. `EXPERIMENT_RESULTS/direct_v1/`、`direct_v2/`、`memory_ablation/`、`stopselect_d2/`
5. 需要全局时再读 `DATASET_INVENTORY.md` 和 `SOURCE_REFERENCES.md`

## 2. 已经能独立复核的事实

| 事实 | 原始证据 |
|---|---|
| v1 动作 544/1,019 = 0.5338567，macro-F1 0.3697665 | `EXPERIMENT_RESULTS/direct_v1/val_metrics.json` |
| v1 STOP TP=0/13、FP=2/1,006、AUC=0.7230463 | 同上 |
| v2 动作 684/1,019 = 0.6712463，macro-F1 0.3301250 | `EXPERIMENT_RESULTS/direct_v2/val_metrics.json` |
| v2 STOP TP=0/13、FP=5/1,006、AUC=0.7069124 | 同上 |
| memory reset16 543/1,019、carry 571/1,019；STOP 两臂 TP=0/13 | `EXPERIMENT_RESULTS/memory_ablation/results.json` |
| memory 逐帧 reset16/carry STOP 分数 | `EXPERIMENT_RESULTS/memory_ablation/per_step.csv` |
| D2 stop_auc best epoch=2：529/1,019、macro-F1 0.3034313、STOP AUC 0.7438446、TP=0/13 | `EXPERIMENT_RESULTS/stopselect_d2/val_metrics.json`、`run_summary.json` |
| D2 逐帧 STOP 分数 | `EXPERIMENT_RESULTS/stopselect_d2/d2_val_per_step.csv` |
| task73 75 步：LEFT 38、RIGHT 37、FWD 0、STOP 0；SR=0/1 | `CLOSED_LOOP_EVIDENCE/task73/{actions.jsonl,vln_eval.json}` |
| task73 每步 pose/action/frame SHA | `CLOSED_LOOP_EVIDENCE/task73/task73_step_table.csv` |
| 13 个 STOP 正例的距离/分数/指令 | `STOP_EVIDENCE/stop13_val.csv` |
| 72 个 STOP 正例 FOV 筛查：26/72 完全在 FOV 外 | `STOP_EVIDENCE/stop_visibility_72.json` |
| 冻结 DINO 线性探针 AUC 0.55–0.61 | `STOP_EVIDENCE/probe_results.json` |

## 3. 不能从本包直接得出的结论

- **不能说 STOP 失败只由某一项导致**。本包能排除“数据错位”和“简单记忆不足”作为充分解释；不能单独证明数据、记忆、损失、结构或阈值哪一个是根因。
- 不能把 13 个 val 正例当独立测试集：它们参与过 v1 模型选择。
- 不能把 task73 单集当总体 SR；它是 collect_val 的开发 smoke。
- 不能把 D2 的 AUC 提升当 STOP 修复：0.5 阈值下仍 TP=0/13。
- 不能从本包判断 SAGE 原始图像/视频的视觉内容：图像受许可证限制，未上传；`task73_step_table.csv` 提供帧 SHA/索引，但不是图像。

## 4. 关键限制与缺失

- SAGE-3D/InteriorGS 场景与图像：**CC-BY-NC-4.0 + 不得再分发**；本包未上传任何 SAGE 原始图像或 task73 视频。仅上传语言/动作/位姿/索引和少量 VLN 文本/轨迹点。
- 模型权重 `best.pt` 未上传（体积/权重共享权限）；只上传 checkpoint SHA。
- 没有 v1/v2 的逐帧预测文件；只有 aggregate val_metrics 和 v1 的 memory per_step。缺失导出方法见 `MISSING_EVIDENCE.md`。
- v2 的 `run.log` 原目录缺失；不能伪造。
- `final` 组未飞；sealed test 未读。
- 本包不声称第一阶段完整闭环完成。

## 5. 机器可读优先

请直接解析：

- JSON：`train_config.json`、`run_summary.json`、`val_metrics.json`、`language_check.json`、`results.json`
- CSV：`per_step.csv`、`d2_val_per_step.csv`、`stop13_val.csv`、`task73_step_table.csv`
- JSONL：`actions.jsonl`、`oracle.jsonl`、`direct_dino_trace.jsonl`、`trace.jsonl`
- Markdown 只作索引/解释，不替代原始文件。

## 6. 复核方式

```bash
cd research/phase1_evidence
python3 TOOLS/verify_manifest.py --root . --manifest MANIFEST.json
```

`verify_manifest.py` 会逐文件重算 SHA-256；任何缺失/改动的文件都会报错。
