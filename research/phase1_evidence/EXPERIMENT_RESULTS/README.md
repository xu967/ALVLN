# EXPERIMENT_RESULTS

| 目录 | 内容 | 备注 |
|---|---|---|
| `direct_v1/` | train_config、run_summary、val_metrics、language_check、curves.jsonl、run.log、overfit.log、DONE | `DONE rc=0`；overfit gate passed=false；无 best.pt |
| `direct_v2/` | train_config、run_summary、val_metrics、language_check、curves.jsonl、DONE | **无 run.log**；无 overfit；`DONE rc=0` |
| `memory_ablation/` | config、results、per_step.csv、run.log、DONE、evaluate_memory_ablation.py | `DONE rc=0`；冻结 v1，不训练 |
| `stopselect_d2/` | train_config、run_summary、val_metrics、language_check、curves、run.log、d2_val_per_step.csv、DONE | 训练完成；`DONE rc=127` 是 watcher 等待码，不是训练失败；见 run_summary |
| `overfit_runs/024727|025019|025231|025625/` | 每个 run 的 metrics/run_summary/curves/language_check/overfit.log | 都是小样本 gate；passed=false |

## 关键分母

- v1/v2：val 15 集 / 1,019 帧；STOP 13 正 / 1,006 负。
- memory：同一 15 集 / 1,019 帧。
- D2：同一 15 集 / 1,019 帧；best epoch=2。
- overfit：4 集 / 173 帧（025625 等）；thresholds 见 metrics。

## 不要混淆

- `val_metrics.json` 是离线单步诊断，不是闭环 SR。
- `per_step.csv`（memory）是冻结 v1 的离线评估；不是 v1 训练时预测。
- D2 的 `d2_val_per_step.csv` 是 2026-12-05 用 D2 best.pt 离线重跑，非训练日志。
- `DONE rc=0` 只表示进程正常退出，不表示指标验收通过。
