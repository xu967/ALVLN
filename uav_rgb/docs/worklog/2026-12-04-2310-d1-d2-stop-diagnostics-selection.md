# D1/D2：STOP 概率诊断与 STOP-aware 选模

- 时间：2026-12-04 23:10（Asia/Shanghai）
- 范围：`proto/direct_dino_adapter.py`、`sim/3dgs/run_vln.py`、`proto/train_direct_vln.py` 及对应测试；D2 单臂训练。
- 性质：诊断/选模改动，不是 STOP 阈值或模型结构改动。

## 做了什么

### D1：STOP 概率诊断

- `DirectDinoResult` 增加 `stop_prob`；`DirectDinoAdapter.step()` 从 `model.act()` 的 `stop_prob` 读取，并在 action/task_stop/timeout/invalid_action 结果中携带。
- `DirectDinoEpisodePolicy` 记录 `stop_prob` 到 `last_decision`；`collect_3dgs` 已有逻辑会把 `last_decision` 写进 `actions.jsonl`，因此后续 direct_dino 闭环可直接看到 STOP 分数，不再必须靠离线重放。
- 不改 `stop_prob >= 0.5` 判定、动作选择、阈值、权重或数据。

### D2：可选 STOP-aware checkpoint 选择

- `proto/train_direct_vln.py` 新增 `SELECT_METRIC`、`selection_score()`、`--select-metric`：
  - `action_macro_f1`（默认，保持旧行为）；
  - `stop_auc`；
  - `combined = 0.5*action_macro_f1 + 0.5*stop_auc`。
- epoch 的 `improved`、best checkpoint、早停使用所选指标；`curves.jsonl`、checkpoint meta、`train_config.json`、`run_summary.json` 记录 `select_metric`、`selection_score`、`best_selection_score`、`best_stop_auc`。
- 修正文档中“验证按 episode 整段延续”的旧说法：实际是 16 帧 chunk、每 chunk 清零；`val_metrics.json` 的 note 同步。

### D2 实验

- 目录：`/root/rivermind-data/uav_rgb/exp-direct-dino-stopselect-v1-20261204-225442`
- 命令：`proto/train_direct_vln.py --mode train --select-metric stop_auc`，数据/seed/超参与 v1 相同；`--allow-existing` 只允许 run.log/run.pid。
- 结果：4 epochs，early stop，825.65 s；best epoch=2，`best.pt` SHA-256 `7f826f27643c6f7b446b4a1ac9679eb1b2bc0960e87291c883301fb9fd3ad45f`。
- best val（15 集 / 1,019 帧）：动作 **529/1,019 = 0.5191364**，macro-F1 **0.3034313**；STOP TP=0/13、FP=5/1,006、FN=13、TN=1,001，AUC **0.7438446**，recall=0。
- epoch 4（动作 macro-F1 更高但未被 stop_auc 选中）：macro-F1 0.3673982，STOP AUC 0.7228169。说明选模确实从 epoch4 移到 epoch2，STOP AUC +0.021，但阈值 0.5 下仍然 TP=0。
- 对照：v1 action-only 选 epoch4，macro-F1 0.3697665、STOP AUC 0.7230463、TP=0/13、FP=2/1,006。D2 的 epoch4 指标接近但不逐位相同，不能作严格单变量。

## 没做什么

- 未改 STOP 阈值 0.5、动作表、类权重、模型结构或数据。
- 未跑闭环/真机；D2 是离线单步验证。
- 未把 D2 checkpoint 接进 `run_vln`（入口仍只授权 v1 best.pt）。
- 未在 sealed test 上调参；val 参与过 v1 模型选择，D2 结果不是独立泛化。
- 完整 `tools/check.sh` 未完成；本轮跑了针对性 CPU 单测 34 项（`proto.test_direct_vln` + `proto.test_direct_dino_adapter`），全部 OK。`--python-only` 门禁在 300 s 超时被终止（rc=143），不是测试失败。

## 验证到哪一步

| 项 | 结果 |
|---|---|
| D1 adapter/policy 单测 | 19 tests OK |
| D2 selection 单测 | 15 tests OK |
| 合计 | 34 tests OK |
| D2 训练 | rc=0，4 epochs，best epoch=2，run_summary/val_metrics/DONE 已落盘 |
| STOP 召回 | 0/13；比 v1 未改善；AUC 0.7438 高于 v1 0.7230 |
| 闭环 | 未跑 |
