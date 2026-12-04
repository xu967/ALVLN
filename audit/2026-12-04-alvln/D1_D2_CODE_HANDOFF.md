# D1/D2 代码改动与实验交接（2026-12-04）

## 0. 范围

- D1：Direct DINO 的 STOP 概率诊断记录；**不改变动作、STOP 阈值、权重或训练**。
- D2：`proto/train_direct_vln.py` 新增 `--select-metric`，可选 `action_macro_f1`（默认，保持旧行为）、`stop_auc`、`combined`；**只改变 best checkpoint 选择，不改变 loss、数据、模型结构或阈值**。
- 原仓库未改数据/权重；只改产品代码中的诊断与选模选项。

## 1. D1：STOP 概率诊断

### 1.1 文件

| 文件 | 改动 |
|---|---|
| `proto/direct_dino_adapter.py` | `DirectDinoResult` 增加 `stop_prob: float | None`；`step()` 从 `model.act()` 读取 `stop_prob`，在 action/task_stop/timeout 结果中带上 |
| `sim/3dgs/run_vln.py` | `DirectDinoEpisodePolicy` 记录 `self.stop_prob`，并设置 `last_decision={"stop_prob": ...}`；`collect_3dgs` 会把 `last_decision` 写进 actions.jsonl |
| `proto/test_direct_dino_adapter.py` | 断言 task_stop 的 `stop_prob` 和 policy 的 `last_decision["stop_prob"]` |

### 1.2 行为

- 不改变 `stop_prob >= 0.5` 的 STOP 判定。
- 不改变动作选择、类权重、checkpoint、数据。
- 未来 direct_dino 的 `actions.jsonl` 会多一个 `stop_prob` 字段；旧数据文件不变。
- 这正好补上 task73 trace 没有 raw stop prob 的缺口；现有 task73 仍只能靠离线重放补分数。

### 1.3 验证

```bash
cd /root/claude-code-backup-20261028/code/uav_rgb
CUDA_VISIBLE_DEVICES="" /root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python \
  -m unittest proto.test_direct_dino_adapter
```

结果：**19 tests OK**（2026-12-04 本机）。

## 2. D2：STOP-aware checkpoint 选择

### 2.1 文件

| 文件 | 改动 |
|---|---|
| `proto/train_direct_vln.py` | 新增 `SELECT_METRIC`、`selection_score()`、`--select-metric`；epoch 的 `improved`/best checkpoint/早停使用所选指标；`curves.jsonl`、checkpoint meta、`train_config.json`、`run_summary.json` 记录 `select_metric`、`selection_score`、`best_selection_score`、`best_stop_auc` |
| `proto/test_direct_vln.py` | 测试默认值、三种分数和 `combined` 缺失值 |

### 2.2 指标定义

```text
action_macro_f1 = val_metrics["action"]["macro_f1"]       # 旧默认
stop_auc        = val_metrics["stop"]["auc"]
combined        = 0.5 * action_macro_f1 + 0.5 * stop_auc   # 两项都非空才算
```

- 默认值仍是 `action_macro_f1`，旧命令行为不变。
- `stop_auc` 只按 STOP 排序质量选模，不把动作 macro-F1 当门槛；这是 D2 的实验臂。
- `combined` 是等权诊断臂；如果动作 macro-F1 差距大于 STOP AUC 差距，仍可能选回动作最优 epoch。

### 2.3 验证

```bash
CUDA_VISIBLE_DEVICES="" /root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python \
  -m unittest proto.test_direct_vln
```

结果：**15 tests OK**（2026-12-04 本机；与 D1 合计 34 tests OK）。

## 3. D2 实验

- 运行目录：`/root/rivermind-data/uav_rgb/exp-direct-dino-stopselect-v1-20261204-225442`
- 命令：`proto/train_direct_vln.py --mode train --select-metric stop_auc`，数据/seed/超参与 v1 相同；`--allow-existing` 只允许 run.log/run.pid。
- 状态：**完成**（2026-12-04 22:54–23:09，rc=0；4 epochs，early stop；825.65 s）。
- best checkpoint：epoch 2，`best.pt` SHA-256 `7f826f27643c6f7b446b4a1ac9679eb1b2bc0960e87291c883301fb9fd3ad45f`。
- best val（15 集 / 1,019 帧）：action 正确 **529/1,019 = 0.5191364**，macro-F1 **0.3034313**；STOP TP=0/13、FP=5/1,006、FN=13、TN=1,001，AUC **0.7438446**、recall=0。
- epoch 4（动作 macro-F1 更高，但未被 stop_auc 选为 best）：macro-F1 **0.3673982**、STOP AUC **0.7228169**；说明 D2 确实把 best 从 epoch4 移到 epoch2，STOP AUC +0.021，但阈值 0.5 下仍然 TP=0。
- 与 v1 对照：v1 action-only 选 epoch4（macro-F1 0.3697665、STOP AUC 0.7230463、TP=0/13、FP=2/1,006）。D2 的 epoch4 指标接近但不逐位相同（训练代码/数值路径不同），不能当严格单变量。
- D2 逐帧复核（`scripts/d2_stop_scores.py`）：AUC 0.7436；0.5 下 TP0/13、FP5/1,006；0.4 下 TP1/13、FP14/1,006；task73 75 帧重放 LEFT60/RIGHT15/FWD0/STOP0，stop_max 0.0327（v1 38/37/0/0，0.0301）。D2 选模改变动作平衡，但没有产生前进或 STOP。详见 `STOP_PROBE_RESULTS.md`。
- 限制：单 seed；val 参与过 v1 模型选择；没有独立 test；D2 只证明“选模可以保留更好的 STOP AUC”，没有证明 STOP recall/泛化/阈值校准改善。

## 4. 未做

- 没有改 STOP 阈值、动作表、类权重、模型结构或数据。
- 没有跑闭环/真机；D2 是离线单步验证。
- 没有把 D2 的 checkpoint 接入 `run_vln`（入口仍只授权 v1 best.pt）；需要另开授权。
- 没有在 sealed test 上调参。

## 5. 发布

- 审计包：`audit/2026-12-04-alvln` 分支（commit `c6f331a`，基于 `main@49393fb`）。
- 源仓库提交：`9270c0c`（D1/D2 代码 + 发布说明/工作日志/progress）+ `0d617bc`（测试在缺 transformers 时跳过）。
- GitHub 代码分支：`feat/stop-aware-d1-d2`，基于 `main@49393fb`；代码 commit `e2c1ed8`、文档 commit `b309786`、测试 commit `1165839`。https://github.com/xu967/ALVLN/tree/feat/stop-aware-d1-d2
