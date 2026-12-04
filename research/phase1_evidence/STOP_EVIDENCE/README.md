# STOP_EVIDENCE

> `$D=/root/rivermind-data/uav_rgb`。

## 文件

| 文件 | 内容 | 机器可读 |
|---|---|---|
| `stop13_val.csv` | 13 个 val STOP 正例：episode、step、frame、instruction、goal、distance、v1 reset16/carry score、动作/stop、pose/yaw | CSV |
| `stop_positive_samples.jsonl` | 72 个 STOP 正例（train+val）的原始字段/路径/分数/可见性线索 | JSONL |
| `v1_stop_scores.json` | v1 13 正例/1,006 负例分数、阈值扫描 | JSON |
| `d2_probe.json` | D2 checkpoint 的 15 集/1,019 帧逐帧 STOP/动作 + task73 75 帧重放 | JSON |
| `goal_visibility_independent.json` | 13 个 val 正例的独立 bbox/FOV 复核 | JSON |
| `stop_visibility_72.json` | 72 个正例的最近同类 bbox FOV 筛查（26/72 完全在外） | JSON |
| `goal_category_coverage.json` | 13 正例 goal 类别与训练 goal/labels 覆盖 | JSON |
| `probe_results.json` | 冻结 DINO 线性探针 band/paired、holdout/group CV | JSON |
| `data_integrity.json` | 源 collect→640 的逐行标签/帧/位姿核验 | JSON |

## 最重要的数字

- v1 0.5 阈值：TP=0/13、FP=2/1,006、AUC=0.7230；v2：TP=0/13、FP=5/1,006、AUC=0.7069。
- D2：TP=0/13、FP=5/1,006、AUC=0.7438（`val_metrics.json` 汇总口径）；逐帧重放 `d2_probe.json` 的 AUC=0.7436（差 0.00023，来自实现/数值路径）；0.4 阈值 TP=1/13、FP=14/1,006。
- 72 正例：26/72（36.1%）最近目标 bbox 完全在 FOV 外；train 21/59、val 5/13。
- 冻结 DINO 均值线性探针：band holdout AUC 0.609；group CV 0.549；paired holdout 0.592；paired CV 0.573。

## 缺失

- **没有上传 STOP 正例的连续图像/终点图**：SAGE/InteriorGS 许可禁止再分发；只上传帧索引/位姿/语言/动作/分数。
- 没有 v1/v2 原始逐帧预测（v1/v2 只存 aggregate）；v1 的 `per_step.csv` 在 memory_ablation，是额外离线评估。
- 没有 D2 闭环；D2 是离线训练/验证。

## 复核

```bash
python3 TOOLS/verify_manifest.py --root . --manifest MANIFEST.json
```

`stop13_val.csv` 的 `v1_reset16_stop_score`/`v1_carry_stop_score` 来自 memory `per_step.csv`；`d2_probe.json` 的 D2 分数由 `TOOLS/d2_stop_scores.py` 生成；`probe_results.json` 由 `TOOLS/stop_feature_probe.py` 生成；`stop_visibility_72.json` 由 `TOOLS/stop_visibility_72.py` 生成。
