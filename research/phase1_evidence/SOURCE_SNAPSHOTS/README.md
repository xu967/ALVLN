# SOURCE_SNAPSHOTS

只放**实验实际使用、且 GitHub 当前 main 不再逐字对应**的源码快照；其余源码只给 GitHub 路径/版本索引。

| 文件 | 来源/版本 | SHA-256 | 说明 |
|---|---|---|---|
| `train_direct_vln_v2_f6bbf592.py` | Git commit `1c9233a` 的 `proto/train_direct_vln.py` | `f6bbf592…` | v2 训练配置记录的 trainer SHA；与当前 D1/D2 版本不同 |
| `direct_vln_688acc39.py` | Git commit `1c9233a` 的 `proto/direct_vln.py` | `688acc39…` | v1/v2 共用模型定义 |
| `dino_encoder_50e899b6.py` | Git commit `1c9233a` 的 `proto/dino_encoder.py` | `50e899b6…` | 冻结 DINO 编码器 |
| `run_vln_task73_pre_repair.py` | `$D/exp-direct-dino-task65-20261204/run_vln.pre-repair.bfeee1ca.py` | `bfeee1ca…` | task73 运行时的预修复版入口；当前 HEAD 已改，不能逐字复现 trace |

v1 trainer SHA `1d961b13…` **没有保存在 Git**；D2 trainer SHA `e9ae5cb1…` 也没有单独快照（当前 Git 只有 v2 `f6bbf592…` 和 D2 后的 `a3e6364…`）。见 `MISSING_EVIDENCE.md`，不能用 v2 文件替代 v1/D2。
