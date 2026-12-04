# 第一阶段实验完成情况

> “程序正常退出”不等于“指标达到验收”。下表分开记录。  
> `$D=/root/rivermind-data/uav_rgb`。

| 实验 | 类型 | 目录 | DONE/退出 | 指标 | 状态 |
|---|---|---|---|---|---|
| Direct DINO v1 | 正式训练（离线） | `$D/exp-direct-dino-v1-20261204-025625` | `DONE rc=0` 03:26:13 | 544/1,019；macro-F1 .3697665；STOP 0/13 | **已完成实验；STOP 未通过** |
| v1 overfit gate | 小样本门槛 | `.../025625/overfit` | passed=false（acc .8959538 < .90） | 4 集/173 帧；STOP AUC 1.0 | **已执行、未通过验收** |
| Direct DINO v2 | 正式训练（离线） | `$D/exp-direct-dino-sqrtinv-v2-20261204-155000` | `DONE rc=0` 16:12:18 | 684/1,019；macro-F1 .3301250；STOP 0/13 | **已完成实验；STOP 未通过** |
| v2 首次尝试 | 拒绝启动 | `...-152900` | rc=1（目录已存在） | 无 | **未执行/环境拒绝** |
| Memory reset16 vs carry | 冻结 v1 离线评估 | `$D/exp-memory-ablation-v1-best-20261204-182700` | `DONE rc=0` 18:30:11 | 543 vs 571 正确；STOP 均 0/13 | **已完成实验；STOP 未通过** |
| D2 stop_auc 选模 | 正式训练（离线） | `$D/exp-direct-dino-stopselect-v1-20261204-225442` | `run_summary` 完整；`DONE rc=127` 是 watcher 写的等待码，不是训练失败 | best epoch=2；529/1,019；macro-F1 .3034313；STOP AUC .7438446、TP 0/13 | **训练完成；STOP 未通过；D2 只改选模** |
| task73 单集闭环 | CF-SITL smoke | `$D/task73-v1-cfsitl-Yqw7XH` | `DONE rc=0` 18:38:19 | 75 步；LEFT 38/RIGHT 37/FWD 0/STOP 0；SR 0/1 | **已完成 smoke；失败；不能外推** |
| M3 retrain（主线 C++） | 正式训练 | `$D/exp-m3-retrain-20261202` | rc=0 | 开发集 locator .444/.436/.254 | **已完成但退步；当前参数不采纳** |
| 第一阶段完整闭环评测 | 多集闭环 | — | — | — | **尚未完成** |
| final 组 | 正式报数 | — | — | — | **未飞** |

## 第一阶段判定

- v1/v2 都是**离线单步诊断**，不是闭环 SR；两者 STOP recall 均 0/13。
- v2 名义单变量（inverse→sqrt_inverse）但 trainer SHA 不同；不能严格因果归因。
- memory carry 的 +28 正确帧只在参与过选模的 val 上；不是训练消融，STOP 仍 0/13。
- D2 的 stop_auc 选模把 best 从 epoch4 移到 epoch2，AUC 从 .7228 到 .7438，但 0.5 阈值仍 0/13；选模不是修复。
- task73 的单集失败只证明该集的左右振荡/零前进；不能估计总体。
