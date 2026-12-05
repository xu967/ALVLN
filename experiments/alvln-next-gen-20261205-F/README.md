# 实验线 F：跨场景闭环

- 日期：2026-12-05
- 状态：完成（C3 在 scene 10/12 各缺 1 次重复）
- 数据：AerialVLN-S val_seen scene 10/12/5，val_unseen scene 13/24
- 输入：RGB + 语言；不调参、不选模

## 问题

A–D 四线全部只在 scene 3 的 29 条 episode 上做。需要知道结论是否只对 scene 3 成立，以及模型在从未参与选模的场景上表现如何。

## 设计

| split | scene | episode 数 | 模型 | 重复 |
|---|---|---:|---|---:|
| val_seen | 10 | 81 | V5 token、C3 | 2 |
| val_seen | 12 | 47 | V5 token、C3 | 2 |
| val_seen | 5 | 46 | V5 token、C3 | 2 |
| val_unseen | 13 | 88 | V5 token、C3 | 2 |
| val_unseen | 24 | 46 | V5 token、C3 | 2 |

- 每次只启动一个 Unreal 场景，端口 41451，独占；跑完切换下一个场景。
- 官方 SR、stopped SR、NE、SPL、提前停止、正确 STOP、转向振荡按场景分别统计。
- val_unseen 不参与任何模型选择；C3 只在 val_seen 上按离线准确率选过 checkpoint。

## 口径

与 B/C/D 相同：官方 SR = ended 且最终 XY ≤20 m；stopped SR 要求主动 STOP；提前停止是 STOP 且最终 >20 m。单次运行不可复现，报 2 次均值和各次值。

## 复现

```bash
python3 -I tools/airvln_adapter.py --backend airsim --split val_seen --scene 10 \
  --policy model --ckpt .../best.pt --out cl_v5_s10_r1.jsonl --score
python3 -I tools/closed_loop_analysis.py --gt ... --scene 10 --preds ... --out analysis.json
```

## 没做什么

- 没有跑全部 8 个 val_seen 场景或全部 5 个 val_unseen 场景。
- 没有在跨场景结果上重新选模或调阈值。
- 没有跑 test。
- 场景与 env 目录按 `env_N` 对应 `scene_id=N` 使用，与 scene 3 的历史用法一致；没有额外核对每个 env 的资产版本。

## 结果（2026-12-06 04:51）

| split | 模型 | 官方 SR | OSR | NE | 提前停止 |
|---|---|---:|---:|---:|---:|
| val_seen | V5 | 0.0259 | 0.0948 | 117.6 m | 0.96–0.99 |
| val_seen | C3 | 0.0144 | 0.1034 | 125.4 m | 0.23–0.79 |
| val_unseen | V5 | 0.1231 | 0.2313 | 48.8 m | 0.87–0.88 |
| val_unseen | C3 | 0.0746 | 0.2649 | 68.1 m | 0.21–0.48 |

- V5 主要靠提前停止拿到 SR；C3 更接近目标但经常不停。
- 未见场景 SR/OSR 高于已见场景，本轮未做逐集归因，不能直接当作泛化能力。
- C3 在 scene 10/12 各缺 1 次重复，原因是并行渲染下超时。
