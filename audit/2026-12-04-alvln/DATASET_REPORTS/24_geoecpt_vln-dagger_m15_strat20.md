# geoecpt_vln dagger_m15_strat20

- 家族：`geoecpt_vln`
- 绝对路径：`/root/rivermind-data/geoecpt_vln/dagger_m15_strat20`
- 证据等级：`high`；封存：`False`
- 类型：DAgger training set (2 rounds)
- 来源：b0_odom policy rollouts on AerialVLN scenes; beta 0.50 then 0.25, seed 42
- 版本/schema：round1_beta050_seed42 / round2_beta025_seed42; dagger_index.json + summary.json
- 许可：inherits AerialVLN academic terms
- 大小：4.1 GiB（4404233518 B，逻辑大小）

## splits / counts

```json
{
  "round1": {
    "selected": 255,
    "collected": 249,
    "frames": 31007,
    "beta": 0.5
  },
  "round2": {
    "selected": 255,
    "collected": 249,
    "frames": 35482,
    "beta": 0.25
  },
  "total": {
    "trajectories": 498,
    "frames": 66489
  }
}
```

```json
{
  "trajectories": 498,
  "frames": 66489,
  "rounds": 2
}
```

## 格式

trajs/ + dagger_index.json + summary.json per round.

## 来源与历史使用

summary.json per round: rc=0, collected 249 each; frozen_benchmark_v1.json records 498 DAgger trajectories x2 repeat = 996 training episodes.

使用方：
- `geoecpt_vln training (archived)`

## 关联与未知

related:

```json
[
  "geoecpt compact_rgbd",
  "frozen_benchmark_v1.json"
]
```

unknowns:

- Only 249/255 selected collected per round; 6 dropped each round

## 复现/核验

```bash
test -e "/root/rivermind-data/geoecpt_vln/dagger_m15_strat20" && echo exists
du -sh "/root/rivermind-data/geoecpt_vln/dagger_m15_strat20"
# 只读；封存 test 不读样本
```

## 异常提示

- 本报告的数字来自 `DATASET_INVENTORY.json`；若为派生集/子集，不能单独当作独立来源。
- 封存项只记录存在性/聚合元数据，不读样本、不导出、不调参。
