# same-start-pairs-v1

- 家族：`same-start-pairs`
- 绝对路径：`/root/rivermind-data/uav_rgb/datasets/same-start-pairs-v1`
- 证据等级：`high`；封存：`False`
- 类型：same-start / different-goal task pairs (evaluation pairs)
- 来源：tools/make_same_start_pairs.py; starts taken from the first 10 train routes of 4 SAGE-3D scenes
- 版本/schema：3dgs scene JSON with routes + multi_stage_routes (10 pairs -> 20 routes per scene)
- 许可：No license file in this derived artifact; inherits SAGE-3D CC-BY-NC-4.0 + InteriorGS non-commercial/no-redistribution terms.
- 大小：539.4 KiB（552324 B，逻辑大小）

## splits / counts

```json
{
  "scenes": 4,
  "pairs_per_scene": 10,
  "routes_per_scene": 20
}
```

```json
{
  "scenes": 4,
  "pairs": 40,
  "episodes": 80
}
```

## 格式

scene.json + pairs.png per scene.

## 来源与历史使用

Created 2026-11-29 13:37. Docs state v1 starts are the first 10 train routes, which the student trained on; v1 was retired after 2026-11-29 evening.

使用方：
- `Historical only; train.py default is v2`

## 关联与未知

related:

```json
[
  "same-start-pairs-v2 (replacement, starts skip first 25 routes)"
]
```

unknowns:

- No explicit per-pair IDs beyond scene.json routes

## 复现/核验

```bash
test -e "/root/rivermind-data/uav_rgb/datasets/same-start-pairs-v1" && echo exists
du -sh "/root/rivermind-data/uav_rgb/datasets/same-start-pairs-v1"
# 只读；封存 test 不读样本
```

## 异常提示

- 本报告的数字来自 `DATASET_INVENTORY.json`；若为派生集/子集，不能单独当作独立来源。
- 封存项只记录存在性/聚合元数据，不读样本、不导出、不调参。
