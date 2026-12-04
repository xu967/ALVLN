# same-start-pairs-v2

- 家族：`same-start-pairs`
- 绝对路径：`/root/rivermind-data/uav_rgb/datasets/same-start-pairs-v2`
- 证据等级：`high`；封存：`False`
- 类型：same-start / different-goal task pairs (current evaluation pairs)
- 来源：tools/make_same_start_pairs.py --skip 25; 4 SAGE-3D scenes
- 版本/schema：3dgs scene JSON with routes + multi_stage_routes
- 许可：No license file in this derived artifact; inherits SAGE-3D CC-BY-NC-4.0 + InteriorGS non-commercial/no-redistribution terms.
- 大小：196.3 KiB（201037 B，逻辑大小）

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

scene.json per scene; no images.

## 来源与历史使用

Created 2026-11-29 18:57-18:58. Starts skip the first 25 routes to avoid student-trained starts; docs/EVAL_STANDARD.md counts 80 episodes.

使用方：
- `train.py:46 UAVRGB_PAIRS_DATA default`
- `docs/EVAL_STANDARD.md section 5.7`

## 关联与未知

related:

```json
[
  "same-start-pairs-v1",
  "SAGE-3D scenes"
]
```

unknowns:

- No images; rendered on the fly from SAGE-3D scenes

## 复现/核验

```bash
test -e "/root/rivermind-data/uav_rgb/datasets/same-start-pairs-v2" && echo exists
du -sh "/root/rivermind-data/uav_rgb/datasets/same-start-pairs-v2"
# 只读；封存 test 不读样本
```

## 异常提示

- 本报告的数字来自 `DATASET_INVENTORY.json`；若为派生集/子集，不能单独当作独立来源。
- 封存项只记录存在性/聚合元数据，不读样本、不导出、不调参。
