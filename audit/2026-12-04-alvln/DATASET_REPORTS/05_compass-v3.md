# compass-v3

- 家族：`compass`
- 绝对路径：`/root/rivermind-data/uav_rgb/datasets/compass-v3`
- 证据等级：`high`；封存：`False`
- 类型：incremental superset: 3 unseen scenes expanded to 24k poses
- 来源：tools/make_compass_data.py; 4 scenes symlinked from compass-v2
- 版本/schema：uavrgb.compass_data.v1
- 许可：No license file in this derived artifact; inherits SAGE-3D CC-BY-NC-4.0 + InteriorGS non-commercial/no-redistribution terms.
- 大小：6.4 GiB（6838700981 B，逻辑大小）

## splits / counts

```json
{
  "new_scenes": [
    "sage3d_839934",
    "sage3d_840865",
    "sage3d_841980"
  ],
  "symlinked_from_v2": [
    "sage3d_839992",
    "sage3d_840139",
    "sage3d_841012",
    "sage3d_841150"
  ],
  "pose_counts_logical": {
    "sage3d_839934": 24000,
    "sage3d_839992": 24000,
    "sage3d_840139": 24000,
    "sage3d_840865": 24000,
    "sage3d_841012": 24000,
    "sage3d_841150": 24000,
    "sage3d_841980": 24000
  }
}
```

```json
{
  "scenes": 7,
  "poses_logical": 168000,
  "poses_new": 72000,
  "images_new": 72000
}
```

## 格式

Same as compass-v1; 4 symlinks to v2.

## 来源与历史使用

Created 2026-11-29 15:39-15:52. Sampled 839934/000000.jpg is byte-identical to v1, confirming reuse of v1's first 3k poses plus 21k new.

使用方：
- `docs/experiments/2026-11-30-bearing-net-m4-0c.md (compass-v3 bearing nets)`

## 关联与未知

related:

```json
[
  "compass-v2 (superset edge)",
  "compass-v4 (v4 symlinks 4 v3 scenes)"
]
```

unknowns:

- Only sampled equality of reused prefix

## 复现/核验

```bash
test -e "/root/rivermind-data/uav_rgb/datasets/compass-v3" && echo exists
du -sh "/root/rivermind-data/uav_rgb/datasets/compass-v3"
# 只读；封存 test 不读样本
```

## 异常提示

- 本报告的数字来自 `DATASET_INVENTORY.json`；若为派生集/子集，不能单独当作独立来源。
- 封存项只记录存在性/聚合元数据，不读样本、不导出、不调参。
