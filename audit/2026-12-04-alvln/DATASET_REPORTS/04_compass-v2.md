# compass-v2

- 家族：`compass`
- 绝对路径：`/root/rivermind-data/uav_rgb/datasets/compass-v2`
- 证据等级：`high`；封存：`False`
- 类型：incremental superset of compass-v1 (4 scenes expanded to 24k poses)
- 来源：tools/make_compass_data.py; reuses 3 compass-v1 scene dirs via symlink
- 版本/schema：uavrgb.compass_data.v1
- 许可：No license file in this derived artifact; inherits SAGE-3D CC-BY-NC-4.0 + InteriorGS non-commercial/no-redistribution terms.
- 大小：8.6 GiB（9275453383 B，逻辑大小）

## splits / counts

```json
{
  "new_scenes": [
    "sage3d_839992",
    "sage3d_840139",
    "sage3d_841012",
    "sage3d_841150"
  ],
  "symlinked_from_v1": [
    "sage3d_839934",
    "sage3d_840865",
    "sage3d_841980"
  ],
  "pose_counts_logical": {
    "sage3d_839934": 3000,
    "sage3d_839992": 24000,
    "sage3d_840139": 24000,
    "sage3d_840865": 3000,
    "sage3d_841012": 24000,
    "sage3d_841150": 24000,
    "sage3d_841980": 2000
  }
}
```

```json
{
  "scenes": 7,
  "poses_logical": 104000,
  "poses_new": 96000,
  "images_new": 96000
}
```

## 格式

Same as compass-v1; symlinks for 3 v1 scenes.

## 来源与历史使用

Created 2026-11-29 13:30-13:56. Sampled hashes for 839992 images 000000.jpg and 004000.jpg are byte-identical to v1, proving v2 reuses v1 renders and adds 16k new poses per expanded scene (not an independent re-render).

使用方：
- `Historical; superseded by v3/v4`

## 关联与未知

related:

```json
[
  "compass-v1 (superset edge)",
  "compass-v3 (v3 symlinks 4 v2 scenes)"
]
```

unknowns:

- Only sampled equality, not full hash of all reused images

## 复现/核验

```bash
test -e "/root/rivermind-data/uav_rgb/datasets/compass-v2" && echo exists
du -sh "/root/rivermind-data/uav_rgb/datasets/compass-v2"
# 只读；封存 test 不读样本
```

## 异常提示

- 本报告的数字来自 `DATASET_INVENTORY.json`；若为派生集/子集，不能单独当作独立来源。
- 封存项只记录存在性/聚合元数据，不读样本、不导出、不调参。
