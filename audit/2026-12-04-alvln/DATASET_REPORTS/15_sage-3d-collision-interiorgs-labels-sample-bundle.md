# SAGE-3D collision / InteriorGS labels / sample bundle

- 家族：`sage3d`
- 绝对路径：`/root/rivermind-data/uav_rgb/pubdata/sage3d`
- 证据等级：`high`；封存：`False`
- 类型：public collision meshes, InteriorGS labels, and a single-scene sample bundle
- 来源：InteriorGS labels from modelscope spatialverse/InteriorGS revision 5b8f6c1df92dabf2824e4757f1fa4bc77326eb5e; collision USD from SAGE-3D USDZ; sample 841150 USDZ/PLY/trajectory.
- 版本/schema：sources.json / occupancy_sources.json record bytes, sha256, revision, source_url
- 许可：InteriorGS terms: non-commercial research/teaching only, no redistribution; SAGE-3D CC-BY-NC-4.0.
- 大小：429.4 MiB（450284392 B，逻辑大小）

## splits / counts

```json
{
  "collision_scenes": 6,
  "label_scenes": 6,
  "sample_scenes": 1
}
```

```json
{
  "collision_usd": 6,
  "label_scenes": 6,
  "sample_files": 4,
  "sample_duplicates": "converted/841150.ply and 841150_collision.usd are hardlinked to other SAGE-3D artifacts (2 links each)",
  "usdz_dir_empty": true
}
```

## 格式

collision/*_collision.usd; interiorgs_labels/<scene>/{labels.json,occupancy.json,occupancy.png}; sample/{841150.usdz,841150_collision.usd,converted/841150.ply,train_trajectories_overall_0590_841150.json}.

## 来源与历史使用

labels sources.json records 6 scenes with sha256; sample is one scene only; pubdata/sage3d/usdz is empty, so full USDZ set was not retained.

使用方：
- `SAGE-3D scene import/collision checks`

## 关联与未知

related:

```json
[
  "SAGE-3D 3DGS scenes"
]
```

unknowns:

- Full USDZ collection absent
- sample hardlinks double-count logical bytes

## 复现/核验

```bash
test -e "/root/rivermind-data/uav_rgb/pubdata/sage3d" && echo exists
du -sh "/root/rivermind-data/uav_rgb/pubdata/sage3d"
# 只读；封存 test 不读样本
```

## 异常提示

- 本报告的数字来自 `DATASET_INVENTORY.json`；若为派生集/子集，不能单独当作独立来源。
- 封存项只记录存在性/聚合元数据，不读样本、不导出、不调参。
