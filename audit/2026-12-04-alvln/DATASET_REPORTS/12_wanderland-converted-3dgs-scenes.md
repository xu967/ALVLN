# Wanderland converted 3DGS scenes

- 家族：`wanderland`
- 绝对路径：`/root/rivermind-data/uav_rgb/3dgs-scenes/wanderland_10nvb, /root/rivermind-data/uav_rgb/3dgs-scenes/wanderland_1MlUucug`
- 证据等级：`high`；封存：`False`
- 类型：converted 3DGS scene assets for outdoor evaluation
- 来源：tools/scene_import_wanderland.py from downloads/wanderland scene dirs
- 版本/schema：uavrgb.3dgs_scene.v1; scene.json + collision_mesh.ply + lidar.ply
- 许可：Apache-2.0
- 大小：2.7 GiB（2859827015 B，逻辑大小）

## splits / counts

```json
{
  "scenes": 2,
  "routes": {
    "wanderland_10nvb": 13,
    "wanderland_1MlUucug": 15
  }
}
```

```json
{
  "scenes": 2,
  "routes": 28
}
```

## 格式

scene.ply, collision_mesh.ply, lidar.ply, scene.json, routes_check.json, scene.short_v1.json.

## 来源与历史使用

Converted from the two raw Wonderland downloads; route checks written per scene.

使用方：
- `train.py:251 scene asset check`
- `train.py:584-593 outdoor long eval`

## 关联与未知

related:

```json
[
  "Wanderland raw downloads"
]
```

unknowns:

- Conversion scale/alignment not independently re-verified in this audit

## 复现/核验

```bash
test -e "/root/rivermind-data/uav_rgb/3dgs-scenes/wanderland_10nvb, /root/rivermind-data/uav_rgb/3dgs-scenes/wanderland_1MlUucug" && echo exists
du -sh "/root/rivermind-data/uav_rgb/3dgs-scenes/wanderland_10nvb, /root/rivermind-data/uav_rgb/3dgs-scenes/wanderland_1MlUucug"
# 只读；封存 test 不读样本
```

## 异常提示

- 本报告的数字来自 `DATASET_INVENTORY.json`；若为派生集/子集，不能单独当作独立来源。
- 封存项只记录存在性/聚合元数据，不读样本、不导出、不调参。
