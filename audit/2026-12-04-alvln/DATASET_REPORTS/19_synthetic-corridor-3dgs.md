# synthetic corridor 3DGS

- 家族：`synthetic`
- 绝对路径：`/root/rivermind-data/uav_rgb/3dgs-scenes/synthetic`
- 证据等级：`high`；封存：`False`
- 类型：self-generated synthetic 3DGS scene (not a real reconstruction)
- 来源：Self-authored synthetic 3DGS corridor generator
- 版本/schema：uavrgb.3dgs_scene.v1; 0 routes
- 许可：self-authored, MIT-equivalent
- 大小：10.8 MiB（11285932 B，逻辑大小）

## splits / counts

```json
{
  "scenes": 1,
  "routes": 0
}
```

```json
{
  "scenes": 1
}
```

## 格式

scene.ply + scene.json.

## 来源与历史使用

Self-generated for smoke tests; not a captured scene.

使用方：
- `Smoke/rendering tests`

## 关联与未知

related:

```json
[]
```

unknowns:


## 复现/核验

```bash
test -e "/root/rivermind-data/uav_rgb/3dgs-scenes/synthetic" && echo exists
du -sh "/root/rivermind-data/uav_rgb/3dgs-scenes/synthetic"
# 只读；封存 test 不读样本
```

## 异常提示

- 本报告的数字来自 `DATASET_INVENTORY.json`；若为派生集/子集，不能单独当作独立来源。
- 封存项只记录存在性/聚合元数据，不读样本、不导出、不调参。
