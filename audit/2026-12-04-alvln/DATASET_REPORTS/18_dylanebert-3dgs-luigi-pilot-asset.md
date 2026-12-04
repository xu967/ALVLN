# dylanebert/3dgs luigi pilot asset

- 家族：`luigi`
- 绝对路径：`/root/rivermind-data/uav_rgb/3dgs-scenes/luigi`
- 证据等级：`high`；封存：`False`
- 类型：public 3DGS pilot asset (single scene)
- 来源：HuggingFace dylanebert/3dgs, luigi/luigi.ply (14,526 gaussians, 988 KB); upstream provenance not stated
- 版本/schema：uavrgb.3dgs_scene.v1; 0 routes
- 许可：UNKNOWN: HF dataset card declares no license; downloaded for pilot rendering validation only, do not redistribute
- 大小：966.6 KiB（989790 B，逻辑大小）

## splits / counts

```json
{
  "scenes": 1,
  "routes": 0
}
```

```json
{
  "scenes": 1,
  "gaussians": 14526
}
```

## 格式

scene.ply + scene.json.

## 来源与历史使用

Pilot rendering validation only; no route/task annotations.

使用方：
- `Pilot only`

## 关联与未知

related:

```json
[]
```

unknowns:

- Original scene provenance and license

## 复现/核验

```bash
test -e "/root/rivermind-data/uav_rgb/3dgs-scenes/luigi" && echo exists
du -sh "/root/rivermind-data/uav_rgb/3dgs-scenes/luigi"
# 只读；封存 test 不读样本
```

## 异常提示

- 本报告的数字来自 `DATASET_INVENTORY.json`；若为派生集/子集，不能单独当作独立来源。
- 封存项只记录存在性/聚合元数据，不读样本、不导出、不调参。
