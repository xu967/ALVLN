# LUH Callinstrasse Campus 3DGS

- 家族：`callinstrasse`
- 绝对路径：`/root/rivermind-data/uav_rgb/3dgs-scenes/callinstrasse`
- 证据等级：`medium`；封存：`False`
- 类型：public campus 3DGS scene asset (single scene)
- 来源：LUH Callinstrasse Campus 3DGS, 3dgs_data.ply; assembled 2026-11-05
- 版本/schema：uavrgb.3dgs_scene.v1; 6 routes
- 许可：MIT (dataset page dc:rights)
- 大小：576.3 MiB（604339352 B，逻辑大小）

## splits / counts

```json
{
  "scenes": 1,
  "routes": 6
}
```

```json
{
  "scenes": 1,
  "routes": 6,
  "ply_bytes": 511469292,
  "partial_artifact_bytes": 2437120,
  "download_full_rc": 18
}
```

## 格式

3dgs_data.ply + scene.json (+ three scene.json backups) + colmap.zip + logs.

## 来源与历史使用

assemble.rc=OK, assemble.size=511469292; download_full.rc=18 and a 2.4 MB .partial remain, so the raw download path had failures but the assembled PLY is usable.

使用方：
- `Pilot scene; not in train.py`

## 关联与未知

related:

```json
[]
```

unknowns:

- Whether assembled PLY covers the full campus
- raw download failure details

## 复现/核验

```bash
test -e "/root/rivermind-data/uav_rgb/3dgs-scenes/callinstrasse" && echo exists
du -sh "/root/rivermind-data/uav_rgb/3dgs-scenes/callinstrasse"
# 只读；封存 test 不读样本
```

## 异常提示

- 本报告的数字来自 `DATASET_INVENTORY.json`；若为派生集/子集，不能单独当作独立来源。
- 封存项只记录存在性/聚合元数据，不读样本、不导出、不调参。
