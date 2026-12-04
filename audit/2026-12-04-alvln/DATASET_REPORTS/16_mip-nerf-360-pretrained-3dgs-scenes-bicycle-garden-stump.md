# Mip-NeRF 360 pretrained 3DGS scenes (bicycle/garden/stump)

- 家族：`mipnerf360`
- 绝对路径：`/root/rivermind-data/uav_rgb/3dgs-scenes/bicycle, garden, stump`
- 证据等级：`high for files; medium for PLY license`；封存：`False`
- 类型：public pretrained 3DGS scene assets (3 scenes; source photos not downloaded)
- 来源：Mip-NeRF 360 (Barron et al. CVPR 2022); Inria 3DGS iteration_30000 PLY extracted from models.zip via HTTP Range; scaled by ply_scale.py
- 版本/schema：uavrgb.3dgs_scene.v1; 6 routes per scene
- 许可：Mip-NeRF 360 photos: CC-BY-4.0 as declared on the SMERF page; project page has no license text. Inria/MPII 3DGS PLY terms not verified.
- 大小：4.0 GiB（4261971626 B，逻辑大小）

## splits / counts

```json
{
  "scenes": 3,
  "routes_per_scene": 6
}
```

```json
{
  "scenes": 3,
  "routes": 18,
  "gaussians_unknown": true
}
```

## 格式

*_30k_m.ply + scene.json + align.json + probe_quality/.

## 来源与历史使用

Downloaded 2026-11-07 by tools/scene_import_mipnerf.py / remote_zip.py; scale factors 0.9367/0.5550/0.6319.

使用方：
- `Pilot/validation scenes; not in train.py TRAIN_SCENES`

## 关联与未知

related:

```json
[]
```

unknowns:

- Original photos not downloaded
- Inria PLY redistribution terms

## 复现/核验

```bash
test -e "/root/rivermind-data/uav_rgb/3dgs-scenes/bicycle, garden, stump" && echo exists
du -sh "/root/rivermind-data/uav_rgb/3dgs-scenes/bicycle, garden, stump"
# 只读；封存 test 不读样本
```

## 异常提示

- 本报告的数字来自 `DATASET_INVENTORY.json`；若为派生集/子集，不能单独当作独立来源。
- 封存项只记录存在性/聚合元数据，不读样本、不导出、不调参。
