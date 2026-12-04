# SAGE-3D InteriorGS 3DGS scenes (7)

- 家族：`sage3d`
- 绝对路径：`/root/rivermind-data/uav_rgb/3dgs-scenes/sage3d_*`
- 证据等级：`high`；封存：`False`
- 类型：converted public 3DGS scene assets (7 scenes)
- 来源：HF spatialverse/SAGE-3D_InteriorGS_usdz (NuRec USDZ -> INRIA PLY via tools/nurec_to_ply.py); routes/instructions HF spatialverse/SAGE-3D_VLN_Data. Scene 839934 is a symlink to exp-vln-new-scenes-20261124/uav_rgb/3dgs-scenes/sage3d_839934.
- 版本/schema：uavrgb.3dgs_scene.v1; geometry 3dgs.v1; align.json/import_summary.json/routes_check.json
- 许可：CC-BY-NC-4.0 for SAGE-3D_InteriorGS_usdz; InteriorGS terms: non-commercial research/teaching only, no redistribution. Routes/instructions from SAGE-3D_VLN_Data are CC-BY-4.0.
- 大小：1.3 GiB（1356272304 B，逻辑大小）

## splits / counts

```json
{
  "scenes": 7,
  "routes": {
    "sage3d_839934": 93,
    "sage3d_839992": 155,
    "sage3d_840139": 145,
    "sage3d_840865": 84,
    "sage3d_841012": 92,
    "sage3d_841150": 97,
    "sage3d_841980": 5
  },
  "multi_stage_routes": {
    "sage3d_839934": 24,
    "sage3d_839992": 24,
    "sage3d_840139": 24,
    "sage3d_840865": 24,
    "sage3d_841012": 24,
    "sage3d_841150": 24,
    "sage3d_841980": 3
  }
}
```

```json
{
  "scenes": 7,
  "routes_total": 671,
  "multi_stage_total": 171,
  "gaussians": 4924227,
  "ply_bytes_total": 1221219014,
  "feasible_instructions": 12036,
  "collision_meshes": 7
}
```

## 格式

scene.ply (INRIA 3DGS), collision_mesh.ply, scene.json, align.json, import_summary.json, routes_check.json, scene.gaussians_v1.json (6 scenes).

## 来源与历史使用

Converted 2026-11-24..29; import_summary per scene records n_ok, n_multi_stage, n_gaussians and ply_bytes. 839934's 125,933,184 bytes live outside the scan root (exp-vln-new-scenes) and are counted here via symlink target.

使用方：
- `train.py:86-92 TRAIN_SCENES / VAL_SCENE / COMPASS scenes`
- `sim/3dgs/*`
- `compass-*`
- `same-start-pairs-*`
- `t5-640 source episodes`

## 关联与未知

related:

```json
[
  "SAGE-3D VLN data",
  "compass-v1..v4",
  "same-start-pairs-v1/v2"
]
```

unknowns:

- Scene 840818 is described as sealed in docs/REVIEW_2026-12-02 but is not present in this tree
- Full SAGE-3D USDZ set not retained (only sample 841150)

## 复现/核验

```bash
test -e "/root/rivermind-data/uav_rgb/3dgs-scenes/sage3d_*" && echo exists
du -sh "/root/rivermind-data/uav_rgb/3dgs-scenes/sage3d_*"
# 只读；封存 test 不读样本
```

## 异常提示

- 本报告的数字来自 `DATASET_INVENTORY.json`；若为派生集/子集，不能单独当作独立来源。
- 封存项只记录存在性/聚合元数据，不读样本、不导出、不调参。
