# compass-v1

- 家族：`compass`
- 绝对路径：`/root/rivermind-data/uav_rgb/datasets/compass-v1`
- 证据等级：`high`；封存：`False`
- 类型：rendered pose-image library for locator / implicit-compass training and evaluation
- 来源：tools/make_compass_data.py over 7 SAGE-3D 3DGS scenes; instructions from SAGE-3D_VLN_Data
- 版本/schema：uavrgb.compass_data.v1 (meta.json); images 320x240 JPEG, fov 60 deg
- 许可：No license file in this derived artifact; inherits SAGE-3D CC-BY-NC-4.0 + InteriorGS non-commercial/no-redistribution terms.
- 大小：3.9 GiB（4208921832 B，逻辑大小）

## splits / counts

```json
{
  "scenes": 7,
  "pose_counts": {
    "sage3d_839934": 3000,
    "sage3d_839992": 8000,
    "sage3d_840139": 8000,
    "sage3d_840865": 3000,
    "sage3d_841012": 8000,
    "sage3d_841150": 8000,
    "sage3d_841980": 2000
  }
}
```

```json
{
  "scenes": 7,
  "poses": 40000,
  "images": 40000,
  "goals": 460,
  "instructions": 12036,
  "near_pairs": 58298
}
```

## 格式

Per scene: images/*.jpg (320x240), clip_image.npy, clip_text.npz, labels.npz, goals.json, meta.json, poses.png.

## 来源与历史使用

Created 2026-11-29 12:48-12:57 (+08:00), GPU0, 7 scenes in 3 parallel groups; run.sh/DONE record rc=0.

使用方：
- `Predecessor library; not the current train.py default`
- `docs/PLAN_2026-11-29_language_student.md`

## 关联与未知

related:

```json
[
  "compass-v2 is a superset for 4 scenes",
  "SAGE-3D scenes"
]
```

unknowns:

- No license file; derived-scene redistribution restricted

## 复现/核验

```bash
test -e "/root/rivermind-data/uav_rgb/datasets/compass-v1" && echo exists
du -sh "/root/rivermind-data/uav_rgb/datasets/compass-v1"
# 只读；封存 test 不读样本
```

## 异常提示

- 本报告的数字来自 `DATASET_INVENTORY.json`；若为派生集/子集，不能单独当作独立来源。
- 封存项只记录存在性/聚合元数据，不读样本、不导出、不调参。
