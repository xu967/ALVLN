# SAGE-3D VLN annotations (6 scenes)

- 家族：`sage3d`
- 绝对路径：`/root/rivermind-data/uav_rgb/pubdata/sage3d/vln`
- 证据等级：`high`；封存：`True`
- 类型：public route/instruction annotations (train parsed; official test splits sealed)
- 来源：HF spatialverse/SAGE-3D_VLN_Data (stored under pubdata/sage3d/vln)
- 版本/schema：JSON {scenes:[{scene_id, scene_name, samples:[trajectory_id, instructions, points]}]}
- 许可：CC-BY-4.0 (SAGE-3D_VLN_Data)
- 大小：65.8 MiB（68944765 B，逻辑大小）

## splits / counts

```json
{
  "train_scenes": [
    "839992",
    "840139",
    "840865",
    "841012",
    "841150"
  ],
  "train": {
    "scenes": 5,
    "trajectories": 656,
    "instructions": 12089,
    "per_scene": {
      "839992": [
        195,
        3530
      ],
      "840139": [
        154,
        2858
      ],
      "840865": [
        99,
        1825
      ],
      "841012": [
        104,
        1910
      ],
      "841150": [
        104,
        1966
      ]
    }
  },
  "test_sealed": {
    "files": 5,
    "bytes": 2831111,
    "splits": [
      "test_Instruction_Unseen",
      "test_Trajectory_Unseen",
      "test_Scene_Unseen"
    ],
    "note": "existence/size only; contents not read"
  },
  "scene_coverage_gaps": {
    "839934": "no VLN dir",
    "841150": "train only",
    "841980": "test only"
  }
}
```

```json
{
  "scene_dirs": 6,
  "files": 10,
  "train_trajectories": 656,
  "train_instructions": 12089,
  "test_files": 5,
  "test_bytes": 2831111
}
```

## 格式

Per-scene train_trajectories_overall_*.json and test_trajectories_overall_*_simplify.json.

## 来源与历史使用

Routes/instructions match SAGE-3D scene import summaries: feasible instructions 1665/2740/2644/1516/1615/1831/25. 839934 has no VLN file.

使用方：
- `tools/scene_import_sage3d.py`
- `compass instruction counts`
- `same-start pairs`

## 关联与未知

related:

```json
[
  "SAGE-3D 3DGS scenes"
]
```

unknowns:

- Test split counts (sealed)
- why 839934 has no VLN data

## 复现/核验

```bash
test -e "/root/rivermind-data/uav_rgb/pubdata/sage3d/vln" && echo exists
du -sh "/root/rivermind-data/uav_rgb/pubdata/sage3d/vln"
# 只读；封存 test 不读样本
```

## 异常提示

- 本报告的数字来自 `DATASET_INVENTORY.json`；若为派生集/子集，不能单独当作独立来源。
- 封存项只记录存在性/聚合元数据，不读样本、不导出、不调参。
