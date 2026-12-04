# compass-v4

- 家族：`compass`
- 绝对路径：`/root/rivermind-data/uav_rgb/datasets/compass-v4`
- 证据等级：`high`；封存：`False`
- 类型：current dense pose-image library (incremental superset; default for train.py)
- 来源：tools/make_compass_data.py; 4 scenes symlinked from compass-v3
- 版本/schema：uavrgb.compass_data.v1
- 许可：No license file in this derived artifact; inherits SAGE-3D CC-BY-NC-4.0 + InteriorGS non-commercial/no-redistribution terms.
- 大小：13.0 GiB（14004891066 B，逻辑大小）

## splits / counts

```json
{
  "new_scenes": [
    "sage3d_839992",
    "sage3d_840139",
    "sage3d_841150"
  ],
  "symlinked_from_v3": [
    "sage3d_839934",
    "sage3d_840865",
    "sage3d_841012",
    "sage3d_841980"
  ],
  "pose_counts_logical": {
    "sage3d_839934": 24000,
    "sage3d_839992": 34000,
    "sage3d_840139": 78000,
    "sage3d_840865": 24000,
    "sage3d_841012": 24000,
    "sage3d_841150": 33000,
    "sage3d_841980": 24000
  }
}
```

```json
{
  "scenes": 7,
  "poses_logical": 241000,
  "poses_new": 145000,
  "images_new": 145000,
  "goals": 460,
  "instructions": 12036
}
```

## 格式

Same as compass-v1; 4 symlinks to v3. 320x240 JPEG + CLIP features + labels.npz.

## 来源与历史使用

Created 2026-11-30 00:08-09:05. Sampled 840139/000000.jpg is byte-identical to v2; v4 adds 10k/54k/9k poses to 839992/840139/841150. 241k poses matches docs/HANDOFF.md and progress.md.

使用方：
- `train.py:39 UAVRGB_COMPASS_DATA default`
- `exp-m3-retrain-20261202/run_config.json`
- `tools/probe_goal_likelihood.py:213`

## 关联与未知

related:

```json
[
  "compass-v3",
  "compass-v2",
  "compass-v1"
]
```

unknowns:

- Symlinked scenes are physically in v3/v2/v1; copying v4 alone without symlinks loses 4 scenes

## 复现/核验

```bash
test -e "/root/rivermind-data/uav_rgb/datasets/compass-v4" && echo exists
du -sh "/root/rivermind-data/uav_rgb/datasets/compass-v4"
# 只读；封存 test 不读样本
```

## 异常提示

- 本报告的数字来自 `DATASET_INVENTORY.json`；若为派生集/子集，不能单独当作独立来源。
- 封存项只记录存在性/聚合元数据，不读样本、不导出、不调参。
