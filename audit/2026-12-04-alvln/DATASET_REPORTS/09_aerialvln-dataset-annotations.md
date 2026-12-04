# AerialVLN dataset annotations

- 家族：`aerialvln`
- 绝对路径：`/root/rivermind-data/uav_rgb/downloads/AerialVLN`
- 证据等级：`high for train/val counts; high for test size only`；封存：`True`
- 类型：public VLN dataset annotations (JSON index; test split sealed)
- 来源：HF mirror LeonMiao/AerialVLN revision 07e42576f569d8e58d006ce1384734c5f34c6103; official AirVLN repo / Kaggle shuboliu/aerialvln; ICCV 2023 AerialVLN.
- 版本/schema：AerialVLN ICCV 2023 JSON: {episodes:[{episode_id, trajectory_id, scene_id, instruction, goals, reference_path}]}
- 许可：Mirror dataset card declares apache-2.0; original AerialVLN is released under academic-use terms per the ICCV 2023 supplement. Redistribution status is ambiguous; treat as research-only.
- 大小：375.7 MiB（393931815 B，逻辑大小）

## splits / counts

```json
{
  "train": {
    "episodes": 16386,
    "trajectories": 7326,
    "scenes": 17,
    "file_bytes": 303722815
  },
  "val_seen": {
    "episodes": 1818,
    "trajectories": 1154,
    "scenes": 16,
    "file_bytes": 37588493
  },
  "val_unseen": {
    "episodes": 2310,
    "trajectories": 942,
    "scenes": 8,
    "file_bytes": 48982587
  },
  "test": {
    "episodes": "unknown (sealed, not parsed)",
    "file_bytes": 3548819,
    "sealed": true
  },
  "total_train_val": {
    "episodes": 20514,
    "trajectories": 9422
  }
}
```

```json
{
  "files": 6,
  "json_bytes": 393931815,
  "unique_scenes_train_val": 25,
  "splits_not_parsed": [
    "test"
  ]
}
```

## 格式

train.json, val_seen.json, val_unseen.json, test.json, train_vocab.txt.

## 来源与历史使用

downloads/AerialVLN/download.sh from HF mirror; file sizes exactly match manifest.json. sha256 of val_seen.json = 183f8ceadb0dc90188a95d2ddf1f4701e55e1b496be91a4539d8562582f107d6, matching manifest lfs_sha256. test.json stat only; contents not read.

使用方：
- `geoecpt_vln (AerialVLN-derived project)`
- `docs/REVIEW_2026-12-02_readonly_audit.md:368 (comparison only, not same action space)`

## 关联与未知

related:

```json
[
  "AerialVLN simulators",
  "geoecpt_vln compact_rgbd"
]
```

unknowns:

- Test episode counts (sealed)
- original AerialVLN license terms vs apache-2.0 mirror card

## 复现/核验

```bash
test -e "/root/rivermind-data/uav_rgb/downloads/AerialVLN" && echo exists
du -sh "/root/rivermind-data/uav_rgb/downloads/AerialVLN"
# 只读；封存 test 不读样本
```

## 异常提示

- 本报告的数字来自 `DATASET_INVENTORY.json`；若为派生集/子集，不能单独当作独立来源。
- 封存项只记录存在性/聚合元数据，不读样本、不导出、不调参。
