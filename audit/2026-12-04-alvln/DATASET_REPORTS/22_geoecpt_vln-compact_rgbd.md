# geoecpt_vln compact_rgbd

- 家族：`geoecpt_vln`
- 绝对路径：`/root/rivermind-data/geoecpt_vln/compact_rgbd`
- 证据等级：`high`；封存：`False`
- 类型：AerialVLN-derived RGB-D trajectory dataset (another project, archived)
- 来源：AerialVLN 25 envs + AerialVLN simulators; geoecpt collector
- 版本/schema：geoecpt.aerialvln_manifest.v1; per-trajectory NPZ keys meta_json/poses/actions/rgb_jpeg/depth_zlib
- 许可：inherits AerialVLN academic terms; no separate license file
- 大小：6.5 GiB（6946643808 B，逻辑大小）

## splits / counts

```json
{
  "source_manifest": {
    "train": {
      "scenes": 17,
      "trajectories": 1464,
      "episodes": 3255,
      "frames": 297907
    },
    "val_seen": {
      "scenes": 16,
      "trajectories": 234,
      "episodes": 377,
      "frames": 45547
    },
    "val_unseen": {
      "scenes": 8,
      "trajectories": 188,
      "episodes": 472,
      "frames": 41268
    }
  },
  "env_dirs": 25
}
```

```json
{
  "npz_files": 1886,
  "trajectories": 1886,
  "envs": 25,
  "total_frames_from_manifest": 384722
}
```

## 格式

One NPZ per trajectory: meta_json.npy, poses.npy, actions.npy, rgb_jpeg.npy, depth_zlib.npy.

## 来源与历史使用

collect_m1_strat20/manifest.json records a 20% stratified AerialVLN sample: 1886 trajectories / 4104 episodes. collect_m1 summary says total_collected=0, skipped=1886, so that pass was a no-op; compact_rgbd predates it.

使用方：
- `geoecpt_vln features/dagger/runs (archived project; not current uav_rgb training)`

## 关联与未知

related:

```json
[
  "AerialVLN annotations/simulators",
  "geoecpt features/dagger"
]
```

unknowns:

- Which exact collector produced compact_rgbd
- why collect_m1 skipped all 1886

## 复现/核验

```bash
test -e "/root/rivermind-data/geoecpt_vln/compact_rgbd" && echo exists
du -sh "/root/rivermind-data/geoecpt_vln/compact_rgbd"
# 只读；封存 test 不读样本
```

## 异常提示

- 本报告的数字来自 `DATASET_INVENTORY.json`；若为派生集/子集，不能单独当作独立来源。
- 封存项只记录存在性/聚合元数据，不读样本、不导出、不调参。
