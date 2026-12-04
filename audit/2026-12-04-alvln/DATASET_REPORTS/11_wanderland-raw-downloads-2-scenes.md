# Wanderland raw downloads (2 scenes)

- 家族：`wanderland`
- 绝对路径：`/root/rivermind-data/uav_rgb/downloads/wanderland`
- 证据等级：`high`；封存：`False`
- 类型：public outdoor 3DGS / episode raw download (partial: 2 of 335 scenes)
- 来源：HF ai4ce/wanderland data/v1/02_evaluation_ready, scenes 10nvbQnL3fUaY8zb5Orh_t3mk7wnal26i and 1MlUucugRAnrx86cpUuQt8fUtxFMddxju
- 版本/schema：Wanderland v1 (arXiv 2511.20620); episodes.json + scene.usdz + 3dgs.ply + transforms.json
- 许可：Apache-2.0 (HF dataset card + github.com/ai4ce/wanderland LICENSE)
- 大小：3.3 GiB（3526201839 B，逻辑大小）

## splits / counts

```json
{
  "scenes": 2,
  "episodes_per_scene": 18,
  "episode_split_labels": "none in episodes.json"
}
```

```json
{
  "scenes_downloaded": 2,
  "scenes_available_upstream": 335,
  "episodes": 36,
  "episode_files": 2
}
```

## 格式

scene.usdz, 3dgs.ply, episodes.json, transforms.json, sparse/, raw_pcd.ply, usd/.

## 来源与历史使用

Downloaded 2026-11-14; CORE_OK_10nvb and 1MlUucug/DONE markers. Only 2 of 335 public scenes were fetched.

使用方：
- `Converted into 3dgs-scenes/wanderland_* for outdoor eval`

## 关联与未知

related:

```json
[
  "Wanderland converted 3DGS scenes"
]
```

unknowns:

- Which upstream split these 2 scenes belong to
- remaining 333 scenes not downloaded

## 复现/核验

```bash
test -e "/root/rivermind-data/uav_rgb/downloads/wanderland" && echo exists
du -sh "/root/rivermind-data/uav_rgb/downloads/wanderland"
# 只读；封存 test 不读样本
```

## 异常提示

- 本报告的数字来自 `DATASET_INVENTORY.json`；若为派生集/子集，不能单独当作独立来源。
- 封存项只记录存在性/聚合元数据，不读样本、不导出、不调参。
