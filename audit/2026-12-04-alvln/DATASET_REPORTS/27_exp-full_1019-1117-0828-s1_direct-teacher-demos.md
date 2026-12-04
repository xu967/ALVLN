# exp-full_1019-1117-0828 s1_direct teacher demos

- 家族：`teacher-sets`
- 绝对路径：`/root/rivermind-data/uav_rgb/exp-full_1019-1117-0828/s1_direct/collect_train, .../collect_val, .../collect_dagger`
- 证据等级：`medium`；封存：`False`
- 类型：teacher demonstration episodes reused as existing S1 collection
- 来源：train.py s1_direct mode over SAGE-3D train scenes
- 版本/schema：navlab.episode.v1; geometry 3dgs.v1
- 许可：No license file in this derived artifact; inherits SAGE-3D CC-BY-NC-4.0 + InteriorGS non-commercial/no-redistribution terms.
- 大小：4.5 GiB（4856905893 B，逻辑大小）

## splits / counts

```json
{
  "train": {
    "episodes": 75,
    "frames": 6903
  },
  "val": {
    "episodes": 15,
    "frames": 915
  },
  "dagger": {
    "episodes": 45
  }
}
```

```json
{
  "episodes": 90,
  "frames": 7818,
  "dagger_episodes": 45
}
```

## 格式

PNG frames + actions/oracle/scene/manifest per episode.

## 来源与历史使用

Referenced by train.py:60 UAVRGB_EXISTING_S1_COLLECT as a 90-episode teacher demo set to reuse. Frame count 6903+915=7818 is lower than exp-m3's 8941; these are a different rollout set, not a copy of exp-m3.

使用方：
- `train.py:60 UAVRGB_EXISTING_S1_COLLECT`

## 关联与未知

related:

```json
[
  "exp-m3 collect_train/val"
]
```

unknowns:

- Experiment output; canonical status undocumented
- why frame count differs from exp-m3

## 复现/核验

```bash
test -e "/root/rivermind-data/uav_rgb/exp-full_1019-1117-0828/s1_direct/collect_train, .../collect_val, .../collect_dagger" && echo exists
du -sh "/root/rivermind-data/uav_rgb/exp-full_1019-1117-0828/s1_direct/collect_train, .../collect_val, .../collect_dagger"
# 只读；封存 test 不读样本
```

## 异常提示

- 本报告的数字来自 `DATASET_INVENTORY.json`；若为派生集/子集，不能单独当作独立来源。
- 封存项只记录存在性/聚合元数据，不读样本、不导出、不调参。
