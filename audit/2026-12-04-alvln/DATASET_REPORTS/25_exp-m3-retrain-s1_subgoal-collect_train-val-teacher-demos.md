# exp-m3-retrain s1_subgoal collect_train/val (teacher demos)

- 家族：`teacher-sets`
- 绝对路径：`/root/rivermind-data/uav_rgb/exp-m3-retrain-20261202/s1_subgoal/collect_train, .../collect_val`
- 证据等级：`high`；封存：`False`
- 类型：teacher demonstration episodes (training data; source of t5-640)
- 来源：train.py s1_subgoal mode over SAGE-3D scenes 840139/841012/841150 + val 839992
- 版本/schema：navlab.episode.v1; geometry 3dgs.v1
- 许可：No license file in this derived artifact; inherits SAGE-3D CC-BY-NC-4.0 + InteriorGS non-commercial/no-redistribution terms.
- 大小：3.4 GiB（3685619570 B，逻辑大小）

## splits / counts

```json
{
  "train": {
    "episodes": 75,
    "frames": 7922,
    "scenes": 3
  },
  "val": {
    "episodes": 15,
    "frames": 1019,
    "scenes": 1
  }
}
```

```json
{
  "episodes": 90,
  "frames": 8941,
  "source_camera": "320x240"
}
```

## 格式

Per episode: rgb_*.png 320x240 + actions/oracle/scene/episode_manifest (same layout as t5-640 source).

## 来源与历史使用

run_config.json for exp-m3-retrain-20261202; batch_report t5-640 identifies these exact dirs as input. Frame counts 7922+1019 match t5-640 output 1:1.

使用方：
- `tools/rerender_640.py --input`
- `proto/direct_dino_route.py val root`
- `t5-640-batch-20261204-0205`

## 关联与未知

related:

```json
[
  "t5-640-batch-20261204-0205",
  "SAGE-3D scenes"
]
```

unknowns:

- Experiment output, not a canonical dataset; may be cleaned independently

## 复现/核验

```bash
test -e "/root/rivermind-data/uav_rgb/exp-m3-retrain-20261202/s1_subgoal/collect_train, .../collect_val" && echo exists
du -sh "/root/rivermind-data/uav_rgb/exp-m3-retrain-20261202/s1_subgoal/collect_train, .../collect_val"
# 只读；封存 test 不读样本
```

## 异常提示

- 本报告的数字来自 `DATASET_INVENTORY.json`；若为派生集/子集，不能单独当作独立来源。
- 封存项只记录存在性/聚合元数据，不读样本、不导出、不调参。
