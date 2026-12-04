# exp-m3-retrain s1_subgoal collect_dagger

- 家族：`teacher-sets`
- 绝对路径：`/root/rivermind-data/uav_rgb/exp-m3-retrain-20261202/s1_subgoal/collect_dagger`
- 证据等级：`medium`；封存：`False`
- 类型：DAgger demonstration data (training set)
- 来源：train.py s1_subgoal DAgger rollouts over SAGE-3D train scenes
- 版本/schema：navlab.episode.v1; 45 episode dirs
- 许可：No license file in this derived artifact; inherits SAGE-3D CC-BY-NC-4.0 + InteriorGS non-commercial/no-redistribution terms.
- 大小：1.9 GiB（2009405051 B，逻辑大小）

## splits / counts

```json
{
  "episodes": 45
}
```

```json
{
  "episodes": 45,
  "files": 10097
}
```

## 格式

PNG frames + actions/oracle/scene/manifest per episode.

## 来源与历史使用

Part of exp-m3-retrain-20261202 s1_subgoal outputs; ds_dagger adds 802,719,814 bytes of consolidated data.

使用方：
- `exp-m3-retrain training`

## 关联与未知

related:

```json
[
  "exp-m3 collect_train/val"
]
```

unknowns:

- Episode-level step counts not enumerated in this audit

## 复现/核验

```bash
test -e "/root/rivermind-data/uav_rgb/exp-m3-retrain-20261202/s1_subgoal/collect_dagger" && echo exists
du -sh "/root/rivermind-data/uav_rgb/exp-m3-retrain-20261202/s1_subgoal/collect_dagger"
# 只读；封存 test 不读样本
```

## 异常提示

- 本报告的数字来自 `DATASET_INVENTORY.json`；若为派生集/子集，不能单独当作独立来源。
- 封存项只记录存在性/聚合元数据，不读样本、不导出、不调参。
