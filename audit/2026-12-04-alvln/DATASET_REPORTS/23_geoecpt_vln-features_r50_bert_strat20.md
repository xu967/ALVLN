# geoecpt_vln features_r50_bert_strat20

- 家族：`geoecpt_vln`
- 绝对路径：`/root/rivermind-data/geoecpt_vln/features_r50_bert_strat20`
- 证据等级：`high`；封存：`False`
- 类型：derived precomputed visual/language features
- 来源：ResNet-50 features over compact_rgbd trajectories + BERT instruction features
- 版本/schema：summary.json: total_trajs 1886, extracted_trajs 1878, extracted_frames 382525; bert_instructions.pt
- 许可：inherits AerialVLN academic terms
- 大小：24.3 GiB（26043239582 B，逻辑大小）

## splits / counts

```json
{
  "trajectories_expected": 1886,
  "trajectories_extracted": 1878,
  "missing": 8,
  "frames": 382525
}
```

```json
{
  "traj_files": 1886,
  "extracted": 1878,
  "frames": 382525,
  "bert_bytes": 564826798
}
```

## 格式

trajs/env_*/*.pt + bert_instructions.pt + summary.json.

## 来源与历史使用

Extraction completed 2026-11-20 04:43:36; 8 trajectories failed extraction.

使用方：
- `geoecpt_vln runs/eval (archived)`

## 关联与未知

related:

```json
[
  "geoecpt compact_rgbd"
]
```

unknowns:

- Identity/reason for 8 missing trajectories

## 复现/核验

```bash
test -e "/root/rivermind-data/geoecpt_vln/features_r50_bert_strat20" && echo exists
du -sh "/root/rivermind-data/geoecpt_vln/features_r50_bert_strat20"
# 只读；封存 test 不读样本
```

## 异常提示

- 本报告的数字来自 `DATASET_INVENTORY.json`；若为派生集/子集，不能单独当作独立来源。
- 封存项只记录存在性/聚合元数据，不读样本、不导出、不调参。
