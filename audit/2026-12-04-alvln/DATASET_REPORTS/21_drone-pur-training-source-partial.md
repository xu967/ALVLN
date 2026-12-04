# Drone-PUR training-source (partial)

- 家族：`drone-pur`
- 绝对路径：`/root/rivermind-fs/data/Drone-PUR/training-source/Drone-PUR`
- 证据等级：`high that it is partial`；封存：`False`
- 类型：public training images (partial download: one Dronemillion shard)
- 来源：HF Drone-PUR training-source; only images/Dronemillion/DM_002 present
- 版本/schema：image folder shard DM_002
- 许可：CC-BY-NC-SA-4.0 (inherits benchmark terms; verify on source card)
- 大小：20.5 GiB（22060969327 B，逻辑大小）

## splits / counts

```json
{
  "train": {
    "complete_images": 2638,
    "partial_files": 28,
    "subdirs": [
      "Dronemillion/DM_002"
    ]
  }
}
```

```json
{
  "complete_jpg": 2638,
  "partial_files": 28,
  "shards_present": 1
}
```

## 格式

JPEG + .partial files.

## 来源与历史使用

Partial download; 28 .partial files indicate interrupted transfer.

使用方：
- `UAV-PUR model training (outside this repo)`

## 关联与未知

related:

```json
[
  "Drone-PUR Benchmark",
  "UAV-PUR-4B/8B"
]
```

unknowns:

- Full training-source shard list and total size
- whether DM_002 is complete

## 复现/核验

```bash
test -e "/root/rivermind-fs/data/Drone-PUR/training-source/Drone-PUR" && echo exists
du -sh "/root/rivermind-fs/data/Drone-PUR/training-source/Drone-PUR"
# 只读；封存 test 不读样本
```

## 异常提示

- 本报告的数字来自 `DATASET_INVENTORY.json`；若为派生集/子集，不能单独当作独立来源。
- 封存项只记录存在性/聚合元数据，不读样本、不导出、不调参。
