# Drone-PUR Benchmark (test split)

- 家族：`drone-pur`
- 绝对路径：`/root/rivermind-fs/data/Drone-PUR/benchmark`
- 证据等级：`high`；封存：`True`
- 类型：public UAV perception / VQA benchmark (test split only)
- 来源：HF Drone-PUR benchmark; paper arXiv 2610.40801; images from VisDrone, DroneVehicle, DroneCrowd, MDMT, MDOT, DroneRGBT, AnimalDrone, Dronemillion.
- 版本/schema：11 tasks: OD, OC, OR, MIG, CJ, VG, PSJ, SI, CR, MMR(OC/VG/R), MVR(VG/R); annotations/*/test.json
- 许可：CC-BY-NC-SA-4.0 (benchmark LICENSE)
- 大小：37.7 GiB（40464211985 B，逻辑大小）

## splits / counts

```json
{
  "test": {
    "images": 22248,
    "questions": 20051,
    "tasks": 11,
    "choice_questions": 18431,
    "od_questions": "open-ended multi-box"
  },
  "train": "not in this directory (see training-source)"
}
```

```json
{
  "images": 22248,
  "questions": 20051,
  "tasks": 11,
  "images_by_source": {
    "AnimalDrone": 403,
    "DroneBird": 434,
    "DroneCrowd": 641,
    "Dronemillion": 8046,
    "DroneRGBT": 1234,
    "DroneVehicle": 5311,
    "MDMT": 4851,
    "MDOT": 531,
    "VisDrone": 797
  },
  "annotation_tasks": 11
}
```

## 格式

JPEG images + annotation JSON per task + metadata/image_manifest.json (sha256 per image).

## 来源与历史使用

README declares 22,248 images and 20,051 test questions; per-source directory counts sum exactly to 22,248. Sampled img_000001.jpg sha256 matches metadata/image_manifest.json (46391e93...).

使用方：
- `UAV-PUR-4B/8B model training/eval; train.py uses UAV-PUR-4B as VLM teacher/base`

## 关联与未知

related:

```json
[
  "Drone-PUR training-source",
  "UAV-PUR models"
]
```

unknowns:

- No training split in benchmark dir; benchmark is test-only by design

## 复现/核验

```bash
test -e "/root/rivermind-fs/data/Drone-PUR/benchmark" && echo exists
du -sh "/root/rivermind-fs/data/Drone-PUR/benchmark"
# 只读；封存 test 不读样本
```

## 异常提示

- 本报告的数字来自 `DATASET_INVENTORY.json`；若为派生集/子集，不能单独当作独立来源。
- 封存项只记录存在性/聚合元数据，不读样本、不导出、不调参。
