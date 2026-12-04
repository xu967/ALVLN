# AerialVLN simulators

- 家族：`aerialvln`
- 绝对路径：`/root/rivermind-data/uav_rgb/downloads/AerialVLN/env_*`
- 证据等级：`high`；封存：`False`
- 类型：public Unreal Engine simulator scene assets (25 envs)
- 来源：HF mirror LeonMiao/AerialVLN-Simulators; official Kaggle shuboliu/aerialvln-simulators
- 版本/schema：Unreal LinuxNoEditor: AirVLN.sh, AirVLN/Binaries, AirVLN/Content/Paks, Engine/*
- 许可：Mirror card apache-2.0; original simulator academic terms (same ambiguity as annotations).
- 大小：37.8 GiB（40541074951 B，逻辑大小）

## splits / counts

```json
{
  "envs": 25,
  "env_ids": "env_1..env_18, env_20..env_26 (env_19 not expected by simulator_tree.json)"
}
```

```json
{
  "expected_files": 277,
  "present_files": 295,
  "missing": 0,
  "size_mismatches": 0,
  "expected_bytes": 40541074951,
  "env_dirs": 25,
  "paks": 25,
  "one_readme_partial": "README.md.pinned.part"
}
```

## 格式

Unreal Engine packaged Linux simulator per scene.

## 来源与历史使用

simulator_tree.json expected 277 files / 40,541,074,951 bytes; simulator_downloaded.tsv has 295 rows (277 sim + metadata files), 0 missing and 0 size mismatch. SIMULATORS_DONE marker exists. download.sh's DONE marker is absent but all JSON sizes match.

使用方：
- `geoecpt_vln/envs/airvln runtime`

## 关联与未知

related:

```json
[
  "AerialVLN dataset annotations"
]
```

unknowns:

- env_19 numbering gap is expected but not independently documented by upstream

## 复现/核验

```bash
test -e "/root/rivermind-data/uav_rgb/downloads/AerialVLN/env_*" && echo exists
du -sh "/root/rivermind-data/uav_rgb/downloads/AerialVLN/env_*"
# 只读；封存 test 不读样本
```

## 异常提示

- 本报告的数字来自 `DATASET_INVENTORY.json`；若为派生集/子集，不能单独当作独立来源。
- 封存项只记录存在性/聚合元数据，不读样本、不导出、不调参。
