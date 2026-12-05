# EVIDENCE 目录说明

本目录保存本轮研究的机器可读证据与只读脚本。所有脚本用绝对路径读取本地数据，输出写到 `json/`；不修改原始数据，不训练。

## 文件

| 文件 | 生成脚本 | 内容 |
|---|---|---|
| `json/version_audit.json` | `scripts/build_episode_cache.py`、`version_audit_stats.py`、`add_file_integrity.py` | 四版本每 split 计数、场景/轨迹/路径重叠、异常、S 重排矩阵、episode_id 交集、文件哈希 |
| `json/verified_deep_checks.json` | `scripts/verified_deep_checks.py` | Verified 的 goal 位移、reference_path 差异、instruction/动作改写分类与示例 |
| `json/expert_stop_geometry.json` | `scripts/expert_stop_geometry.py` | 专家终点距离、20 m 环带、S train/val_seen 的 trajectory/path 重叠 |
| `json/geoecpt_metadata_audit.json` | `scripts/geoecpt_metadata_audit.py` | 1,886 NPZ 的帧数、动作词表、最后动作、重复、暗帧 |
| `json/geoecpt_alignment_audit.json` | `scripts/geoecpt_alignment_audit.py` | 与原始 episode 的关联、start diff、动作一致率、泄漏、重复几何 |
| `json/geoecpt_pose_action_audit.json` | `scripts/geoecpt_pose_action_audit.py` | poses 动作前后假设检验、步长/转角复算 |
| `json/geoecpt_stop_audit.json` | `scripts/geoecpt_stop_audit.py` | 最后 STOP 与 goal 距离、短轨迹、异常终止 |
| `json/geoecpt_image_depth_audit.json` | `scripts/geoecpt_image_depth_audit.py` | 抽样 JPEG 解码、尺寸、相邻帧哈希、深度形状与饱和 |
| `json/geoecpt_s_variant_overlap.json` | `scripts/geoecpt_s_variant_overlap.py` | GeoECPT 与 S 的 episode/trajectory/split 覆盖、clean 归属 |
| `json/geoecpt_clean_frames.json` | `scripts/geoecpt_clean_frames.py` | clean 归属到单一 S split 的轨迹/episode/帧数，含 792 traj / 90,082 frames |
| `json/supervision_feasibility.json` | `scripts/supervision_stats.py`、`supervision_supplement.py` | 动作/指令/STOP/记忆标签的可得性与统计 |
| `json/papers.json` | 手工整理（Agent B） | 论文清单、代码 commit、数据版本、未验证项 |
| `json/unified_schema_manifest.json` | `scripts/convert_alvln.py` | S 转换后的计数、动作/长度分布、质量标记、split 重叠 |
| `samples/unified_episode_sample.json` | `scripts/convert_alvln.py` | 一条 val_seen episode 的统一 schema 示例 |

## 复现顺序

```bash
cd research/aerialvln_next_generation
python3 -I EVIDENCE/scripts/build_episode_cache.py
python3 -I EVIDENCE/scripts/version_audit_stats.py
python3 -I EVIDENCE/scripts/verified_deep_checks.py
python3 -I EVIDENCE/scripts/add_file_integrity.py
python3 -I EVIDENCE/scripts/expert_stop_geometry.py
python3 -I EVIDENCE/scripts/geoecpt_metadata_audit.py
python3 -I EVIDENCE/scripts/geoecpt_alignment_audit.py
python3 -I EVIDENCE/scripts/geoecpt_pose_action_audit.py
python3 -I EVIDENCE/scripts/geoecpt_stop_audit.py
python3 -I EVIDENCE/scripts/geoecpt_image_depth_audit.py
python3 -I EVIDENCE/scripts/geoecpt_s_variant_overlap.py
python3 -I EVIDENCE/scripts/supervision_stats.py
python3 -I EVIDENCE/scripts/supervision_supplement.py
python3 -I EVIDENCE/scripts/geoecpt_clean_frames.py

# 统一 schema 转换与合成测试
python3 -I EVIDENCE/scripts/convert_alvln.py \
  --data-root /root/rivermind-data/scratch_audit/nextgen/variants \
  --dataset AerialVLN-S
python3 -I EVIDENCE/scripts/test_convert_alvln.py
```

脚本内的数据根是 `/root/rivermind-data/...`，在别的机器上要改成自己的路径。`build_episode_cache.py` 会把 episode 缓存写到 `/tmp/aerialvln_audit/episode_cache.pkl`，其余版本脚本读取该缓存；先跑缓存脚本，再跑统计脚本。

## 边界

- 不含原始图像、视频、模型权重、凭据。
- 不含 AerialVLN test 的逐样本 instruction/actions/goals；test 只有聚合计数与字段存在性。
- 不含 GeoECPT 原始 NPZ；只保留聚合统计、抽样哈希与字段。
- 论文只保留链接、页码/章节与必要短引文，不复制大段原文。
