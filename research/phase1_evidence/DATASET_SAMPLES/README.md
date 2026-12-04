# DATASET_SAMPLES

只放少量、可共享的真实样本；不复制大型数据集。

| 目录/文件 | 来源 | 内容 | 许可/边界 |
|---|---|---|---|
| `t5_full_1155_200069/` | `$D/t5-full-1155/train/200069` | 1 个程序化 Gazebo episode 的 actions/oracle/scene/manifest；**无图像** | 自生成合成标签；无 LICENSE；只作格式/轨迹样例 |
| `sage3d_vln/sage3d_839992_trajectory_1.json` | `$D/pubdata/sage3d/vln/839992/train/...` | 1 条 SAGE 轨迹的完整 instructions + points | SAGE-3D_VLN_Data **CC-BY-4.0**；无场景图像 |
| `wanderland/wanderland_1MlUucug_episode_1.json` | `$D/downloads/wanderland/1MlUucug.../episodes.json` | 1 条 Wanderland episode（文本/路径/goals） | 数据集卡 Apache-2.0；无图像 |
| `t5_640_batch_sample_index.json` | `$D/t5-640.../collect_val/sage3d_839992/tr_1_1` | 1 集的 manifest、帧文件名、stop 步索引；**不含图像/完整 actions** | 派生自 SAGE/InteriorGS，受限；只作索引 |

## 未包含

- SAGE/InteriorGS 原始图像、3DGS、compass 图像库：不得再分发。
- AerialVLN 原始样本：原始学术条款/镜像许可冲突，未确认可再分发。
- Wanderland 其余 333 场景、图像/点云：未下载/大。
- Drone-PUR 图像/benchmark：CC-BY-NC-SA-4.0，未发布。
- sealed test 样本：不读不导出。

## 读取

- JSON/JSONL 都是原始字段格式；`t5_full_1155_200069` 的 `actions.jsonl` 引用不存在的 `rgb_*.png`，因为该数据集本身无图像。
- SAGE 样本的 `points[].position` 是 `[x,y,z]`，z=0.5 m（地面机器人高度），项目飞行高度另算。
- Wanderland 样本无图像；`reference_path`/`goals` 是原始路径/目标。
