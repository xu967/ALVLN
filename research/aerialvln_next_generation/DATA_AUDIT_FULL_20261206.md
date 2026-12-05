# AerialVLN-S 全量数据底账

- 日期：2026-12-06
- 数据：`/root/rivermind-data/scratch_audit/nextgen/variants/AerialVLN-S_{split}.json`
- 渲染：`/root/rivermind-data/geoecpt_vln/compact_rgbd`（已有） + `/root/rivermind-data/uav_rgb/alvln-render`（本轮补齐）
- 工具：`tools/full_data_audit.py`、`tools/data_quality_flags.py`、`tools/validate_render.py`

## 1. 规模

| split | 指令 | 物理轨迹 | 指令加权动作步 | 场景 |
|---|---:|---:|---:|---|
| train | 10,113 | 4,406 | 1,171,047 | 12 |
| val_seen | 333 | 320 | 32,699 | 8 |
| val_unseen | 531 | 197 | 57,220 | 5 |
| test | 770 | 336 | 0（无动作） | 4 |

- 同一 trajectory 的多条指令共享动作序列与起点，0 条冲突。
- 每条指令的动作序列以 STOP 结尾，0 条例外。
- 动作只含 0–7，无非法值。
- train 与 val_seen 共享 293 条 trajectory；val_unseen 与 train 不共享。
- test 只有 770 条指令，论文报告 771，差 1 条，未找到缺失条目，保持原样记录。

## 2. 文件哈希

| 文件 | sha256 |
|---|---|
| AerialVLN-S_train.json | `64a06ef2228579e6e19f688d1eaa3fd3a407d8913fad38ce74e133e0b9336dee` |
| AerialVLN-S_val_seen.json | `29b52c9b7a5554376410f5d1d0631f563b29df730c20fb1b7adc23f36c004ac3` |
| AerialVLN-S_val_unseen.json | `e364ca423fa27422857e101ad3705f6b14dbdac5c7e49bbeafee3d5ab2ed7504` |
| AerialVLN-S_test.json | `a0658d366b67cebcf49b1e5a02cb6009491861edb3064fa721ce7e392994c3ca` |

这 4 个文件是 2026-12-05 保存到 `variants/` 的 S 版本注解，计数与官方 S 的 10,113/333/531/770 一致。未在本轮重新从网络下载比对，哈希只用于本地复现。

## 3. 已有帧覆盖

GeoECPT compact_rgbd：1,886 条轨迹、384,722 帧，全部带 depth_zlib。

| split | 轨迹覆盖 | 指令加权步覆盖 |
|---|---:|---:|
| train | 878 / 4,406（19.9%） | 229,568 / 1,171,047（19.6%） |
| val_seen | 60 / 320 | 6,056 / 32,699 |
| val_unseen | 13 / 197 | 3,850 / 57,220 |

- 三条 split 的轨迹并集 4,966 条，其中 915 条已有帧。
- 待渲染 4,051 条轨迹、432,206 步；扣除 test 的 316 条无动作轨迹后，AerialVLN-S 训练与验证实际待渲染 3,735 条、432,206 步。
- 分两批：val 先渲染 444 条 / 45,388 步；train 后渲染 3,291 条 / 386,818 步。

## 4. 数据检查

| 项 | 结果 |
|---|---|
| NPZ 可读 | 1,886 / 1,886 |
| poses/actions/frames 长度一致 | 已有帧 895 条 S 轨迹全部一致 |
| 位姿递推一致性 | 18,035 步最大误差 2.18e-5 m |
| 帧尺寸 | 抽样 240 帧全部 224×224 |
| 近黑帧 | 抽样 240 帧 0 条；全量校验 895 条里 10 条有近黑帧（1.1%） |
| JPEG 质量 | GeoECPT meta 记录 q85，与渲染器默认一致 |

## 5. 质量清单（不删除原始数据）

| 类别 | train | val_seen | val_unseen | test |
|---|---:|---:|---:|---:|
| 无人机随笔文本，不是导航指令 | 12 | 0 | 0 | 0 |
| 仅 STOP 动作 | 6 | 0 | 0 | 0 |
| 超过 200 词 | 208 | 7 | 17 | 19 |
| 不含导航关键词 | 9 | 1 | 0 | 3 |

- 12 条随笔全部在 scene 4，各占一条轨迹；`exclude_essay.json` 提供 episode_id 清单，训练时可用 `ALVLN_EXCLUDE_IDS` 显式排除，默认不排除。
- 仅 STOP 的 6 条保留，训练时与正常样本同等对待，指标单列。
- 近黑帧轨迹记录在 `render_validate.json` 的 warnings 中，不自动剔除。

## 6. 文本长度

- CLIP tokenizer 下 49.7% 的指令超过 77 token（p50 77，p95 176）。
- 当前 V1/V5 用 `max_length=77` 截断，一半指令的后半段没有进入模型。
- 这一项不是数据缺失，而是编码器接口限制；B 线必须把它与融合结构分开处理。

## 7. 验收门槛

- 渲染文件结构检查通过率 ≥99.5%。
- 位姿递推最大误差 <0.01 m。
- 计划内轨迹全部存在。
- 失败与近黑帧逐条可追踪。
- 达到门槛后才启动正式全量训练；未达到时先修数据，不用不完整数据训练。

## 8. 渲染结果（2026-12-06 06:22 完成）

| 项 | 结果 |
|---|---|
| 计划轨迹 | val 444 + train 3,291 = 3,735 |
| 实际渲染 | 3,735 / 3,735，0 缺失 |
| 结构校验 | 3,735 / 3,735 通过 |
| 位姿递推最大误差 | 2.9e-5 m |
| JPEG 解码 | 11,199 抽样帧全部成功 |
| 近黑帧 | 57 条轨迹（1.5%），逐条记录 |
| 磁盘 | 5.9 GB |
| 增量特征 | 4,627 条轨迹图像特征、10,434 条样本文本特征 |

scene 11 前半 223 条在前两次尝试中因 AirSim 实例状态失败（一次 `simSetVehiclePose` 异常，一次 120 秒超时），在新建实例上重跑后 223/223 完成，34 步/秒。

## 9. 最终 index

| 口径 | split | 指令 | 轨迹 |
|---|---|---:|---:|
| official | train | 10,101 | 4,403 |
| official | val_seen | 333 | 320 |
| official | val_unseen | 531 | 197 |
| internal | train | 8,190 | 3,514 |
| internal | internal_dev | 1,380 | 596 |
| internal | val_seen | 333 | 320 |
| internal | val_unseen | 531 | 197 |

- official 比原始 10,113 少 12 条，是排除的无人机随笔；这两个口径分开报告。
- internal 排除与 val_seen/val_unseen 共享的轨迹，dev 按 trajectory 的 sha256 划分。
- 数据规模子集：10% 792 条 / 352 轨迹，25% 2,007 / 879，50% 4,071 / 1,758，100% 8,190 / 3,514；dev 固定 1,380 / 596。
