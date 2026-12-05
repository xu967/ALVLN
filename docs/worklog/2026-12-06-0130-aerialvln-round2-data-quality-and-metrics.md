# 数据质量清单、渲染验收、严格 STOP 指标与新实验线目录

- 时间：2026-12-06 01:30
- 范围：`tools/{data_quality_flags.py,validate_render.py,closed_loop_analysis.py,text_chunk_features.py,prepare_full_dataset.sh,run_input_ablation.sh,run_chunk_text.sh}`、`experiments/alvln-next-gen-20261206-{A,B,C}`
- 结论：完成。数据质量可追踪，渲染验收有门槛，闭环指标加入严格 STOP，三条新实验线目录建立。

## 做了什么

- `data_quality_flags.py`：标出 12 条无人机随笔（train/scene 4）、6 条仅 STOP、251 条超长文本、13 条无导航关键词；生成 `exclude_essay.json`，默认不排除。
- `validate_render.py`：检查长度、末尾 STOP、起点位姿、位姿递推、JPEG 解码、黑帧、计划覆盖；在 GeoECPT 上试跑，895 条 S 轨迹全部通过，10 条有近黑帧警告，991 条非 S 轨迹单独计入 out_of_scope。
- `closed_loop_analysis.py`：新增严格 SR（停止 + 无碰撞 + ≤20 m）、STOP precision/recall/F1、经过目标继续飞、超时未停。
- `text_chunk_features.py`：把指令切成重叠块分别编码取均值，生成 `text_chunk.npy`；当前 2,005 条样本平均 1.68 块。
- `run_input_ablation.sh`：full/text/image/last_frame 四臂，AUX=0、CF=0，与 V1 超参一致；full 臂前 11 个 epoch 的 loss 与 V1 日志逐位一致。
- `prepare_full_dataset.sh`：渲染完成后建 internal 全量 index、抽特征、建 official 与 10/25/50% 子集。
- `run_chunk_text.sh`：等输入消融结束后训练分块文本一臂。
- 新建 `experiments/alvln-next-gen-20261206-{A-full-data,B-language,C-dagger}` 的 README 与 config。

## 没做什么

- 没有启动批量渲染，F 线仍占用仿真器。
- 分块文本训练排队中，尚未出结果。
- 输入消融只跑了 full 臂，text/image/last_frame 排队中。
- 严格 STOP 指标没有在旧结果上重算，只在 scene 10 的 V5 上做了一次冒烟。
- 没有为「经过目标附近」「目标可见但未完成」建立语义标注，只保留几何类别。

## 验证到哪一步

| 项 | 结果 |
|---|---|
| 数据质量清单 | 269 条标记，12 条随笔，6 条仅 STOP，251 条超长，13 条无导航词 |
| GeoECPT 验收 | 895 / 895 结构通过，位姿最大误差 3.0e-5 m，近黑帧 10 条 |
| 严格指标冒烟 | scene 10 V5：strict SR 0.0247，stop precision 0.0247，recall 0.2222，F1 0.0444 |
| 输入消融 full 臂 | epoch 1–11 与 V1 日志完全一致 |
| 分块文本特征 | 2,005 条，3,360 块，均值 1.68 |
| 脚本语法 | 4 个 shell 脚本 `bash -n` 通过，4 个 Python 文件 `py_compile` 通过 |

## 风险与遗留

- 严格 SR 的 recall 分母是「曾经进入 20 m 的 episode」，不是所有 episode；报告时要写清分母。
- 近黑帧可能是真实场景（建筑内部、地下），不自动当作坏帧；需要人工抽查。
- 分块文本用均值池化，可能弱于注意力聚合；本轮只作为截断对照。
- 新实验线目录只有计划和配置，RESULTS.json 要等实验完成后再写。

## 下一步

- F 线结束后先做渲染校验，再启动 val 优先的渲染队列。
- 输入消融结束后跑分块文本与 eval，汇总 B 线文本侧结果。
