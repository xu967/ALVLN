# 全量数据接入钩子、DAgger 官方教师与分叉帧评估

- 时间：2026-12-06 01:25
- 范围：`tools/offline_baseline.py`、`tools/dagger_build.py`、`tools/fork_counterfactual.py`
- 结论：完成。代码支持多渲染根、官方/内部两套划分、内部 dev、输入消融；DAgger 增加官方动作教师；分叉帧评估已在已覆盖的 val_seen 上跑通。

## 做了什么

- `offline_baseline.py`
  - `ALVLN_GEO_ROOT` 支持多个 NPZ 根（`os.pathsep` 分隔），先 GeoECPT 后新渲染。
  - `ALVLN_PROTOCOL=official|internal`：official 的 train 包含与 val_seen 共享轨迹；internal 排除 val 轨迹。
  - `ALVLN_DEV_FRAC`：按 trajectory 的 sha256 确定性划内部 dev，split 记 `internal_dev`；训练自动用它选模。
  - `ALVLN_MAX_FRAMES`：全量 S 有 1 条轨迹 514 步，默认 512 会截断，可提到 520。
  - `ALVLN_EXCLUDE_IDS`：显式排除 episode 列表，日志记录数量。
  - `ALVLN_INPUT_ABLATION=none|text|image|last_frame`：文本置零、图像置零、当前帧置零，用于历史/语言捷径对照。
  - 训练日志新增轨迹数、有效监督步数、选模 split、协议；结束时记录 GPU 峰值显存。
- `dagger_build.py`
  - 新增 `--teacher official`：沿官方动作重建专家位姿，取最近位姿的官方动作作标签；只有目标 20 m 内才允许 STOP，否则回退几何控制器并计数。
  - 记录教师来源分布与最近专家距离的均值、p95、最大值。
- 新增 `tools/fork_counterfactual.py`：在配对分叉帧上，同一段图像与历史动作分别喂两条指令，统计单边准确率、配对双对、交换改变率、方向裕度，按场景与动作对分组。

## 没做什么

- 没有在全量数据上运行：渲染尚未开始。
- 没有改 `tools/eval_metrics.py` 与闭环适配器；官方 SR 口径不变。
- 没有把 `internal_dev` 接入 `eval` 子命令的 split 选择；只改了训练选模。
- 没有验证 official 协议下 val_seen 与 train 的 293 条共享轨迹对离线指标的影响。
- 没有给 DAgger 采集加入「专家轨迹上采状态」，仍只对学生访问到的状态打标签。
- 分叉帧工具只在已覆盖的 63 对 val_seen 上做了冒烟，样本 9–12 对，不作结论。

## 验证到哪一步

| 项 | 结果 |
|---|---|
| 默认 index 回归 | train 1,905 / val_seen 63 / val_unseen 37，与旧产物一致 |
| official + dev 0.15 | train 1,710 + dev 300，合计 2,010，比 internal 多 105 条共享轨迹 |
| internal + dev 0.15 | train 1,618 + dev 287，合计 1,905 |
| 分叉冒烟 V1 | 9 对，单边准确率 0.222，交换改变率 0.000，配对双对 0 |
| 分叉冒烟 V5 token | 12 对，单边准确率 0.167，交换改变率 0.333，配对双对 0 |
| 编译 | 三个文件 `py_compile` 通过 |

## 风险与遗留

- 冒烟样本太少，不能说明模型在分叉帧上的真实水平；等 val 轨迹渲染完再跑 300–500 对。
- official 协议的 train 含 val_seen 共享轨迹，离线 val_seen 会偏乐观；必须与 internal 结果分开报告。
- 官方教师依赖最近位姿匹配，学生偏离很远时标签可能不对应；已用 25 m 阈值回退并记录比例。
- 内部 dev 只按 trajectory 分组，没有同时约束 scene 与动作分布；报告时需给出 dev 的场景分布。
- 训练入口新增了环境变量，但还没有写进 README 的一页命令；等全量流程定稿后补。

## 下一步

- F 线结束后先校验渲染，再启动 val 优先的渲染队列。
- 渲染完成后按 official 与 internal 各建一次 index，跑数据规模对照。
