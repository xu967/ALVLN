# 交接文档与代码静态审核

- 时间：2026-11-22 12:44 CST
- 范围：`README.md`、`docs/HANDOFF.md`、VLN 实验计划、近期 worklog、`train.py`、3DGS 指标与训练增强实现
- 结论：部分完成。完成无 GPU 静态审核、文档纠偏和 swap 配对修复，保留两个训练复现高优先级待修项

## 做了什么

- 并行 agents 阅读交接文档、实验配置、活跃代码及死代码候选，交叉核对当前进度、历史结果、超参数和运行入口。
- 更新 `README.md`，说明当前已有 VLM grounder/15 维条件，但学生局部控制门禁仍为 `0/2`，不能称原始语言到动作端到端。
- 在 `docs/HANDOFF.md` 顶部加入 2026-11-22 无 GPU 当前交接，明确阶段 1 阻塞、运行契约指纹缺口和历史章节边界。
- 在 `docs/experiments/2026-11-21-vln-paper-plan.md` 标记阶段 1 未放行，阻止在局控未通过前启动正式语言实验或新训练。
- 标记 11 月 21 日 worklog 的“没做什么”为初始审计阶段，并在 11 月 18 日交接文档增加多日期快照说明。
- 修复 `run_vln.py` 的 `swap` 对照配对逻辑。候选指令现在必须来自相同起始位置和朝向的路线，增加 CPU 单测覆盖跳过异起点候选及无同起点候选时失败关闭。
- 运行 `tools/check.sh --python-only`，覆盖数据门禁、教师策略、采集、评测、3DGS mock、UI 和工具测试。
- 并行死代码/日志审查未发现其他可安全删除的活跃源码。工作树已有的大量删除不属于本轮，不做批量恢复或扩删。

## 没做什么

- 没有启动 GPU、训练、3DGS 真渲染闭环、VLM 推理或 Gazebo/CUDA 构建，因为当前 `nvidia-smi -L` 未列出设备，且用户要求无 GPU 模式先审核。
- 尝试运行已有 CTest `test_trainer` 后确认它会触发 CUDA 分配。无设备时在 0.19 秒内因 `cudaMemGetInfo` 失败退出，因此没有把它计为通过，也没有继续重试。
- 没有修改 `train.py` 的默认增强。当前 `UAVRGB_S1_AUGMENT=all` 会对 RGB 做 ±4 像素平移，而深度监督目标不平移。该配方与论文候选的 `photo,flip` 约定不一致，需在 GPU 训练前决定改默认值或同步标签并重新验证。
- 没有修改运行契约实现。当前契约没有覆盖场景引用的 PLY/碰撞网格、VLM 权重分片和复用教师示范的逐帧 RGB/深度内容。修复需要定义完整输入清单和哈希成本，不能在本次只读审查中静默改变复现合同。
- 没有删除源码或实验产物。删除了被忽略且无复用价值的 `build/check/Testing/Temporary/LastTest.log`。保留 `LastTestsFailed.log` 的失败测试名和 `build/check-cf-sitl/Testing/Temporary/LastTest.log` 的 9 项历史通过明细。

## 验证到哪一步

| 项 | 结果 |
| --- | --- |
| `nvidia-smi -L` | 无设备输出，按无 GPU 处理 |
| `CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 bash tools/check.sh --python-only` | 通过。明确跳过 C++/CUDA、CTest、GPU、cf_sitl；3DGS 测试按环境可用解释器执行 |
| `CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 .venv-tools/bin/python -m unittest sim.3dgs.test_vln sim.3dgs.test_grounder tools.test_train_entry` | 99 项通过 |
| 同一组定向测试（含新增 swap 起点测试） | 100 项通过 |
| `ctest --test-dir build/check -R '^test_trainer$' --output-on-failure` | 未通过：该测试需要 CUDA，当前设备不可用，不能据此判断为源码回归 |
| `python3 -m py_compile train.py` | 通过 |
| `git diff --check` | 通过 |

## 审核发现

- 高优先级：`train.py` 的运行契约只哈希报告、`scene.json` 和部分元数据，不哈希实际读取的 PLY/碰撞网格、VLM `safetensors` 分片及复用示范帧。替换这些文件后，同一 `.stage_complete` 可能被复用。
- 高优先级：默认 `augment=all` 的 RGB 平移和深度辅助标签空间错位。当前代码把它标成已知 shortcut，论文计划已要求正式候选改用 `photo,flip`，但唯一入口仍保留 `all`。
- 实验设计：`s1_direct` 与 `s1_subgoal` 会分别重训 R0、采 DAgger、重训 R1，同时改变监督标签和访问状态分布，不能作为纯运行时单因素消融。11 月 21 日固定权重的局控对照才是可归因版本。
- 估时：`estimate_eta_minutes()` 使用固定历史常数，未随采集集数、DAgger 集数和录像集数变化。它只能作为历史参考，不能当作当前任务的可靠完成时间。
- swap 对照：修复前只按目标、文本和任务合同挑指令，普通单段任务会因 `route_contract` 同为缺省而配到不同起点。现在只有起始位置与朝向完全相同的路线可配对，旧的 G3 手工配对不受影响。
- 指标：`stage_csr` 与有序 `stage_task_sr` 已分开。当前代码没有足够证据证明 `stage_csr` 本身违反既定公式，不将其列为确定 bug。

## 待确认

- 是否将运行契约扩展为递归资产清单哈希，还是在数据包生成阶段写入不可变 `dataset.uavr`/`dataset.aux` 哈希并由训练阶段校验。
- 正式训练配方是否把 `UAVRGB_S1_AUGMENT` 默认改成 `photo,flip`。这会使后续训练与历史 `all` 配方明确分开。

## 风险与遗留

- 工作树仍有大量已有删除、修改和未跟踪文件。本次没有整体恢复、提交或推送，不能把当前工作树视为干净版本。
- OpenUAV 下载的 `DONE` 和分卷大小不能替代完整 CRC、解压、场景联调和官方评测。公开评测仍未开始。
- 真正验证运行契约、增强配方和控制修复仍需要 GPU。当前没有启动条件，后续需要用户确认设备可用后再执行。
