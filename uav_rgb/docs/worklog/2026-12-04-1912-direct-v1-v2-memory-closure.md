# 单阶段 Direct VLN v1/v2、记忆离线对照与闭环证据边界

- 时间：2026-12-04 19:12（Asia/Shanghai）
- 范围：单阶段 Direct VLN v1/v2 离线指标、冻结 v1 记忆状态对照、单路线仿真 smoke 证据与发布状态
- 结论：部分完成。已核对并记录 v1、v2、离线记忆对照和一个开发集闭环失败案例；这些材料不能支持闭环泛化或安全性结论。

## 做了什么

- 核对 v1、后续实际 v2 训练报告、冻结 v1 的离线记忆对照、v1 小样本过拟合门槛、task-73 单集运行证据和 task-78 CPU/mock 结果。v2 以实际运行目录为准，修正较早记录里“尚未启动 v2”的状态。
- 更新 progress.md，记录结果、分母、选择偏差、源码/文件 SHA 与未完成事项。没有修改实验代码、权重或结果文件。

## 核实到的结果

### v1：STOP 漏检和小样本门槛

原始来源：/root/rivermind-data/uav_rgb/exp-direct-dino-v1-20261204-025625/train_config.json、run_summary.json、val_metrics.json、language_check.json、DONE。

- 训练 75 episodes / 7,922 frames，验证 15 episodes / 1,019 frames，合计 8,941 frames。全数据 STOP 正例 72/8,941，训练 59/7,922，验证 13/1,019。
- 冻结 DINOv3 ViT-B/16 共 85,660,416 参数，可训练 1,094,149 参数；seed=0，训练 6 epochs 后 early stop，best epoch=4。
- 验证动作正确 544/1,019，accuracy=0.5338567；4 类 macro-F1=0.3697665。SAFE_NEUTRAL/FORWARD_SLOW/YAW_LEFT/YAW_RIGHT 支持数为 13/700/159/147。
- STOP 阈值 0.5，正例 13、负例 1,006；TN/FP/FN/TP=1,004/2/13/0，recall=0/13=0，F1=0，AUC=0.7230463。训练 pos_weight=7,863/59=133.2712，类别不平衡没有转化成 STOP 命中。
- best.pt SHA-256：0cea7cf67e32b0f99e632964e0e05509944c6ea08ffe947a18f04190ffa705a0。
- language_check.json 记录 50 个文本对、5 帧，动作 argmax 改变 12/50=0.24；只能说明输出对文本输入有响应，不证明语义正确或有目的的闭环行为。

v1 小样本过拟合门槛未通过。来源：/root/rivermind-data/uav_rgb/exp-direct-dino-v1-20261204-025625/overfit/metrics.json。该检查含 4 episodes / 173 frames、100 steps；action accuracy=0.8959538，未达 0.90 门槛；macro-F1=0.8746350，STOP AUC=1.0，plain loss 相对下降 0.8468541。metrics.json 标记 passed=false；上游任务交接记该门槛进程 rc=4。此失败只说明规定的小样本门槛未通过，不代表泛化表现。

### v2：单变量动作加权结果

原始来源：/root/rivermind-data/uav_rgb/exp-direct-dino-sqrtinv-v2-20261204-155000/train_config.json、run_summary.json、val_metrics.json、DONE。较早 agent-61 状态报告时训练尚未启动；随后实际运行报告记录 DONE rc=0，故本节按该结果目录记录。

- 名义单变量是动作 CE 类别权重从默认 inverse 改为均值归一化的 sqrt_inverse；seed=0、split 与超参数相同。v1 trainer SHA 为 1d961b13275dea2de25e2ecc3b005021789e4c9bbdcdf91480c715d36df5e2f4，v2 运行配置记录的 trainer SHA 为 f6bbf5926d5deb3b1337dac3b72ec162e40c259a68210df3a8e95d7a40afe186，代码快照不同，因此不能严格因果归因。训练 75 episodes / 7,922 frames，验证仍为 15 episodes / 1,019 frames；配置记录的 STOP BCE pos_weight、模型结构等相同。6 epochs 后 early stop，best epoch=4。
- 验证动作正确 684/1,019，accuracy=0.6712463；4 类 macro-F1=0.3301250。相对 v1，accuracy 高 140/1,019，即 13.74 个百分点，但 macro-F1 低 0.0396415；SAFE_NEUTRAL 从 v1 的 3/13 变为 0/13。
- STOP 没改善：阈值 0.5 下 TP/FN=0/13，recall=0/13=0、F1=0；FP/TN=5/1,001，负类分母 1,006；AUC=0.7069124。v1 为 FP=2/1,006、AUC=0.7230463。
- v2 best.pt SHA-256：0a6629a9c8398b72ba1241bfaa9fa12ffac62297a526a6407a09994265e9abc7。DONE rc=0 只表示训练流程结束，不表示 STOP 门槛通过。单 seed、同一验证集的离线差异不是显著性或泛化证据。

### 冻结 v1 的 offline memory ablation

来源：/root/rivermind-data/uav_rgb/exp-memory-ablation-v1-best-20261204-182700/config.json、results.json、run.log、DONE。实验于 2026-12-04 18:30:11+08:00 DONE rc=0，elapsed=31.73 s，no_training=true，复用 v1 best checkpoint 0cea7cf67e32b0f99e632964e0e05509944c6ea08ffe947a18f04190ffa705a0；同一 val 的 15 episodes / 1,019 frames，阈值 0.5，未拟合阈值。

| 离线状态臂 | 动作准确 | 4 类 macro-F1 | STOP TP/FN，正例分母 13 | STOP FP，负例分母 1,006 | STOP AUC | STOP AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| reset16 | 543/1,019 = 0.5328754 | 0.3685450 | 0/13，recall 0 | 2/1,006 | 0.7228934 | 0.060999 |
| carry_episode | 571/1,019 = 0.5603533 | 0.3888863 | 0/13，recall 0 | 6/1,006 | 0.7300046 | 0.052241 |

在这组已用于 v1 模型选择的 val 上，carry_episode 相对本次 reset16 的正确帧数净增 28/1,019，macro-F1 高 0.0203413；STOP recall 仍是 0/13，误报增加 4/1,006，STOP AP 为 0.052241（reset16 为 0.060999）。此为冻结模型的离线状态对照，不是训练消融、闭环结果或独立泛化证据。同一 results.json 的 reset16 历史参考为 544/1,019，本次为 543/1,019，只有汇总正确帧数净差 1；不能据此声称逐帧预测不同，逐帧差异未核实。

### 单 episode 失败、选择偏差和闭环边界

单集证据来自 task73 run 产物，已读取内容并计算 SHA-256：/root/rivermind-data/uav_rgb/task73-v1-cfsitl-Yqw7XH/episode/vln_eval.json `be096850fee69a8ab3896aa3a5fe0653d5719607ffc0bb41984f9fbd72e2d2fd`；/root/rivermind-data/uav_rgb/task73-v1-cfsitl-Yqw7XH/episode/sage3d_839992/tr_1_0/actions.jsonl `eb534b75aaeaa9b74703d4e1800a960c9c23c9b9d8eee69277263477ee0e3e15`；同目录 direct_dino_trace.jsonl `461879e28593f973731b820ddbf3df93ec5285f9f8b711aabaf2a3e097f79fbf`；任务根 WORKLOG.md `940eba6111ebf11c4d5369de150d8dc1aa235c1fc3cecf7f4fe9056555ac2f34`。该单集日志只证实 task-73 这一次 smoke 未成功，不可泛称所有 direct-DINO 路线失败。task73 WORKLOG 记载的 views.mp4 SHA-256 为 95662181a63c425de22023073aa67ac662c95b5e92a2b1066ab9db49d69ac9e0；视频只保留本地，本轮未解码或上传。

- 单集 route key sage3d_839992/tr_1/1，canonical route source index 5 / instruction 1，映射到 isolated pool 0 / 0。task73 WORKLOG 记载 pool/requested/completed=1/1/1；vln_eval.json 记录 n_failed=0、SR=0/1。n_failed=0 仅表示运行记录完成，不代表任务成功。75/75 步预算耗尽；此归因由 agent-88 实跑、agent-89 核对。
- actions.jsonl 与 direct_dino_trace.jsonl 各有 75 条 step 记录（0–74），并经内容核对：YAW_LEFT=38/75、YAW_RIGHT=37/75、FORWARD=0/75、STOP=0/75；actions.jsonl 碰撞数为 0/75。vln_eval.json 记录 NE=4.5768806356 m、OSR=0/1、SPL=0/1、nDTW=0.0891438935/1。75 步预算耗尽；这是单个开发 smoke，不是总体成功率估计。
- 选择偏差：task73 WORKLOG 与 episode_manifest 说明该路线取自 collect_val，且用于 v1 模型选择，标注 smoke only，不是独立 holdout。source route split 为 train，但 episode manifest split 为 val；不能作为未见路线泛化证据。此处只报告这一条 task-73 单集运行，不泛称所有 direct-DINO 路线均失败。task-78 是另一项 CPU/mock 检查，32 calls / 23 independent cases，没有 GPU/真实仿真或实验日志路径。
- 本轮没有多 episode 闭环成功率的可用分母；除上述 1 个 smoke episode 外，不推导系统 SR，不将 task-78 mock 通过等同于飞行结果。

### 本次核实的源码版本与 SHA

- 写文档前在线核对 Git HEAD 为 1c9233a5c2c795a09357bbc5b8c20bc54b50dd43，分支 main，工作树原已不干净。v2 train_config.json 也记该 HEAD、dirty_worktree=true。
- v2 运行时 source SHA：proto/train_direct_vln.py f6bbf5926d5deb3b1337dac3b72ec162e40c259a68210df3a8e95d7a40afe186；proto/direct_vln.py 688acc39dea52a2439eb772f49e99a54ee08b29770e514a11fa3c5dfec7496fd；proto/dino_encoder.py 50e899b67b8d5b02f902e3efd547859f9e1ce6e9a0359a84fe54c79432c5cd50。
- 写文档前从当前工作树实算：proto/direct_dino_adapter.py a4539c3b4dd6ca594b171b8c2759ce543ba313c2101d0d2ab225ba39e07d55a0；proto/test_direct_dino_adapter.py ca909d5b993db03b4525761218b7339028eb45fef3c0038ca91dbd335fe8b886；proto/direct_dino_route.py 4cb4e763abac6fad46347af85507f5d015da43b38754f57aadd73f9a76de4f8d；proto/test_direct_dino_route.py a31d0eaa301f7a621ddfe69cd920e30eb81a100f382a12a6e5b13ca901285304；sim/3dgs/run_vln.py 2fec163136caf46bf18eccb751105adb4c6e500282c244572d64244241834b79。
- 上述仅记录已核验的 HEAD、运行配置与文件 SHA，不表示提交或发布。

## 没做什么

- 未在本轮重训 v2 或重算 v1、v2、memory 指标；只读原始报告和 DONE，避免覆盖既有实验。
- 未扩展单集运行到多 episode 闭环矩阵；没有可报告的总体 SR 分子/分母、独立路线集、完整视频审阅或多阶段/视频模型结果。
- 未做统计显著性、独立泛化、STOP 阈值校准、独立语义正确性或安全性验证；v1/v2/memory 使用同一 15 episode / 1,019 frame val，且该 val 参与过 v1 模型选择。
- 未修复 reset16 与历史参考相差 1 帧的问题；未改代码或实验数据；未编辑 GITHUB_RELEASE_NOTES.md。
- 未暂存、提交或推送；本次授权仅含 worklog 与 progress.md。

## 待确认

- 核对 memory reset16 与 v1 历史结果的单帧差异，确认预测缓存、非确定性或报告版本原因。
- 真实闭环失败轨迹对应的 collect_val 选择偏差限制了结论；后续独立评估需预先冻结未参与模型选择的路线。
- 若要估计闭环成功率，应先定义多 episode 分母和配对方案，再保存逐步 trace、失败分类和视频。

## 验证到哪一步

| 项 | 结果 |
| --- | --- |
| v1 run_summary.json / val_metrics.json / DONE | 原始记录已读，DONE rc=0；15 episodes / 1,019 val frames；本轮未重跑 |
| v1 overfit/metrics.json | 4 episodes / 173 frames，passed=false；任务交接记 rc=4；本轮未重跑 |
| v2 run_summary.json / val_metrics.json / DONE | 后续实际运行目录已核实，DONE rc=0，6 epochs，best epoch=4；与 v1 为名义单变量对照，trainer SHA 不同，不作严格因果归因；本轮未重跑 |
| memory results.json / config.json / DONE | 原始 offline 评估已读，rc=0，2 个状态臂、15 episodes / 1,019 frames；无训练 |
| task-73 单 episode | 已读取并哈希 vln_eval.json、actions.jsonl、direct_dino_trace.jsonl、WORKLOG.md；75步预算耗尽，success=0/1，n_failed=0仅表示运行完成；视频未上传 |
| task-78 CPU/mock | agent-90 最终报告为 32 calls / 23 independent cases；没有日志路径，不是 GPU 或模拟器验证 |
| 文档范围 | 仅 worklog 与 progress.md；写后回读并对限定路径做 diff/状态核验；不运行训练或 GPU 测试 |

## 风险与遗留

- v1、v2 STOP recall 均为 0/13；“到点停”行为没有命中验证样本。v2 action accuracy 上升但 macro-F1 下降，不能用 accuracy 单项作结论。
- memory carry_episode 只是在同一选择过的 val 上离线提高汇总帧级指标，STOP 仍 0/13；reset16 历史与本次正确数净差 1，逐帧差异未核实。
- 单集实际闭环失败展示持续左右偏航且没有前进或停止，但来源路线存在模型选择偏差；单样本不能估计总体 SR 或安全性。
- 视频为本地证据，没有进入发布包；真实多 episode 闭环结果尚缺。

## 更新 2026-12-04 19:33 · 独立 QA 口径修订

- 单集失败证据限定为 task-73 这次 run。原始 vln_eval.json、actions.jsonl、direct_dino_trace.jsonl、WORKLOG.md 均存在，已读取内容并写入相应 SHA；内容证明该单集运行记录完成但任务失败，75 步预算耗尽。n_failed=0仅表示运行记录完整，不代表任务成功，不据此泛化到所有 direct-DINO 路线。
- v2 修订为名义单变量对照：seed、split 与超参数相同，预期动作权重为变化项；v1/v2 trainer SHA 不同，因此不作严格因果归因。
- memory 补充 STOP AP：reset16 0.060999，carry_episode 0.052241。reset16 历史 544/1,019 与本次 543/1,019 只写汇总正确数净差 1，不推断逐帧预测差异。
- 未改代码、模型、实验结果、固定发布说明；未暂存、提交或推送。
