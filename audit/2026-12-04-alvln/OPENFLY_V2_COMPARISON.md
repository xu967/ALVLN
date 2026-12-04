# OpenFlyV2 参考实现与论文对照（审计稿）

- 日期：2026-12-04
- 性质：只读审计；未修改项目、未训练、未下载权重、未执行第三方代码。
- 证据文件：`/root/claude-code-backup-20261028/audit-2026-12-04-alvln/STATISTICS/openfly_evidence.json`
- 路径简写：
  - `V2 = /root/claude-code-backup-20261028/audit-2026-12-04-alvln/work/openfly/source/OpenFlyV2-b9ebb073`
  - `OF1 = /root/claude-code-backup-20261028/audit-2026-12-04-alvln/work/openfly/source/OpenFly-Platform`
  - `LA = /root/claude-code-backup-20261028/audit-2026-12-04-alvln/work/openfly/local_archive`
  - `WEB = /root/claude-code-backup-20261028/audit-2026-12-04-alvln/work/openfly/web`

## 0. 结论摘要

1. **本地没有 OpenFlyV2 的源码、论文、配置或权重。** 唯一本地 OpenFly 源码是原版 `OpenFly-Platform.zip`（commit `c075075`，arXiv 2502.18041），不是 arXiv 2610.39287 的 OpenFlyV2。
2. **OpenFlyV2 官方代码已公开**：`SHAILAB-IPEC/OpenFlyV2`，本次固定到 commit `b9ebb0734e61e85ac73d9ba7b1291e5dc7e648ad`（2026-12-02）；旧仓库 `Ideal-ljl/AeroBrain` 已改为迁移提示。
3. **源码支持的机制**：因果运动事件切分、事件起止端点图像、动作段卷积编码、每事件 6 个记忆 token、动作 query 对端点视觉特征的交叉注意力、记忆 token 作为 VLM 前缀、动作 expert 对完整前缀 KV 的注意力、4 类运动原型先验、12×4 连续动作块的 flow matching、停止通道 0.7 门控。
4. **实际发布配置不是模型类默认值，也不完全等于论文。** 配置是 `chunk_size=12`、`mam_history_steps=240`、`mam_m_max=12`、`mam_tokens_per_event=6`、`mam_event_mode=causal`、`mam_tau_action=0.25`、`mam_max_seg_steps=40`、`mam_min_gap=4`、`mam_live_tail=true`。模型类默认却是 `chunk_size=10`、`history_steps=48`、`m_max=16`、`tokens_per_event=2`、`event_mode=window`。
5. **本次最大的坑是版本漂移：官方 PDF v3 与 ar5iv 镜像不是同一版内容。**
   - 官方 PDF v3：真机 53.33%（160/300，10 environments，2 seen + 8 unseen）；仿真 SR 63.25/51.33 seen/unseen；success = 终点距离 <25 m 且无碰撞；episode 在 stop 或 250 步结束；RL 用 8 of 10 training environments；正文没有给 epoch 数。
   - ar5iv 镜像（旧版）：真机 48%/100 trials/4 environments；仿真 62.88/52.67；显式 stop 作为 SR 条件；200 步；8 of 9 envs；2+3 epochs。
   - 本报告以官方 PDF v3 为准；ar5iv 只作为版本漂移的警示，不再用于 v3 事实。
6. **官方 PDF v3 仍与项目页/代码有若干不一致**：
   - 项目页仿真 SR 62.88/52.67 vs PDF 63.25/51.33。
   - 项目页仍写“success 需要 25 m 内显式 stop”；PDF v3 与代码都是“终点距离 <25 m + 无碰撞”，stop 只终止 episode。
   - 代码评测默认 `max_steps=200` vs PDF 的 250 步。
   - 论文说真机异步 chunk 执行与 action-prefix conditioning；发布推理默认同步、执行完 12 步才重规划，且配置 `use_action_prefix_conditioning=false`。
   - 论文正文只用符号 M/P，没有给数值；发布配置是 12/6。不能把 12/6 当作论文明确声明。
   - 模型类默认 10/48/16/2/window vs 实际配置 12/240/12/6/causal。
   - README/配置 1+5 epochs；PDF 正文没给 epoch 数（补充材料 S2-S4 未包含在下载的 15 页 PDF 中），因此不能判为直接冲突，但旧 ar5iv 的 2+3 不能再用。
7. **10 Hz、真机成功率、72,352/60,006 数据规模属于论文/项目页声称，发布源码没有实时时钟或原始飞行日志可独立核验。** 源码能支持的是数据结构、损失、动作维度、事件算法和评测代码路径。
8. **“本地 openfly v2”是命名碰撞**：2026-11-16 的本地实验是 6 场景、100 条路线、CMA/Seq2Seq + BERT，动作仍是 OpenFly 0–9 离散 token，没有 MAM 事件记忆，也没有 12 步动作块。它不能当作 arXiv OpenFlyV2 的本地实现。

## 1. 本地检索结果

检索范围严格限定在任务给出的路径；没有做全盘 `find /root`。

| 路径 | 结果 |
|---|---|
| `/root/claude-code-backup-20261028/code/` | 只有 `code/ALVLN/references/snapshots/OpenFly-Platform.zip`（24 MB，解压 36 MB）。`ALVLN` 与 `uav_rgb` 工作树没有活的 OpenFly 代码。 |
| `/root/rivermind-data/uav_rgb/downloads` | 无 OpenFlyV2。`after_download_runner.py` 仍引用已删除的旧 OpenFly annotation 审计工具 `tools/audit_openfly_annotations.py`。 |
| `/root/rivermind-data/uav_rgb/pubdata` | 无 OpenFly 匹配。 |
| `/root/rivermind-data/uav_rgb/baselines` | 无 OpenFly 匹配。 |
| `/root/rivermind-data/uav_rgb/archive` | 有 2026-11-29 worktree 备份：旧 OpenFly 文档、`train_openfly_subset.py`、`eval_openfly_subset.py`、以及被删除的 `experiments/2026-11-16-openfly-v2/run.py`。这些是本地旧线，不是 arXiv OpenFlyV2。 |
| `/root/rivermind-data/geoecpt_vln` | 无 OpenFly 匹配。 |
| `/root/rivermind-data/uav_datasets` | 无 OpenFly 匹配。 |
| `analysis-2026-12-03/` | 只有 `09_handoff.md`、`05_experiments_benchmark.md` 提到 OpenFly 作为公开基准/旧代码已删；没有 OpenFlyV2 机制或数字。 |
| `docs/uav-vln-prior-art-2026-12.md` | B3 把 OpenFly 列为 arXiv 2502.18041 / ICLR 2026 的基础设施；没有 OpenFlyV2。 |

**本地未找到的事实（明确记录）**：

- 没有 OpenFlyV2（arXiv 2610.39287）的 PDF/HTML/LaTeX 源。
- 没有 `AeroBrain` / `OpenFlyV2` 的 checkpoint、safetensors、pt 权重。
- 没有 OpenFlyV2-130K 数据集或 LeRobot 目录。
- 没有 `configs/train.json`、`configs/mam_msp.json` 或等价配置。
- 本地旧 OpenFly 线在 2026-11-29 的清理中删除；当前工作树无活引用。
- 未遍历 `/root/rivermind-data/uav_rgb/hf-cache`（不在任务列出的子目录内）。

## 2. 网络来源、版本与访问日期

| ID | 来源 | URL | 版本/commit | 访问日期 | 备注 |
|---|---|---|---|---|---|
| S1 | 论文官方 PDF | https://arxiv.org/abs/2610.39287；https://arxiv.org/pdf/2610.39287v3 | arXiv:2610.39287v3；2026-10-29 提交，2026-12-01 修订；下载 PDF 15 页；23.5 MB；sha256 `604a7a64...b33c4`；本地 `WEB/openflyv2_v3.pdf`、`WEB/openflyv2_v3_pdf.txt` | 2026-12-04 | **权威文本**；53.33% real-world；63.25/51.33 sim；success = distance<25 + no collision；250 steps；8 of 10 envs |
| S2 | 论文 ar5iv 镜像（旧版） | https://ar5iv.labs.arxiv.org/html/2610.39287 | 与官方 PDF v3 内容不同；本地 `WEB/openflyv2_ar5iv.txt` | 2026-12-04 | **陈旧镜像**：48%/100/4、2+3 epochs、显式 stop、200 steps、8 of 9 envs、62.88/52.67；只作版本漂移警示，不用于 v3 事实 |
| S3 | 官方源码 | https://github.com/SHAILAB-IPEC/OpenFlyV2 | commit `b9ebb0734e61e85ac73d9ba7b1291e5dc7e648ad`（2026-12-02T07:02:56Z），Apache-2.0 | 2026-12-04 | 1.1 MB tar.gz，解压 2.2 MB；未执行代码 |
| S4 | 官方项目页 | https://shailab-ipec.github.io/OpenFlyV2/ | 页面抓取 | 2026-12-04 | 报告 53%/300 trials/10 environments |
| S5 | 旧仓库迁移提示 | https://github.com/Ideal-ljl/AeroBrain | commit `b2b8613e48a3219c04583a9e818a0197d44c3dcd`（2026-12-03），父提交 `5e4c3ab`（2026-10-30） | 2026-12-04 | 旧仓库约 235 MB，未克隆 |
| S6 | 早期模型定义快照 | https://github.com/Ideal-ljl/AeroBrain-project | commit `9759d61309c8ce9a0b969d063193bfbedbbe24c4`（2026-11-08） | 2026-12-04 | 仅模型定义/权重加载，41 KB tar.gz；用于交叉核对 |
| S7 | 原版 OpenFly 本地快照 | https://github.com/SHAILAB-IPEC/OpenFly-Platform | commit `c075075497a7122bad82f5b76b9be926ad5a81b3`（2026-01-13） | 2026-12-04 | 本地 zip，shallow clone |
| S8 | 原版 OpenFly 论文 | https://arxiv.org/abs/2502.18041 | 未在本次抓取全文 | 2026-12-04 | 仅用于区分两条线 |
| S9 | 本地 prior-art | `docs/uav-vln-prior-art-2026-12.md` | 本地文档 | 2026-12-04 | B3 行 |
| S10 | 本地旧 OpenFly 评测文档 | `LA/docs/OPENFLY_LOCAL_EVAL.md`（源：archive tar.gz） | 2026-11-16 | 2026-12-04 | 0–9 动作、20 m、SR 不要求 STOP |
| S11 | 本地 “openfly-v2” 实验文档 | `LA/docs/experiments/2026-11-16-s1-g2-openfly-v2-scenelong.md` | 2026-11-16 | 2026-12-04 | 命名碰撞 |
| S12 | 删除的本地实验代码 | `archive/worktree-backup-20261129/worktree_vs_head.patch:40810-40990` | 2026-11-29 备份 | 2026-12-04 | CMA/Seq2Seq + BERT |
| S13 | ALVLN 项目文档 | `code/ALVLN/uav_rgb/CLAUDE.md`、`docs/EVAL_STANDARD.md`、`PLAN_2026-11-29_language_student.md` | 本地文档 | 2026-12-04 | 四动作 + STOP、0.5 s 窗 |
| S14 | HF checkpoint/dataset | https://huggingface.co/IPEC-COMMUNITY/AeroBrain；https://huggingface.co/datasets/IPEC-COMMUNITY/AeroBrain | 仅 URL | 2026-12-04 | HF API 超时，未独立核实 |

**网络限制**：`WebFetch` 对 arxiv.org、export.arxiv.org、github.io 均被域名校验拦截；`curl` 可访问 arXiv abs、arXiv PDF 与 GitHub API/raw。arxiv.org/html 直连超时；曾用 ar5iv 镜像，后来发现它与官方 PDF v3 内容不同，最终以官方 PDF v3 为准。Hugging Face API 请求超时，未下载权重或数据集。

## 3. 三条线不要混淆

| 线 | 论文/仓库 | 主干模型 | 动作表示 | 本地证据 |
|---|---|---|---|---|
| 原版 OpenFly | arXiv 2502.18041；`SHAILAB-IPEC/OpenFly-Platform` | OpenVLA-7B 全量微调（本地 README） | 模型：8-D 连续值 + 256-bin per-dim tokenizer；执行：映射到 0–9 宏动作，未匹配默认 0 (STOP) | `OF1`、`S10` |
| OpenFlyV2 | arXiv 2610.39287；`SHAILAB-IPEC/OpenFlyV2` | Qwen3.5-0.8B VLM + 0.2B action expert | 连续 12×4 body-frame increments + stop；flow matching | `V2` |
| 本地 “openfly v2” | 2026-11-16 本地实验，非论文 | CMA/Seq2Seq + BERT，6 场景 100 路线 | 0–5 离散原语（含 ±3 m 升降），单步 | `S11`、`S12` |

这条区分很重要：本地历史讨论里的 “OpenFly v2” 不是 arXiv OpenFlyV2；原版 OpenFly 也不是 V2。把三者的窗口、动作块、事件数混用会得到错误结论。

## 4. 证据表

类型说明：`paper` = 论文正文；`config` = 发布配置；`code` = 发布源码；`readme/project` = 官方 README/项目页；`local` = 本地旧线或 ALVLN 文档；`derived` = 由前两者计算；`unverified` = 未能独立核验。完整 50 条见 `openfly_evidence.json`。

| ID | 主张 | 来源 | 类型 | 置信度 | 路径/URL |
|---|---|---|---|---|---|
| C01 | OpenFlyV2（2610.39287）与 OpenFly（2502.18041）是两篇不同论文 | S1/S7/S8 | paper+local | 高 | arXiv 两篇 abs |
| C02 | 官方代码已迁到 `SHAILAB-IPEC/OpenFlyV2` | S3/S5 | repo | 高 | `github.com/SHAILAB-IPEC/OpenFlyV2` |
| C03 | 本地唯一 OpenFly 源码是原版 Platform 快照 | S7 | local | 高 | `code/ALVLN/references/snapshots/OpenFly-Platform.zip` |
| C04 | 本地 “openfly-v2” 是 CMA/Seq2Seq 6 场景 100 路线实验，非论文 V2 | S11/S12 | local | 高 | `worktree_vs_head.patch:40810-40990` |
| C05 | 指定路径内没有 V2 论文/源码/配置/数据/权重 | 本地检索 | negative | 高 | 本文 §1 |
| C06 | 官方 PDF v3：0.8B VLM + 0.2B expert；12-waypoint；10 Hz；真机 53.33%/300/10（2 seen + 8 unseen） | S1 | paper | 高 | PDF §1/§2.6/§4.3；`WEB/openflyv2_v3_pdf.txt:60-115,648-666` |
| C07 | README/项目页 53%/300/10 与 PDF 一致；但项目页 sim SR 62.88/52.67 vs PDF 63.25/51.33，且项目页仍写显式 stop vs PDF/代码的 distance+no-collision | S3/S4/S1 | readme/project vs paper | 高 | `V2/README.md:18`；`WEB/openflyv2_project.txt:350-380`；PDF:408-409,460-464 |
| C08 | 官方 PDF v3 只写两个 supervised stages，正文未给 epoch 数；补充 S2-S4 不在下载的 15 页 PDF 中。旧 ar5iv 的 2+3/5 epochs 不能用于 v3 | S1/S2 | paper + version drift | 高 | `WEB/openflyv2_v3_pdf.txt:1090-1106`；旧 `ar5iv` |
| C09 | 发布配置 Base 1 + MAM/MSP 5 epochs；与 PDF 正文不直接冲突（正文未给数），但与旧 ar5iv 的 2+3 冲突 | S3/S1/S2 | config + version drift | 高 | `V2/configs/train.json:24`；`mam_msp.json:24` |
| C10 | 实际配置：12 / 240 / 12 / 6 / causal / 0.25 / 40 / 4 / live_tail true | S3 | config | 高 | `V2/configs/train.json:8,18,65-72` |
| C11 | 模型类默认：10 / 48 / 16 / 2 / window | S3 | code | 高 | `V2/model/configuration.py:111-144` |
| C12 | 因果事件切分：novelty > tau 或 age >= max_seg_steps，min_gap；保留最近 m_max 整段 | S3 | code | 高 | `V2/model/mam/saliency.py:433-532` |
| C13 | 每个事件与前一事件配对成段；按整段淘汰；端点稳定可缓存 | S3 | code | 高 | `saliency.py:505-525` |
| C14 | 每事件一个 start + 一个 end 端点图；unique anchors；vision tower 只跑 anchors | S3 | code | 高 | `V2/data/dataset.py:402-443` |
| C15 | 动作段编码：2×Conv1d + masked mean + Linear + P 个 learned offsets | S3 | code | 高 | `V2/model/mam/segment_encoder.py:23-101` |
| C16 | 动作 query 对 start/end patch 交叉注意力；age embedding 后加 | S3 | code | 高 | `segment_encoder.py:114-210`；`encoder.py:334-374` |
| C17 | 实际记忆预算最多 12×6=72 tokens；current image 另算 | S3 | code+config | 高 | `configs/train.json:65-72` |
| C18 | 论文只写 M/P 符号；446→≤218 tokens，降幅 ≥51.1% | S1 | paper | 高 | PDF §4.4/§2.5 |
| C19 | 记忆 token 作为 VLM embedding 前缀拼接，进入 VLM 因果注意力 | S3 | code | 高 | `V2/model/aerobrain.py:1022-1118` |
| C20 | 动作 expert suffix 看完整 prefix KV；joint full-attn 共享 K/V；linear state 共享可关 | S3 | code | 高 | `V2/model/backbone.py:110-175,291-330` |
| C21 | 动作块 12×4：三个 body-frame increment + stop | S1 | paper | 高 | PDF §4.3 |
| C22 | 数据 schema：896² 20 FPS；state 4；action 4 (x,y,z,s) | S3 | doc | 高 | `V2/docs/dataset.md:42-53` |
| C23 | chunk 取未来 12 帧 at meta.fps（20 FPS）；未附时间戳/速度 | S3 | code | 高 | `V2/data/lerobot_dataset.py:829-843` |
| C24 | flow matching MSE；Beta(1.5,1)；stop channel 权重 1.0 | S3 | code | 高 | `V2/model/aerobrain.py:1348-1420,1245-1256` |
| C25 | MSP：K=4 原型；class + length/yaw；协方差 Cholesky；noise_scale 0.25；stop 独立 N(0,1) | S1/S3 | paper+code | 高 | PDF §4.5；`model/msp/template_motion_prior.py` |
| C26 | MSP warm-up：100k/10k/20k，1000 steps，LR 1e-4，classification-only | S3 | config | 高 | `V2/configs/msp_head.json` |
| C27 | 默认推理：12 步队列耗尽才重规划；RTC 可选 | S3 | code | 高 | `V2/inference/policy.py:50-55,529-568` |
| C28 | 发布配置 `use_action_prefix_conditioning=false`，默认不能用 RTC 早重规划 | S3 | config | 高 | `configs/train.json:13` |
| C29 | 论文说真机异步 chunk + APC；发布推理同步、APC 关闭 | S1/S3 | paper vs code | 高 | PDF §4.8；`policy.py:529-568` |
| C30 | stop 通道 >0.7 清零 xyz；policy stop=True 仅当 xyz 全零 | S3 | code | 高 | `policy.py:576-582,671-673` |
| C31 | env 终止：stop / 全零 delta / max_steps=200；碰撞不终止 | S3 | code | 高 | `evaluation/env.py:270-291`；`__main__.py:20` |
| C32 | 代码 success = 终态距离 <25 且无碰撞；终态距离取 goal/building/surface 三种距离的最小值（变量名 `_current_min_distance` 每个 step 覆盖，不是时间最小值）；不要求 stop；stop_error 仅记录 | S3 | code | 高 | `evaluation/env.py:400-408,313-320` |
| C33 | 官方 PDF v3：success = 终点距离 <25 m 且无碰撞；episode 在 stop 或 250 步结束；stop 是终止命令，不是额外 success 条件。代码 success 与之一致，但默认 max_steps=200 | S1/S3 | paper+code | 高 | PDF:408-409,1153-1160；`evaluation/env.py:313-320`；`__main__.py:20` |
| C34 | Table 1：Base 49.82/56.36；MAM 53.45/59.45；MAM+MSP 57.09/57.73 | S1 | paper | 高 | PDF Table 1 |
| C35 | 官方 PDF 主实验 SR 63.25/51.33 seen/unseen；项目页写 62.88/52.67 | S1/S4 | paper+project | 高 | PDF:460-464；项目页 340-380 |
| C36 | 72,352 trajectories + 60,006 VQA，13 envs，254.81 km²；3 envs 排除出 VLN/VQA 训练；公开再排除 2 个 GS Ruins | S1/S4/S3 | paper+project | 高 | PDF:293-298,363-366；项目页；README:32 |
| C37 | 默认训练配置只用 8 个环境；8 环境轨迹数按项目页求和为 54,730（派生） | S3/S4 | config+derived | 中 | `configs/data.yaml`；项目页计数 |
| C38 | VLM 来自 Qwen3.5-0.8B；action expert 随机初始化；无真机训练数据 | S3/S2 | code+paper | 高 | `V2/model/aerobrain.py:2207-2239` |
| C39 | batch 8/GPU × grad accum 2 × 8 GPU；BF16/TF32；AdamW；LR 5e-5/1e-5 | S3 | config | 高 | `configs/train.json:26-40,74-76` |
| C40 | VLN action batch 用 FM loss；VQA batch 用 AR loss；full_joint 加 prior NLL 0.1 | S3 | code | 高 | `aerobrain.py:1760-1785,1418-1420` |
| C41 | 论文：自动标注 + 200 人工审核，60% 通过 | S1 | paper | 高 | PDF §3/§4.2 |
| C42 | RL：4,000 tasks / 8 of 10 training envs（排除两个 ruins）；group 4；2 SDE steps；只更新 expert | S1/S3 | paper+config | 高 | PDF:1107-1112；`configs/rl.yaml` |
| C43 | action 是 dataset units 的 body-frame delta；yaw 由 atan2(dy,dx) 推出；pos_ratio 只用于 GS 渲染 | S3 | code | 高 | `evaluation/kinematics.py:1-70`；`env.py:8-17` |
| C44 | 10 Hz 是论文/项目页声称；PDF 说 episode 在 stop 或 250 步结束；代码默认 max_steps=200，无实时时钟 | S1/S3 | paper+inspection | 中 | PDF:1153-1156；`evaluation/__main__.py:20` |
| C45 | 原版 OpenFly：OpenVLA-7B + 256-bin per-dim tokenizer；eval 把 8-D 输出映射到 0–9 宏动作，未匹配默认 0 (STOP)；本地评测 20 m，SR 不要求 STOP | S7/S10 | local | 高 | `OF1/train/model/action_tokenizer.py`；`OF1/train/eval.py:404-421`；`S10` |
| C46 | ALVLN：四动作 + STOP，0.5 s 窗；reach/stop/task_success 分开 | S13 | local | 高 | `ALVLN/uav_rgb/CLAUDE.md`；`EVAL_STANDARD.md` |
| C47 | stop 标签生成规则不在发布代码/文档；只有 0.7 dataset convention | S3 | inspection | 高 | `policy.py:671`；`docs/dataset.md` |
| C48 | HF checkpoint/dataset 未独立核实 | S14 | unverified | 低 | Hugging Face URLs |
| C49 | ar5iv 镜像是旧版：48%/100/4、2+3 epochs、显式 stop、200 步、8/9 envs、62.88/52.67；不能归给 v3 | S1/S2 | version-drift | 高 | `WEB/openflyv2_ar5iv.txt` vs `WEB/openflyv2_v3_pdf.txt` |
| C50 | PDF v3 真机 53.33%（160/300；95% CI 47.7-58.9）；unseen 54.51%（127/233）；seen 49.25%（33/67）；成功由人工按指令跟随 + 终点地标出现在最终图像判定 | S1 | paper | 高 | PDF:648-666 |

## 5. 机制对照

下表的“源码事实”指发布快照 `V2` 的实际代码/配置；“论文声称”指 arXiv v3；最后一列只列差异和可验证问题，不评价优劣。

| 机制 | 源码事实（实际配置） | 论文声称 | 置信度 | 与 ALVLN 的差异/问题 |
|---|---|---|---|---|
| 运动事件划分 | causal；first valid 强制；`||a_i-a_{i-1}|| > 0.25` 或段长 ≥40 步；min_gap 4；保留最近 12 段；live_tail=true | 动作变化超阈值或段达最大长度，且有最小间隔；未给数值 | 高 | ALVLN 0.5 s/四动作下，“事件”粒度会完全不同；0.25 是归一化动作差，不是米/秒，不能直接搬 |
| 事件端点图像 | 每事件 start/end 各一帧；unique anchors ≤2M；只对这些帧跑 vision tower | 每事件在起止处锚定图像 | 高 | ALVLN 若只有 4 帧堆叠，端点图与当前帧的冗余关系需实测；端点图数量/延迟是 onboard 约束 |
| 动作编码 | 2×Conv1d(k=3)+GELU → masked mean → Linear → P=6 query + learned offsets | 时间卷积 + masked pooling + P 个 action query | 高 | ALVLN 的动作是离散原语，不是连续 4D 段；可迁移的是“段级动作编码”，不是具体层数 |
| 记忆 token | 最多 M×P=12×6=72；加 age embedding；可缓存内容；可加 “Recent flight memory:” 文本 | 最多 M 事件、M×P tokens；current image 不在历史预算内 | 高 | ALVLN 的历史更短；72 token 对 100 g 平台是否可承受未验证；事件数/每事件 token 需重扫 |
| 融合注意力 | MAM 内 action query → start/end patch 交叉注意力；记忆 token 作为 VLM 前缀；expert suffix 看完整 prefix KV；joint full-attn 共享 K/V | 共享 vision-language prefix 条件化动作生成 | 高 | “fusion attention”不是单一模块名；ALVLN 的地面语言向量 + FiLM 是另一条路线，共享前缀的收益需蒸馏/消融验证 |
| 运动先验 | K=4 原型；class + length/yaw 系数；类协方差 Cholesky；noise_scale 0.25；stop 独立 N(0,1) | K-means K=4；式 (2) 的 context-conditioned source | 高 | ALVLN 可把“直行/转向/升降/停止”当原型假设，但四动作与原型的对应关系需实验，不可假定一一对应 |
| 动作块预测 | 12×4；flow matching；推理默认 5 步，论文/部署 1 步；每个 flow step 更新整块 | H=12；三个 body-frame increment + stop；final 1 step | 高 | ALVLN 是单步离散动作；块长 12 对应 20 FPS 数据 0.55 s 的帧跨度、10 Hz 执行 1.2 s，时间语义需先定义 |
| 重规划 | 默认 open-loop：每次 act 弹一个动作，队列空才生成新块；RTC 可选且需 APC | 真机异步执行，当前块执行时生成下一块 | 高 | 发布推理没有异步线程；ALVLN 0.5 s 窗口下的“重规划”定义需与固件执行对齐 |
| 停止条件 | stop 通道 >0.7 清零 xyz；policy stop=xyz 全零；env 终止于 stop/全零/max_steps；success 不要求 stop | 官方 PDF v3：episode 在 stop 或 250 步结束；success = 终点距离 <25 m 且无碰撞；stop 是终止命令，不是额外 success 条件；OSR 68.36 vs SR 57.09 显示终止缺口 | 高 | 代码 success 与 PDF 一致，但默认 max_steps=200 vs 250；ALVLN 已分 reach/stop/task_success，比较时必须先统一口径 |
| 监督来源 | LeRobot：20 FPS RGB、4D state、4D action、未来 12 帧；VQA LLaVA 格式；action batch FM，VQA batch AR | 72,352 轨迹 + 60,006 VQA；自动标注 + 200 人审核，60% 通过 | 高（schema/loss）/中（数据量） | stop 标签生成规则未发布；ALVLN 的 STOP 标签来自规则/教师，不能假定同分布 |

## 6. 配置、窗口、事件数、动作块长度

### 6.1 论文 vs README vs 实际 config vs 模型默认

| 项 | 论文 v3 | README/项目页 | 实际 config | 模型类默认 | 置信度 |
|---|---|---|---|---|---|
| Base epochs | 正文未给（补充 S2-S4 未含） | 1 | `1.0` | — | 高 |
| MAM+MSP epochs | 正文未给 | 5 | `5.0` | — | 高 |
| Ablation epochs | 正文未给 | — | — | — | 高 |
| chunk_size | 12 | 12 | 12 | 10 | 高 |
| Base history | 4 images + current | 4 images | `history_size=4` | 0 | 高 |
| MAM stage history | MAM replaces history | MAM replaces history | `history_size=0`，`mam_history_steps=240` | 48 | 高 |
| 事件数 M | 符号 M，无数值 | — | 12 | 16 | 高 |
| 每事件 token P | 符号 P，无数值 | — | 6 | 2 | 高 |
| 事件模式 | 因果阈值/最大长度/最小间隔 | — | `causal` | `window` | 高 |
| tau | 未给数值 | — | `0.25`（归一化 L2） | 0.25 | 高 |
| max_seg_steps | 未给数值 | — | 40 | 40 | 高 |
| min_gap | 未给数值 | — | 4 | 4 | 高 |
| live_tail | 未提 | — | `true` | `true` | 高 |
| APC / 异步 | 真机使用 | — | `false` | `false` | 高 |
| 推理 flow steps | final 1 | — | 默认 5；论文/部署 1 | — | 高 |
| 真机结果 | 53.33% / 300 / 10 envs（2 seen + 8 unseen） | 53% / 300 / 10 envs | — | — | 高 |
| 主实验 SR | 63.25 / 51.33 | 62.88 / 52.67（项目页） | — | — | 高 |
| success 定义 | 终点距离 <25 m 且无碰撞 | 项目页仍写“25 m 内显式 stop” | 代码：距离 + 无碰撞 | — | 高 |
| episode 预算 | stop 或 250 步 | — | 默认 `max_steps=200` | — | 高 |

### 6.2 时间换算：不要把它们当固定事实

源码的 `mam_history_steps` 和 `chunk_size` 是“帧/步数”，不是秒。数据文档说视频 20 FPS；论文/项目页说部署 10 Hz。由此：

- 240 步历史：按数据 20 FPS 是 12 s；按部署 10 Hz（每 0.1 s 一个动作）是 24 s。源码没有给 action 附时间戳，因此两种解释都未被代码钉死。
- 40 步最大段：按 20 FPS 是 2 s；按 10 Hz 是 4 s。
- 12 步动作块：按 20 FPS 数据是 0.55 s 的帧跨度（12 个连续帧间隔 11/20 s）；按 10 Hz 执行是 1.2 s。论文把每个 entry 叫 waypoint，但源码把它当 body-frame displacement increment，不是带时间的速度。
- `mam_tau_action=0.25` 作用在“每环境 min-max 归一化后的 4D action 差”的 L2 范数上，不是米或 m/s；换环境/换归一化后阈值含义会变。

结论：历史讨论若出现 “240 帧窗口 / 12 事件 / 6 token / 12 步块 / 10 Hz”，只能作为“某一版配置 + 某种帧率解释”的记录；不能当作 OpenFlyV2 的固定定义，更不能直接搬到 ALVLN 的 0.5 s 动作窗。

### 6.3 历史讨论核对

本地能查到的历史数字如下；没有找到任何“OpenFlyV2 论文的 240/12/6/12”在本地文档中的预先记录。

| 来源 | 动作/窗口 | 事件/动作块 | 停止/半径 | 结论 |
|---|---|---|---|---|
| 本地旧 OpenFly 评测（S10） | 0–9 离散 token；前进 3/6/9 m；左右转 30°；升降 ±3 m；单步宏动作 | 无事件记忆；无 chunk | 20 m；本地记录明确说作者 SR 不要求 STOP | 这是原版 OpenFly 本地适配，不是 V2 |
| 本地 “openfly v2”（S11/S12） | CMA/Seq2Seq + BERT；6 场景 100 路线；0..5 因果原语；15 epochs / 1,200 updates | 无 MAM；无 chunk；STOP weight 3.0；prev-action dropout 0.2 | 20 m（本地 evaluator） | 命名碰撞；与 arXiv OpenFlyV2 无关 |
| ALVLN（S13） | 四动作 + STOP；0.5 s/步；100 g 微四轴；C++/CUDA | 计划 4 帧堆叠/GRU；无事件记忆 | reach_ever / stop_success / task_success 分开 | 0.5 s 是 ALVLN 自己的契约 |
| OpenFlyV2 论文/配置（S1/S3） | 12×4 连续 body-frame increments + stop；10 Hz 声称 | 240 步历史；最多 12 事件；6 token/event；72 token | 25 m；success = 距离 + 无碰撞；stop 终止但非 success 条件；250 步 vs 代码默认 200 | 这是本次对照的对象 |

## 7. 关键不一致与未核实项

### 7.1 高置信度不一致 / 版本漂移

1. **ar5iv 镜像 vs 官方 PDF v3（本次最重要）**：ar5iv 写 48%/100/4、2+3 epochs、显式 stop、200 步、8 of 9 envs、62.88/52.67；官方 PDF v3 写 53.33%/300/10、无 epoch 数、distance+no-collision success、250 步、8 of 10 envs、63.25/51.33。arXiv abs 页摘要也仍写 48%/4 envs，和 PDF v3 不一致；本报告以 PDF v3 为准。任何引用必须先确认 PDF 版本。
2. **项目页 vs 官方 PDF（仿真 SR + stop 口径）**：项目页 62.88/52.67；PDF 63.25/51.33。真机 53% 两者一致。项目页仍写 success 需要显式 stop，PDF v3 与代码都是终点距离 + 无碰撞；项目页至少在这一点上是旧的。
3. **代码 episode 预算 vs PDF**：代码 `evaluation/__main__.py` 默认 `--max-steps 200`；PDF 说 episode 在 stop 或 250 步结束。`max_steps` 是 CLI 参数，可用 `--max-steps 250` 覆盖，因此这是默认值差异而非硬冲突。
4. **异步 chunk/APC**：PDF §4.8 说真机异步执行 + action-prefix conditioning；发布推理 `act()` 同步，默认队列耗尽才重规划，配置 APC=false。发布代码可能只是仿真/离线推理路径，真机栈未发布；仍是待核实点。
5. **M/P 数值**：PDF 正文只有符号 M/P；发布配置 12/6。不能把 12/6 写成“论文声明”，只能写“发布配置”。
6. **模型默认 vs 实际配置**：10/48/16/2/window vs 12/240/12/6/causal。读代码时若直接取 `AeroBrainConfig` 默认值会得到错误结论。
7. **epoch**：README/配置 1+5；PDF 正文没给 epoch 数，补充 S2-S4 不在下载的 15 页 PDF 中。因此不能判为直接冲突；旧 ar5iv 的 2+3 不能再用。

### 7.2 未核实项

- 10 Hz 端到端 onboard 延迟：论文/项目页声称；源码没有实时时钟或延迟测试。
- 项目页至少在两点上是旧的：仿真 SR 62.88/52.67 vs PDF 63.25/51.33；显式 stop success vs PDF/代码 distance+no-collision。
- 53.33%（160/300）真机：PDF 给了 95% CI 与分站点拆分，但没有原始飞行日志/逐 trial 表可复核。
- HF checkpoint/dataset 的存在与内容：只有 URL；HF API 超时。
- 72,352 / 60,006 与 60% 人工通过率：PDF/项目页声称；数据集未下载。
- stop 标签如何生成：发布代码只消费第 4 维，未给生成规则。
- action 的绝对米制单位：代码明确说 “dataset units”，`pos_ratio` 只用于 GS 渲染；论文用米报 NE，但未给 action 到米的转换。
- 发布 checkpoint 是否与 PDF v3 的训练 schedule/协议一致：无权重，无法核对。
- 论文 M/P 是否就是 12/6：正文未写，补充 S2-S4 不在下载的 15 页 PDF 中。
- 发布 checkpoint 的 MSP prior 是否就是代码默认的 noise_scale=0.25 和同一组四原型：未下载 prior.json/权重。
- 发布 checkpoint 保存的 MAM 配置是否就是 configs/train.json 的 12/240/12/6/causal：未检查权重目录的 config.json。
- 真机是否真的用了 APC/异步：发布配置关闭 APC，代码默认同步；发布代码可能只是仿真/离线路径。
- 项目页 62.88/52.67 与 PDF 63.25/51.33 哪个是最终仿真数：无更新日志。
- `max_steps=200`（代码默认）是否用 `--max-steps 250` 覆盖到论文预算：论文只写 250 步，未给 CLI 配置。
- 原版 OpenFly ICLR 2026 proceedings 版本与 arXiv 2502.18041 是否一致：本次未抓取。

## 8. 与 ALVLN 的差异（只列差异，不评价优劣）

ALVLN 事实来自 `code/ALVLN/uav_rgb/CLAUDE.md`、`docs/EVAL_STANDARD.md`、`docs/PLAN_2026-11-29_language_student.md`。

| 维度 | ALVLN | OpenFlyV2 | 可验证问题 |
|---|---|---|---|
| 平台 | 约 100 g 微四轴；LicheeRV Nano + ESP32；单目 RGB；C++/CUDA onboard | 1B 模型；DJI M30T + Jetson Orin NX；PyTorch/Qwen3.5 | 1B/12×4 的算力/内存假设与 100 g 平台差几个量级；任何迁移都要先做预算裁剪 |
| 动作 | 4 个高层离散动作 + STOP 意图；0.5 s/步；ESP32 可否决 | 12×4 连续 body-frame increments + stop；10 Hz 声称 | 连续 waypoint 不能直接进 ALVLN 固件；必须先映射到四原语或安全层 |
| 记忆 | 计划 4 帧堆叠/GRU；短时 | MAM 事件记忆，最多 12 事件×6 token；240 步动作历史 | 0.5 s 窗下事件数会很少；“事件”是否有足够区分度需数据统计 |
| 语言 | 地面站句向量 + 机上 FiLM（计划） | 共享 VLM 前缀（图像+指令+记忆 token） | 共享前缀的 grounding 收益能否蒸馏到小模型，是研究问题 |
| 训练 | 自写 C++/CUDA 学生；教师/DAgger；单卡 2080 Ti | Qwen3.5-0.8B + 0.2B expert；8 GPU；72k 轨迹 + 60k VQA | 数据规模/模型规模不可直接比；应做数据效率曲线而非单点复刻 |
| 评测 | reach_ever / stop_success / task_success 分开；1.5 m/0.5 m 等本地半径 | SR/OSR/SPL；PDF/代码 success = distance <25 m + no collision；项目页仍写显式 stop；episode 在 stop 或 250 步结束 | stop 是否作为 success 条件、半径、步数预算必须先统一；否则 SR 不可比 |
| 安全 | ESP32 飞控最终否决；绝不输出 PWM/姿态 | 论文/代码面向仿真 kinematic 与真机 waypoint 跟踪 | OpenFlyV2 的 action 语义不是 ALVLN 的安全动作契约，不能绕过否决层 |

## 9. 对 ALVLN 的可迁移候选点（研究假设，不实施）

以下只给假设和验证方法，不写代码、不改训练、不声称会提升。

### A1. 事件级记忆，而不是固定帧堆叠

- 证据：MAM 用动作 novelty/最大段长切事件，最多 12 事件，每事件 6 token，起点/终点图做 cross-attention；论文报告 446→≤218 tokens、单步 SR +3.63（49.82→53.45）。
- 假设：在 ALVLN 的 0.5 s 离散决策序列上，按动作变化切事件可能比固定 4 帧堆叠/GRU 更省 token 地保留“转弯/停止”上下文。
- 验证：同 token 预算下比较 4 帧堆叠、GRU、事件 token 三臂；在 ALVLN 自己的 0.5 s 节奏上扫 window/event cap/tokens-per-event；同路线同种子 SITL 闭环；报 SR、task_success、stop F1/ECE、延迟、内存。不要把 240/12/6 当常数。

### A2. 独立 stop 通道 vs STOP 作为第五类

- 证据：OpenFlyV2 第 4 维 stop，>0.7 清零 xyz，stop 是 episode 终止命令；MAM+MSP 单步 OSR 68.36 vs SR 57.09，说明“进入目标区”和“最终成功”之间有缺口；PDF v3 的 success 还要求终点距离 <25 m 且无碰撞。
- 假设：独立 stop 通道 + 块级监督可能比“STOP 当普通类”或“半径规则触发”更早/更准地终止。
- 验证：同一批 ALVLN rollout 分别按 reach_ever、stop_success、task_success 重打分；比较 stop precision/recall/F1、ECE/Brier；在留出路线校准阈值；同时报 reach-only 和 stop-inclusive 两套结果。

### A3. 小运动原型先验，用于离散动作选择或提议重排

- 证据：MSP K=4 原型，class + length/yaw，类协方差采样；单步 SR 53.45→57.09，两步无增益。
- 假设：ALVLN 的直行/转向/升降/停止四类原语可以先验化，降低 0.5 s 窗口下的动作抖动和切换率；收益可能只在低算力/少 refinement 时出现。
- 验证：把先验作为辅助分类/正则或 proposal re-ranker；匹配算力消融；报 SR/SPL、碰撞、action switches per meter、jerk、延迟；检查增加 refinement 后收益是否消失（对应 OpenFlyV2 的两步结果）。

### A4. 共享多模态前缀 vs 地面句向量 + FiLM

- 证据：OpenFlyV2 把 MAM token、当前图像 token、语言 token 放进同一 VLM 前缀，action expert 看完整 prefix KV；ALVLN 计划是地面站句向量 + 机上 FiLM。
- 假设：共享前缀（或蒸馏出的前缀特征）可能比冻结句向量更好地保持指令-视觉对应，但只有在上机延迟/内存可接受时才有意义。
- 验证：把前缀特征蒸馏到 ALVLN 小模型；与句向量+FiLM 基线比；用现有 instruction swap/zero 反事实测试；报动作差异率、SR、stop 行为、目标平台延迟/内存。不要假设 1B 模型可上机。

### A5. 评测口径审计：reach-only vs stop-inclusive

- 证据：官方 PDF v3 与代码都用 “终点距离 <25 m + 无碰撞” 作为 success，stop 只是终止命令；旧 ar5iv 镜像却写显式 stop，说明版本/口径漂移本身就会改变结论。原版本地 OpenFly 评测用 20 m 且记录“作者 SR 不要求 STOP”；ALVLN 已分 reach_ever/stop_success/task_success。
- 假设：stop 是否计入 success、半径 20/25 m、碰撞如何处理、步数预算 200/250，会改变方法排名和增益大小；论文应同时报两套。
- 验证：对同一批已完成 rollout 重打分，不训练新模型；报 paired delta 和置信区间；把“到达”“停住”“任务成功”拆开。

## 10. 限制与复现说明

1. **只读**：没有运行 `V2` 的任何训练/推理/评测代码；没有安装依赖；没有执行第三方脚本。
2. **无权重/数据**：没有下载 HF checkpoint 或 OpenFlyV2-130K；所有性能数字都是论文/项目页声称，不是本机复现。
3. **网络限制**：`WebFetch` 被域名校验拦截；arXiv HTML 直连超时；官方 PDF 通过 curl 下载成功并作为主文本；ar5iv 镜像被证明是旧版；HF API 超时。
4. **版本漂移**：官方 PDF v3（2026-12-01，本地 sha256 `604a7a64...b33c4`）与 ar5iv 镜像内容不同：PDF 是 53.33%/300/10、63.25/51.33、distance+no-collision、250 steps、8 of 10 envs；ar5iv 是 48%/100/4、62.88/52.67、显式 stop、200 steps、8 of 9 envs、2+3 epochs。本报告以官方 PDF v3 为准；项目页的 62.88/52.67 仍与 PDF 的 63.25/51.33 不一致。任何后续引用都必须同时带论文版本（v3）和 commit/日期。
5. **源码快照**：`V2` 是 2.2 MB 的发布树，不是完整 git 历史；行号均相对 commit `b9ebb073`。
6. **“源码支持”的边界**：代码能证明实现存在、配置值、损失、数据结构、评测逻辑；不能证明论文的 10 Hz、真机成功率、数据质量或“official protocol”。
7. **命名碰撞**：本地 “openfly v2” 与 arXiv OpenFlyV2 无关；原版 OpenFly 与 V2 也无关。任何后续引用都应带论文号/commit。

## 11. 产物

- 本文件：`/root/claude-code-backup-20261028/audit-2026-12-04-alvln/OPENFLY_V2_COMPARISON.md`
- 证据 JSON：`/root/claude-code-backup-20261028/audit-2026-12-04-alvln/STATISTICS/openfly_evidence.json`
- 固定源码快照：`/root/claude-code-backup-20261028/audit-2026-12-04-alvln/work/openfly/source/OpenFlyV2-b9ebb073/`
- 原版 OpenFly 快照：`/root/claude-code-backup-20261028/audit-2026-12-04-alvln/work/openfly/source/OpenFly-Platform/`
- 网页抓取：`/root/claude-code-backup-20261028/audit-2026-12-04-alvln/work/openfly/web/`
- 官方论文 PDF：`/root/claude-code-backup-20261028/audit-2026-12-04-alvln/work/openfly/web/openflyv2_v3.pdf`（23.5 MB，sha256 `604a7a64...b33c4`）
- 官方论文文本：`/root/claude-code-backup-20261028/audit-2026-12-04-alvln/work/openfly/web/openflyv2_v3_pdf.txt`
- 本地旧线抽取：`/root/claude-code-backup-20261028/audit-2026-12-04-alvln/work/openfly/local_archive/`
