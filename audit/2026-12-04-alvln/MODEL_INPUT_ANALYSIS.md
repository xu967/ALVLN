# ALVLN 现有模型输入分析（审计稿）

- 审计日期：2026-12-04
- 代码仓库：`/root/claude-code-backup-20261028/code/uav_rgb`
- Git HEAD：`7073ea161aa9090db6eb5a5e4ca5e11674902772`（main；审计时工作树无未提交代码改动）
- 审计方式：只读源码、配置、checkpoint 与实验产物；另做一次 CPU 3 帧前向核验（`CUDA_VISIBLE_DEVICES=""`，float32 DINO），未占用共享 GPU、未训练、未改权重。
- 封存 test 未读取。本文所有数字均给出分母；标注「观察」的是文件/实际运行可复核的内容，标注「推断」的是由代码与产物推导、尚未直接验证的解释。

## 1. 结论摘要

1. **DirectVLN 的运行时输入只有 RGB 帧和指令 token**：`forward(frames, instruction_tokens, hidden)`，没有位姿、深度、目标坐标、oracle/final 标签入口（`proto/direct_vln.py:275-310`）。适配器也只接受 `rgb + instruction + 内部 hidden`（`proto/direct_dino_adapter.py:57-94`）。
2. **唯一的记忆是 256 维 GRU hidden**；训练按 16 帧 clip、每个 clip 从零状态开始；验证按不重叠 16 帧 chunk、每个 chunk 从零状态开始；闭环推理把 hidden 跨整集延续（`proto/train_direct_vln.py:314-326,465-513,516-553`；`proto/direct_dino_adapter.py:44-47,69-85`；`sim/3dgs/run_vln.py:112-126`）。
3. **STOP 是独立 sigmoid 头，不是第 5 个动作类**；动作头只在 4 类内 softmax，STOP 与 SAFE_NEUTRAL 不互斥（`proto/direct_vln.py:37,203-208,301-302,312-330`）。
4. **训练输入来自教师轨迹，推理输入来自学生自己执行后的闭环轨迹**；模型没有「上一动作」输入，也没有 DAgger 式在线纠正。训练标签是 `action_expert`/`stop_requested`，推理执行的是模型预测动作。该分布差异是当前最大的输入一致性缺口之一（`proto/train_direct_vln.py:184-230`；`sim/3dgs/collect_3dgs.py:519-580`）。
5. **`direct_policy.py`/`direct_action_worker.py` 是另一条 VLM 路径，不是 DirectVLN**：它把最近 4 帧发给 Qwen3VL worker；当前 `run_vln --policy direct_vlm` 被显式拒绝，实际可运行的只有 `direct_dino`（`sim/3dgs/direct_policy.py:137-194`；`sim/3dgs/direct_action_worker.py:37-102`；`sim/3dgs/run_vln.py:861-866`）。
6. **发现一处文档与实现不一致**：`evaluate()` 实际每个 16 帧 chunk 清零 GRU，但 `val_metrics.json` 的说明写「episode 内 GRU 延续」，训练脚本开头也写「验证按 episode 顺序整段跑」。以代码与实际 `evaluation.hidden_reset_per_chunk=true` 为准（`proto/train_direct_vln.py:465-513,1042-1063`）。

## 2. 真实调用链

### 2.1 训练链

```
scan_episodes()                       # 读 manifest、vln.text、actions.jsonl 的 frame/action_expert/stop_requested
  -> Episode(text, frame_files, actions, stops)
attach_tokens()                       # 只用训练集指令建 300 词词表，编码到 32 长
collate_clips()                       # 16 帧 clip，stride 8，短集重复末帧 + valid mask
DirectVLN.forward(frames, tokens)     # hidden=None -> 每个 clip 零状态
  -> DinoV3Encoder.encode(flat)       # 冻结 DINOv3 ViT-B/16，640x640 -> 1600 patch token x 768
  -> InstructionEncoder(tokens)       # 词嵌入 128 + 双向 GRU 128*2 -> token 序列/句向量 256
  -> LanguageConditionedAttention      # 句向量 + 语言 token 对 1600 patch token 做 8 头交叉注意力
  -> nn.GRU(256->256)                 # 16 步时序
  -> action_head(256->4) / stop_head(256->1)
loss_parts()                          # 加权动作 CE + pos_weight 加权 STOP BCE
```

证据：`proto/train_direct_vln.py:184-230,233-242,314-347,350-371,516-553`；`proto/direct_vln.py:275-310`。

### 2.2 闭环推理链（task73 实际路径）

```
run_vln.py: load_policy_from_checkpoint(v1 best.pt)
  -> DirectDinoAdapter(model)
  -> DirectDinoEpisodePolicy(adapter, instruction)
       __call__(rgb, _depth, _state)  # 明确忽略 depth 和 state
         -> adapter.step(rgb, instruction)
              -> model.act(rgb, token_ids, hidden)
                   -> forward(B=1,T=1)
              -> 更新 self.hidden = out["hidden"]
              -> 返回 action 或 task_stop
  -> collect_3dgs.run_episode: dyn.step(action, hold_s) -> 新位姿 -> 下一帧 RGB
```

证据：`sim/3dgs/run_vln.py:112-126,1019-1032`；`proto/direct_dino_adapter.py:44-94`；`proto/direct_vln.py:312-330`；`sim/3dgs/collect_3dgs.py:519-580`。

### 2.3 另一条 direct_vlm 路径（当前不可运行）

- `DirectPolicy.step(instruction, rgb_history, t)` 取 `rgb_history[max(0,t-3):t+1]`，最多 4 帧，编码 base64 后交给子进程（`sim/3dgs/direct_policy.py:155-194`）。
- `direct_action_worker` 调 `Qwen3VLForConditionalGeneration`（UAV-PUR-4B），输入 1-4 帧+文本，输出动作 token 或 `task_stop`（`sim/3dgs/direct_action_worker.py:37-102`）。
- `run_vln` 对 `--policy direct_vlm` 直接报错拒绝，因为 DINO 适配器未接入且标准加载器会读混合航线场景（`sim/3dgs/run_vln.py:861-866`）。
- 该路径没有 GRU、没有 checkpoint 训练记录；不要把它的 4 帧历史与 `direct_dino` 的 GRU hidden 混为一谈。

## 3. 张量、时间索引与维度

| 量 | 形状 / 取值 | 产生位置 | 说明 |
| --- | --- | --- | --- |
| 输入帧 | `[B,T,3,640,640]`，uint8 或 [0,1] 浮点 | `_normalize_frames` `direct_vln.py:219-238` | 单帧 `[H,W,3]` 自动变 `[1,1,3,H,W]`；4 维按 T=1 |
| DINO 输入 | `[B*T,3,640,640]` | `direct_vln.py:288-289` | 640/16=40，40x40=1600 patch |
| 视觉 token | `[B*T,1600,768]` | `dino_encoder.py:375-387` | 去掉 1 个 CLS + 4 个 register，只留 patch token |
| 指令 token | `[B,32]`，pad=0，unk=1 | `direct_vln.py:38-73,240-254` | 训练/验证/推理共用同一词表；OOV 全变 `<unk>` |
| 指令 mask | `[B,32]`，`token_ids.ne(0)` | `direct_vln.py:285` | `<unk>` 是有效 token，不 mask |
| 语言 token 序列 | `[B,32,256]` | `InstructionEncoder` `direct_vln.py:130-138` | 双向 GRU，每向 128，拼接 256 |
| 句向量 | `[B,256]` | 同上 | 对有效 token 做 mask 平均 |
| 交叉注意力 query | `[B*T,33,256]` | `direct_vln.py:152-159` | 句向量放第 0 个 query，后接 32 个语言 token |
| 融合向量 | `[B*T,256]` | 同上 | 只取第 0 个 query 的输出，残差 + LayerNorm |
| GRU 输入 | `[B,T,256]` | `direct_vln.py:295-299` | 每帧一个融合向量 |
| GRU hidden | `[1,B,256]` | `direct_vln.py:205,256-272` | `hidden=None` 等价全零；float32 |
| 动作 logits | `[B,T,4]` | `direct_vln.py:301` | 4 类 softmax 只在动作头内 |
| STOP logit | `[B,T]` | `direct_vln.py:302` | 独立 sigmoid；阈值 0.5 |
| 单步 act 输出 | 动作 `[B]`、stop_prob `[B]`、hidden `[1,B,256]` | `direct_vln.py:312-330` | 取 `[:, -1]`；B=1 时即当前帧 |

训练时 `B=8` 个 clip、`T=16`，一步最多 128 帧；验证 chunk 也是 16 帧、8 个 chunk 一批；闭环推理 `B=T=1`（每次一帧）。证据：`train_direct_vln.py:58,465-513,516-553`；`direct_dino_adapter.py:69-73`。

## 4. 语言编码

- 分词：小写，正则 `[a-z0-9]+`，标点当分隔符；不做词干化（`direct_vln.py:45-53`）。
- 词表：只从训练集 75 集指令构建，`[<pad>, <unk>, ...按字母序]`；v1/v2 checkpoint 词表均为 300（`direct_vln.py:56-61`；`checkpoint` 观察）。
- 编码：截断/补齐到 32；pad id=0，unk id=1（`direct_vln.py:64-73`）。
- 编码器：`nn.Embedding(300,128)` -> dropout 0.1 -> 1 层双向 GRU（每向 128）-> token 序列 `[B,32,256]` + mask 平均句向量 `[B,256]`（`direct_vln.py:116-138`）。
- 不是复用仓库旧 teacher 指令编码；v1 worklog 也强调自建（`docs/worklog/2026-12-04-1221-direct-v1.md`）。
- 语言在每个训练 clip 内编码一次后按 T 扩展；闭环每步重新编码当前指令（没有语言缓存）。这只是计算重复，不改变输入（`direct_vln.py:290-294`；`direct_dino_adapter.py:49-55,69-73`）。

## 5. 视觉编码

- 冻结 DINOv3 ViT-B/16；输入 640x640，patch 16，40x40=1600 token；`num_prefix_tokens=1+4=5`，输出去掉 CLS/register（`proto/dino_encoder.py:43-46,339,375-387`）。
- 权重：`/root/rivermind-data/DINOv3_weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`，342,860,279 B，SHA-256 `73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c`；85,660,416 参数，全部冻结（`dino_encoder.py:37-42,284-338`）。
- 预处理：uint8/255 -> ImageNet mean/std；不隐式 resize，调用方必须给 640x640 RGB（`dino_encoder.py:352-373`）。
- 训练与推理的视觉路径相同：都是 uint8 RGB -> `DinoV3Encoder` -> bf16 主干；训练外层 autocast，推理主干本身 bf16（`direct_vln.py:213-217,287-296`；`train_direct_vln.py:529-530`）。
- 训练数据是从 320x240 源轨迹批量重渲染到 640x640；推理是 3DGS 在线 640x640 渲染。两者都是 640 RGB，但不是同一像素管线（`t5-640-batch-20261204-0205/NOTES.md`；`task73` manifest `camera_source=gsplat`）。

## 6. 融合

- `visual_proj`: Linear(768->256) + LayerNorm（`direct_vln.py:144-150`）。
- query = `[句向量, 32 个语言 token]`，共 33 个；8 头、每头 32 维，`batch_first=True`（`direct_vln.py:152-159`）。
- key/value 是 1600 个视觉 patch token；没有额外视觉位置编码。DINO 内部 RoPE 已带图像内相对位置，但交叉注意力本身把 patch 当集合。
- 只取 `attended[:,0]`（句向量 query 的输出），`out_norm(sentence + attended[:,0])`。其余 32 个语言 token query 的输出被丢弃；它们只通过注意力影响第 0 个 query。
- 因此每个时间步的融合向量是 256 维「指令条件下的视觉摘要」，不是逐 patch 输出，也不是语言-视觉对齐矩阵。

## 7. 动作头与 STOP 头

- 动作：`Linear(256->4)`，4 类 `SAFE_NEUTRAL/FORWARD_SLOW/YAW_LEFT/YAW_RIGHT`；`argmax` 输出；softmax 仅用于概率/置信度（`direct_vln.py:37,207,301,318-320`）。
- STOP：`Linear(256->1)` + sigmoid；阈值 0.5，独立于动作 softmax（`direct_vln.py:208,302,319,327`）。
- STOP 与 SAFE_NEUTRAL 不互斥：STOP 是任务完成意图，SAFE_NEUTRAL 是这一帧不动（`direct_vln.py:16-18`）。
- 闭环中 STOP 是建议：`DirectDinoAdapter.step` 若 stop 为真，返回 `task_stop` 且 action 固定 SAFE_NEUTRAL；`run_episode` 在 `stop_on_request` 下执行一个 SAFE 窗口并结束（`direct_dino_adapter.py:85-94`；`collect_3dgs.py:530-546,633-637`）。
- 训练损失：动作加权 CE + `stop_loss_weight=1.0` × `BCEWithLogits(pos_weight=133.2712)`（v1/v2 相同）；pos_weight=(7863/59)=133.2712（`train_direct_vln.py:350-371`；v1 train_config `stop_bce_pos_weight`；v2 同）。
- STOP 正例极稀疏：训练 59/7,922（0.745%），验证 13/1,019（1.276%），全量 72/8,941（0.805%）（`t5-640-batch.../batch_report.json:82-92`）。

## 8. 位姿/目标/深度/真值静态检查

### 8.1 模型与训练脚本

- `DirectVLN.forward(frames, instruction_tokens, hidden=None)` 只有这三个入口；`act` 也只是包装（`direct_vln.py:275,313`）。
- `DirectVLN.__init__` 只接收 vocab/config/encoder/device/dino weights；checkpoint 只保存 student 参数、config、vocab、DINO 元信息，明确禁止 encoder 参数混入（`direct_vln.py:170-210,345-351,370-379`）。
- `scan_episodes` 只读 manifest 的 `split/camera/vln.text/num_steps` 和 actions.jsonl 的 `frame/action_expert/stop_requested`；没有读 `pose_before`、`pose_gt`、`oracle.jsonl`、`depth_file`（`train_direct_vln.py:184-230`）。
- 训练输入检查：`_normalize_frames` 只接受 3 通道 RGB 640x640；没有姿态/深度张量入口（`direct_vln.py:219-238`）。
- 标签只有专家动作和 stop 标签，没有目标坐标回归或位姿辅助损失（`train_direct_vln.py:350-371`）。

### 8.2 推理适配器与仿真

- `DirectDinoAdapter` 文档明确「never accepts depth, pose, goal, or labels」；`step(rgb, instruction)` 只校验 RGB shape/dtype/size 和指令，然后调 `model.act(rgb, token_ids, hidden_in)`（`direct_dino_adapter.py:27-94`）。
- `DirectDinoEpisodePolicy.__call__(rgb, _depth, _state)` 把 `_depth`、`_state` 丢弃，只传 rgb 和 instruction（`run_vln.py:121-126`）。
- `run_episode` 每步渲染 RGB 和 depth，但 direct 策略只收到 rgb；depth 仅用于渲染/质量记录，不进入模型（`collect_3dgs.py:519-530`）。
- 场景 waypoint、spawn、collision mesh、A* 路径用于仿真推进、教师标签生成和评分，不传给 `DirectVLN`（`run_vln.py:624-625,652-664`；`collect_3dgs.py:652-718`）。
- 指令文本来自 episode manifest 的 `vln.text`，是任务输入（允许的语言输入），不是目标坐标；task73 的文本为 `Please bring the book from the shelf over to the section illuminated by track lighting.`（`task73.../episode_manifest.json`）。

### 8.3 结论

**观察**：DirectVLN 的模型输入不包含位姿、目标坐标、深度或仿真真值。训练与推理都只喂 RGB + 指令 token + 内部 hidden。  
**边界**：仿真器仍然使用真值位姿推进动力学、用 waypoint 评分；这些是环境和评测，不是模型输入。不能因为「场景里有 waypoint」就推断模型看到了目标坐标。  
**未检查项**：没有对 C++ 机载栈做同等审计；本文结论只覆盖 `proto/` 的 DirectVLN 与 `sim/3dgs` 的 direct_dino 入口。

## 9. 训练/验证/推理一致性

| 项 | 训练 | 验证 | 闭环推理 | 一致性判断 |
| --- | --- | --- | --- | --- |
| RGB | 640x640 uint8 PNG | 同训练 | 640x640 uint8 在线渲染 | 尺寸/dtype 一致；像素管线不同 |
| DINO | 冻结 bf16 | 同训练 | 同 checkpoint 冻结 bf16 | 权重 SHA 一致 |
| 词表/分词 | 训练集 300 词；32 长 | 同训练 | checkpoint 内嵌词表；同正则/长度 | 一致 |
| 时序长度 | 16 帧 clip | 16 帧 chunk | 整集最多 75 步（task73） | **不一致** |
| GRU 初态 | 每个 clip 零 | 每个 chunk 零 | 整集从零开始后一直延续 | **不一致**（训练只见过 0-15 步状态） |
| 批大小 | 8 clip × 16 帧 | 8 chunk × 16 帧 | 1 帧 | 数值路径不同；语义应等价 |
| 采样 | stride 8 重叠 clip | 不重叠 chunk，每帧一次 | 每步一帧 | 验证分母 1,019 帧 |
| 输入分布 | 教师轨迹帧 | 教师轨迹帧 | 学生执行后的闭环帧 | **不一致**；无 DAgger |
| 上一动作 | 不是输入 | 不是输入 | 不是输入 | 模型不知道上一步动作 |
| STOP 标签 | 专家 `stop_requested` | 同训练 | 模型自己的 stop 概率 | 训练/推理目标一致，但分布偏移 |

### 9.1 验证协议的实际实现与文档矛盾

- `evaluate()` 把每个 episode 切成不重叠的 16 帧 chunk；每个 chunk 调 `model(frames, tokens)`，`hidden=None`，即清零；指标只统计 `valid` 帧（`train_direct_vln.py:465-513`）。
- `val_metrics.json` 的 `evaluation` 写 `hidden_reset_per_chunk=true`、`frames_counted_once=true`；72 个 chunk，1,019 帧（v1/v2 相同）。
- 但同文件 `note` 写「episode 内 GRU 延续」，训练脚本开头也写「验证按 episode 顺序整段跑（GRU 状态在 episode 内延续、开头清零）」（`train_direct_vln.py:16-17,1042-1063`）。
- **以代码为准：验证并没有整段延续，而是每 16 帧清零。** 这会直接影响对「记忆」的判断：验证指标衡量的是短 clip 单步诊断，不是长程记忆。

### 9.2 训练时专家历史 vs 推理时实际执行历史

- 训练帧来自教师执行的轨迹（`exp-m3-retrain` 的 collect_train/val，再重渲染到 640），标签 `action_expert` 是教师动作；模型从未见过自己动作造成的状态（`t5-640-batch.../batch_report.json:18-19`；`train_direct_vln.py:216-225`）。
- 推理时 `run_episode` 执行模型的 `action`，动力学推进后下一帧由新位姿渲染；后续输入是「模型自己造成的状态」（`collect_3dgs.py:530-580`）。
- 训练没有输入上一动作，也没有 DAgger/在线纠正；GRU hidden 只通过过去的融合特征间接携带历史。  
  **推断**：这是闭环分布偏移的直接来源之一；但本轮没有做 DAgger 对照，不能量化其占比。

### 9.3 预测动作 vs 反馈动作

- 训练标签 `action_expert` 与推理执行 `action_executed` 是两个不同字段。v1/v2 训练只把 `action_expert` 当监督；推理只执行模型 `argmax` 动作。
- task73 的 `actions.jsonl` 同时记录 `action_expert` 和 `action_executed`；在 direct_dino 中两者相同（模型即策略），但没有教师纠正（`task73.../actions.jsonl:1-75`）。
- STOP 是模型输出但由 `run_episode` 执行：`stop_requested=true` 时强制 SAFE 并结束；它不是动作头的第 5 类，也不会被动作 argmax 覆盖（`collect_3dgs.py:533-546,633-637`）。

## 10. CPU 3 帧前向核验（实际运行）

- 运行方式：`CUDA_VISIBLE_DEVICES=""`，v1 checkpoint `0cea7cf6...`，DINO float32 CPU，取 task73 的 `rgb_00000..00002.png`，指令来自 manifest。
- 观察结果：
  - 模型可加载；trainable=1,094,149；hidden 形状 `(1,1,256)`。
  - carry 三帧动作：`YAW_RIGHT, YAW_LEFT, YAW_LEFT`；stop 概率 0.01539/0.00676/0.00591；hidden norm 8.4145/10.363/10.8306。
  - 同样三帧每帧重置：`YAW_RIGHT, YAW_LEFT, YAW_LEFT`，但第 1/2 帧 logits 与 carry 不同（例如第 1 帧 FORWARD 0.3532 carry vs 0.2226 reset）。
  - 三帧动作与 GPU replay 的 step0-2 一致；数值因 CPU float32 vs GPU bf16 略有差异。
- **证据类型**：实际运行（CPU，3 帧，小样本）；只证明调用链、hidden 形状与 carry 会改变输出，不证明全量指标或 GPU 复现。
- 脚本与输出：`/root/claude-code-backup-20261028/audit-2026-12-04-alvln/scripts/cpu_task73_replay.py`；全 75 帧 CPU 版本已完成，输出 `STATISTICS/task73_cpu_replay.json`；详见 `MEMORY_ARCHITECTURE_ANALYSIS.md` §6.5。

## 11. 发现与风险

1. **输入契约干净**：没有发现位姿/目标/深度/真值进入 DirectVLN。  
2. **时序契约不干净**：训练 16 帧清零、推理整集 carry；验证又被文档误写成整集 carry。  
3. **STOP 监督极稀疏**：13 个验证正例、0 TP；模型没有显式的「到点/进度」输入，只能从 RGB + 指令隐式推断。  
4. **动作历史缺失**：模型没有上一动作输入，闭环中容易出现左右振荡；task73 的 75 步只有左右转，没有前进。  
5. **语言融合只取句向量 query**：32 个语言 token query 的输出被丢弃；语言对动作的影响可能弱于视觉。v2 的 language_check 中 action argmax 改变 0/50，是弱语言敏感性的旁证（但样本只有 5 帧）。  
6. **direct_vlm 不能当作 DirectVLN 的对照**：它使用 4 帧历史 + Qwen3VL，且入口被拒绝。
7. **checkpoint 溯源是“路径钉住 + 记录 SHA”，不是运行时校验**：`run_vln` 要求 checkpoint 路径等于 v1 best.pt，并计算 `ckpt_sha256` 写进输出，但没有把它与期望常量比较（`run_vln.py:875-876,1030,1092`）。task73 的 SHA `0cea7cf6...` 由 WORKLOG/事后核对保证，不是入口强校验。

## 12. 未决问题

- v1/v2 的 543 vs 544 单帧差异的具体帧身份；现有产物只有汇总混淆矩阵，没有历史逐帧预测。
- v1 trainer 源码 SHA `1d961b...` 未保存在 Git 中（Git 中 db9bd8e/HEAD 的 trainer 都是 `f6bbf5...`），无法逐行核对 v1/v2 代码差异。
- 训练分布（教师轨迹）与推理分布（学生闭环）的差距有多大；需要 DAgger/多集闭环对照。
- GRU 在 16 步以上是否真的提供有用信息，还是只在已选择 val 上做短期平滑；需要独立路线与 reset/carry 配对实验。
- STOP 失败是标签稀疏、目标不可见、语言/视觉融合不足，还是动作先验压制；需要独立 STOP 诊断集。
