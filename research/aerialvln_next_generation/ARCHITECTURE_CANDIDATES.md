# ALVLN 新模型架构候选（技术预研）

日期：2026-12-05。工作树：`/root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation/`。本文只写架构候选、数据契约、训练依据和对照实验，不写实现代码，不修改源码或数据。

证据边界：AerialVLN 版本与规模引用 `EVIDENCE/AGENT_CONTEXT.md`（下称 AGENT_CONTEXT）；现有模型输入与记忆行为引用 `origin/audit/2026-12-04-alvln` 的 `MODEL_INPUT_ANALYSIS.md`、`MEMORY_ARCHITECTURE_ANALYSIS.md`、`OPENFLY_V2_COMPARISON.md`；AeroAct 引用本地论文文本 `/root/rivermind-data/scratch_audit/nextgen/AeroAct.txt` 和源码 `/root/rivermind-data/scratch_audit/nextgen/AeroAct/`；AerialVLN 指标引用本地论文 `/root/rivermind-data/scratch_audit/nextgen/AerialVLN_ICCV2023.txt`。本文重新从 `sources/AerialVLN-S/train.json` 计算了指令长度、轨迹长度和动作分布，只用 train split，不读 test 逐样本内容。

## 0. 结论先行

1. **方案 A 作为第一实现**：CLIP 视觉/文本编码 + 逐步视觉语言融合 + 因果时序 Transformer，输入当前帧、历史关键帧、历史动作。它改动面最小，能直接替换现有 DirectVLN 的“单层 GRU + 句向量单 query”结构，也最容易做训练时记忆长度对照。
2. **方案 B 作为第二实现**：在 A 的共享视觉编码上增加长短期记忆和分层决策。上层每 U 步输出任务状态、子目标或进度，下层每步输出动作。它针对 AerialVLN-S 的中位 106 步、90 分位 193 步长轨迹，但训练难度和失败模式明显高于 A。
3. **方案 C 只作为参照臂**：AeroAct 式 VLM next-token + 关键帧 + 动作合并。AeroAct 在 AerialVLN-S 上有直接公开结果，但它用 2B/8B 全量微调、4 张 A100、global batch 128、1 epoch（AeroAct §III-E），本机无法原样复现。C 只能做 2B 级 LoRA 或更小模型，用于判断“大模型 next-token 路线”在本数据规模上的上限，不作为第一交付。
4. **不预设固定超参**：层数、维度、记忆长度、CLIP 型号、损失权重都给出候选区间和选择依据。下面出现的数值是“初始候选”，不是最终配置。
5. **关键数据事实**（本次从 AerialVLN-S train 重算）：10,113 集、1,171,047 步；每集恰好一个 STOP，且 STOP 是最后一个动作；STOP 步占比 0.86%；FORWARD 44.6%、左转 14.5%、右转 15.1%、上升 11.0%、下降 10.6%、左移 1.7%、右移 1.6%；轨迹长度中位 106、90 分位 193、95 分位 224、最大 514；指令词数中位 68、90 分位 130、95 分位 158。长度 ≤16 的 episode 只占 0.1%，≤64 占 20.3%，≤128 占 63.1%，≤192 占 90.0%，16 帧 clip 与数据长度严重不匹配。
6. **STOP 不是普通类别问题**：每集一个终止 STOP，正例与“轨迹末帧”强耦合。架构必须同时提供终止/进度证据和阈值校准，否则单纯换时序模型不会解决 0/13 的 STOP 失败（`MEMORY_ARCHITECTURE_ANALYSIS.md` §5.3、§10.4）。
7. **部署口径分开**：AerialVLN 八动作与项目四动作不是同一接口。八动作结果只在 AerialVLN-S 闭环上报；四动作成功率只在本地 3DGS/固件在环上报，中间经过一个非学习的映射层。

## 1. 共同约束与事实基线

### 1.1 数据与任务事实

| 项 | 事实 | 来源 |
|---|---|---|
| 训练集 | 10,113 集 / 1,171,047 步 / 12 个 seen 场景 | AGENT_CONTEXT §1.1 |
| val_seen | 333 集 / 32,699 步 / 8 个场景 | AGENT_CONTEXT §1.1；本次重算 |
| val_unseen | 531 集 / 57,220 步 / 5 个场景 | AGENT_CONTEXT §1.1；本次重算 |
| 原始 AerialVLN | 16,386 集 / 3,162,458 步 | AGENT_CONTEXT §1.1 |
| 成功判定 | 论文为 STOP 位置距目标 <20 m；代码为 `is_end` 且 XY 距离 ≤20 m，`is_end` 可由 STOP/碰撞/超步触发；OSR 为轨迹任一点 <20 m；NE 为终止位置到目标距离；SDTW 为按归一化 DTW 加权的成功率 | AerialVLN 论文 §6.1；AirVLN `env.py:674-683`；AGENT_CONTEXT §1.3 |
| 动作空间 | 0 STOP、1 前进、2 左转、3 右转、4 上升、5 下降、6 左移、7 右移；前进/平移 5、升降 2、转向 15° | AGENT_CONTEXT §1.3；AirVLN `airsim_settings.py:17-25` |
| 相机 | AirVLN/AeroAct 仿真 RGB 224×224、FOV 90° | `AirVLN/airsim_plugin/AirVLNSimulatorServerTool.py:28-30`；AeroAct settings |
| 指令长度 | 词数中位 68、90 分位 130、95 分位 158、99 分位 249、最大 7,380 | 本次从 S train 重算 |
| 轨迹长度 | 中位 106、90 分位 193、95 分位 224、最大 514 | 本次从 S train 重算 |
| STOP | 每集恰好 1 个，且为最后一个动作；步占比 0.86%（train）、1.02%（val_seen）、0.93%（val_unseen） | 本次从 S 三个 split 重算 |

这些数字决定三件事：32 词词表和 32 长度截断会截掉 90 分位以上指令的一半以上；16 步窗口让大多数 episode 的中间状态从未进入训练；动作不平衡和 STOP 稀疏必须在损失与采样层处理。

### 1.2 输入边界

三个方案统一遵守：

- 运行时输入只有 RGB 帧、指令文本、模型自己的内部状态和已执行动作历史。不输入深度、位姿、目标坐标、参考路径、专家规划、碰撞真值、场景几何。
- 训练时可以从标注文件读取 `actions`、`goals`、`reference_path`、`instruction`，用于动作标签、进度/终止辅助标签和评测。推理入口不出现这些字段。
- 训练帧来自专家轨迹，推理帧来自模型自己执行后的闭环轨迹。这个分布差是现有 DirectVLN 的已知缺口（`MODEL_INPUT_ANALYSIS.md` §9.2）。新架构必须显式处理：训练时对动作历史做 scheduled sampling 或动作 dropout，或者用 DAgger 采集学生状态，不能只喂专家历史。
- 跨版本泄漏：S val_unseen 含 354 条原始 test episode，S test 含 552 条原始 test + 217 条原始 val_unseen（AGENT_CONTEXT §1.2）。原始 train 可做预训练，原始 val/test 不得用于选择或预训练后再评 S val_unseen/test。

### 1.3 辅助监督隔离

统一采用“三入口”隔离：

1. **数据入口**：`EpisodeSample` 只含 `episode_id`、`split`、`scene_id`、`instruction`、`frame_refs`、`actions`、`stop_flags`。训练专用字段放在 `AuxLabels`，由单独的参数传入训练循环，不进入模型 `forward`。
2. **模型入口**：`forward(rgb, instruction_tokens, state)` 只有三个参数。辅助头在 `forward_aux(...)` 或训练专用方法里调用，推理代码不调用。单元测试应断言 `forward` 对多余关键字参数报错。
3. **评测入口**：仿真器用位姿、目标、参考路径推进和打分，但这些量只在 `eval_closed_loop.py` 的环境侧；策略侧只收到 RGB 和指令。日志中把 `policy_input_keys` 固定记录为 `rgb/instruction/state`，便于事后审计。

### 1.4 评估与部署映射

- 公开 benchmark 只报 AerialVLN-S 闭环 SR、OSR、NE、SDTW，分 val_seen/val_unseen；离线动作准确率只作诊断。论文口径是“stop within 20 m”，代码实现是 `is_end` 且 XY 距离 ≤20 m，`is_end` 也可由碰撞/超步触发。必须同时报“到达但未停”（OSR=1、SR=0）和“停在 20 m 内”（SR=1），AeroAct 把后者归为 stop failure（AeroAct §IV-D）。
- 部署四动作映射层是非学习的确定性层：0 STOP→STOP 意图；1 前进→FORWARD_SLOW；2 左转→YAW_LEFT；3 右转→YAW_RIGHT；4/5 升降、6/7 平移在当前四动作固件里没有对应动作，映射为 SAFE_NEUTRAL，并单独记录“被映射掉的步数比例”。如果未来固件支持垂起或平移，再开第二套映射。不得把上升/下降偷偷映射成前进。八动作结果与四动作结果分开报告，不互相排名。

## 2. 方案 A：CLIP + 视觉语言融合 + 因果时序 Transformer

### 2.1 设计依据

现有 DirectVLN 的三个结构性弱点都有明确证据：只有一个 1 层 256 维 GRU（`proto/direct_vln.py:205`）；训练 clip 16、每个 clip 零初态，推理整集 carry（`MEMORY_ARCHITECTURE_ANALYSIS.md` §2、§4）；语言融合只取句向量 query，其余 32 个语言 token 的输出被丢弃（`MODEL_INPUT_ANALYSIS.md` §6）。A 用显式历史 token 和因果注意力替代隐状态，用完整语言 token 序列参与融合，用动作历史弥补“模型不知道上一步动作”的缺口。

AeroAct 的历史策略消融提供了直接参照：在 AerialVLN-S val_unseen、2B 模型、K=8 下，Current-Only SR 4.1、Short-Term FIFO k=8 SR 4.3、Long-Horizon Uniform Sampling k=8 SR 5.5（AeroAct Table VII）。历史不是越长越好，但“只看当前帧”和“只看最近 8 帧”都不如从整条历史均匀采样。A 的记忆设计因此以“短窗口 + 长历史关键帧”为主，不采用单一 FIFO。

### 2.2 输入与输出

**输入**

- RGB：`I_t ∈ R^{H×W×3}`，uint8。候选分辨率 224、320、384，初始以 224 为基线，因为 AirVLN/AeroAct 同源仿真相机设置为 224×224、FOV 90°；320/384 作为上限搜索。预处理只做 resize（保持 FOV 语义，必要时 pad 到方形）、ImageNet 或所选 CLIP 官方 mean/std、训练期颜色抖动、轻微模糊、JPEG 噪声。**不做水平翻转**，因为左右转和左右平移的语义会被翻转。
- 语言：使用所选 CLIP 文本编码器的官方 tokenizer，最大长度候选 96/128/192。依据是词数 90 分位 130、95 分位 158；子词 token 通常比词多，初始 192 更稳妥。pad 用 attention mask，截断只发生在超过 99 分位的长指令上，并记录截断率。
- 历史帧：从 `≤t` 的帧里因果选择 `K_f` 帧。必选首帧和当前帧，其余按两种策略之一：整段历史均匀采样，或动作变化边界关键帧。`K_f` 候选 4/8/16/32；AeroAct 的 K=8 是初始值，不是结论。
- 历史动作：最近 `H_a` 个已执行动作的 embedding，`H_a` 候选 8/16/32。训练时历史动作来自专家序列；推理时来自模型自己的预测。为缩小分布差，训练期以概率 p 把历史动作替换为模型预测或 `<unk>`，p 候选 0.1/0.2/0.3。
- 时间步：AerialVLN 的一个动作索引 t 为一步，每步预测 `a_t`。训练窗口 `W` 候选 64/128/192，采用跨窗口 carry 状态和截断 BPTT；验证和推理跑完整 episode。动作合并或动作段只作为可选输出形式，不改变评测时的原始步定义。
- 输出：7 类运动 logits（或 8 类统一 logits，见 2.5）、独立 STOP logit、可选进度 `p_t ∈ [0,1]`、可选终止 logit。推理返回动作、STOP 概率、更新后的状态。

**不输入**：深度、位姿、目标坐标、参考路径、专家规划、碰撞标记、场景 ID。场景 ID 也不作为模型输入，避免模型记住场景到动作的捷径。

**辅助监督隔离**：`reference_path` 和 `goals` 只用于生成进度/终止标签和闭环评分。训练循环把 `AuxLabels` 单独传入 `forward_aux`；推理入口没有这些参数。语言对比学习只在目标区域可靠可见或标注可靠时启用，且只在训练集上构造正负对。

### 2.3 张量传递

符号：B 批量，T 窗口步数，D 模型维度，N 当前帧 patch 数，L 文本 token 数，S 每步视觉摘要 token 数，K_m 记忆 token 数，H_a 动作历史长度。

| 阶段 | 输入形状 | 操作 | 输出形状 |
|---|---|---|---|
| 视觉编码 | `[B,T,3,H,W]` | 展平为 `[B*T,3,H,W]`，CLIP/SigLIP patch encoder | patch `[B*T,N,D_v]`，pooled `[B*T,D_v]` |
| 文本编码 | `[B,L]` | 官方 tokenizer + 文本 encoder | `[B,L,D_t]` |
| 投影 | patch / text | 线性或 MLP 投到 D | `[B*T,N,D]`，`[B,L,D]` |
| 当前帧摘要 | `[B*T,N,D]` | S 个可学习 query 对当前 patch 做 cross-attention | `[B*T,S,D]` |
| 历史帧摘要 | `[B,T,K_f,N,D]` | 每帧 attention pooling 到 m 个 token，m 候选 1/2/4 | `[B,T,K_f*m,D]` |
| 步内融合 | 文本 `[B,L,D]`、视觉摘要 `[B*T,S,D]` | 文本 query 对视觉 key/value 做 cross-attention，或拼接后 2–4 层 self-attention | `[B*T,L,D]` 与 `[B*T,S,D]` |
| 步表示 | 上述 token | 取一个 readout token 或 masked mean | `z_t [B,T,D]` |
| 时序输入 | `z_t [B,T,D]`、动作 embedding `[B,T,H_a,D]`、记忆 token `[B,K_m,D]` | 步 token 与记忆 token 分开拼接，记忆 token 作为独立段 | `U [B, K_m + T*(1+H_a), D]` |
| 因果时序 Transformer | `U` | 因果 self-attention，`L_t` 层；步段不能看未来步 | `H [B, K_m + T*(1+H_a), D]`，取步位置得 `h_t [B,T,D]` |
| 记忆读取 | `h_t` query，记忆 token key/value | cross-attention | `r_t [B,T,D]` |
| 动作头 | `h_t + r_t` | 线性 | `[B,T,7]` 或 `[B,T,8]` |
| STOP 头 | `h_t + r_t` | 线性 + sigmoid | `[B,T,1]` |

跨模态 attention 的来源必须写死，避免实现时混淆：

- 步内视觉摘要：query 是 S 个可学习 query，key/value 是当前帧 patch token。历史帧各自做同样的 pooling，不与当前帧混在一起。
- 文本到视觉：query 是文本 token，key/value 是当前帧 patch token；输出文本 token 保留，不丢弃。
- 时序：query 是当前步 readout 和记忆 readout，key/value 是所有 `≤t` 的步 token、记忆 token 和动作 token。因果 mask 按时间块构造，当前步的动作 token 不能看见自己。
- 记忆读取：query 是当前步 `h_t`，key/value 是记忆槽 token 加 age embedding。

维度候选：`D ∈ {256, 384, 512}`，步内融合层数 2/4/6，时序层数 2/4/6/8，attention heads 取 D 可整除的 8/12/16。选择依据是 2–3 组小规模预训练的验证 loss、显存和闭环表现，不预先固定。当前 DirectVLN 的 256 维是一个合理下界，但 256 对 192 token 的语言序列可能偏窄，384 应进入首轮搜索。

### 2.4 历史记忆

A 采用两级记忆，但都在同一个因果时序 Transformer 内读取。

- **短期记忆**：最近 `K_s` 步的 `z_t` 和动作 embedding，`K_s` 候选 16/32/64。短期记忆不做压缩，直接作为时序 token。它负责动作连续性、转向回正和短期视觉变化。
- **长期记忆**：关键帧槽位 `K_l`，候选 8/16/32。写入条件为动作变化、视觉 pooled 特征余弦距离超过阈值 τ、或每隔 Δ 步强制写入；τ 候选 0.1/0.2/0.3，Δ 候选 8/16/32。每槽保留 m 个 token（m 候选 1/2/4）、动作类型、age。淘汰策略候选 FIFO、视觉显著性、动作变化幅度加权。长期记忆负责“我来过哪里、目标大致在哪个方向、还剩多少路”。
- **容量与压缩**：总记忆 token 预算 `K_s + K_l*m` 候选 32/64/128/192。AeroAct 的 8 帧关键帧是视觉层面的长历史，不是事件记忆；A 的长期槽位是压缩后的视觉摘要，不直接存原图。压缩用 attention pooling 或线性投影，不用固定均值池化，因为均值会丢掉小目标。
- **因果 mask**：时间维 block-causal；记忆写入只使用 `≤t` 的帧和动作；训练窗口重叠时，窗口起点的记忆状态必须由过去帧计算，不能用未来帧重新编码。若为了省算力预计算 CLIP 特征，预计算必须按 episode 顺序、逐帧完成，不能整集先编码再回填。
- **训练与推理一致**：训练用 `W` 长窗口、跨窗口 carry、截断 BPTT；验证和推理整集 carry。禁止“训练每 16 步清零、推理整集 carry”的旧做法（`MEMORY_ARCHITECTURE_ANALYSIS.md` §7）。如果显存不够，优先减 batch 或分辨率，不要退回到每 16 步清零。
- **reset 条件**：每个 episode 开始 reset；STOP 后 reset；仿真重置后 reset。不在固定步数、动作段边界或验证 chunk 边界 reset。动作段边界只触发长期记忆写入，不触发状态清零。

### 2.5 动作与 STOP

- **统一 8 类头 vs 独立 STOP 头**：两者都实现，作为必做消融。统一 8 类头与官方动作空间一致，实现简单；独立头是 7 类运动 softmax + 1 个 STOP sigmoid，STOP 不参与运动 softmax。依据是 STOP 只占 0.86%、每集一个、且是终止事件；让它和 FORWARD 竞争 8 类概率，容易被多数类压制。现有 DirectVLN 的独立头仍然 0/13，说明独立头本身不够，但它至少把“停”和“往哪走”解耦，便于阈值校准。
- **动作段/关键帧**：可选动作 chunk 头预测未来 M 个动作，M 候选 1/3/5；动作合并最大长度候选 2/3/5。执行时 open-loop 执行 chunk 后重规划。关键帧在动作变化边界采集，当前帧和首帧必选。AeroAct 的动作合并最大 3、关键帧在合并段边界，这是初始依据，不直接搬。
- **STOP 阈值/校准**：不固定 0.5。在 val_seen 上做温度缩放或 Platt scaling，再选阈值；候选阈值 0.1–0.9。选择准则按部署代价：漏停的代价是 SR=0，误停的代价是提前结束；建议先固定“误停率 ≤2%”再最大化召回。报告 ROC/PR、ECE、Brier、TP/FN/FP/TN，阈值和校准参数只由 val_seen 拟合，val_unseen 只评一次。
- **部署映射**：按 §1.4 的确定性表映射到四动作。STOP 在部署侧要求连续两次请求或 STOP 且速度低于阈值才执行，避免单帧误停。映射层单独评测，不参与训练。

### 2.6 训练监督与损失

| 损失 | 标签来源 | 形式 | 权重候选 | 说明 |
|---|---|---|---|---|
| 动作 CE | `actions` 字段 | 类别加权交叉熵 | 1.0（基准） | 权重方案：无、逆频率、sqrt 逆频率、effective number；由 val_seen 动作 macro-F1 和闭环表现选 |
| STOP BCE | 每集最后一个动作的 STOP | BCEWithLogits | 0.5–5.0 | pos_weight 候选：无、sqrt 逆频率、全逆频率（S train 约 115）、effective number；不固定 133 |
| 进度回归 | `reference_path` 到目标的归一化进度 | MSE 或 ordinal | 0.0–0.5 | 只在训练用；推理不输入参考路径 |
| 终止预测 | 轨迹末帧或距目标 <20 m | BCE | 0.0–0.5 | 与 STOP 头分开，提供“是否该结束”的稠密信号 |
| 子目标/阶段 | 由 `reference_path` 的动作段或路点切分 | CE/对比 | 0.0–0.3 | 无人工子目标标注，只能弱监督；不作为 A 的主损失 |
| 语言对比 | `instruction` 与目标区域视觉特征 | InfoNCE | 0.0–0.2 | 只在目标可见或标注可靠时启用；否则不启用 |
| 历史一致性/自监督 | 下一帧 pooled 特征或动作条件前向模型 | MSE/cosine | 0.0–0.2 | 只在训练用；帮助学习动作后果，不作为推理输入 |

损失形式统一写成：

`L = L_act + λ_stop L_stop + λ_prog L_prog + λ_term L_term + λ_sub L_sub + λ_lang L_lang + λ_self L_self`

权重不预先固定。建议先跑 `λ_stop` 和动作权重两组单变量，再决定是否加辅助项。AeroAct 的辅助任务权重是 λ_sp=1.0、λ_tr=0.5（AeroAct §III-E），但它的辅助任务有外部 VQA 和人工子轨迹标注；AerialVLN 本地没有这些标注，不能直接照搬。

**分阶段训练**：

1. 动作-only，冻结 CLIP，窗口 64，短记忆，确认动作学习和闭环基线。
2. 加长窗口到 128/192，跨窗口 carry，加长期关键帧记忆，比较无记忆/短期/长期。
3. 加 STOP 采样和阈值校准，固定动作部分，单独调 STOP。
4. 加进度/终止辅助，比较有无辅助对闭环和长轨迹子集的影响。
5. 最后才考虑 LoRA 或部分解冻 CLIP；如果冻结基线已经过拟合或欠拟合，再决定方向。

### 2.7 CLIP 适配与过拟合

- **CLIP 型号不固定**。候选：CLIP ViT-B/16、CLIP ViT-B/32、SigLIP SO400M。选择标准是 val_seen 线性探针动作 macro-F1、224/320 分辨率下的显存与吞吐、以及小样本闭环。ViT-B/32 的 token 少、吞吐高，但空间细节弱；ViT-B/16 是平衡点；SigLIP 的 token 更多、显存更高。先做 2–3 个候选的冻结线性探针，再决定主编码器。
- **冻结**：最省显存，但 AerialVLN 是航拍视角，CLIP 的互联网地面图像先验可能不足。冻结特征缓存的代价要算清楚：1,171,047 帧 × 196 token × 768 维 × 2 字节 ≈ 353 GB（224 分辨率、ViT-B/16）；384 分辨率约 1.04 TB。全量缓存不现实，只能缓存 pooled 特征（约 1.8 GB）或在线编码。在线编码是默认。
- **LoRA**：在 q/k/v/out 投影上加 rank 4/8/16/32，训练参数约为 CLIP 的 1%–5%。显存增加约 2–6 GB，吞吐下降约 20%–40%。适合在冻结基线稳定后做中期适配。
- **部分解冻**：只解冻最后 2–4 个 block，学习率比新头低 10–50 倍。过拟合风险高于 LoRA，作为最后手段。
- **过拟合风险**：AerialVLN-S 只有 12 个 seen 场景、10,113 集、117 万步；可训练参数到 50M 以上时，场景记忆和语言捷径风险明显。原始 AerialVLN 的 16,386 集/316 万步可用于预训练，但要去重 episode，且原始 val/test 不得进入与 S val_unseen/test 有关的流程（AGENT_CONTEXT §1.2）。正则化候选：dropout 0.1–0.3、weight decay 0.01–0.1、label smoothing 0.0–0.1、动作历史 dropout、早停；模型选择只看 val_seen。

### 2.8 资源需求

本机 `nvidia-smi` 实测为 RTX 4080 SUPER，显存 32,760 MiB；该型号官方规格通常是 16 GB，因此下面同时给 32 GB 实测和 16 GB 保守两档。所有数字是规划区间，不是承诺，需用 2,000 帧做一次吞吐标定。

| 配置 | 分辨率 | batch（clip×T） | 显存（32 GB） | 16 GB 可行调整 | 估计吞吐 | 1 epoch 估计 |
|---|---|---:|---:|---|---:|---:|
| A 冻结 CLIP，D=384，L_t=4 | 224 | 8×64 | 10–14 GB | 4×64 或 8×32 | 200–600 帧/s | 30–90 min |
| A 冻结 CLIP，D=512，L_t=6 | 224 | 4×128 | 12–18 GB | 2×128 或 4×64 | 150–400 帧/s | 45–120 min |
| A LoRA，D=384 | 224 | 4×64 | 12–18 GB | 2×64 | 100–300 帧/s | 60–150 min |
| A 冻结 CLIP，D=384 | 320 | 4×64 | 14–20 GB | 2×64 | 80–250 帧/s | 80–180 min |
| B 分层，D=384 | 224 | 4×64 | 14–20 GB | 2×64 | 80–250 帧/s | 60–160 min |
| C 2B LoRA，K=8 | 224 | 1–2×8 关键帧 | 14–22 GB | 需 4-bit + checkpoint | 20–60 帧/s | 数天到一周 |

推理延迟目标（地面站，Wi-Fi RGB）：端到端决策 ≤250 ms 支持 4 Hz，≤500 ms 支持 2 Hz。现有 direct_dino 在 task73 上推理中位 22.4 ms、渲染 3–4 ms（`MEMORY_ARCHITECTURE_ANALYSIS.md` §6.2），说明小模型路径不是瓶颈；A/B 在 224 分辨率、batch 1 下应落在 50–150 ms。C 的 2B 模型未量化时约 300–800 ms，量化后约 150–400 ms，Wi-Fi 传输另加 30–80 ms，2 Hz 是现实下限。

### 2.9 技术缺陷与失败模式

- **语言 grounding 弱**：指令长、指代多，冻结 CLIP 文本编码器可能只抓关键词。现有 v2 的语言干预只改变 0/50 帧动作（`MODEL_INPUT_ANALYSIS.md` §11），说明语言通路可能被视觉先验压制。A 用完整文本 token 和跨模态注意力缓解，但必须做指令交换/指令置空测试，不能只看动作准确率。
- **STOP 标签稀疏且与末帧耦合**：每集一个终止 STOP，模型可能学“走到固定步数就停”或“看到 SAFE 就停”。需要终止预测、进度辅助和独立校准集，不能只换头。
- **记忆 OOD**：训练窗口 64/128 仍短于 95 分位 224 步；长轨迹子集上的 carry 状态是分布外。必须按轨迹长度分层报告，并单独看 >192 步子集。
- **动作类别不平衡**：FORWARD 44.6%、平移合计 3.3%。类别加权可能把平移召回拉高但增加误报；需要 per-class recall 和闭环切换率。
- **CLIP 域偏移**：航拍小目标、俯视视角、运动模糊。冻结特征可能对“目标在画面中的位置”不敏感；LoRA 有帮助但增加过拟合。
- **因果泄漏**：最常见的是整集先编码视觉再按窗口切、或验证时用未来帧算记忆。必须用逐帧因果编码和单元测试检查 mask。
- **部署分布偏移**：8 动作到 4 动作映射会丢掉升降/平移；Wi-Fi 压缩、相机 FOV、曝光与仿真不同。四动作闭环必须单独测。

### 2.10 对照实验

每个方案至少四组消融，A 的实验矩阵如下。所有指标都是闭环，离线动作准确率只作诊断。

| 编号 | 变量 | 臂 | 主要指标 | 最小样本 |
|---|---|---|---|---|
| A1 | 记忆 | 无记忆（只看当前帧）/ 短期 K_s / 短期+长期关键帧 | SR、OSR、NE、SDTW，分 seen/unseen；>192 步子集 | val_unseen 531 集，3 seeds |
| A2 | STOP | 统一 8 类 / 7 类+独立 STOP / 独立 STOP+校准 | STOP precision/recall/F1、ECE、误停率、SR、OSR=1 但 SR=0 的比例 | val_seen 333 集校准，val_unseen 531 集评测 |
| A3 | 辅助任务 | 无辅助 / 进度 / 终止 / 进度+终止 / 加语言对比 | SR、OSR、NE、SDTW；长轨迹子集；指令交换动作变化率 | 同上，3 seeds |
| A4 | CLIP 适配 | 冻结 / LoRA r=8 / 最后 2 block 解冻 | SR、OSR、训练显存、吞吐、train-val gap | 同上，2–3 seeds |
| A5 | 关键帧策略 | 均匀 / FIFO / 动作变化边界 | 同 A1；记忆 token 预算匹配 | 同上 |

指标定义：SR 为终止时 XY 距离 ≤20 m（代码 `is_end`，可由 STOP/碰撞/超步触发）；OSR 为轨迹任一点 <20 m；NE 为终止位置到目标距离；SDTW 按官方定义。分 seen/unseen 报告，且报告每场景分母。部署四动作成功率另表：严格映射（升降/平移→SAFE）和扩展映射两套，至少 100–200 集/臂，3 seeds。

最小可判定样本量：val_unseen 固定 531 集。按独立两比例、基线 SR 10%、80% power、α=0.05 估算，531 集约可检出 5–6 个百分点差异；考虑训练方差和多重比较，建议把小于 5 个百分点的差异视为不确定，只报置信区间。配对 McNemar 可提高效率，但必须用同一批 episode 和同一评测协议。3 seeds 用于估计训练方差，不增加评测样本量。

### 2.11 实现落点

建议新目录 `uav_rgb/proto/nextgen/`，不改现有 `proto/direct_vln.py` 和 `proto/train_direct_vln.py` 的行为：

- `contracts.py`：`EpisodeSample`、`AuxLabels`、`PolicyInput`、`PolicyOutput`、`MemoryState` 的 dataclass；`PolicyInput` 只有 `rgb`、`instruction_tokens`、`state`。
- `visual.py`、`text.py`、`fusion.py`：CLIP/SigLIP 封装（frozen/LoRA/partial）、官方 tokenizer、步内视觉摘要与文本-视觉 cross-attention。
- `memory.py`、`temporal.py`、`heads.py`：短期 ring buffer、长期关键帧槽、因果 mask、因果时序 Transformer、运动/STOP/进度/终止头。
- `model_a.py`：组装 A，暴露 `forward(rgb, instruction_tokens, state)` 和 `act(...)`。
- `data.py`、`train_a.py`：读取与 `proto/train_direct_vln.py` 相同的 manifest/actions.jsonl，但新增 episode 级窗口、carry 状态和 `AuxLabels`；训练入口把参数集中顶部，分阶段开关。
- `eval_closed_loop.py`：包装 AirVLN 环境或本地 3DGS，只把 RGB/指令送给策略，位姿/目标只用于环境推进和评分。

与现有接口的关系：A 的 `forward` 签名与 `DirectVLN.forward(frames, instruction_tokens, hidden)` 保持“三参数”形状，但 `state` 从 `[1,B,256]` 变为 dict（短记忆、长记忆、上一步动作）。`DirectDinoAdapter` 不能直接复用，需在 `nextgen/adapter.py` 写新适配器；不要为了兼容旧 adapter 把 dict 状态塞进 GRU hidden。根目录 `uav_rgb/train.py` 是 C++ 主线编排器，不是 proto 训练器；A 的训练先独立入口，等研究结论稳定后再决定是否加 stage。

## 3. 方案 B：CLIP + 长短期记忆 + 分层导航决策

### 3.1 设计依据

B 针对 A 的两个不足：一是所有决策同一时间尺度，长轨迹上的“现在该朝哪走”和“这一段任务是否完成”混在一个头里；二是长期记忆只作为 token 拼接，没有显式的任务状态压缩。分层把“任务状态/子目标”和“动作”分开，上层可以跑得慢，下层跑得快。

证据有三处：AerialVLN-S 轨迹中位 106 步、90 分位 193 步，单步反应式策略难维持全局方向，AeroAct 的长历史均匀采样也优于短期 FIFO（Table VII）；OpenFlyV2 用事件记忆 token 作为 VLM 前缀，由动作 expert 读取完整前缀 KV（`OPENFLY_V2_COMPARISON.md` §4 C12–C20），说明事件级压缩可实现，但它是 1B 模型、8 GPU、12×4 连续动作块，不能直接搬；现有审计显示单纯加长 GRU carry 不能解决零前进和 STOP（`MEMORY_ARCHITECTURE_ANALYSIS.md` §6.3–§6.5），所以 B 把进度/终止作为独立监督，而不是只加长隐状态。

### 3.2 输入与输出

输入与 A 相同：RGB、指令、历史帧、历史动作；不输入深度/位姿/目标/参考路径。差别在时间尺度：

- 上层每 `U` 步更新一次，`U` 候选 1/4/8/16。更新时读取当前帧、指令和长期事件记忆，输出任务状态 `s_t`、子目标 `g_t`（连续 embedding 或 K_sub 类离散子目标）、进度 `p_t`、终止/STOP logit。
- 下层每步更新，读取当前帧局部 token、最新 `g_t`、短期记忆和上一步动作，输出 7 类运动 logits。
- 输出还包括上层 STOP 概率和下层运动动作。STOP 只在一个层级产生，另一个层级不重复；具体放上层还是下层作为消融。
- 训练时可用 `reference_path` 生成进度和子目标标签；推理时只用模型预测的 `g_t`，不输入参考路径。

辅助监督隔离与 A 相同，但 B 多一层风险：子目标标签来自训练集参考路径，推理时不能把真子目标喂给下层。训练时用 teacher forcing 喂真子目标，推理时喂预测子目标，会造成 exposure bias；必须做 scheduled sampling，逐步用预测子目标替换真子目标。

### 3.3 张量传递

| 阶段 | 输入 | 操作 | 输出 |
|---|---|---|---|
| 共享视觉编码 | `[B,T,3,H,W]` | CLIP/SigLIP | `[B*T,N,D]`，pooled `[B*T,D]` |
| 文本编码 | `[B,L]` | 文本 encoder | `[B,L,D]` |
| 上层输入 | 文本、当前视觉摘要、长期记忆 | 上层 Transformer，`L_u` 层 | `s_t [B,D]` |
| 子目标头 | `s_t` | 线性/离散分类 | `g_t [B,D]` 或 `[B,K_sub]` |
| 进度/终止 | `s_t` | 线性 | `p_t [B,1]`，`term_t [B,1]` |
| 上层 STOP | `s_t` | 线性 + sigmoid | `stop_t [B,1]` |
| 下层输入 | 当前视觉局部 token、`g_t`、短期记忆、上一步动作 | 下层 Transformer/GRU，`L_l` 层 | `h_t [B,D]` |
| 运动头 | `h_t` | 线性 | `[B,7]` |

跨模态 attention 来源：

- 上层：query 是任务 query（可学习）加文本 token；key/value 是当前视觉摘要和长期记忆 token。输出任务状态。
- 下层：query 是当前视觉局部 token 加子目标 token；key/value 是当前视觉 token、短期记忆和动作 token。子目标作为条件 token 参与 self-attention，不单独做交叉注意力，避免下层忽略它。
- 长期记忆读取：上层任务 query 对事件记忆做 cross-attention；下层不直接读长期记忆，只读上层压缩后的 `g_t`。这是分层的信息瓶颈，也是 B 与 A 的核心差别。

维度候选与 A 相同，`D ∈ {256,384,512}`；上层 `L_u ∈ {2,4,6}`，下层 `L_l ∈ {2,4,6}`。上下层可以共享 CLIP，但不共享 Transformer 参数，避免不同时间尺度的梯度互相干扰。上层更新频率 `U` 是 B 的关键超参，必须单独搜索。

### 3.4 历史记忆

- **长期记忆（事件级）**：写入条件为动作变化、视觉 novelty 超阈值、或固定间隔；每个事件保留起止摘要 token，每事件 `P` 个 token，`P` 候选 2/4/8；事件数 `M` 候选 4/8/16。总预算 `M*P` 候选 16/32/64/128。读取只在上层发生。写入和读取都因果，事件结束前不能用未来端点。OpenFlyV2 的实际配置是 M=12、P=6、causal、τ=0.25、max_seg_steps=40、min_gap=4（`OPENFLY_V2_COMPARISON.md` §6.1），但它的动作是连续 4D、20 FPS 数据；AerialVLN 是离散八动作、每步语义不同，不能直接搬这些数，只把它们作为搜索起点。
- **短期记忆**：最近 `K_s` 步的视觉摘要和动作，`K_s` 候选 8/16/32，只供下层读取。短期记忆不做事件压缩，保证转向回正和连续动作。
- **容量与压缩**：长期事件用起止帧的 patch 摘要做 attention pooling，压缩到 P 个 token；加 age embedding 和动作类型 embedding。短期记忆直接保留每步一个摘要 token。
- **因果 mask**：上层事件写入只使用事件结束前的帧；下层只能看当前和过去步；训练窗口重叠时，事件状态按时间顺序重建。禁止先整集编码再切窗口。
- **训练与推理一致**：训练用完整 episode 或长窗口 carry；上层状态和长期记忆跨窗口延续；验证和推理整集 carry。reset 只在 episode 开始、STOP、仿真重置时发生。上层更新周期 U 在训练和推理必须一致；如果推理为了省算力改 U，必须单独报告性能变化。
- **状态一致性**：上层 `s_t` 在两次更新之间保持不变，下层每步使用同一个 `g_t`。训练时上层每 U 步计算一次 loss，下层每步计算；不能让上层在每个下层步都重算，否则训练/推理时间语义不一致。

### 3.5 动作与 STOP

- 上层 STOP 与下层 STOP 都实现，作为消融。上层 STOP 是任务级终止，语义更接近“任务完成”；下层 STOP 是反应式终止，容易受单帧影响。初始候选是上层 STOP + 下层运动，因为 STOP 与进度/终止证据更相关，但必须用实验比较。
- 运动头仍是 7 类（或统一 8 类），与 A 的消融对齐。独立 STOP 头的理由同 A。
- 子目标可以是连续 embedding 或离散类。离散类需要定义 K_sub，候选 3/5/8，类别来自参考路径的动作段或路点阶段；连续 embedding 不需要人工类别，但更容易塌缩。初始候选连续 embedding + 辅助动作预测，避免子目标变成常数。
- STOP 阈值校准、部署四动作映射、连续两次 STOP 保护与 A 相同。上层 STOP 的校准集必须与下层解耦：如果两层都调阈值，要在 val_seen 上做网格搜索并报告过拟合风险，更稳妥的是只让一层输出 STOP。

### 3.6 训练监督与损失

| 损失 | 标签来源 | 形式 | 权重候选 |
|---|---|---|---|
| 下层动作 CE | `actions` | 类别加权 CE | 1.0 |
| 上层子目标 | `reference_path` 动作段/路点 | CE 或对比 | 0.0–0.5 |
| 上层进度 | 到目标归一化距离 | MSE/ordinal | 0.0–0.5 |
| 上层终止 | 末帧/距目标 <20 m | BCE | 0.0–0.5 |
| STOP BCE | 每集最后一个动作 | BCEWithLogits | 0.5–5.0 |
| 子目标可预测性 | 用 `g_t` 预测未来 k 步动作或动作段 | CE/MSE | 0.1–0.5 |
| 语言对比 | 指令与目标区域 | InfoNCE | 0.0–0.2 |
| 历史一致性 | 下一帧表示/动作条件前向 | MSE/cosine | 0.0–0.2 |

`L = L_low_act + λ_sub L_sub + λ_prog L_prog + λ_term L_term + λ_stop L_stop + λ_pred L_pred + λ_lang L_lang + λ_self L_self`

`L_pred` 是防止上层子目标塌缩的关键：如果 `g_t` 不能预测未来动作，下层会学会忽略它，分层退化成 A。训练时可以先训下层动作-only，再冻结下层、训上层子目标/进度，最后联合微调；或者联合训练但给上层更低学习率。AeroAct 的 λ_sp=1.0、λ_tr=0.5 只作为辅助任务权重的量级参考，不直接用于 B。

标签来源：`actions` 给下层动作和未来动作；`reference_path` 给进度、子目标段、终止；`instruction` 给语言对比；AerialVLN 没有人工子目标文本，不能用 AeroAct 的 3k 子轨迹标注，除非另行标注。Agent D 的 `MULTITASK_SUPERVISION_DESIGN.md` 与 `STOP_LABEL_ANALYSIS.md` 已落地，B 的子目标/进度标签定义与它们一致。

### 3.7 CLIP 适配与过拟合

B 与 A 共享 CLIP 选择逻辑，但 B 的上层读取长期记忆，CLIP 的局部 token 质量更重要。冻结 CLIP 时，长期记忆的视觉摘要可能只保留语义，不保留小目标位置；LoRA 或部分解冻对 B 的收益可能大于 A，但过拟合风险也更大。

过拟合风险来源：上层子目标/进度标签由参考路径生成，模型可能学会从视觉场景直接回归路径形状，而不是从指令和观察推断；12 个 seen 场景给了场景记忆的机会。缓解：场景级 split、子目标标签只在训练用、对 `g_t` 加信息瓶颈（低维、噪声、dropout）、用未来动作预测作为正则、在 val_seen 上早停。原始 AerialVLN 预训练同样要遵守 §2.7 的去重和版本隔离规则。

### 3.8 资源需求

B 的共享视觉编码成本与 A 相同，上层每 U 步一次，Transformer 成本增加约 20%–50%；长期记忆 cross-attention 增加少量。224 分辨率、D=384、batch 4×64 时约 14–20 GB（32 GB 卡），16 GB 卡用 2×64 或 4×32。推理时上层可以 2–4 Hz、下层 4–10 Hz；如果上层和下层都每步跑，延迟接近 A 的 1.2–1.5 倍。目标仍是端到端 ≤250 ms（4 Hz）或 ≤500 ms（2 Hz）。B 的吞吐估计 80–250 帧/s，1 epoch 约 60–160 min。

### 3.9 技术缺陷与失败模式

- **子目标塌缩**：上层输出常数或只编码场景，下层忽略 `g_t`。监控 `g_t` 的方差、用 `g_t` 预测未来动作的准确率、以及去掉 `g_t` 后下层性能下降幅度。
- **上下层错配**：上层每 U 步更新，下层在 U 步内可能已经转错方向；U 太大时上层反应慢，U 太小时退化成 A。U 必须和动作步长、转向 15° 的物理时间一起调。
- **误差累积**：上层子目标错，下层跟着错；下层偏离后上层看不到足够历史，形成闭环漂移。需要长轨迹子集和 DAgger。
- **STOP 层级歧义**：上层和下层都想停，或者都不停。只让一层输出 STOP，另一层只提供证据，减少歧义。
- **长期记忆 OOD**：事件切分在训练和推理不一致，novelty 阈值对航拍场景不稳定；事件数 M 太小会丢历史，太大增加延迟。
- **标注缺失**：没有人工子目标/进度标签，弱监督可能引入路径形状捷径。
- **调试复杂度**：两层、两套记忆、多个损失，消融成本高于 A。没有明确证据前，不应把 B 作为第一实现。

### 3.10 对照实验

| 编号 | 变量 | 臂 | 指标 | 样本 |
|---|---|---|---|---|
| B1 | 分层 | A 式扁平 / B 分层（无长期记忆）/ B 分层+长期事件记忆 | SR、OSR、NE、SDTW，>192 步子集 | val_unseen 531，3 seeds |
| B2 | 上层频率 | U=1/4/8/16 | 同上；延迟；上层更新次数 | 同上 |
| B3 | 子目标监督 | 无子目标 / 连续 embedding / 离散 K_sub / 加未来动作预测 | 同上；`g_t` 方差；去掉 `g_t` 的降幅 | 同上 |
| B4 | STOP 层级 | 上层 STOP / 下层 STOP / 统一 8 类 | STOP F1、ECE、误停率、SR、OSR=1 但 SR=0 | val_seen 校准，val_unseen 评测 |
| B5 | CLIP 适配 | 冻结 / LoRA / 部分解冻 | SR、显存、吞吐、train-val gap | 2–3 seeds |

B 与 A 必须用同一数据、同一评测、同一视觉编码器、同一动作头预算比较；否则无法判断分层收益。B 的“最小可判定样本量”与 A 相同，531 集 val_unseen 只能稳定检出约 8 个百分点差异。

### 3.11 实现落点

在 `uav_rgb/proto/nextgen/` 下增加：

- `model_b.py`：上层 `TaskStateEncoder`、下层 `ActionPolicy`，共享 `visual.py`。
- `memory.py`、`heads.py`：增加与 A 的 `KeyframeMemory` 并列的 `EventMemory`，以及子目标/进度/终止头，不混用两套记忆。
- `train_b.py`：分阶段训练入口，支持“下层-only”“冻结下层训上层”“联合微调”。
- `eval_closed_loop.py`、`adapter.py`：记录上层/下层更新频率和每步 `g_t`；支持 B 的 dict 状态，不改 `proto/direct_dino_adapter.py`。

与 `proto/direct_vln.py` 的关系：B 不复用 DirectVLN 的 GRU，但复用其“模型不接收真值”的输入契约和 checkpoint 元信息格式。与根 `uav_rgb/train.py` 的关系：不接入 C++ 主线，先作为 PyTorch 研究臂；如果后续要上机，需要把上层子目标蒸馏成小模型，不能把 1B 级 VLM 直接搬到 100 g 平台（`OPENFLY_V2_COMPARISON.md` §8）。

## 4. 方案 C：AeroAct 式 VLM next-token（参照臂）

### 4.1 设计依据

AeroAct 把导航建模为 next-token prediction，输入单目 RGB 和语言，用关键帧选择、动作合并、空间感知和轨迹推理辅助任务训练 NVILA-lite-2B/8B。它在 AerialVLN-S 上报告 seen NE 79.6/SR 11.4/OSR 37.7/SDTW 6.3，unseen NE 95.8/SR 8.1/OSR 28.9/SDTW 2.2（AGENT_CONTEXT §1.4；AeroAct Table II）。历史策略消融显示 Long-Horizon Uniform Sampling 优于 Current-Only 和 Short-Term FIFO（Table VII）。这些是三个方案中最直接的 AerialVLN-S 证据。

但 C 的复现条件与本机差距大：AeroAct 论文用 4 张 A100、global batch 128、1 epoch、全量微调（§III-E），发布脚本用 8 卡 NVILA-Lite-8B；本机单卡 32 GB 只能做 2B LoRA 或更小模型，且没有它的 Open3D-VQA/GQA 和 3k 人工子轨迹标注。C 的定位是参照臂/上限探测，不是第一交付。

### 4.2 输入与输出

- RGB：224×224、FOV 90°，与 AirVLN/AeroAct 一致；候选 224/320/384。预处理用所选 VLM 的 processor，保持宽高比或 pad。
- 语言：VLM 官方 tokenizer；AerialVLN-S 指令长，最大长度候选 256/384/512，必须测截断率。
- 历史：K 个关键帧，K 候选 4/8/16；首帧和当前帧必选，其余从整段历史均匀采样或动作变化边界采样。AeroAct 用 K=8，作为初始值。
- 动作合并：连续相同动作合并，最大长度候选 2/3/5；AeroAct 用 3。合并后的动作段对应文本动作，执行时展开为原始动作。
- 输出：文本动作（如 “move forward”），或动作 token；可选独立 STOP 头。解析器把文本映射到八动作。
- 不输入深度/位姿/目标/参考路径。辅助任务的空间 VQA 只在训练用，推理 prompt 不包含。

辅助监督隔离：空间感知 VQA 的图像和问答对只进入训练数据混合；推理 prompt 只含关键帧和导航指令。轨迹推理的子指令只用于训练；推理不提供子轨迹摘要。所有辅助数据必须与 AerialVLN-S val_unseen/test 场景隔离，不能把 val_unseen 的图像做成 VQA 训练样本。

### 4.3 张量传递

| 阶段 | 输入 | 操作 | 输出 |
|---|---|---|---|
| 视觉编码 | `[B,K,3,H,W]` | SigLIP/CLIP vision tower | patch `[B*K,N,D_v]` |
| 空间 token 压缩 | patch | STC，g×g 网格拼接通道 | `[B*K,N/g²,D_v*g²]` |
| 投影 | 压缩 token | 2 层 MLP | `[B*K,N/g²,D]` |
| 文本 | `[B,L]` | tokenizer + embedding | `[B,L,D]` |
| 多模态序列 | 视觉 token、文本 token | 拼接 | `[B,K*N/g²+L,D]` |
| LLM | 序列 | 因果自回归 | hidden `[B,Seq,D]` |
| 动作输出 | hidden | 语言模型头或动作 token 分类 | 文本 token 序列 / `[B,8]` |
| STOP | hidden | 独立 sigmoid 或特殊 token | `[B,1]` |

跨模态 attention 来源：LLM 的 causal self-attention，query/key/value 都来自拼接后的多模态序列；视觉 token 是 prefix，文本 token 和动作 token 在后。没有单独的跨模态 cross-attention，融合发生在 LLM 内部。STC 的 g 候选 2/4；g 越大 token 越少，空间细节越少。AeroAct 用 g=2 的示意（Fig. 4），实际值需按显存和分辨率扫。

### 4.4 历史记忆

- 短期/长期：C 没有显式事件记忆，历史由 K 个关键帧表示。K 候选 4/8/16；关键帧策略候选均匀、FIFO、动作变化边界。AeroAct 的证据是长历史均匀采样优于 FIFO，因此 C 的默认候选是均匀 + 首帧 + 当前帧。
- 容量与压缩：K 个关键帧 × STC 后的 token 数；K=8、224、g=2 时约 8×49=392 个视觉 token，加文本约 500–700 token。K=16 时翻倍，显存和延迟上升。
- 因果 mask：LLM 因果 attention 保证不看未来 token；关键帧只能从 `≤t` 选。训练窗口内不能用未来帧做关键帧。
- 训练 clip 与推理 episode：训练样本是 `(τ_t, I, a_t)`，τ_t 是到 t 为止的关键帧；推理每步更新关键帧队列。训练和推理的关键帧策略必须一致；如果训练用动作合并后的段边界，推理也要用同样的边界定义。
- reset：每个 episode 开始清空关键帧队列；STOP 后清空。不在固定步数 reset。

### 4.5 动作与 STOP

- 动作文本解析：正则解析器把 “turn left/right, move forward, ascend, descend, move left/right, stop” 映射到八动作。AeroAct 报告解析成功率 100%（§III-C），但这是在其动作文本格式下；本项目要单独测解析失败率和歧义率。
- 动作段：合并连续相同动作，最大长度 3；执行时展开为原始步。合并会改变评测时间语义，必须把原始动作序列还原后再算 SR/OSR/NE/SDTW。
- STOP：AeroAct 把 stop 作为动作之一；本项目增加独立 STOP 头作为消融。理由是 AeroAct 自己报告辅助任务会增加 stop failures（OSR=1 但终止错误，§IV-D），说明文本 STOP 不够可靠。独立头可以校准阈值，但仍需终止/进度证据。
- 部署映射：同 §1.4；文本动作解析后再进四动作映射层。升降/平移映射为 SAFE，并记录比例。

### 4.6 训练监督与损失

- 主损失：动作 token 的自回归 CE，按动作频率重加权（AeroAct 用 inverse frequency 的归一化权重，Eq. 6）。
- 辅助损失：空间感知 VQA CE、轨迹推理 CE；权重 λ_sp、λ_tr 候选 0.0–1.0，AeroAct 用 1.0/0.5。本项目没有外部 VQA 时，只能从 `reference_path` 生成轨迹推理/进度标签，空间 VQA 需要另找数据，不能假装有。
- STOP：独立 BCE 或 stop token CE；权重候选 0.5–5.0；pos_weight 候选同 A。
- 语言对比/历史一致性：可选，权重 0.0–0.2。
- 分阶段：先动作-only LoRA，再加轨迹推理，再加 STOP/独立头；辅助任务在全量微调时才有 AeroAct 的效果，LoRA 下收益需实测。
- 标签来源：`actions`、`instruction`、`reference_path`；AeroAct 的 Open3D-VQA/GQA 和人工子轨迹标注不在本地，不能作为默认训练数据。

### 4.7 VLM 适配与过拟合

- 2B 全量微调在 32 GB 单卡不可行；LoRA rank 8/16/32，或冻结 LLM 只训 projector + 动作头。8B 不进入本机方案。
- 过拟合风险：2B 模型在 10,113 集上 LoRA 仍可能记住 12 个 seen 场景；指令长、语言先验强，可能忽略视觉。需要场景级 split、指令交换测试、视觉遮挡/模糊鲁棒性测试。
- 显存：2B bf16 权重约 4 GB；LoRA 优化器状态和激活使总显存到 14–22 GB（224、K=8、batch 1–2、gradient checkpointing）。16 GB 卡需要 4-bit 量化或更小模型。
- 吞吐：2B LoRA 在 4080 SUPER 上估计 20–60 帧/s（按关键帧计），1 epoch 可能数天；全量数据不现实，需先做 10%–20% 子集或课程学习。

### 4.8 资源需求

| 配置 | 分辨率 | batch | 显存 | 可行性 |
|---|---|---:|---:|---|
| 2B LoRA，K=8 | 224 | 1–2 | 14–22 GB | 32 GB 可行，16 GB 需 4-bit |
| 2B LoRA，K=16 | 224 | 1 | 18–26 GB | 32 GB 勉强，16 GB 不可行 |
| 2B 全量微调 | 224 | 1 | >40 GB | 不可行 |
| 8B LoRA | 224 | 1 | >50 GB | 不可行 |

推理延迟：2B 未量化 300–800 ms/步，4-bit/AWQ 后 150–400 ms/步；Wi-Fi 30–80 ms。地面站 2 Hz 可行，4 Hz 需要更小模型或动作 chunk。AeroAct 报告 8B AWQ 约 0.5 s、接近 2 Hz（§IV-C），可作为量级参考。

### 4.9 技术缺陷与失败模式

- **STOP 失败**：AeroAct 自己报告辅助任务使 stop failures 增加，模型能到目标区但不会正确终止（§IV-D）。C 不能解决本项目最痛的 STOP 问题，除非加独立头和终止证据。
- **解析器脆弱**：文本动作格式漂移、数值参数、幻觉动作都会导致执行失败；需要严格语法和回退策略。
- **外部数据依赖**：空间 VQA、轨迹推理标注不在本地；没有它们，C 退化成纯动作 next-token，优势缩小。
- **延迟和显存**：2B 在单卡上训练慢、推理接近 2 Hz，不适合 4 Hz 控制；动作 chunk 可以缓解，但增加开环风险。
- **域偏移**：VLM 的互联网先验与航拍视角差距大；LoRA 容量有限时可能只学到场景偏置。
- **评测口径**：文本动作合并后必须还原原始动作再算指标，否则 SR 不可比。

### 4.10 对照实验

| 编号 | 变量 | 臂 | 指标 |
|---|---|---|---|
| C1 | 与 A/B 对比 | A、B、C（2B LoRA）同数据同评测 | SR、OSR、NE、SDTW，seen/unseen；显存、吞吐 |
| C2 | 关键帧 | K=4/8/16；均匀/FIFO/动作边界 | 同上；长轨迹子集 |
| C3 | STC/分辨率 | g=2/4；224/320 | 同上；token 数、延迟 |
| C4 | 辅助任务 | 无辅助 / 轨迹推理 / 轨迹推理+空间 VQA（若有数据） | 同上；stop failure 分类 |
| C5 | STOP | 文本 stop / 独立头 / 独立头+校准 | STOP F1、ECE、误停率、SR、OSR=1 但 SR=0 |
| C6 | 适配 | 冻结 LLM / LoRA / projector-only | 同上；train-val gap |

C 的样本量同 A/B：val_unseen 531，3 seeds；由于 C 训练成本高，可以先做 1 seed + 10% 数据子集筛选，再对最优 1–2 个配置跑全量 3 seeds。C 与 A/B 的比较必须匹配算力或至少匹配训练帧数，否则只能说明“大模型更强”，不能说明架构优劣。

### 4.11 实现落点

新目录 `uav_rgb/proto/nextgen/vlm/`：

- `processor.py`、`parser.py`：图像/文本预处理、关键帧选择、STC、动作文本解析和回退。
- `model_c.py`、`train_c.py`：VLM 加载、LoRA 注入、动作 token 头、独立 STOP 头；LoRA/冻结训练入口，支持子集和梯度累积。
- `eval_closed_loop.py`：复用 A/B 的评测包装，确保指标口径一致。

与现有代码的关系：C 不复用 `proto/direct_vln.py`，但复用 `proto/nextgen/contracts.py` 的数据契约和 `eval_closed_loop.py`。不修改根 `uav_rgb/train.py`；C 是研究臂，不进入 C++ 机载主线。

## 5. 三方案对照

| 维度 | 方案 A | 方案 B | 方案 C |
|---|---|---|---|
| 核心结构 | CLIP + 步内融合 + 因果时序 Transformer | 共享 CLIP + 长短期记忆 + 上层任务状态/下层动作 | VLM next-token + 关键帧 + 动作合并 |
| 可训练参数 | 10–50M（不含冻结 CLIP） | 20–80M | 2B LoRA，适配器 10–40M |
| 相对算力 | 1× | 1.2–1.5× | 5–10× |
| AerialVLN-S 直接证据 | 组件有证据，整体需自测 | 间接证据，需自测 | AeroAct 直接结果，但复现条件不同 |
| 长轨迹适配 | 中，靠长窗口+关键帧 | 强，显式分层和事件记忆 | 中，靠 K 关键帧 |
| STOP 处理 | 独立头+校准+终止辅助 | 上层 STOP+进度/终止 | 文本 stop 或独立头，AeroAct 报告 stop failure |
| 训练难度 | 低 | 高 | 中高，依赖大模型和外部数据 |
| 主要风险 | 记忆 OOD、语言 grounding、CLIP 域偏移 | 子目标塌缩、上下层错配、标注缺失 | 显存/延迟、STOP、解析器、外部数据 |
| 适合角色 | 第一实现和基线 | 第二实现，验证分层收益 | 参照臂/上限探测 |

方案 A 与 B 的根本差异：A 在一个时间尺度上做“当前观测 + 历史 token → 动作”，历史是注意力的上下文；B 显式把“任务状态/子目标”从动作中分离，用较慢的上层压缩长期记忆，用较快的下层执行。A 的失败通常是记忆或 grounding 不足；B 的失败通常是上层子目标错或下层忽略子目标。若 B 不能证明 `g_t` 对未来动作有预测力，B 就退化成 A 的复杂版本，应回退到 A。

## 6. 统一实验矩阵与最小样本量

所有方案共用一套闭环评测：

- 数据与指标：AerialVLN-S train/val_seen/val_unseen，test 只在最终冻结后评一次；原始 AerialVLN 只用于预训练并遵守版本隔离。报 SR、OSR、NE、SDTW，分 seen/unseen，额外报 SPL（若有路径长度）、每场景分母、>192 步长轨迹子集、OSR=1 但 SR=0 的 stop failure 比例。
- 部署与诊断：本地 3DGS 四动作闭环，严格映射和扩展映射两套，至少 100–200 集/臂、3 seeds，报 reach/stop/task success 分开（与 `EVAL_STANDARD.md` 口径一致）；诊断离线动作 macro-F1、per-class recall、STOP ROC/PR/ECE/Brier、指令交换动作变化率、记忆 token 数、延迟、显存。
- 禁止：用离线动作准确率代替闭环 SR；用 val_unseen 调阈值或早停；用不同分辨率/不同动作空间的 SR 直接排名。

样本量：val_unseen 531 集，3 seeds；约 5–6 个百分点差异可在 80% power 下检出，更小差异需要配对设计或更多集。部署 100–200 集/臂可检出约 10 个百分点差异；小于 10 个百分点的部署差异只报置信区间。

## 7. 推荐的最小可行实验顺序

1. **先搭闭环评测，不训模型**：用 AirVLN 环境渲染 AerialVLN-S val_seen/val_unseen 的 RGB，核对 224×224、FOV 90°、动作步长、20 m 成功判定、STOP 终止语义；用随机策略和动作采样策略跑通 SR/OSR/NE/SDTW，确认分母与官方一致。没有这一步，后面的数字不可比。
2. **复现扁平基线**：用 A 的最小版本（冻结 CLIP、D=256/384、窗口 64、短期记忆、独立 STOP）跑通训练和闭环，建立本机基线。不要直接拿论文数字当基线。
3. **A1 记忆消融**：无记忆/短期/短期+长期关键帧，匹配 token 预算。先看长轨迹子集和 OSR=1 但 SR=0 的比例，不只看总 SR。
4. **A2 STOP 消融**：统一 8 类 vs 7+独立 STOP vs 独立+校准；在 val_seen 校准，val_unseen 只评一次。
5. **A3 辅助任务**：进度/终止/语言对比逐项加，确认不是只提高离线准确率。
6. **A4 CLIP 适配**：冻结 vs LoRA vs 部分解冻；224 vs 320；确定主编码器和分辨率。
7. **B 分层**：在 A 的最佳配置上加上层，先冻结下层训上层，再联合微调；比较 U=1/4/8/16 和有无长期事件记忆。若 B 不超过 A，保留 A 作为主方案。
8. **C 参照**：只在 A/B 稳定后跑 2B LoRA 子集，用于判断大模型 next-token 路线是否值得继续；不与 A/B 抢第一优先级。
9. **最终冻结**：val_unseen 和 test 各评一次；部署四动作闭环单独评；写清楚 seen/unseen、分母、阈值、映射规则。

## 8. 资源估算汇总

- 本机实测 RTX 4080 SUPER，32,760 MiB；官方同型号常见 16 GB，规划按 16 GB 保守档准备。
- A：224、冻结 CLIP、D=384、batch 4–8×64，32 GB 卡 10–18 GB，16 GB 卡 6–10 GB；吞吐 200–600 帧/s；1 epoch 30–90 min；10 epoch 约 5–15 h。LoRA 再加 2–6 GB，吞吐降 20%–40%。B 比 A 多 20%–50% 算力，1 epoch 60–160 min。
- C：2B LoRA、224、K=8、batch 1–2，14–22 GB（32 GB），16 GB 需 4-bit；吞吐 20–60 帧/s；全量 1 epoch 数天到一周，建议先 10%–20% 子集。推理 A/B 50–150 ms/步，C 150–800 ms/步，Wi-Fi 30–80 ms，目标 2–4 Hz；现有 direct_dino 的 22.4 ms 中位推理说明小模型路径有充足余量（`MEMORY_ARCHITECTURE_ANALYSIS.md` §6.2）。

## 9. 最大风险与未解决问题

**最大风险**

1. **评测口径不一致**：AerialVLN-S 的 RGB 需要重新渲染，若分辨率、FOV、动作步长、STOP 终止语义与官方/AeroAct 不一致，所有 SR 不可比。这是第一风险，必须先解决。
2. **STOP 标签的终止 confound**：每集一个末帧 STOP，模型可能学“到末帧就停”或“看到 SAFE 就停”。换架构不能自动修复，必须有终止/进度证据和独立校准集。
3. **语言 grounding 不足**：指令 90 分位 130 词，冻结 CLIP 文本编码器可能只抓关键词；现有语言干预证据很弱。A/B/C 都要做指令交换和指令置空测试。
4. **记忆 OOD 与因果泄漏**：训练窗口仍短于 95 分位 224 步；整集预编码、窗口重叠回填、验证用未来帧都是常见泄漏点。
5. **算力与版本泄漏**：32 GB 实测但官方 16 GB 规格，C 的 2B LoRA 已是上限，全量 C 训练在本机不现实；S val_unseen 含原始 test episode，原始 val/test 不能用于任何与 S 评测有关的预训练或选择。

**未解决问题**

- AerialVLN-S 的官方 RGB 渲染脚本、分辨率、FOV、帧率与 AeroAct 是否一致；本地只有标注和 AirVLN 仿真器，需实际渲染核对。CLIP 与 SigLIP 在航拍小目标上的线性探针也缺本地对比。
- 分层在 10k 集规模上是否真的优于扁平时序模型；OpenFlyV2 的数据规模和模型规模都更大，不能直接外推。STOP 应该放在上层还是下层、终止预测和 STOP 头是否重复，也还没有证据。
- 八动作到四动作的严格映射会丢掉约 24.9% 的专家动作（升降 21.6% + 平移 3.3%），部署四动作成功率与八动作 SR 的转换关系未知；需要本地 3DGS 实测。记忆 token 预算与延迟的 Pareto 前沿也需要联合搜索。
- Agent D 的 `MULTITASK_SUPERVISION_DESIGN.md` 与 `STOP_LABEL_ANALYSIS.md` 已落地；本文的进度/终止/子目标定义已按它们的标签可靠性结论对齐，仍需实验验证。原始 AerialVLN 预训练能否提升 S 的 unseen 泛化，也需要严格的去重和版本隔离实验。
