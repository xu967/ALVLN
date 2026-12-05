# AerialVLN 数据版本及官方标准核查

日期：2026-12-05
核查人：Agent A
工作树：`/root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation/`
证据脚本：`EVIDENCE/scripts/build_episode_cache.py`、`version_audit_stats.py`、`verified_deep_checks.py`、`add_file_integrity.py`
机器可读结果：`EVIDENCE/json/version_audit.json`、`EVIDENCE/json/verified_deep_checks.json`

标注约定：[Observed] 表示由本地文件、哈希、脚本输出或源码原文直接得到；[Inferred] 表示由观察推出的判断，附风险说明。

## 0. 核心结论

1. [Observed] 服务器 `/root/rivermind-data/uav_rgb/downloads/AerialVLN/` 是原始 AerialVLN ICCV 2023 版本，不是 AerialVLN-S，也不是任一 Verified 版本。四个 split 的字节数、SHA-256 或 git blob 哈希与 HF `LeonMiao/AerialVLN` 捕获文件树逐个一致。
2. [Observed] 原始 train/val_seen/val_unseen 的 SHA-256 分别匹配 HF LFS 的 `1135f75e...`、`183f8cea...`、`717bc0c6...`；test.json 不是 LFS 文件，其 git blob SHA-1 `454eb32e...` 匹配 HF 文件树。
3. [Observed] 四个版本规模为：AerialVLN 25,344 episodes；AerialVLN-S 11,747；AerialVLN-Verified 25,188；AerialVLN-S-Verified 11,692。S 不是原始版本的简单子集，它重排了 episode 的 split 归属，并有 2 个新 episode_id。
4. [Observed] 论文 Table 3 的 “Path” 列在所有 8 个单元格都精确等于 “Instr.” 列除以 3。5,460/3,371/606/770/1,610/111/177/257 是每个原始飞行 3 条指令这一生成假设下的计数，不是对发布 JSON 做 `trajectory_id` 或 `reference_path` 去重能复算出的数。
5. [Observed] 发布数据并不保持每 path 恰好 3 条指令：原始 train 有 742 个单指令 path、730 个双指令 path、4,725 个三指令 path；AerialVLN-S val_seen 有 305 个单指令 path、14 个双指令 path、0 个三指令 path。用 `reference_path` 或 start/goal 去重得到 6,199/760/916，与 5,460/606/770 不符。
6. [Observed] 原始 train 有 204 个非法动作 8/9，分布在 6 个 episode；9 个仅含 STOP 的 episode；12 条离题垃圾指令；1 对重复指令。Verified 把非法动作和 STOP-only 全部清除，并删除了 113/16/4 个 train/val_seen/val_unseen episode。
7. [Observed] AerialVLN-S val_unseen 的 531 条中有 354 条来自原始 test（66.7%），且带 actions/goals/reference_path 标签；S test 的 770 条中有 552 条来自原始 test、217 条来自原始 val_unseen。用原始 test 做任何训练或选择，再评 S val_unseen 会构成跨版本泄漏。
8. [Inferred] 公开 benchmark 复现优先用官方 AerialVLN-S split；实际无人机训练优先用 AerialVLN-Verified 或 AerialVLN-S-Verified，但必须先在官方 simulator 中复核修正后的 goals/trajectories。Verified 没有任何已发表基线，不能直接与论文或 AeroAct 数字比较。

## 1. 服务器实际拥有的版本

### 1.1 哈希与 HF 文件树对齐

证据来源：`/root/rivermind-data/uav_rgb/downloads/AerialVLN/manifest.json`、`/root/rivermind-data/scratch_audit/nextgen/tree_AerialVLN.json`、`tree_AerialVLN-S.json`、`tree_AerialVLN-Verified.json`、`tree_AerialVLN-S-Verified.json`。哈希由 `EVIDENCE/scripts/add_file_integrity.py` 用流式读取计算，结果写入 `EVIDENCE/json/version_audit.json` 的 `file_integrity`。命令：`python3 -I EVIDENCE/scripts/add_file_integrity.py`。

| 文件 | 本地字节 | 本地 SHA-256 | HF 期望 | 匹配 |
|---|---:|---|---|---|
| train.json | 303,722,815 | `1135f75e632a0b01da4de7baf3836cf6bf382887d223cfec92fbf6b164bb6482` | LFS `1135f75e...` | 是 |
| val_seen.json | 37,588,493 | `183f8ceadb0dc90188a95d2ddf1f4701e55e1b496be91a4539d8562582f107d6` | LFS `183f8cea...` | 是 |
| val_unseen.json | 48,982,587 | `717bc0c6f3ebef3086d95cb8ecd1c27102823b02ba889112c3bff7dd5887217f` | LFS `717bc0c6...` | 是 |
| test.json | 3,548,819 | `703916b1b75225fafcc1cae7a81f386e4f6e1b21c410df1b60bed46185c4f02a` | git blob `454eb32e...` | 是 |
| train_vocab.txt | 89,101 | `583a33a44f978c1d75437a54d5028ecc95ab3a7565c9352282a2c119c228ba17` | git blob `e081a38e...` | 是 |

[Observed] test.json 与 train_vocab.txt 不在 HF 的 LFS 列表中，HF 文件树给出的是 git blob SHA-1；本地 `git hash-object` 与文件树 `oid` 一致。`version_audit.json` 的 `file_integrity.all_present_files_match_hf_tree` 为 `true`，但该字段只覆盖 5 个数据文件（train/val_seen/val_unseen/test/train_vocab），不覆盖 README.md 与 .gitattributes。本地 README.md 为 3,325 B、.gitattributes 为 32,148 B，与 manifest 的 3,137 B、2,653 B 不同；这两个辅助文件不是 split 注解，不影响版本结论。不能把本句表述为“整个 downloads/AerialVLN 目录与 HF 逐字节一致”。

[Observed] 三个变体集的 12 个 JSON 也逐个匹配各自 HF 文件树：LFS 文件用 SHA-256，非 LFS 文件用 git blob SHA-1。S train 为 `64a06ef2...`，Verified train 为 `cde8ff42...`，S-Verified train 为 `7cf45d18...`。完整值见 JSON 的 `file_integrity.files`。

[Observed] `manifest.json` 记录镜像 revision `07e42576f569d8e58d006ce1384734c5f34c6103`，同时记录官方来源为 `https://github.com/AirVLN/AirVLN` 与 Kaggle `shuboliu/aerialvln`。HF 直连超时，本轮用 `hf-mirror.com` 文件树与本地捕获文件树对齐；Kaggle 与官方 S3 未实时重拉。

### 1.2 字段、动作空间与 split 计数

[Observed] 本地四个原始文件的 episode 是原生 JSON 结构，不是 Python 字符串：

- `instruction` 是对象，键为 `instruction_text`；
- `goals` 是 `[{"position": [x, y, z]}]`；
- `actions` 是整数数组；
- `reference_path` 是 `[[x, y, z, roll, pitch, yaw], ...]`，yaw 为弧度；
- test 的 episode 只有 `episode_id, trajectory_id, scene_id, start_position, start_rotation, instruction`，没有 `goals/actions/reference_path`。

[Observed] 动作空间来自官方源码 `/root/rivermind-data/scratch_audit/nextgen/AirVLN/airsim_plugin/airsim_settings.py:17-25`：0 STOP，1 MOVE_FORWARD，2 TURN_LEFT，3 TURN_RIGHT，4 GO_UP，5 GO_DOWN，6 MOVE_LEFT，7 MOVE_RIGHT。步长定义在同文件 `:60-63`：前进 5，升降 2，左右 5，转向 15 度。原始 train 出现的 8/9 不在该枚举内。

[Observed] 四个 split 的 episode 数为 16,386 / 1,818 / 2,310 / 4,830，与 HF 文件树字节大小、以及论文 Table 3 的 Instr. 列一致，train 比论文 16,380 多 6。脚本输出见 `EVIDENCE/json/version_audit.json` 的 `basic.AerialVLN`。

### 1.3 test 的使用边界

[Observed] test 只用于聚合计数与字段存在性：4,830 episodes，2,321 个 unique `trajectory_id`，8 个 scene（6,7,9,13,15,18,21,24），302 个 unique start_position，4,830 个 unique instruction 哈希，instruction 长度均值 425.3 字符，最小 46，最大 3,320，空指令 0。test 没有 actions/goals/reference_path，因此不计算动作统计与 path 去重。

[Observed] 本报告和 JSON 没有导出 test 的 instruction 文本、逐样本动作或目标。`build_episode_cache.py` 对 test 只保存 `episode_id, trajectory_id, scene_id, start_position, instruction 长度, instruction 哈希`。所有 test 逐样本分析均被排除。

## 2. 四个版本的规模、split 与继承关系

### 2.1 规模表

[Observed] 数据来自 `EVIDENCE/scripts/version_audit_stats.py`，路径为 `EVIDENCE/json/version_audit.json` 的 `basic`。`paths` 指 unique (start_position, goal) 精确匹配数，对原始版本与 `unique reference_path hash` 相同；Verified 因 goal/path 被改写而不同，另列 reference_path 去重数。

| 版本 | split | episodes | unique traj | scenes | action steps | mean actions | paths | unique ref hash | mean words |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AerialVLN | train | 16,386 | 7,326 | 17 | 3,162,458 | 193.0 | 6,199 | 6,199 | 84.74 |
| AerialVLN | val_seen | 1,818 | 1,154 | 16 | 394,540 | 217.0 | 760 | 760 | 83.30 |
| AerialVLN | val_unseen | 2,310 | 942 | 8 | 515,381 | 223.1 | 916 | 916 | 80.16 |
| AerialVLN | test | 4,830 | 2,321 | 8 | 未发布 | 未发布 | 未验证 | 未验证 | 未统计 |
| AerialVLN-S | train | 10,113 | 4,406 | 12 | 1,171,047 | 115.8 | 3,840 | 3,840 | 82.18 |
| AerialVLN-S | val_seen | 333 | 320 | 8 | 32,699 | 98.2 | 319 | 319 | 78.01 |
| AerialVLN-S | val_unseen | 531 | 197 | 5 | 57,220 | 107.8 | 197 | 197 | 81.80 |
| AerialVLN-S | test | 770 | 336 | 5 | 未发布 | 未发布 | 未验证 | 未验证 | 未统计 |
| AerialVLN-Verified | train | 16,273 | 7,310 | 17 | 3,119,347 | 191.7 | 6,220 | 6,371 | 82.05 |
| AerialVLN-Verified | val_seen | 1,802 | 1,144 | 16 | 388,086 | 215.4 | 772 | 841 | 83.18 |
| AerialVLN-Verified | val_unseen | 2,306 | 942 | 8 | 513,417 | 222.6 | 916 | 921 | 80.20 |
| AerialVLN-Verified | test | 4,807 | 2,311 | 8 | 未发布 | 未发布 | 未验证 | 未验证 | 未统计 |
| AerialVLN-S-Verified | train | 10,064 | 4,395 | 12 | 1,157,437 | 115.0 | 3,863 | 3,987 | 78.15 |
| AerialVLN-S-Verified | val_seen | 332 | 319 | 8 | 32,460 | 97.8 | 319 | 319 | 77.84 |
| AerialVLN-S-Verified | val_unseen | 530 | 197 | 5 | 56,651 | 106.9 | 197 | 197 | 81.75 |
| AerialVLN-S-Verified | test | 766 | 333 | 5 | 未发布 | 未发布 | 未验证 | 未验证 | 未统计 |

[Observed] S 的 action steps 只有原始版本的 37.0%，每 episode 平均动作数从 193.0 降到 115.8。论文声称 S 的平均 path length 降低 51.5%，与动作步数降幅不是同一口径，不能互相替代。

### 2.2 场景与 split 结构

[Observed] 原始版本 train scenes：1,2,3,4,5,8,10,11,12,14,16,17,20,22,23,25,26；val_seen 去掉 scene 25，共 16 个，是 train 子集；val_unseen 与 test 都是 6,7,9,13,15,18,21,24，共 8 个，与 train 完全不相交。

[Observed] S 版本 train scenes：2,3,4,5,8,10,11,12,14,17,20,22；val_seen 为 2,3,5,8,10,12,14,17；val_unseen 与 test 都是 7,9,13,21,24。Verified 与各自基底场景集合相同。

[Observed] val_unseen 与 test 共享全部 scene：原始与 Verified 为 8/8，S 与 S-Verified 为 5/5。这意味着在 val_unseen 上做模型选择会接触 test 的场景外观，虽然 episode 与 path 不同。这个风险在 AGENT_CONTEXT 中未列出。

### 2.3 继承关系

[Observed] 四个版本的 episode_id 并集与交集：

| 关系 | 共享 episode_id | 仅左有 | 仅右有 |
|---|---:|---:|---:|
| AerialVLN & AerialVLN-S | 11,745 | 13,599 | 2 |
| AerialVLN & AerialVLN-Verified | 25,188 | 156 | 0 |
| AerialVLN-S & AerialVLN-S-Verified | 11,692 | 55 | 0 |
| AerialVLN & AerialVLN-S-Verified | 11,690 | 13,654 | 2 |
| AerialVLN-Verified & AerialVLN-S-Verified | 11,690 | 13,498 | 2 |

[Observed] AerialVLN-Verified 是原始版本的真子集，没有新增 ID；AerialVLN-S-Verified 是 S 的真子集，没有新增 ID，并保留 S 的 2 个新 ID。AerialVLN-S 与原始版本共享 11,745 个 ID，另有 2 个新 ID。

[Observed] 对共享 ID，S 与原始版本的 `scene_id/trajectory_id/start/goal/actions/reference_path` 精确相同；instruction 有 1 条不同。不同 ID 是 `3N8OEVH1F0OQ4Z3MHIOJBUGNAHUOOB`，原始 val_seen 写 `flys pass tree leaves`，S train 写 `fly pass tree leaves`，并多一个尾空格。AerialVLN-S 不是简单重命名，也不是简单子集。

[Observed] 官方性分层：AerialVLN 与 AerialVLN-S 在 ICCV 2023 论文与官方 AirVLN 仓库中有定义，官方脚本分别下载两套注解。AerialVLN-Verified 与 AerialVLN-S-Verified 来自 HF 用户 `LeonMiao` 的数据集 README，README 说明使用 ViRC-7B 与约 150 小时人工核验；这两个版本不是 ICCV 2023 官方发布物。

## 3. 论文 Table 3 的 “paths” 与 JSON `trajectory_id` 的差异

### 3.1 论文原文与数字

[Observed] 论文 `/root/rivermind-data/scratch_audit/nextgen/AerialVLN_ICCV2023.txt` 第 119-123 行称共有 8,446 条 flying paths，每条 path 配 3 条 AMT 指令；第 441 行称共收集 25,338 条 instruction。Table 3 位于第 630-663 行：AerialVLN 的 Scene/Path/Instr. 为 17/5,460/16,380、17/606/1,818、8/770/2,310、8/1,610/4,830；S 为 12/3,371/10,113、12/111/333、5/177/531、5/257/771。

### 3.2 复算：Path 列等于 Instr. 列除以 3

[Observed] 八个单元格全部满足 `Path × 3 = Instr.`，没有例外：

| split | 论文 Path | 论文 Instr. | `Path×3` | 本地 Instr. | 差 |
|---|---:|---:|---:|---:|---:|
| AerialVLN train | 5,460 | 16,380 | 16,380 | 16,386 | +6 |
| AerialVLN val_seen | 606 | 1,818 | 1,818 | 1,818 | 0 |
| AerialVLN val_unseen | 770 | 2,310 | 2,310 | 2,310 | 0 |
| AerialVLN test | 1,610 | 4,830 | 4,830 | 4,830 | 0 |
| AerialVLN-S train | 3,371 | 10,113 | 10,113 | 10,113 | 0 |
| AerialVLN-S val_seen | 111 | 333 | 333 | 333 | 0 |
| AerialVLN-S val_unseen | 177 | 531 | 531 | 531 | 0 |
| AerialVLN-S test | 257 | 771 | 771 | 770 | −1 |

[Observed] 因此 5,460 对应 `16,380/3`，3,371 对应 `10,113/3`，606、770、1,610、111、177、257 分别是各自 Instr. 除以 3。这排除了“5,460 是 `trajectory_id` 去重数”或“是 `reference_path` 去重数”的解释。

[Observed] 用 `reference_path` 去重与用 (start_position, goal) 去重结果完全相同：原始 6,199/760/916；S 3,840/319/197。`trajectory_id` 去重为 7,326/1,154/942 与 4,406/320/197。三套数都不是 5,460/606/770 或 3,371/111/177。

### 3.3 发布数据没有保持 3 指令/路径

[Observed] 按 (start_position, goal) 分组后的组大小分布：

| 版本/split | 1 条指令 | 2 条指令 | 3 条指令 | 4 条 | 5 条 |
|---|---:|---:|---:|---:|---:|
| AerialVLN train | 742 | 730 | 4,725 | 1 | 1 |
| AerialVLN val_seen | 224 | 14 | 522 | 0 | 0 |
| AerialVLN val_unseen | 120 | 198 | 598 | 0 | 0 |
| AerialVLN-S train | 358 | 694 | 2,786 | 1 | 1 |
| AerialVLN-S val_seen | 305 | 14 | 0 | 0 | 0 |
| AerialVLN-S val_unseen | 17 | 26 | 154 | 0 | 0 |

[Observed] S val_seen 的 333 条 instruction 分布在 319 个不同 (start, goal) 上，其中 305 个只有 1 条指令，14 个有 2 条，0 个有 3 条。论文 Table 3 却写 111 paths、333 instructions，说明 Path 列不可能是从发布 episode 的 path 字段或轨迹字段直接去重得到的。

[Inferred] Table 3 的 Path 数是数据生成阶段的“飞行段”计数，或直接按“每条路径 3 条指令”换算出的数；发布 JSON 丢失了能把这 25,344 条 episode 映射回 8,446 条原始飞行的字段。反例是单指令与双指令 path 的存在。

### 3.4 无法解释的部分

- [Observed] 论文正文写 25,338 条 instruction，Table 3 的 Instr. 列实际求和为 25,344，相差 6；本地 train 比 16,380 多 6，恰好解释这 6 条差异。这是论文内部不一致，不是本地损坏。
- [Observed] S test 本地 770 条，论文 Table 3 写 771 条；无法从本地文件恢复第 771 条。
- [Unverified] test 的 1,610 paths 无法复核，因为 test 不发布 goals/reference_path；本地只能看到 2,321 个 `trajectory_id` 与 302 个 unique start_position。
- [Unverified] 8,446 条原始飞行 path 的 path 级清单未在本地发布，无法把 25,344 条 episode 反查到原始飞行编号。

## 4. 异常样本与修复

### 4.1 非法动作 8/9

[Observed] 只有原始 train 出现非法动作，共 204 次：动作 8 出现 84 次，动作 9 出现 120 次；涉及 6/16,386 个 episode，占 0.037%。其他三个 split 的原始版本与全部 S/Verified split 均为 0。

[Observed] 6 个 episode 成两组，每组 3 条指令共享同一 start/goal/actions：

- `38V5ACM9HTL2IRBHUTIGR4HN7UCP0J`、`31PDM6H9HPNAISB6UOAPCA7L0QLPQ9`、`3P8AAD6WLQM1L3VLBTFKR8K5YDV8UK`：228 个动作，各含 4 个 8、2 个 9；
- `PA8YAFZGXT95SUIEUTOEW9HOHRC5Y6`、`4DAMLQFOREFQ6UEYUH5E3O1KTFQMC6`、`1ODRQ0HXHSLX7GZUR74MEW7UYHQNQV`：808 个动作，各含 24 个 8、38 个 9。

[Observed] Verified 保留这 6 个 episode_id，但动作序列被改写；三个 228 动作版本改为 226 个动作，三个 808 动作版本改为 570 个动作，非法动作计数降为 0。

### 4.2 仅 STOP 轨迹

[Observed] 原始 train 有 9/16,386 个 episode 的 actions 只有一个 0，占 0.055%。ID 为 `3F0BG9B9MYLVD7FP6JGF2ZSTHMK7Y1`、`3FE7TXL1LRLFI4RX9XIQTM8J6YRQ2C`、`3IGI0VL64GI8ME3AG3O6W5GIJB2ONG`、`3JNQLM5FTDK4R7BKHSAUC09QE3D2LE`、`3LS2AMNW5OOTPBG2WVGN0ZBM8B4QOG`、`3R2UR8A0IJEDY8HEI9BFU77F3QOXO3`、`3RKNTXVS3VWXY2Z3OF4SW1QCM094AZ`、`3T111IHZ5NOQUPRW7LM58ZQ27AI9R6`、`3WYGZ5XF35DMC0A0Q7DZOI9E46IKS4`。

[Observed] AerialVLN-S train 保留其中 6 个：`3WYGZ5XF...`、`3T111IHZ...`、`3F0BG9B9...`、`3JNQLM5F...`、`3R2UR8A0...`、`3LS2AMNW...`。其余 split 为 0。Verified 与 S-Verified 对上述 ID 全部删除，stop-only 计数为 0。

### 4.3 最后动作非 STOP、空动作、空指令

[Observed] 四个版本的全部非 test split 中，最后动作非 STOP 的 episode 为 0；空 actions 的 episode 为 0；空 instruction 的 episode 为 0。test 的空 instruction 计数为 0。

[Observed] 原始 train 的 instruction 字符长度最大 41,778，词数最大 7,380；Verified train 最大 4,220 字符、832 词。超过 2,000 字符的 instruction：原始 train 49 条、原始 val_seen 6 条、原始 val_unseen 6 条；S train 23 条；Verified train 32 条；S-Verified train 11 条。

### 4.4 重复 episode 与重复指令

[Observed] episode_id 在任一 split 内重复数为 0；跨 split 的 episode_id 交集为 0。按 (trajectory_id, scene, start, goal, actions, instruction) 计算的完全重复记录为 0。

[Observed] 原始 train 有 1 对重复 instruction：`31T4R4OBO1EIA4EKARYQ580AAKBC7B` 与 `36NEMU28XOBA95RCVO0G0K43XPTWMK`，同为 15,284 字符的离题文本，但 `trajectory_id` 不同。两条都在 Verified 中被删除。

[Observed] Verified train 在改写后新产生 1 对重复 instruction：`33FBRBDW6XXMAIJ3KWQWJ8W5QMT8CB` 与 `33PPO7FEC4DP4G1UTEXYG381EIBIDU`，文本为 83 字符的 `navigate the drone over the buildings / homes...`。S-Verified train 没有重复 instruction。

[Observed] 原始 train 有 12 条离题垃圾 instruction，均以 `heres been a lot of discussion...` 开头并提到 `telephoto lens`，长度 6,062 到 41,778 字符；12 条全部被 Verified 删除。S train 同样包含这 12 条，S-Verified 也全部删除。

### 4.5 scene 泄漏与 split 重叠

[Observed] scene 级：

| 检查 | AerialVLN | AerialVLN-S | Verified | S-Verified |
|---|---:|---:|---:|---:|
| train 与 val_unseen 共享 scene | 0 | 0 | 0 | 0 |
| train 与 test 共享 scene | 0 | 0 | 0 | 0 |
| val_seen 是 train scene 子集 | 是 | 是 | 是 | 是 |
| val_unseen 与 test 共享 scene | 8/8 | 5/5 | 8/8 | 5/5 |

[Observed] episode_id 级 split 重叠为 0。`trajectory_id` 级重叠只有 S 与 S-Verified 的 train & val_seen：293 个共享 trajectory_id，其余版本与其他 split 对为 0。S 的这 293 个 trajectory_id 对应的 (start, goal) 路径完全相同。示例：trajectory_id `3INZSNUD98OT7VBYZHMJEREAW239DN` 同时出现在 S train 的 `3A4TN5196TGF3TKWN0K2WLP4HDACHP` 与 S val_seen 的 `3GU1KF0O4RZO65QESDWCUALDLI8PBM`，两条 start/goal 完全相同，instruction 不同。

[Observed] path 级 train & val_seen 重叠：原始 232 个 unique path，对应 241/1,818 个 val_seen episode（13.3%）；S 308/319 个 unique path（96.6%），对应 321/333 个 val_seen episode（96.4%）；Verified 226 个 path，235/1,802 个 episode（13.0%）；S-Verified 306 个 path，318/332 个 episode（95.8%）。

[Inferred] S 的 val_seen 几乎是 S train 路径的另一种指令表述。把它当作独立的 seen 验证集会高估泛化，路径级泄漏比原始版本严重得多。

### 4.6 Verified 的修复类型与数量

[Observed] 删除：AerialVLN-Verified 相对原始删除 train 113、val_seen 16、val_unseen 4、test 23；S-Verified 相对 S 删除 train 49、val_seen 1、val_unseen 1、test 4。被删除的 train 113 条中，9 条是 STOP-only，12 条是离题垃圾指令；其余 92 条从 actions 看不含 8/9、不是空动作、不是 STOP-only，删除原因无法只靠本地注解复核。

[Observed] 指令改写（按共享 ID 比较）：

| 版本/split | instruction 改动 | 仅标点/大小写/空白 | 词或语法改动 | 未改 |
|---|---:|---:|---:|---:|
| Verified train | 13,106 | 1,596 | 11,510 | 3,167 |
| Verified val_seen | 1,534 | 86 | 1,448 | 268 |
| Verified val_unseen | 1,822 | 223 | 1,599 | 484 |
| S-Verified train | 8,044 | 1,072 | 6,972 | 2,020 |
| S-Verified val_seen | 248 | 34 | 214 | 84 |
| S-Verified val_unseen | 421 | 68 | 353 | 109 |

[Observed] 典型修改模式按共享 ID 的 episode 计数：`youre` 253→71、`dont` 33→1、`cant` 12→7、`walk way` 11→0、`foreword` 25→0、`froward` 7→0、连续两个句点 417→0（Verified train）。示例：`he left` 改为 `the left`，`90 degree` 改为 `90 degrees`，`chek` 类拼写修正，插入逗号与句号。修改并不彻底，`youre` 与 `cant` 仍有残留。

[Observed] 动作改写：Verified train 6,913 条，其中 5,971 条长度改变、942 条等长替换；最后动作在 6,913 条中全部保持为 0，首动作保持 6,727 条，186 条首动作改变。Verified val_seen 954 条，val_unseen 1,073 条，均保持最后动作。S-Verified train 4,454 条，首动作保持 4,310 条，最后动作全部保持。

[Observed] goal 与 reference_path：Verified 的 start_position 与原始逐位相同（0 条改变）。goal 距离改变超过 1 mm 的：train 368、val_seen 66、val_unseen 54；超过 1 m 的同样是 368/66/54，最大位移 14.19 m、21.89 m、9.91 m。S-Verified 超过 1 m 的为 314/12/2。reference_path 在 action 未改的 episode 上只有浮点序列化噪声，最大差小于 1e-6；在 action 改写的 6,913 条上发生语义变化。

[Inferred] Verified 的 README 声称保持起点与终点动作以及 UAV 位姿一致；本地观察显示 start 位姿一致，最后动作一致，但 368 条 train episode 的 goal 位移超过 1 m，且首动作有 186 条改变。因此“终点位姿保持一致”不能按字面成立，NE 与成功判定必须使用 Verified 自己的 goal，不能沿用原始 goal。

## 5. AerialVLN-S 的 episode 级重排与 test 泄漏

### 5.1 重排矩阵

[Observed] 按 episode_id 追溯每个 S episode 来自原始哪个 split：

| S split | 来自原始 train | 原始 val_seen | 原始 val_unseen | 原始 test | S-only | 合计 |
|---|---:|---:|---:|---:|---:|---:|
| S train | 9,941 | 172 | 0 | 0 | 0 | 10,113 |
| S val_seen | 327 | 6 | 0 | 0 | 0 | 333 |
| S val_unseen | 0 | 0 | 176 | 354 | 1 | 531 |
| S test | 0 | 0 | 217 | 552 | 1 | 770 |

[Observed] S 的 2 个新 ID 为 `3QJOXOW4XSPGS55LAO6AEEX3SKUME0`（S val_unseen，scene 24，24 个动作）与 `39N5ACM9HNL5ICBHUTIG34QN7DCP9J`（S test，scene 21）。两者都被 S-Verified 保留。

[Observed] S 与原始共享 ID 的字段逐项相同：train 9,941/9,941、val_seen 6/6、val_unseen 176/176 的 instruction 完全一致；跨 split 的 172 条 val_seen→train 中有 1 条 instruction 差一个字符；scene_id、trajectory_id、start、goal、actions、reference_path 在共享 ID 上全部一致。

### 5.2 S 不是简单子集

[Observed] S 不是原始四 split 的子集，原因有三：第一，S val_seen 的 327 条来自原始 train，S train 的 172 条来自原始 val_seen，方向与原始 split 相反；第二，S val_unseen 的 354 条来自原始 test，S test 的 552 条来自原始 test；第三，另有 2 个新 ID。S 是“按场景与路径长度重新划分的独立 benchmark”，不是原始数据的筛选副本。

### 5.3 test 泄漏事实与风险

[Observed] S val_unseen 含 354 条原始 test episode，占该 split 的 66.7%，并且这些 episode 在 S val_unseen 中带 actions/goals/reference_path 标签。示例：`37XITHEIS57SSNYZJ5WWAPRA727RCZ` 的 episode_id 属于原始 test，但在 S val_unseen 中带有 160 个 actions 与 goal 标签。S test 含 552 条原始 test（71.7%）、217 条原始 val_unseen（28.2%）和 1 条新 ID。S-Verified 的 val_unseen 仍含 353 条原始 test，S-Verified test 含 548 条原始 test 与 217 条原始 val_unseen。

[Inferred] 风险有三层。第一，若用 S val_unseen 做早停或模型选择，再评原始 test，等于用 test 标签调参。第二，若用 S test 做最终评估，结果不能与原始 test 对齐，因为 S test 混入了原始 val_unseen。第三，若用原始 test 预训练或做语言先验，再评 S val_unseen，会直接污染 S 的验证集。跨版本实验必须按 episode_id 显式排除这些交集。

## 6. 跨版本兼容性

### 6.1 episode_id 能否跨版本关联

[Observed] 可以，但只对共享 ID 有效。原始↔S 共享 11,745；原始↔Verified 共享 25,188；S↔S-Verified 共享 11,692；原始↔S-Verified 共享 11,690。S 的 2 个新 ID 不在原始版本；Verified 与 S-Verified 没有新增 ID。用 episode_id 做 join 是可行的，但 join 后必须同时携带来源 split，不能假设编号相同的 episode 属于同一 benchmark split。

### 6.2 instruction 与 actions 能否逐字对齐

[Observed] S 与原始版本在共享 ID 上基本逐字一致，只有 1 条 instruction 差一个字符；actions、goals、reference_path、scene_id、trajectory_id 逐位一致。Verified 与原始版本、S-Verified 与 S 版本不能逐字对齐：Verified train 13,106 条 instruction 改变、6,913 条 actions 改变；S-Verified train 8,044 条 instruction 改变、4,454 条 actions 改变。

[Observed] Verified 的 actions 改写保持最后动作 0，起点位置不变；goal 与 reference_path 在动作改写 episode 上被同步改写。跨版本比较 NE/SR 时必须使用对应版本的 goals 与 reference_path，不能把 Verified 的预测轨迹用原始 goal 评分。

### 6.3 能否把一版训练集与另一版验证集混用

[Observed] 技术上可以按 episode_id 对齐，但存在三类不可忽略的问题：

1. 划分语义不同。S val_seen 的 327 条来自原始 train，S val_unseen 的 354 条来自原始 test，S test 的 217 条来自原始 val_unseen。直接把 S 的 split 名称与原始 split 名称互换会改变 seen/unseen 的含义。
2. 路径泄漏不同。S val_seen 有 96.4% 的 episode 与 S train 共享路径；原始 val_seen 为 13.3%。用原始 train 训练、S val_seen 调参，会得到偏乐观的 seen 结果。
3. 标签版本不同。Verified 的 instruction/actions/goals 与原始不一致，训练与验证若来自不同标签版本，语言条件与动作监督会发生漂移。

[Inferred] 可行的组合只有两类。第一，同一标签版本内部使用，例如原始 train 训练、原始 val_seen/val_unseen 验证。第二，明确做跨版本迁移实验时，按 episode_id 排除跨 benchmark 交集，并在报告中声明标签版本。不能用 S val_unseen 选择模型后评原始 test，也不能用原始 val_unseen 训练后评 S test。

### 6.4 官方 simulator 是否通用

[Observed] 官方 AirVLN 仓库同时提供两套数据下载脚本：`scripts/download_dataset_aerialvln.sh:1-4` 与 `scripts/download_dataset_aerialvln-s.sh:1-4`，分别指向 `dataset/aerialvln/` 与 `dataset/aerialvln-s/`。动作空间与步长由同一 `airsim_settings.py` 定义。四个版本保留 scene_id 与 start_position，Verified 只改 goal/reference_path/instruction/actions，不改 scene_id 与 start。

[Observed] 本地 `/root/rivermind-data/uav_rgb/downloads/AerialVLN/` 下有 25 个 `env_*` 目录，覆盖 25 个场景。S 的 train/val_unseen scene 集合都落在这 25 个场景内。

[Inferred] 同一套官方 simulator 可以加载四个版本的场景与起点，动作执行接口通用。Verified 的 goal 改动意味着成功判定与 NE 必须读取 Verified 的 goals；若用原始 goal 评分，会得到错误的 NE。这个兼容性结论只基于注解与源码，未在 simulator 中逐 episode 跑通。

### 6.5 官方评估口径

[Observed] 论文第 671-682 行定义 SR 为 agent stop 后距 destination 小于 20 m，OSR 为轨迹任一点距目标小于 20 m，NE 为 stop 位置到目标的距离，SDTW 为按归一化 DTW 加权的成功率。test 的 goal 不发布，官方通过评测服务器给分。

[Inferred] 四个版本共享这套指标定义，但 Verified 改写了 goal 与 reference_path，必须用该版本自己的目标位置重算 NE/SR/OSR/SDTW。把 Verified 的预测轨迹用原始 goal 评分，或反过来，都会改变分母与成功集合。

## 7. 版本选择建议

### 7.1 公开 benchmark 复现

[Observed] AeroAct 的 README 第 63-67 行明确使用 `aerialvln-s` 数据目录与 `train_merged_triple.json` 等 S 派生文件；AeroAct 是当前可比性较强的近期工作。论文 Table 3 的 S 数字与本地 S 的 instruction 数完全一致（train 10,113、val_seen 333、val_unseen 531），test 差 1。

[Inferred] 复现公开数字应使用官方 AerialVLN-S，而不是 Verified。S 的路径更短、动作更少，训练与评测成本低，且与 AeroAct 等近期论文的 split 对齐。需要同时声明两个限制：S val_unseen 含原始 test 标签；S val_seen 与 S train 的路径重叠为 episode 级 96.4%、path 级 96.6%。若复现 ICCV 2023 的长路径基线，则使用原始 AerialVLN，并接受论文 Path 列不可由发布 JSON 复算的事实。

[Inferred] Verified 不适合作为公开 benchmark 复现的首选，因为 instruction、actions、goals 都被改写，已发表模型的训练分布与评测目标不一致；本地也没有找到基于 Verified 的已发表基线。

### 7.2 实际无人机训练

[Observed] 原始 train 含 204 个非法动作、6 个受影响 episode、9 个 STOP-only、12 条离题垃圾指令、1 对重复指令。对行为克隆而言，8/9 是动作空间外标签，STOP-only 与离题指令是无效监督。S train 没有 8/9，但保留 6 个 STOP-only 与 12 条离题指令。

[Observed] Verified 两版把非法动作、STOP-only、离题垃圾指令全部清除；instruction 做标点、拼写、语法修正；actions 只改中间段并保持最后 STOP。代价是 368/16,273 条 train goal 位移超过 1 m，reference_path 在 6,913 条上被改写，且这些改动没有本地 simulator 复核。

[Inferred] 实际无人机训练优先选 AerialVLN-Verified；算力受限时选 AerialVLN-S-Verified。训练前应在官方 simulator 中抽查修正后的 goal 与轨迹，尤其是 368 条 goal 位移超过 1 m 的 train episode。若要求与公开标签严格一致，则用原始 AerialVLN 并显式过滤 6 个非法动作 episode、9 个 STOP-only、12 条垃圾指令，保留原始 goal 与 actions。

### 7.3 取舍表

| 维度 | AerialVLN | AerialVLN-S | AerialVLN-Verified | AerialVLN-S-Verified |
|---|---|---|---|---|
| 规模 | 最大，25,344 | 11,747 | 25,188 | 11,692 |
| 平均动作数 train | 193.0 | 115.8 | 191.7 | 115.0 |
| 非法动作 8/9 | 204 次/6 ep | 0 | 0 | 0 |
| STOP-only | 9 | 6 | 0 | 0 |
| 离题垃圾指令 | 12 | 12 | 0 | 0 |
| 标签可信度 | 原始，含已知噪声 | 原始，含已知噪声 | 清洗后，goal/path 改动大 | 清洗后，goal/path 改动大 |
| 与近期论文可比 | ICCV 2023 基线 | AeroAct 等 | 未验证 | 未验证 |
| test 标签泄漏 | test 本身无标签 | val_unseen 含 354 条 test | test 仍无标签 | val_unseen 含 353 条 test |
| 建议 | 长路径复现 | benchmark 复现首选 | 实际训练首选 | 算力受限训练 |

[Inferred] 单一选择时，公开 benchmark 用 AerialVLN-S，实际训练用 AerialVLN-Verified；不要在同一个表格里混合两者的 SR/NE，因为 goals、instructions、actions 与 split 都不同。

## 8. 机器可读证据

[Observed] `EVIDENCE/json/version_audit.json` 顶层键：`basic`、`scene_leakage`、`split_overlap`、`s_remap`、`verified_vs_base`、`anomaly_fix_summary`、`anomaly_details`、`path_hypotheses`、`paper_path_identity`、`path_overlap`、`episode_id_coverage`、`verified_deep_checks`、`file_integrity`。内容包括每版本每 split 的 counts、action vocab、异常计数与示例 ID、SHA-256/git blob、path 去重计数、S 重排矩阵、episode_id 交集矩阵。

[Observed] `EVIDENCE/json/verified_deep_checks.json` 保存 Verified 深查：goal 位移分布、reference_path 差异分类、instruction 改动分类与示例、action 改动特征、被删除 episode 的异常画像。

[Observed] 复现命令：

```bash
cd /root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation
python3 -I EVIDENCE/scripts/build_episode_cache.py
python3 -I EVIDENCE/scripts/verified_deep_checks.py
python3 -I EVIDENCE/scripts/version_audit_stats.py
python3 -I EVIDENCE/scripts/add_file_integrity.py
```

[Observed] 所有脚本以 `python3 -I` 运行，读取绝对路径；episode 缓存写到 `/tmp/aerialvln_audit/episode_cache.pkl`，不改动原始数据。

## 9. 与 AGENT_CONTEXT 的差异与未解决问题

### 9.1 复核一致的部分

[Observed] AGENT_CONTEXT 的以下数字与本次脚本一致：四 split 的 episodes、unique trajectory_id、scenes、action steps；S 的全部重排矩阵；204 个非法动作；9 个原始 train STOP-only 与 6 个 S train STOP-only；Verified 的 13,106/6,913、1,534/954、1,822/1,073 改动量；S-Verified 的 8,044/4,454 改动量；S test 论文 771 与本地 770 的差异。

### 9.2 不一致或需要修正的部分

1. [Observed] AGENT_CONTEXT 第 27 行称 `instruction` 是 Python dict 的字符串形式、`goals` 是 list 字符串、`actions` 是整数 list 字符串。本地与 HF 文件实际是原生 JSON 对象/数组。若官方 S3 原版使用字符串编码，本地镜像已把它重写为等价 JSON；实时 S3 未验证。
2. [Observed] AGENT_CONTEXT 第 34 行说 path 差异需用 `reference_path` 去重复核。本次复算得到 6,199/760/916，仍然不是 5,460/606/770；`reference_path` 去重与 start/goal 去重完全相同。Table 3 的 Path 列是 `Instr./3`，不是发布 episode 的轨迹去重。
3. [Observed] AGENT_CONTEXT 第 55 行称 S train 的 9,941/9,941 instruction 全同。按来源拆分后，原始 train 来源的 9,941 条全同；原始 val_seen 来源的 172 条中有 1 条差一个字符（`flys` 对 `fly`，尾空格不同）。原句对共享 ID 整体不成立。
4. [Observed] AGENT_CONTEXT 未列出 val_unseen 与 test 共享全部 scene（8/8 或 5/5），也未列出 S val_seen 与 S train 的路径重叠（episode 级 96.4%，path 级 96.6%）。这两项会直接影响验证协议。
5. [Observed] AGENT_CONTEXT 未列出 Verified 的 goal 位移超过 1 m 的 episode 数（train 368、val_seen 66、val_unseen 54），也未列出 S-Verified 的 314/12/2。这会改变 NE 与成功判定的语义。

### 9.3 未验证事项

- [Unverified] 实时 Kaggle 与官方 S3 的字节一致性。HF 直连超时，本轮用 `hf-mirror.com` 文件树；哈希对齐对象是本地捕获的 HF 文件树与镜像文件树。
- [Unverified] Verified 的 150 小时人工核验与 ViRC-7B 采样过程。只验证了文件与标注差异，没有验证生成过程。
- [Unverified] 被删除的 92 条 train episode（113 减去 9 条 STOP-only 与 12 条垃圾指令）的具体删除原因。本地看不到碰撞检测与 takeoff 失败日志。
- [Unverified] Verified 修正后的轨迹在官方 simulator 中是否可执行、是否更接近真实成功。未跑 simulator。
- [Unverified] S 的 2 个新 episode 是否来自合法的新飞行、是否与其他 episode 重复。只有 ID、scene、start、actions 元数据。
- [Unverified] test 的 1,610 paths 与 S test 的 257 paths，因为 test 无 goals/reference_path。
- [Unverified] 官方 S3 原版是否与 HF 镜像字段编码一致；本地只能确认 HF 镜像内部一致。
