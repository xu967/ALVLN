# 2026-12-08 05:17 — E11b：E10b 单臂补训、评测流水线单臂失败隔离与三臂闭环评测

## 结论

`E11` 在 `03:27` 因 E10b 三臂并行 OOM 失败；本轮以 `UAVRGB_DIRECT_PG_JOBS=1` 单臂补训 E10b，并修复 `tools/eval_direct_vln_suite.py` 的单子任务失败中止问题，随后对 `E10a / E10b / E10c` 跑 7 基准 + 四重反事实闭环。**结论：三臂都没有可用的闭环 SR；最高 `val_unseen_apt` 1/15，`unseen_3apts` 全 0，`pairs_20` 最高 2/40；OSR 明显高于 SR、失败主因是碰撞（E10b `val` OSR 46.7% 但 CR 86.7%；E10c CR 86.7–100%）；`pair-both` 全 0，两两 McNemar 全部 `p=1.0`。** 完整表与归因见 `docs/results.md` 的 2026-12-08 E11b 一节。

## 做了什么

1. **E10b 单臂补训**（不重训 E10a/E10c）：
   - `exp-direct-vln-e11-20261208/ablation` 已存在且 `ablation_summary.json` 不存在，`run_parallel_ablation` 允许原地补臂；E10b 目录此前只有 `train.log`，无 `best.pt`，不会撞 protected 文件。
   - 命令：`UAVRGB_DIRECT_PG_JOBS=1 CUDA_VISIBLE_DEVICES=GPU-b6779aa8-... PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` + `proto/train_direct_vln.py --mode parallel_ablation --arms E10b_clip448_dualstream_v2 ...`。
   - 进程：PID 11978 / PGID 11978，日志 `e10b_retrain.log`，`run.pid` 已落盘。实测 PG 热身 4000 步 `605.4 s`，单臂峰值显存约 `10.6 GiB`。
2. **评测流水线单臂失败隔离**：
   - `tools/eval_direct_vln_suite.py` 新增 `_run_single_eval_job_safe`，单 job 异常转为 `failures` 记录，`ThreadPoolExecutor.map` 不再在首个异常处取消剩余 job；summary 增加 `failures`，`DONE` 的 rc 反映是否有失败。
   - 新增 `tools/test_eval_direct_vln_suite.py` 两项单测（失败被捕获、成功透传），`python3 tools/test_eval_direct_vln_suite.py` → `Ran 2 tests ... OK`。
3. **三臂 7 基准 + 四重反事实闭环**（`correct` 主表；`E10b/E10c` 另跑 `cf_zero_val/fresh`、`cf_swap_val/fresh`、`cf_blind_val/fresh`；`E10a` 的反事实由 suite 设计只覆盖最后两臂，见“没做什么”）。
   - 口径：`collision_model=v2`、`level_horizon=True`、`arc_turn=True`、`workers=6`。
   - 输出：`exp-direct-vln-e11-20261208/closedloop/closed_loop_summary.json`（含 `results`、`failures`、`pairwise_mcnemar`、`same_start_pairs_score_table`）。
4. **外部工作调研**：新增 `docs/experiments/2026-12-08-external-uav-vln-survey.md`（高飞团队 VLN-AR/VLA-AN/CrossFly、OpenFly、AerialVLN、CityNav、OpenUAV、UAV-Flow、AirNav），并记录本项目 2026-11-14/16 OpenFly v2 语言版未超纯 RGB 版的历史。
5. **方向决议**：新增 `docs/PLAN_2026-12-08_hierarchical_grounder.md`（分层 Grounder + 46K 控制器、E12/E13/E14 门禁、视频计划）；E11b 闭环后把 E12 细化为“E10b 高层 + 46K 控制器（E12a）→ 到达头（E12b）→ VLM grounder 对照（E12c）”。
6. **成功视频重跑**：E11b 的 9 条成功集都因 `--videos` 只看每个场景前 N 集而没有录像；已用 `E10a` 同一 checkpoint/seed 重跑 `val_unseen_apt` 15 集并全部录像（`tmp/video-e10a-val-20261208`），目标成功集 `tr_14/15`（NE 0.76 m、SPL 0.92）已生成 `views.mp4`：**1280×720、10 fps、175 帧（约 17.5 s）、1.5 MB**，重跑结果 `SUCCESS stop 0.76 m`。

## 没做什么（及原因）

1. **未补 E10a 的 zero/swap/blind 反事实**：`eval_direct_vln_suite.py` 的 `_append_counterfactual_jobs` 只对 `arm_names[-2:]` 生效（E10b/E10c）。E10a 是清洗对照臂，本轮先保留其 correct 主表；若需四联，需单独 `--arms E10a --benchmarks val_unseen_apt,fresh_unseen_routes` 再跑一遍（约 6 个 job）。
2. **未跑 3 种子 / 未扩到 60 集主比较**：本轮是 pilot（单种子；val 15、fresh 15、sage 13、pairs 12/40、unseen 21）。按 `EVAL_STANDARD` §5.6，n<20 只作 pilot，正式主比较需 3 种子 × ≥20 独立几何。原因：先把三臂闭环失败模式定位清楚，再决定是否值得花 3 倍机时。
3. **未触碰 `final` 封存集**（各场地 `train` 第 71 条之后）、`sage3d_840818`、`AerialVLN/test.json`、`t5-full-1155/test/`；未读取或评测任何封存航线。
4. **未改 `direct_vln.py` / `pose_graph_data.py` / 训练超参**：E10b 补训与 E10a/E10c 使用同一工作树、同一 `PARALLEL_LOCKED_ARGS`；补训后不再改模型文件，避免 `strict` 加载键不匹配。
5. **未做 Git 提交/推送**：按 `CLAUDE.md` 与 `ENGINEERING_RULES.md` §15，只在用户明确说“提交/推送”时动 Git。
6. **未做真机飞行**：全部结果来自 3DGS 渲染 + CF-SITL 固件在环；无物理无人机连接。
7. **未在本会话内重跑 E10b 三臂并行**：三臂各 10.1–10.6 GiB 超过 31.48 GiB 可用显存，根因是全长轨迹反传峰值高于 2 步冒烟；单臂是安全选择。

## 待确认

1. E11b 闭环结果已落盘（`closed_loop_summary.json`，`DONE rc=0 failed=0 @ 06:03:12`）：三臂 SR 最高 6.7%（`val` 1/15），`unseen_3apts` 全 0，`pairs_20` 最高 2/40；`pair-both` 全 0；两两 McNemar 全部 `p=1.0`。详见 `docs/results.md`。
2. 是否按 `PLAN_2026-12-08_hierarchical_grounder.md` 启动 E12：优先把 **E10b 高层子目标（OSR 46.7% 最高）** 接到 46K 控制器，恢复 `clear_gate/yaw_hysteresis` 安全门控，并补到达头；先跑 `val_unseen_apt`/`fresh` 的 15 集 pilot。
3. 视频选型：已用 E10a 同一 checkpoint/seed 重跑 `val_unseen_apt` 15 集并全部录像（`tmp/video-e10a-val-20261208`），目标成功集 `tr_14/15`（NE 0.76 m、SPL 0.92）；E8b `ti_0_0` 作为历史备选（有 839992 位姿图泄漏口径）。

## 验证到哪一步（真实命令与输出）

| 项 | 命令 | 结果 |
| --- | --- | --- |
| E10b 补训存活 | `ps -o pid,pgid,etime,cmd -p 11978` | 存活；PG 热身 `4000/4000 @ 605.4s`；峰值显存约 `10.6 GiB` |
| E10b 训练完成 | `ablation/E10b.../DONE` | `rc=0 finished_at=2026-12-08T05:39:20+08:00`；best epoch 9，动作 acc 0.444 / macro-F1 0.281 / 子目标 0.835 / STOP AUC 0.801 / episode 0/13 |
| 评测单测 | `.venv-tools/bin/python tools/test_eval_direct_vln_suite.py` | `Ran 2 tests ... OK` |
| 三臂闭环 | `run_eval.sh`（6 workers，7 benchmarks + cf） | `DONE rc=0 failed=0 @ 2026-12-08T06:03:12`，墙钟 `1408.15 s`；33/33 子任务完成；汇总 `closed_loop_summary.json` |
| 外部调研 | WebSearch/WebFetch，两个 subagent | 见 `docs/experiments/2026-12-08-external-uav-vln-survey.md` |

## 风险与遗留

1. **单种子小样本**：E11b 的所有 SR 差异只能作 pilot；1 集跳变即 ±6.7 pp（15 集），不能据此下最终结论。
2. **闭环主因是碰撞，不是“没到”**：`E10b` 在 `val` 上 OSR 46.7% 但 SR 6.7%、CR 86.7%（14/15 碰撞）；`E10c` OSR 40.0%、SR 6.7%、CR 86.7–100%；`E10a` OSR 26.7%、CR 40.0%，另有 2 提前停 + 2 飞过未停。**“OSR 高、SR 低”说明高层常能靠近目标，底层避障/停机才是瓶颈；E12 应优先把高层接到 46K 控制器并恢复安全门控，而不是继续重训动作头。**
3. **语言条件化仍无闭环证据**：`pair-both` 全 0，`pairs_20` 正确指令 1–2/40、换指令后仍停在原目标 0–1/40，McNemar `p=1.0`；`E10c` 空指令/全黑时 13–14/15 原地摆头（不前进），`E10b` 空指令 OSR 20.0% 但 SR 0。语言确实改变行为，但没有证明“按指令选对目标并安全到达”。
4. **E10b 补训与 E10a/E10c 不同时**：E10b 的 PG 热身/训练时间与三臂并行时不同，但超参锁定；显存/时间不可横向比较。
5. **磁盘**：本轮不新增大量视频（`pairs_20` 无视频；其他 benchmark 每个场景前 N 集录像）；数据盘约 38 GiB 可用，评测后需复核。
6. **`cf_swap_val/fresh` 只有 n=1**：SAGE 场景没有同起点异目标对，swap 反事实在 `val/fresh` 上不可用；语言因果要看 `same_start_pairs`/`pairs_20`，不要引用这两行。
