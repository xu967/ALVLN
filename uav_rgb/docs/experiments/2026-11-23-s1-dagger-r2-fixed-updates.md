# S1 DAgger R2 fixed-update diagnostic

Date: 2026-11-23  
Status: R2 training and closed-loop diagnostics completed; stage-1 gate remains closed

## Question

The cleanaug dropout-0 student collapsed to turn-only behavior on the two frozen routes. This single diagnostic tests whether adding the R2 learner-state visits changes that behavior while keeping the prior training recipe and total optimizer updates fixed. It does not pass the stage-1 control gate or count as a formal result.

## Data

The package contains 75 teacher train episodes and 45 R1 DAgger episodes from the existing three train scenes, 45 R2 DAgger episodes from the same scenes, and the same 15 teacher validation episodes from `sage3d_839992`.

- R0 teacher source: `/root/rivermind-data/uav_rgb/exp-full_1019-1117-0828/s1_direct/{collect_train,collect_val}`.
- R1 DAgger source: `/root/rivermind-data/uav_rgb/exp-vln-3dgs-g3-1117-1817/s1_direct/collect_dagger`.
- R2 DAgger source: `/root/rivermind-data/uav_rgb/exp-s1-dagger-r2-cleanaug-20261123/collect_r2`.
- Package: `/root/rivermind-data/uav_rgb/exp-s1-dagger-r2-cleanaug-20261123/ds_dagger_r2`.
- Preprocessing: `--drop-collision --cond vln-nav --vln-bearing-source direct --vln-search-dropout 0.45`.
- Samples: 16,065 train, 915 validation, 0 test. The packer removed 38 collision steps.
- `dataset.uavr` SHA256: `08ca281ceb00ef618f38fe85cdf643aab66c6aa1ac97978fdc347c5e2b2a7358`.
- `dataset.aux` SHA256: `01c45f1569012ff74b1e3b9dedd58bd1884ed234cf951fe7d81a6bf75989a564`.

The test split remains empty. Closed-loop test scenes are used only for the pre-existing two-route development regression.

## Fixed training configuration

The only intended experiment change from the cleanaug dropout-0 baseline is adding the R2 episodes to the training data. Fixed settings are seed `20261117`, 25 epoch capacity, exactly 8,375 optimizer updates, batch 32, learning rate 0.001 with cosine schedule, two-frame RGB, VLN navigation conditions, previous-action dropout 0, independent STOP head, depth auxiliary loss 1.5, `photo,flip`, weight decay 0.0001, class weights `1.0,0.75,1.35,1.35`, collision filtering, and best dev macro-F1 checkpoint selection.

Command:

```bash
CUDA_VISIBLE_DEVICES=0 ./build/check/uavrgb_train --data /root/rivermind-data/uav_rgb/exp-s1-dagger-r2-cleanaug-20261123/ds_dagger_r2/dataset.uavr --out /root/rivermind-data/uav_rgb/exp-s1-dagger-r2-cleanaug-20261123/train_r2/model --epochs 25 --max-updates 8375 --batch 32 --lr 0.001 --seed 20261117 --two-frame --vln-nav --prev-action-dropout 0 --stop-head --depth-aux --aux-lambda 1.5 --augment photo,flip --weight-decay 0.0001 --class-weights 1.0,0.75,1.35,1.35 --cosine-lr --drop-collision --cuda-blocking-sync
```

The larger dataset has 503 batches per full epoch. The fixed total-step schedule preserves 8,375 optimizer updates and the corresponding cosine horizon from the paired experiment.

Training completed with `train_rc=0`. The metrics contain exactly 8,375 train steps, all with `total_steps=8375`. Best dev macro-F1/balanced accuracy was `0.645596/0.650809` at step 503, below the cleanaug dropout-0 baseline `0.671536/0.676000` at step 1,005. Best checkpoint SHA256 is `11e67512be11e7d97c8f19fc5110b3470b7a8ff56ef6a06f69f737216e5bb719`.

Same-validation confusion shows SAFE recall `14/14` in both runs and FORWARD `520/648` vs `523/648`; LEFT `51/134` vs `56/134`; RIGHT `50/119` vs `57/119` (R2 vs baseline). LEFT-to-RIGHT errors increased from 16 to 22 and RIGHT-to-LEFT from 14 to 23. This is one seed and does not establish a causal effect.

## Paired follow-up

The corrected evaluation used direct bearing, explicit STOP, 0.5-second action hold, and seed 0. It selected all 10 eligible routes across the two scenes because the command omitted `--limit 1`. The two task keys shared with the earlier baseline are exact matches: `sage3d_839992/ti_0/0` and `sage3d_841980/ts_0/0`.

Across all 10 routes, SR/OSR/STOP was `0/10`, collision was `3/10`, and mean NE was `6.7093 m`. On the two exact shared routes, SR/OSR/STOP remained `0/2` with no collisions. Mean NE improved from `4.130 m` to `3.413 m`, with `ti_0` improving from `5.347 m` to `3.783 m` and `ts_0` changing from `2.913 m` to `3.044 m`. R2 used 11 FORWARD, 67 LEFT, and 62 RIGHT actions on the shared pair. Turn reversals increased from 1 in the baseline pair to 26 in R2. This changes the previous all-turn behavior but leaves persistent turn oscillation and no task success. Four videos were created because `--videos 2` applies per scene. The student does not consume the original language instruction.

## Execution record

- GPU: physical GPU 0 only. GPU 1 was already occupied by other work and was not exposed to this job.
- Start: 2026-11-23 11:51:44 CST.
- Training PID/PGID: `352920`/`352920`.
- Training completed: 2026-11-23 11:55:15 CST with `train_rc=0`.
- First evaluation attempt exited `eval_rc=2` because student evaluation rejects `--teacher-clearance braking`. No route was evaluated by that attempt.
- Corrected evaluation PID/PGID: `358942`/`358942`, started 2026-11-23 11:59:21 CST and completed with `rc=0` at 12:01:33 CST. It omits the unsupported clearance option and uses the default `ray` mode.
- Log and completion marker: `/root/rivermind-data/uav_rgb/exp-s1-dagger-r2-cleanaug-20261123/run.log` and `DONE`.
- Process monitor: `/root/rivermind-data/uav_rgb/exp-s1-dagger-r2-cleanaug-20261123/progress.md`.
- Closed-loop log and marker: `/root/rivermind-data/uav_rgb/exp-s1-dagger-r2-cleanaug-20261123/closed-loop/r2-direct-daemon.log` and `closed-loop/r2-direct-daemon/DONE`.
- Overall result: SR/OSR/STOP `0/10`, collision `3/10`, mean NE `6.7093 m`.
- Exact shared baseline routes: SR/OSR/STOP `0/2`, collision `0/2`, mean NE improved by `0.717 m`; action reversals rose from 1 to 26.
- Four videos and per-episode traces are present under `closed-loop/r2-direct`.

## Action-window diagnostic

The matched R2 traces show that each direction reversal came from the model proposal. The depth gate did not intervene. At `hold=0.5 s`, the policy receives a new observation every 0.5 seconds and commands yaw for one window. A CPU-only debounce replay reduced direct left-right reversals only by inserting SAFE windows, while increasing action switches. That changed command sequence cannot predict the resulting route.

The `hold=0.25 s` diagnostic completed on the same tasks and checkpoint. Overall SR/OSR/SPL and explicit STOP were `1/2`, with mean NE `1.952 m` and no collisions. `ti_0` succeeded with NE `0.905 m`, 60 forward actions, 2 turn reversals, and explicit STOP. At `hold=0.5 s`, that route had NE `3.783 m`, 11 forward actions, and 16 turn reversals, with no success or STOP. `ts_0` remained unsuccessful at both settings, with no forward actions; its NE changed only from `3.044 m` to `2.999 m`, and turn reversals rose from 10 to 12. The timing change is promising on one route but does not pass the stage-1 gate. It also doubles observation frequency and changes the model's temporal input distribution. Full results and command are in the action-window diagnostic (`docs/archive/experiments/2026-11-23-s1-action-window-diagnostic.md` in Git history, commit `e868f94`).

The pre-registered full 10-route pair completed at `hold=0.25 s` on the same checkpoint and conditions as `r2-direct` at `hold=0.5 s`. SR/OSR/SPL and explicit STOP changed from `0/10` to `1/10`, collisions from `3/10` to `4/10`, and mean NE from `6.709 m` to `6.281 m`. The only new success was `ti_0`; `ti_2` gained a collision, and the remaining routes did not succeed. Total FORWARD actions rose from 20 to 97, but trace yaw analysis found no systematic yaw-rate reduction. The result does not pass stage 1. Per-route results and the depth-gate and frame-quality analysis are recorded in the same action-window diagnostic.

The follow-up `direct` versus occupancy-planner `subgoal` input comparison completed with the same 10 task keys, checkpoint, per-episode seeds, logical spawn poses, `hold=0.5 s`, explicit STOP, and SITL profile. The subgoal arm had SR/OSR/SPL/STOP `0/10`, collision `5/10`, mean NE `6.917 m`, and median NE `6.929 m`; direct had `0/10`, `3/10`, `6.709 m`, and `6.930 m`. The subgoal arm increased FORWARD actions from 20 to 52 but did not improve success and added two net collisions. This is a privileged-input pressure test because R2 was trained with `vln_bearing_source=direct`; the subgoal condition is out of its training distribution. The full paired record and per-route table are in the paper experiment plan (`docs/archive/experiments/2026-11-21-vln-paper-plan.md` in Git history, commit `e868f94`). The phase-1 gate remains closed.

## Subgoal-bearing label follow-up, started 2026-11-23 14:55 CST

The original 180-episode source order was used to build direct and subgoal repacks. Original and direct packs match exactly in image, label and auxiliary payloads. Direct and subgoal packs match in all of those fields except the bearing condition. Both contain 16,980 samples with 16,065 train, 915 validation, 0 test, and 38 collision steps removed. The subgoal pack SHA256 values are `fc59eaeb9e8d136425fa06ede2e5ea690500ecb9c2bb7365aff3bfdfb7b3d501` for `dataset.uavr` and `ec2913be4f47d58d8703654091c899addecb29246c69924ef6e924e24a7decfd` for `dataset.aux`.

The 8,375-update training uses the original R2 seed and hyperparameters. Training completed at 15:00:53 CST with `rc=0`; all updates were present and the recorded training configuration matched the R2 recipe except for dataset path and SHA256. Best validation macro-F1 was `0.787543` at step 3,018, with balanced accuracy `0.736004`. The selected checkpoint SHA256 is `513e95a7a26709ab38a0157453138ea28ef0dac663e8f267919c2c64e397e667`.

The daemon then evaluated both bearing inputs sequentially on the same 10 development tasks. The 2x2 comparison is:

| Training labels | Inference bearing | SR / OSR / STOP | Collision | Mean NE | SPL |
| --- | --- | --- | --- | --- | --- |
| R2 direct | direct | 0/10 | 3/10 | 6.709 m | 0 |
| R2 direct | subgoal | 0/10 | 5/10 | 6.917 m | 0 |
| R2 subgoal | direct | 0/10 | 10/10 | 5.315 m | 0 |
| R2 subgoal | subgoal | 7/10 | 1/10 | 2.196 m | 0.631 |

Task keys, pose, yaw, seed, hold, STOP mode, and SITL profile were matched. The 7/10 result is a promising local-control feasibility signal on reused development routes. It is concentrated in one scene, has one collision and two timeouts, and does not pass the formal stage-1 gate. Both evaluations use `grounder=none`; the student has `text_dim=0` and does not consume the English instruction. This is privileged-bearing control evidence, not language-conditioned or end-to-end VLN evidence. Full training progress, per-task metrics, and hashes are in the data-disk `train_r2_subgoal/progress.md`.

## Frozen-frame language probe, 2026-11-23 15:46 CST

Using cached RGB from the completed subgoal-input runs, four samples received correct, swapped, and empty-instruction queries with the same frame bytes and reset VLM memory. The two `sage3d_841980` samples are the same-start `ts_2`/`ts_3` pair at the first observed route separation. Two successful `sage3d_839992` terminal frames test visible-door and wall-destination evidence. Empty input uses the grounder's local SEARCH fast path and does not call the VLM.

The initial prompt produced `parse_fallback` on 4 of 8 nonempty queries because the model emitted decimal values such as `0.8` in the binary near-goal field or a truncated array. The parser correctly failed closed. The worker now requests an integer 0/1 field explicitly and allows 20 output tokens instead of 12. On the same frozen inputs, parsing succeeded for all 8 nonempty queries. The VLM returned `final` once, for the visible door under the correct instruction, but returned `near_goal=0` for every nonempty query. Both correct and swapped prompts produced bearing bin 7 on both branch frames. Empty instructions returned SEARCH with `near_goal=0` for all four samples.

The prompt adjustment fixed output validity, but the language/target-stop gate remains closed. The selected frames did not demonstrate a target-dependent first branch or correct near-target confirmation. No closed-loop VLM run or additional training followed this probe. Per-query raw model text and frame hashes are saved in `/root/rivermind-data/uav_rgb/exp-s1-dagger-r2-cleanaug-20261123/language-grounding-probe-r2-subgoal-20261123/`.
