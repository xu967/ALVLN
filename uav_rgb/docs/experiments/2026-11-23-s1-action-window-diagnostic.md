# S1 action-window diagnostic

Date: 2026-11-23  
Status: two-route pilot and full ten-route paired run completed; stage-1 gate remains closed

## Question

Does a shorter observation/action window reduce turning oscillation or improve progress for the R2 student on the two existing matched-route diagnostics?

## Fixed conditions

- Student checkpoint: `/root/rivermind-data/uav_rgb/exp-s1-dagger-r2-cleanaug-20261123/train_r2/model/ckpt_best.bin`, SHA256 `11e67512be11e7d97c8f19fc5110b3470b7a8ff56ef6a06f69f737216e5bb719`.
- Tasks: `sage3d_839992/ti_0/0` and `sage3d_841980/ts_0/0`, selected with the same split filters, seed 0, and one route per scene.
- Bearing: direct scene-waypoint bearing. Stop: explicit model STOP. Dynamics: `cf_sitl_v1:1bc8fedf:lib31`.
- Baseline window: 0.5 s, already evaluated. Diagnostic window: 0.25 s. The scene step budget is scaled by `run_vln.py` to preserve requested simulated time.
- GPU visibility: physical GPU 0 only. GPU 1 is not used.
- No training or model changes.

## Command

```bash
source env.sh && CUDA_VISIBLE_DEVICES=0 /root/rivermind-data/uav_rgb/3dgs-venv/bin/python -m sim.3dgs.run_vln --policy student --ckpt /root/rivermind-data/uav_rgb/exp-s1-dagger-r2-cleanaug-20261123/train_r2/model/ckpt_best.bin --scene /root/rivermind-data/uav_rgb/3dgs-scenes/sage3d_839992/scene.json --scene /root/rivermind-data/uav_rgb/3dgs-scenes/sage3d_841980/scene.json --out /root/rivermind-data/uav_rgb/exp-s1-dagger-r2-cleanaug-20261123/closed-loop/hold-025 --hold 0.25 --g0-mode direct --stop-mode explicit --split test_Instruction_Unseen --split test_Scene_Unseen --limit 1 --seed 0 --videos 0
```

Output directory: `/root/rivermind-data/uav_rgb/exp-s1-dagger-r2-cleanaug-20261123/closed-loop/hold-025`. The run log is stored beside it as `hold-025.log`.

## Measurements and limits

Record SR/OSR/SPL, final navigation error, collision, STOP, forward/turn action counts, switches, left-right reversals, and yaw motion from the 10 Hz SITL trace. Fewer reversals alone do not indicate improvement. The two routes are a reused development regression and cannot establish generalization or support the language-navigation claim.

## Results

The run completed with two valid episodes, no failures, and no collisions. Overall SR/OSR/SPL and explicit STOP were each `1/2`; mean NE was `1.952 m`. The exact same R2 checkpoint and route starts were used at `hold=0.5 s` in `r2-direct`.

| Task | `hold=0.25 s` | R2 at `hold=0.5 s` |
| --- | --- | --- |
| `sage3d_839992/ti_0/0` | Success and STOP, NE `0.905 m`, SPL `1.0`; 60 FORWARD, 6 LEFT, 7 RIGHT, 4 switches, 2 turn reversals | No success or STOP, NE `3.783 m`; 11 FORWARD, 31 LEFT, 31 RIGHT, 17 switches, 16 turn reversals |
| `sage3d_841980/ts_0/0` | No success or STOP, NE `2.999 m`; 0 FORWARD, 72 LEFT, 62 RIGHT, 12 switches, 12 turn reversals | No success or STOP, NE `3.044 m`; 0 FORWARD, 36 LEFT, 31 RIGHT, 10 switches, 10 turn reversals |

On `ti_0`, the total absolute yaw change across action windows fell from `958.6°` to `103.5°`, and the route progressed far enough to stop successfully. On `ts_0`, path length changed from `0.466 m` to `0.508 m` and the student continued turning without forward actions. The result supports a useful timing hypothesis for one route, while the second route remains a clear failure. Since the shorter window also doubled the observation frequency and changed the model's temporal input distribution, this two-route diagnostic does not isolate a hardware PID issue or establish a general improvement.

The output is in `/root/rivermind-data/uav_rgb/exp-s1-dagger-r2-cleanaug-20261123/closed-loop/hold-025/`; the run log is `hold-025.log` beside it. The checkpoint SHA256 was rechecked after execution.

## Full paired confirmation

The pilot succeeded on `ti_0` and failed on `ts_0`. A full paired confirmation is registered across the same 10 routes already evaluated at `hold=0.5 s`. The checkpoint, seed, per-scene instruction selection, direct bearing, explicit STOP, simulator profile, and requested simulated time remain fixed. Only `hold` changes. The run has no video output.

```bash
source env.sh && CUDA_VISIBLE_DEVICES=0 /root/rivermind-data/uav_rgb/3dgs-venv/bin/python -m sim.3dgs.run_vln --policy student --ckpt /root/rivermind-data/uav_rgb/exp-s1-dagger-r2-cleanaug-20261123/train_r2/model/ckpt_best.bin --scene /root/rivermind-data/uav_rgb/3dgs-scenes/sage3d_839992/scene.json --scene /root/rivermind-data/uav_rgb/3dgs-scenes/sage3d_841980/scene.json --out /root/rivermind-data/uav_rgb/exp-s1-dagger-r2-cleanaug-20261123/closed-loop/hold-025-all10/eval --hold 0.25 --g0-mode direct --stop-mode explicit --split test_Instruction_Unseen --split test_Scene_Unseen --seed 0 --videos 0
```

The daemon log, PID, and `DONE` marker are stored in `/root/rivermind-data/uav_rgb/exp-s1-dagger-r2-cleanaug-20261123/closed-loop/hold-025-all10/`. The run used PID/PGID `383117/383117`, completed with `rc=0` at 12:35:20 CST, and reported `wall_s=51.8` in `vln_eval.json`. The earlier 12:40 ETA was conservative. `run.log` and `DONE` are retained beside the evaluation output. The stop command was `kill -- -383117`. This reused route set remains a development diagnostic.

## Full paired results

Both evaluations contain the same 10 task keys in the same order, with the same checkpoint path and SHA256, seed, start positions and yaws, split filters, direct bearing, explicit STOP, and `cf_sitl_v1:1bc8fedf:lib31` dynamics. Only the action/observation window changed from `0.5 s` to `0.25 s`.

| Metric | `hold=0.5 s` | `hold=0.25 s` |
| --- | ---: | ---: |
| SR / OSR / SPL | `0/10` | `1/10` |
| Explicit STOP | `0/10` | `1/10` |
| Collision | `3/10` | `4/10` |
| Mean NE | `6.709 m` | `6.281 m` |
| Median NE | `6.930 m` | `6.926 m` |
| Evaluator `wall_s` | `130.7` | `51.8` |

| Task | NE at `0.5 s` | NE at `0.25 s` | Outcome change |
| --- | ---: | ---: | --- |
| `sage3d_839992/ti_0/0` | `3.783 m` | `0.905 m` | New success and explicit STOP |
| `sage3d_839992/ti_1/4` | `6.839 m` | `6.832 m` | No success; no collision |
| `sage3d_839992/ti_2/0` | `10.694 m` | `9.349 m` | New collision after forward actions |
| `sage3d_839992/ti_3/1` | `9.225 m` | `9.224 m` | Collision in both settings |
| `sage3d_839992/ti_4/2` | `8.224 m` | `8.192 m` | No success; no collision |
| `sage3d_841980/ts_0/0` | `3.044 m` | `2.999 m` | No success; remains turn-only |
| `sage3d_841980/ts_1/4` | `4.512 m` | `4.453 m` | Collision in both settings |
| `sage3d_841980/ts_2/3` | `7.020 m` | `7.020 m` | No success; no collision |
| `sage3d_841980/ts_3/2` | `3.026 m` | `3.027 m` | No success; no collision |
| `sage3d_841980/ts_4/1` | `10.726 m` | `10.811 m` | Collision in both settings |

At `0.25 s`, FORWARD actions rose from 20 to 97, while total action switches fell from 162 to 120 and turn reversals from 159 to 115. These aggregate counts are affected by early collision and STOP termination and do not establish smoother flight. Trace review found no general reduction in yaw rate: `ts_2` accumulated about `2149°` absolute yaw in both settings, at roughly `33.6°/s`. Proposed actions matched executed actions except the final STOP, and the depth gate did not intervene.

Three of the four `0.25 s` collisions occurred during FORWARD. The model reported center depth of about `1.94–2.88 m` and near-obstacle probability `0.125–0.347`, below the current gate thresholds, so the forward gate did not activate. The fourth collision occurred during LEFT, outside that gate. This is evidence of inadequate safety-head coverage on these collision traces, not enough evidence to choose a new threshold or declare a general implementation bug.

Low-quality frame annotations covered `626/1266` frames (`49.45%`) at `0.25 s`, compared with `301/814` (`36.98%`) at `0.5 s`. Most came from `sage3d_841980`, where the rate was `88.14%` and `84.62%`, respectively. The affected gray frames were `rgb_ok`, had `hole_frac=0`, and were present in both settings. The quality flag annotates but does not filter frames. Keep these routes in the primary denominator and report this observability limitation separately.

The full run adds one successful route and lowers mean NE, but also adds a collision, and five routes remain turn-dominated. Shortening `hold` is a route-dependent timing effect, not a verified jitter fix or general navigation improvement. Stage 1 remains closed. The run is a privileged direct-bearing waypoint diagnostic, not language-conditioned VLN evidence.
