#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
验证 GeoECPT NPZ 中 poses[t] 是“动作 t 之前”还是“动作 t 之后”的状态，
并反推坐标系与动作步长。

方法：
  对每个动作 token a_t，比较 pose 差分 delta(t -> t+1) 与动作语义；
  同时比较 delta(t-1 -> t)。
  - 若 poses[t] 是动作前状态，则 delta(t->t+1) 应匹配 a_t 的语义；
  - 若 poses[t] 是动作后状态，则 delta(t-1->t) 应匹配 a_t 的语义。

坐标约定由数据反推（不做假设）：
  - GO_UP/GO_DOWN 的 z 差分符号 -> z 轴朝向
  - 四元数按 [x,y,z,w] 解析，yaw 用于检验 FORWARD / TURN 方向

输出:
  EVIDENCE/json/geoecpt_pose_action_audit.json
"""
import argparse
import collections
import glob
import json
import math
import os
import time

import numpy as np

COMPACT = "/root/rivermind-data/geoecpt_vln/compact_rgbd"
DEFAULT_OUT = "/root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation/EVIDENCE/json/geoecpt_pose_action_audit.json"

ACTIONS = {0: "STOP", 1: "MOVE_FORWARD", 2: "TURN_LEFT", 3: "TURN_RIGHT",
           4: "GO_UP", 5: "GO_DOWN", 6: "MOVE_LEFT", 7: "MOVE_RIGHT"}


def quat_xyzw_to_yaw(q):
    # q = [qx, qy, qz, qw]
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def stats(values):
    if not len(values):
        return {"n": 0}
    a = np.asarray(values, dtype=np.float64)
    return {
        "n": int(a.size),
        "mean": round(float(a.mean()), 6),
        "median": round(float(np.median(a)), 6),
        "p05": round(float(np.percentile(a, 5)), 6),
        "p95": round(float(np.percentile(a, 95)), 6),
        "min": round(float(a.min()), 6),
        "max": round(float(a.max()), 6),
        "n_abs_lt_0p05": int((np.abs(a) < 0.05).sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--max-traj", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()

    files = sorted(glob.glob(os.path.join(COMPACT, "env_*", "*.npz")))
    if args.max_traj:
        files = files[: args.max_traj]

    # 每个动作的差分池：pre 假设 = delta(t-1->t), post 假设 = delta(t->t+1)
    dz_pre = collections.defaultdict(list)
    dz_post = collections.defaultdict(list)
    dxy_pre = collections.defaultdict(list)
    dxy_post = collections.defaultdict(list)
    dyaw_pre = collections.defaultdict(list)
    dyaw_post = collections.defaultdict(list)
    dh_pre = collections.defaultdict(list)   # 水平位移大小
    dh_post = collections.defaultdict(list)
    fwd_align_post = collections.defaultdict(list)  # 位移方向与 yaw 的一致度 cos
    fwd_align_pre = collections.defaultdict(list)
    lat_align_post = collections.defaultdict(list)
    z_total = []
    n_steps = 0
    n_traj = 0
    quat_norm_dev = []
    per_action_occurrence = collections.Counter()
    ambiguous = []
    # 边界样本：a_t != a_{t-1}，用于排除“连续相同动作”造成的假匹配
    boundary_post = collections.defaultdict(list)  # (dh, dz, dyaw_deg, fwd_cos, lat_cos)
    boundary_pre = collections.defaultdict(list)

    for f in files:
        d = np.load(f, allow_pickle=False)
        P = d["poses"].astype(np.float64)  # [T,7] xyz qx qy qz qw
        A = d["actions"].astype(np.int64)
        d.close()
        T = len(A)
        n_traj += 1
        n_steps += T
        per_action_occurrence.update(A.tolist())
        if T < 2:
            continue
        # 四元数模长
        qn = np.linalg.norm(P[:, 3:7], axis=1)
        quat_norm_dev.append(np.abs(qn - 1.0))
        z_total.extend(P[:, 2].tolist())
        yaw = quat_xyzw_to_yaw(P[:, 3:7])
        dpos = np.diff(P[:, :3], axis=0)          # delta(t -> t+1)
        dyaw = wrap(np.diff(yaw))                  # delta(t -> t+1)
        dh = np.linalg.norm(dpos[:, :2], axis=1)
        hx, hy = dpos[:, 0], dpos[:, 1]

        for t in range(T):
            a = int(A[t])
            if a not in ACTIONS or a == 0:
                continue
            # post 假设: delta(t -> t+1) 属于 a_t
            if t < T - 1:
                dz_post[a].append(float(dpos[t, 2]))
                dxy_post[a].append(float(math.hypot(hx[t], hy[t])))
                dh_post[a].append(float(dh[t]))
                dyaw_post[a].append(float(dyaw[t]))
                heading = np.array([math.cos(yaw[t]), math.sin(yaw[t])])
                fwd_align_post[a].append(float((np.array([hx[t], hy[t]]) @ heading) / max(dh[t], 1e-9)))
                lat_heading = np.array([-math.sin(yaw[t]), math.cos(yaw[t])])
                lat_align_post[a].append(float((np.array([hx[t], hy[t]]) @ lat_heading) / max(dh[t], 1e-9)))
            # pre 假设: delta(t-1 -> t) 属于 a_t
            if t >= 1:
                dz_pre[a].append(float(dpos[t - 1, 2]))
                dxy_pre[a].append(float(math.hypot(hx[t - 1], hy[t - 1])))
                dh_pre[a].append(float(dh[t - 1]))
                dyaw_pre[a].append(float(dyaw[t - 1]))
                heading = np.array([math.cos(yaw[t - 1]), math.sin(yaw[t - 1])])
                fwd_align_pre[a].append(float((np.array([hx[t - 1], hy[t - 1]]) @ heading) / max(dh[t - 1], 1e-9)))
                # 动作边界
                if int(A[t - 1]) != a:
                    lat = np.array([-math.sin(yaw[t - 1]), math.cos(yaw[t - 1])])
                    boundary_pre[a].append((
                        float(dh[t - 1]), float(dpos[t - 1, 2]), float(np.degrees(dyaw[t - 1])),
                        fwd_align_pre[a][-1],
                        float((np.array([hx[t - 1], hy[t - 1]]) @ lat) / max(dh[t - 1], 1e-9)),
                    ))
            if t < T - 1 and t >= 1 and int(A[t - 1]) != a:
                heading = np.array([math.cos(yaw[t]), math.sin(yaw[t])])
                lat = np.array([-math.sin(yaw[t]), math.cos(yaw[t])])
                boundary_post[a].append((
                    float(dh[t]), float(dpos[t, 2]), float(np.degrees(dyaw[t])),
                    float((np.array([hx[t], hy[t]]) @ heading) / max(dh[t], 1e-9)),
                    float((np.array([hx[t], hy[t]]) @ lat) / max(dh[t], 1e-9)),
                ))
        # 若某条轨迹存在多个 STOP 或 STOP 不在最后（元数据脚本已全量确认，这里不重复）

    def match_rate(vals, lo, hi):
        if vals is None or len(vals) == 0:
            return None
        a = np.asarray(vals)
        return round(float(((a >= lo) & (a <= hi)).mean()), 6)

    def angle_match(vals, target_deg, tol_deg=5.0):
        if not vals:
            return None
        a = np.degrees(np.asarray(vals))
        return round(float((np.abs(a - target_deg) <= tol_deg).mean()), 6)

    # 各动作的后/前假设匹配率
    per_action = {}
    for a in [1, 2, 3, 4, 5, 6, 7]:
        name = ACTIONS[a]
        rec = {
            "name": name,
            "n_action_steps": int(per_action_occurrence.get(a, 0)),
            "post_hypothesis": {
                "dz": stats(dz_post[a]),
                "horizontal_disp": stats(dh_post[a]),
                "dyaw_deg": stats(np.degrees(dyaw_post[a]).tolist()),
                "fwd_align_cos": stats(fwd_align_post[a]),
                "lateral_align_cos": stats(lat_align_post[a]),
            },
            "pre_hypothesis": {
                "dz": stats(dz_pre[a]),
                "horizontal_disp": stats(dh_pre[a]),
                "dyaw_deg": stats(np.degrees(dyaw_pre[a]).tolist()),
                "fwd_align_cos": stats(fwd_align_pre[a]),
            },
        }
        if a == 1:
            rec["post_match_rate_disp4to6"] = match_rate(dh_post[a], 4.0, 6.0)
            rec["pre_match_rate_disp4to6"] = match_rate(dh_pre[a], 4.0, 6.0)
            rec["post_match_rate_dz_lt0p1"] = match_rate(dz_post[a], -0.1, 0.1)
            rec["pre_match_rate_dz_lt0p1"] = match_rate(dz_pre[a], -0.1, 0.1)
        elif a in (4, 5):
            sign = -1 if a == 4 else 1  # 先按 data 观察假定 z 向下；两类都记录
            rec["post_match_rate_absdz1p5to2p5"] = match_rate(np.abs(dz_post[a]), 1.5, 2.5)
            rec["pre_match_rate_absdz1p5to2p5"] = match_rate(np.abs(dz_pre[a]), 1.5, 2.5)
            rec["post_frac_dz_negative"] = round(float((np.asarray(dz_post[a]) < -0.5).mean()), 6)
            rec["post_frac_dz_positive"] = round(float((np.asarray(dz_post[a]) > 0.5).mean()), 6)
            rec["pre_frac_dz_negative"] = round(float((np.asarray(dz_pre[a]) < -0.5).mean()), 6)
            rec["pre_frac_dz_positive"] = round(float((np.asarray(dz_pre[a]) > 0.5).mean()), 6)
        elif a == 3:
            rec["post_match_rate_+15deg"] = angle_match(dyaw_post[a], 15.0)
            rec["pre_match_rate_+15deg"] = angle_match(dyaw_pre[a], 15.0)
            rec["post_match_rate_-15deg"] = angle_match(dyaw_post[a], -15.0)
            rec["pre_match_rate_-15deg"] = angle_match(dyaw_pre[a], -15.0)
        elif a == 2:
            rec["post_match_rate_-15deg"] = angle_match(dyaw_post[a], -15.0)
            rec["pre_match_rate_-15deg"] = angle_match(dyaw_pre[a], -15.0)
            rec["post_match_rate_+15deg"] = angle_match(dyaw_post[a], 15.0)
            rec["pre_match_rate_+15deg"] = angle_match(dyaw_pre[a], +15.0)
        elif a == 6:
            rec["post_match_rate_lateral_abs_ge0p8"] = round(float((np.abs(np.asarray(lat_align_post[a])) >= 0.8).mean()), 6) if lat_align_post[a] else None
            rec["post_frac_lateral_positive"] = round(float((np.asarray(lat_align_post[a]) > 0.8).mean()), 6) if lat_align_post[a] else None
            rec["post_frac_lateral_negative"] = round(float((np.asarray(lat_align_post[a]) < -0.8).mean()), 6) if lat_align_post[a] else None
        elif a == 7:
            rec["post_match_rate_lateral_abs_ge0p8"] = round(float((np.abs(np.asarray(lat_align_post[a])) >= 0.8).mean()), 6) if lat_align_post[a] else None
            rec["post_frac_lateral_positive"] = round(float((np.asarray(lat_align_post[a]) > 0.8).mean()), 6) if lat_align_post[a] else None
            rec["post_frac_lateral_negative"] = round(float((np.asarray(lat_align_post[a]) < -0.8).mean()), 6) if lat_align_post[a] else None
        per_action[name] = rec

    # 总判定：post 假设下 forward/turn/up-down 的匹配率
    def overall(key, hypo):
        vals = []
        for a in [1, 2, 3, 4, 5]:
            r = per_action[ACTIONS[a]].get(f"{hypo}_match_rate_" + ("disp4to6" if a == 1 else
                                         ("absdz1p5to2p5" if a in (4, 5) else
                                          ("-15deg" if a == 2 else "+15deg"))))
            if r is not None:
                vals.append(r)
        return round(float(np.mean(vals)), 6) if vals else None

    # 简化：直接汇总匹配率均值
    def pick(a, name):
        return per_action[ACTIONS[a]].get(name)

    post_rates = [pick(1, "post_match_rate_disp4to6"), pick(2, "post_match_rate_-15deg"),
                  pick(3, "post_match_rate_+15deg"), pick(4, "post_match_rate_absdz1p5to2p5"),
                  pick(5, "post_match_rate_absdz1p5to2p5")]
    pre_rates = [pick(1, "pre_match_rate_disp4to6"), pick(2, "pre_match_rate_-15deg"),
                 pick(3, "pre_match_rate_+15deg"), pick(4, "pre_match_rate_absdz1p5to2p5"),
                 pick(5, "pre_match_rate_absdz1p5to2p5")]
    post_rates = [x for x in post_rates if x is not None]
    pre_rates = [x for x in pre_rates if x is not None]

    def boundary_match(vals, a):
        if not vals:
            return None
        ok = 0
        for dh, dz, dyaw_deg, fwd_cos, lat_cos in vals:
            if a == 1:
                ok += int(4.0 <= dh <= 6.0 and abs(dz) <= 0.1 and fwd_cos >= 0.9)
            elif a == 2:
                ok += int(-20.0 <= dyaw_deg <= -10.0)
            elif a == 3:
                ok += int(10.0 <= dyaw_deg <= 20.0)
            elif a == 4:
                ok += int(-2.5 <= dz <= -1.5)
            elif a == 5:
                ok += int(1.5 <= dz <= 2.5)
            elif a == 6:
                ok += int(4.0 <= dh <= 6.0 and lat_cos <= -0.9)
            elif a == 7:
                ok += int(4.0 <= dh <= 6.0 and lat_cos >= 0.9)
        return round(ok / len(vals), 6)

    boundary = {}
    for a in [1, 2, 3, 4, 5, 6, 7]:
        boundary[ACTIONS[a]] = {
            "n": len(boundary_post[a]),
            "post_match_rate": boundary_match(boundary_post[a], a),
            "pre_match_rate": boundary_match(boundary_pre[a], a),
        }
    bpost = [v["post_match_rate"] for v in boundary.values() if v["post_match_rate"] is not None]
    bpre = [v["pre_match_rate"] for v in boundary.values() if v["pre_match_rate"] is not None]
    boundary_summary = {
        "definition": "a_t != a_{t-1} 的动作切换边界；同时要求 pose/动作语义匹配",
        "post_mean_match_rate": round(float(np.mean(bpost)), 6) if bpost else None,
        "pre_mean_match_rate": round(float(np.mean(bpre)), 6) if bpre else None,
        "per_action": boundary,
    }

    qdev = np.concatenate(quat_norm_dev) if quat_norm_dev else np.array([0.0])
    zarr = np.asarray(z_total)
    out = {
        "schema": "geoecpt.pose_action_audit.v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "n_traj": n_traj,
        "n_action_steps": n_steps,
        "action_occurrence": {ACTIONS.get(k, str(k)): v for k, v in sorted(per_action_occurrence.items())},
        "pose_layout": {
            "columns": ["x", "y", "z", "qx", "qy", "qz", "qw"],
            "evidence": "poses[:,3:7] 与原始 start_rotation [w,x,y,z] 对比可确定重排；见 compare_start_rotation",
        },
        "quaternion_norm_abs_dev_from_1": {
            "n": int(qdev.size),
            "max": round(float(qdev.max()), 8),
            "mean": round(float(qdev.mean()), 8),
        },
        "z_coordinate_range": {"min": round(float(zarr.min()), 3), "max": round(float(zarr.max()), 3),
                               "mean": round(float(zarr.mean()), 3)},
        "hypothesis_definition": {
            "post": "poses[t] 为动作 t 之前的状态；action[t] 解释 poses[t]->poses[t+1]",
            "pre": "poses[t] 为动作 t 之后的状态；action[t] 解释 poses[t-1]->poses[t]",
        },
        "mean_match_rate_over_actions_1_2_3_4_5": {
            "post_hypothesis": round(float(np.mean(post_rates)), 6) if post_rates else None,
            "pre_hypothesis": round(float(np.mean(pre_rates)), 6) if pre_rates else None,
        },
        "boundary_test": boundary_summary,
        "verdict": None,
        "per_action": per_action,
        "wall_s": round(time.time() - t0, 2),
    }
    post_m = out["mean_match_rate_over_actions_1_2_3_4_5"]["post_hypothesis"]
    pre_m = out["mean_match_rate_over_actions_1_2_3_4_5"]["pre_hypothesis"]
    if post_m is not None and pre_m is not None:
        out["verdict"] = {
            "alignment": "poses[t] is PRE-action state" if post_m > pre_m else "poses[t] is POST-action state",
            "boundary_supported": (boundary_summary["post_mean_match_rate"] or 0) > (boundary_summary["pre_mean_match_rate"] or 0),
            "coordinate_frame_z": "z increases DOWNWARD (NED-like)" if
                per_action["GO_UP"]["post_hypothesis"]["dz"]["median"] < 0 else "z increases UPWARD (ENU-like)",
            "forward_step_median_m": per_action["MOVE_FORWARD"]["post_hypothesis"]["horizontal_disp"]["median"],
            "up_step_median_dz": per_action["GO_UP"]["post_hypothesis"]["dz"]["median"],
            "down_step_median_dz": per_action["GO_DOWN"]["post_hypothesis"]["dz"]["median"],
            "turn_right_median_deg": per_action["TURN_RIGHT"]["post_hypothesis"]["dyaw_deg"]["median"],
            "turn_left_median_deg": per_action["TURN_LEFT"]["post_hypothesis"]["dyaw_deg"]["median"],
        }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
