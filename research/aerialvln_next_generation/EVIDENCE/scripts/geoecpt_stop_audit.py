#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GeoECPT STOP 标签正确性审计。

对每条 compact 轨迹：
  - 最后动作是否为 0 (STOP)
  - 最后 pose 到该 trajectory 所有原始 episode goals 的距离
  - <=20 m（AerialVLN 官方成功阈值）、<=5 m、>20 m 计数
  - 最后 pose 与原始 reference_path 末点、goals 的一致性
  - 轨迹截断/失败迹象：最后动作非 0、长度过短、pose 静止、终点远离 goals

注意：poses[t] 已由 geoecpt_pose_action_audit.py 证明为动作前状态。
最后一条动作通常是 STOP（不产生位移），所以 poses[-1] 就是停止位置。

输出:
  EVIDENCE/json/geoecpt_stop_audit.json
"""
import argparse
import collections
import glob
import json
import os
import time

import numpy as np

COMPACT = "/root/rivermind-data/geoecpt_vln/compact_rgbd"
RAW_DIR = "/root/rivermind-data/uav_rgb/downloads/AerialVLN"
MANIFEST = "/root/rivermind-data/geoecpt_vln/collect_m1_strat20/manifest.json"
DEFAULT_OUT = "/root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation/EVIDENCE/json/geoecpt_stop_audit.json"
SPLITS = ["train", "val_seen", "val_unseen"]


def d3(a, b):
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64)[:3] - np.asarray(b, dtype=np.float64)[:3]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    t0 = time.time()

    # 原始 goals / ref_last 索引
    raw = {}
    for sp in SPLITS:
        d = json.load(open(os.path.join(RAW_DIR, sp + ".json")))
        for ep in d["episodes"]:
            raw.setdefault(ep["trajectory_id"], []).append({
                "episode_id": ep["episode_id"],
                "split": sp,
                "goals": [[float(x) for x in g["position"]] for g in ep.get("goals", [])],
                "ref_last": [float(x) for x in ep["reference_path"][-1][:3]],
                "ref_len": len(ep["reference_path"]),
                "actions_len": len(ep.get("actions", [])),
            })
        del d

    manifest = json.load(open(MANIFEST))
    split_of = {}
    for sp in SPLITS:
        for e in manifest["splits"][sp]:
            split_of[e["trajectory_id"]] = sp

    files = sorted(glob.glob(os.path.join(COMPACT, "env_*", "*.npz")))
    records = []
    errors = []
    for f in files:
        try:
            d = np.load(f, allow_pickle=False)
            meta = json.loads(str(d["meta_json"]))
            P = d["poses"].astype(np.float64)
            A = d["actions"].astype(np.int64)
            d.close()
        except Exception as e:  # noqa: BLE001
            errors.append({"file": f, "error": repr(e)})
            continue
        tid = meta["trajectory_id"]
        eps = raw.get(tid, [])
        if not eps:
            errors.append({"trajectory_id": tid, "error": "no raw episode"})
            continue
        last = P[-1, :3]
        goal_dists = []
        all_goals = []
        for e in eps:
            for g in e["goals"]:
                all_goals.append(g)
                goal_dists.append(d3(last, g))
        ref_dists = [d3(last, e["ref_last"]) for e in eps]
        # 去重 goals（浮点按 1e-6 量化）
        uniq_goals = sorted({tuple(round(v, 6) for v in g) for g in all_goals})
        T = len(A)
        path_len = float(np.linalg.norm(np.diff(P[:, :3], axis=0), axis=1).sum()) if T >= 2 else 0.0
        rec = {
            "trajectory_id": tid,
            "scene_id": meta.get("scene_id"),
            "split": split_of.get(tid),
            "T": T,
            "last_action": int(A[-1]) if T else None,
            "n_goals_episode_level": len(all_goals),
            "n_unique_goals": len(uniq_goals),
            "all_episode_goals_identical": len(uniq_goals) == 1,
            "goal_dist_min_m": round(min(goal_dists), 6) if goal_dists else None,
            "goal_dist_max_m": round(max(goal_dists), 6) if goal_dists else None,
            "goal_dist_mean_m": round(float(np.mean(goal_dists)), 6) if goal_dists else None,
            "ref_last_dist_min_m": round(min(ref_dists), 6) if ref_dists else None,
            "ref_last_dist_max_m": round(max(ref_dists), 6) if ref_dists else None,
            "last_pose_xyz": [round(float(x), 6) for x in last],
            "pre_stop_pose_dist_to_goal_m": round(d3(P[-2, :3], all_goals[0]), 6) if T >= 2 and all_goals else None,
            "path_len_m": round(path_len, 4),
            "ref_len_matches_T": all(e["ref_len"] == T and e["actions_len"] == T for e in eps),
        }
        records.append(rec)

    def agg(rs):
        gd = [r["goal_dist_min_m"] for r in rs if r["goal_dist_min_m"] is not None]
        gd = np.asarray(gd)
        return {
            "n_traj": len(rs),
            "last_action_counts": dict(collections.Counter(str(r["last_action"]) for r in rs)),
            "n_last_action_0": sum(1 for r in rs if r["last_action"] == 0),
            "n_last_action_nonzero": sum(1 for r in rs if r["last_action"] != 0),
            "goal_dist_min_m": {
                "mean": round(float(gd.mean()), 6) if gd.size else None,
                "median": round(float(np.median(gd)), 6) if gd.size else None,
                "p95": round(float(np.percentile(gd, 95)), 6) if gd.size else None,
                "max": round(float(gd.max()), 6) if gd.size else None,
                "n_le_20m": int((gd <= 20).sum()),
                "n_le_5m": int((gd <= 5).sum()),
                "n_gt_20m": int((gd > 20).sum()),
                "n_gt_50m": int((gd > 50).sum()),
                "n_gt_100m": int((gd > 100).sum()),
                "frac_le_20m": round(float((gd <= 20).mean()), 6) if gd.size else None,
            },
            "n_goals_identical_across_episodes": sum(1 for r in rs if r["all_episode_goals_identical"]),
            "n_n_unique_goals_gt1": sum(1 for r in rs if r["n_unique_goals"] > 1),
            "n_ref_last_dist_gt_0p01": sum(1 for r in rs if (r["ref_last_dist_max_m"] or 0) > 0.01),
            "path_len_m": {
                "min": round(min(r["path_len_m"] for r in rs), 3) if rs else None,
                "median": round(float(np.median([r["path_len_m"] for r in rs])), 3) if rs else None,
                "max": round(max(r["path_len_m"] for r in rs), 3) if rs else None,
            },
        }

    by_split = {sp: agg([r for r in records if r["split"] == sp]) for sp in SPLITS}
    overall = agg(records)

    far = sorted([r for r in records if (r["goal_dist_min_m"] or 0) > 20],
                 key=lambda r: -r["goal_dist_min_m"])
    not_stop = [r for r in records if r["last_action"] != 0]
    short = sorted([r for r in records if r["T"] < 20], key=lambda r: r["T"])
    static = [r for r in records if r["path_len_m"] < 1.0]
    ref_mismatch = [r for r in records if not r["ref_len_matches_T"]]

    out = {
        "schema": "geoecpt.stop_audit.v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "method_notes": [
            "poses[t] 为动作前状态（见 geoecpt_pose_action_audit.py）",
            "STOP=0 不产生位移，故 poses[-1] 即停止位置",
            "goal 距离取该 trajectory 所有原始 episode 的 goals 中最近者",
            "20 m 为 AerialVLN ICCV2023 §6.1 的官方成功阈值",
        ],
        "n_traj": len(records),
        "n_errors": len(errors),
        "errors": errors,
        "overall": overall,
        "by_split": by_split,
        "n_last_stop_but_gt20m": len(far),
        "last_stop_but_gt20m": far,
        "n_ended_without_stop": len(not_stop),
        "ended_without_stop": not_stop,
        "n_short_T_lt20": len(short),
        "short_T_lt20": short,
        "n_static_path_lt1m": len(static),
        "static_path_lt1m": static,
        "n_ref_len_mismatch": len(ref_mismatch),
        "ref_len_mismatch": ref_mismatch,
        "wall_s": round(time.time() - t0, 2),
        "per_trajectory": records,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items()
                      if k not in ("per_trajectory", "last_stop_but_gt20m", "ended_without_stop",
                                   "short_T_lt20", "static_path_lt1m", "ref_len_mismatch", "errors")},
                     ensure_ascii=False, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
