#!/usr/bin/env python3
"""Validate DAgger teachers on real off-path states before training.

For states collected by the student, run each teacher closed-loop for K steps
using the same kinematic action model as AirSim, and measure whether it reduces
distance to the expert path, advances along the path, moves forward, or stops.
This is a teacher check, not a policy result.

Teachers:
  geometric      goal-directed 8-action controller (no path)
  official       nearest expert pose action, reused without heading conversion
  official_world nearest pose action converted to the student heading
  path           nearest pose + lookahead point on the path, student-frame bearing

Usage:
  python3 -I tools/teacher_acceptance.py --steps .../steps_all.jsonl \
    --gt .../AerialVLN-S_train.json --out acceptance.json
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import airvln_adapter as aa  # noqa: E402
import dagger_build as db  # noqa: E402


def nearest(poses, pos):
    best, best_d = 0, float("inf")
    for j, p in enumerate(poses):
        d = math.dist(pos, p[:3])
        if d < best_d:
            best, best_d = j, d
    return best, best_d


def teacher_action(kind, pos, yaw, poses, actions, goal, args):
    if kind == "geometric":
        return aa.expert_action(pos, yaw, goal, stop_radius=2.0), "geometric"
    if kind == "official":
        lab, _, _, src = db.official_label(pos, yaw, poses, actions, goal,
                                           args.stop_radius, args.fallback_m)
        return lab, src
    if kind == "official_world":
        lab, _, _, src = db.world_label(pos, yaw, poses, actions, goal,
                                        args.stop_radius, args.fallback_m, args.lookahead)
        return lab, src
    lab, _, _, src = db.path_label(pos, yaw, poses, actions, goal,
                                   args.stop_radius, args.lookahead)
    return lab, src


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", required=True)
    parser.add_argument("--gt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--stop-radius", type=float, default=20.0)
    parser.add_argument("--fallback-m", type=float, default=25.0)
    parser.add_argument("--lookahead", type=int, default=10)
    parser.add_argument("--per-bucket", type=int, default=40)
    args = parser.parse_args()

    episodes = {e["episode_id"]: e for e in json.load(open(args.gt))["episodes"]}
    by_ep = collections.defaultdict(list)
    for line in open(args.steps):
        row = json.loads(line)
        by_ep[row["episode_id"]].append(row)
    for rows in by_ep.values():
        rows.sort(key=lambda r: r["step"])

    # sample states per distance bucket
    buckets = collections.defaultdict(list)
    for eid, rows in by_ep.items():
        ep = episodes.get(eid)
        if ep is None:
            continue
        poses = db.expert_poses(ep)
        for r in rows:
            j, d = nearest(poses, r["position"])
            key = "near" if d <= 25 else "mid" if d <= 100 else "far"
            buckets[key].append((eid, r, d))
    rng = np.random.default_rng(0)
    sampled = []
    for key, rows in buckets.items():
        idx = rng.permutation(len(rows))[: args.per_bucket]
        sampled.extend(rows[i] for i in idx)

    teachers = ["geometric", "official", "official_world", "path"]
    out = {t: collections.defaultdict(list) for t in teachers}
    sources = {t: collections.Counter() for t in teachers}
    for eid, row, d0 in sampled:
        ep = episodes[eid]
        poses = db.expert_poses(ep)
        actions = ep["actions"]
        goal = ep["goals"][0]["position"]
        j0, _ = nearest(poses, row["position"])
        key = "near" if d0 <= 25 else "mid" if d0 <= 100 else "far"
        for t in teachers:
            pose = [row["position"][0], row["position"][1], row["position"][2], row["yaw"]]
            d_final = d0
            d_min = d0
            forward = 0
            stopped = 0
            j_final = j0
            for _ in range(args.horizon):
                lab, src = teacher_action(t, pose[:3], pose[3], poses, actions, goal, args)
                sources[t][src] += 1
                if int(lab) == 0:
                    stopped = 1
                    break
                pose = aa.apply_action(pose, int(lab))
                if int(lab) == 1:
                    forward += 1
                j, d = nearest(poses, pose[:3])
                j_final = j
                d_final = d
                d_min = min(d_min, d)
            out[t][key].append({
                "d0": d0, "d_final": d_final, "d_min": d_min,
                "delta": d0 - d_final, "improved": int(d_final < d0 - 0.5),
                "forward": forward, "stopped": stopped,
                "progress_steps": j_final - j0,
            })

    summary = {}
    for t in teachers:
        summary[t] = {"sources": dict(sources[t]), "buckets": {}}
        for key, rows in out[t].items():
            n = len(rows)
            summary[t]["buckets"][key] = {
                "states": n,
                "mean_d0": round(float(np.mean([r["d0"] for r in rows])), 2),
                "mean_d_final": round(float(np.mean([r["d_final"] for r in rows])), 2),
                "mean_delta": round(float(np.mean([r["delta"] for r in rows])), 2),
                "improved_rate": round(float(np.mean([r["improved"] for r in rows])), 4),
                "forward_per_state": round(float(np.mean([r["forward"] for r in rows])), 2),
                "stop_rate": round(float(np.mean([r["stopped"] for r in rows])), 4),
                "mean_progress_steps": round(float(np.mean([r["progress_steps"] for r in rows])), 2),
            }
    report = {"horizon": args.horizon, "sampled_states": len(sampled),
              "bucket_sizes": {k: len(v) for k, v in buckets.items()}, "teachers": summary}
    with open(args.out, "w") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
