#!/usr/bin/env python3
"""Expert STOP geometry and S split-overlap audit (read-only).

Inputs:
  - official AerialVLN annotations under /root/rivermind-data/uav_rgb/downloads/AerialVLN
  - downloaded variants under /root/rivermind-data/scratch_audit/nextgen/variants
Output:
  - EVIDENCE/json/expert_stop_geometry.json

No test sample content is used beyond aggregate metadata.
"""
import ast
import hashlib
import json
import math
import os
import statistics
from collections import Counter, defaultdict

BASE = "/root/rivermind-data/scratch_audit/nextgen"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "json", "expert_stop_geometry.json")
SPLITS = ["train", "val_seen", "val_unseen"]
VERSIONS = {
    "AerialVLN": {s: f"/root/rivermind-data/uav_rgb/downloads/AerialVLN/{s}.json" for s in SPLITS},
    "AerialVLN-S": {s: f"{BASE}/variants/AerialVLN-S_{s}.json" for s in SPLITS},
    "AerialVLN-Verified": {s: f"{BASE}/variants/AerialVLN-Verified_{s}.json" for s in SPLITS},
    "AerialVLN-S-Verified": {s: f"{BASE}/variants/AerialVLN-S-Verified_{s}.json" for s in SPLITS},
}


def parse(value):
    if isinstance(value, str):
        return ast.literal_eval(value)
    return value


def d2(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def quantiles(values, qs=(0.1, 0.5, 0.9)):
    values = sorted(values)
    if not values:
        return {}
    return {f"p{int(q * 100)}": round(values[int(q * (len(values) - 1))], 3) for q in qs}


def path_hash(episode):
    return hashlib.sha1(json.dumps(episode.get("reference_path")).encode()).hexdigest()


out = {"schema": "alvln.expert_stop_geometry.v1", "versions": {}, "s_split_overlap": {}}
for version, files in VERSIONS.items():
    out["versions"][version] = {}
    for split, path in files.items():
        if not os.path.exists(path):
            continue
        episodes = json.load(open(path))["episodes"]
        end_d, start_d, prefix_d = [], [], []
        last_stop = end_within = osr = start_within = 0
        neg20 = neg5 = eps_with_neg20 = 0
        for ep in episodes:
            goals = parse(ep["goals"])
            goal = goals[0]["position"]
            ref = parse(ep["reference_path"])
            pts = [p[:3] for p in ref]
            actions = parse(ep["actions"])
            last_stop += int(actions[-1] == 0)
            de = d2(pts[-1], goal)
            ds = d2(pts[0], goal)
            dm = min(d2(p, goal) for p in pts)
            end_d.append(de)
            start_d.append(ds)
            prefix_d.extend(d2(p, goal) for p in pts[:-1])
            end_within += int(de <= 20)
            osr += int(dm <= 20)
            start_within += int(ds <= 20)
            n20 = sum(1 for t, p in enumerate(pts[:-1]) if 0 < d2(p, goal) <= 20)
            n5 = sum(1 for t, p in enumerate(pts[:-1]) if 0 < d2(p, goal) <= 5)
            neg20 += n20
            neg5 += n5
            eps_with_neg20 += int(n20 > 0)
        n = len(episodes)
        out["versions"][version][split] = {
            "episodes": n,
            "last_action_stop": last_stop,
            "end_within_20m": end_within,
            "end_within_20m_frac": round(end_within / n, 6),
            "oracle_success_any_point_within_20m": osr,
            "start_within_20m": start_within,
            "end_distance_2d_quantiles": quantiles(end_d),
            "end_distance_2d_max": round(max(end_d), 3),
            "prefix_steps_within_20m_nonterminal": neg20,
            "prefix_steps_within_5m_nonterminal": neg5,
            "episodes_with_nonterminal_20m_prefix": eps_with_neg20,
            "episodes_with_nonterminal_20m_prefix_frac": round(eps_with_neg20 / n, 6),
            "prefix_distance_2d_quantiles": quantiles(prefix_d),
        }

# S train/val_seen overlap by episode count, trajectory id, and exact reference path.
s_train = json.load(open(f"{BASE}/variants/AerialVLN-S_train.json"))["episodes"]
s_val = json.load(open(f"{BASE}/variants/AerialVLN-S_val_seen.json"))["episodes"]
train_traj = {e["trajectory_id"] for e in s_train}
val_traj = {e["trajectory_id"] for e in s_val}
train_paths = {path_hash(e) for e in s_train}
val_paths = {path_hash(e) for e in s_val}
shared_traj = train_traj & val_traj
traj_counts = defaultdict(Counter)
for split, eps in (("train", s_train), ("val_seen", s_val)):
    for e in eps:
        traj_counts[e["trajectory_id"]][split] += 1
out["s_split_overlap"] = {
    "train_episodes": len(s_train),
    "val_seen_episodes": len(s_val),
    "train_unique_trajectory_id": len(train_traj),
    "val_seen_unique_trajectory_id": len(val_traj),
    "shared_trajectory_id": len(shared_traj),
    "val_seen_episodes_on_shared_trajectory": sum(traj_counts[t]["val_seen"] for t in shared_traj),
    "val_seen_episodes_on_shared_trajectory_frac": round(
        sum(traj_counts[t]["val_seen"] for t in shared_traj) / len(s_val), 6
    ),
    "val_seen_path_unseen_trajectory_id": len(val_traj - train_traj),
    "train_unique_reference_path": len(train_paths),
    "val_seen_unique_reference_path": len(val_paths),
    "shared_reference_path": len(train_paths & val_paths),
    "val_seen_path_unseen_reference_path": len(val_paths - train_paths),
    "val_seen_reference_path_in_train_frac": round(len(train_paths & val_paths) / len(val_paths), 6),
    "val_seen_episodes_on_shared_reference_path": sum(1 for e in s_val if path_hash(e) in train_paths),
    "note": "S val_seen is episode-disjoint but not path-disjoint from S train.",
}

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(out, open(OUT, "w"), indent=2)
print(OUT)
print(json.dumps(out["s_split_overlap"], indent=2))
