#!/usr/bin/env python3
"""Derive frame counts for GeoECPT trajectories cleanly assignable to one AerialVLN-S split.

Input:
  - EVIDENCE/json/geoecpt_metadata_audit.json  (per_trajectory T_actions)
  - EVIDENCE/json/geoecpt_alignment_audit.json (per_trajectory raw_episode_ids)
  - /root/rivermind-data/scratch_audit/nextgen/variants/AerialVLN-S_{split}.json
Output:
  - EVIDENCE/json/geoecpt_clean_frames.json
"""
import json
import os
from collections import Counter, defaultdict

BASE = "/root/rivermind-data/scratch_audit/nextgen"
EVID = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "json")
OUT = os.path.join(EVID, "geoecpt_clean_frames.json")
SPLITS = ["train", "val_seen", "val_unseen", "test"]

s_episode_to_split = {}
for split in SPLITS:
    path = f"{BASE}/variants/AerialVLN-S_{split}.json"
    for episode in json.load(open(path))["episodes"]:
        s_episode_to_split[episode["episode_id"]] = split

meta = json.load(open(os.path.join(EVID, "geoecpt_metadata_audit.json")))
align = json.load(open(os.path.join(EVID, "geoecpt_alignment_audit.json")))
frames = {row["trajectory_id"]: row["T_actions"] for row in meta["per_trajectory"]}

clean = defaultdict(lambda: {"trajectories": [], "episodes": 0, "frames": 0})
for row in align["per_trajectory"]:
    splits = {s_episode_to_split.get(e, "not_in_S") for e in row["raw_episode_ids"]}
    if len(splits) != 1:
        continue
    split = next(iter(splits))
    clean[split]["trajectories"].append(row["trajectory_id"])
    clean[split]["episodes"] += len(row["raw_episode_ids"])
    clean[split]["frames"] += frames.get(row["trajectory_id"], 0)

out = {
    "schema": "geoecpt.clean_frames.v1",
    "definition": "all raw episodes of the trajectory map to exactly one AerialVLN-S split; frames are T_actions",
    "s_source": f"{BASE}/variants/AerialVLN-S_*.json",
    "by_split": {},
    "total_frames_all_npz": sum(frames.values()),
    "note": "S train 90,082 frames is the sum for the 792 trajectory_ids listed under by_split.train.",
}
for split in SPLITS + ["not_in_S"]:
    row = clean[split]
    out["by_split"][split] = {
        "n_trajectories": len(row["trajectories"]),
        "n_episodes": row["episodes"],
        "frames": row["frames"],
        "trajectory_ids": sorted(row["trajectories"]),
    }
json.dump(out, open(OUT, "w"), indent=2)
print(OUT)
print({k: {kk: vv for kk, vv in v.items() if kk != "trajectory_ids"} for k, v in out["by_split"].items()})
