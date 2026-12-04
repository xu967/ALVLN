#!/usr/bin/env python3
"""Build a compact per-episode cache for the AerialVLN version audit.

Reads the four original AerialVLN annotations and the three variant sets.
Test splits store only aggregate-safe fields (no instruction text, no
actions/goals, which the released files do not contain anyway).
"""
import ast
import hashlib
import json
import os
import pickle
import sys

ORIG = "/root/rivermind-data/uav_rgb/downloads/AerialVLN"
VAR = "/root/rivermind-data/scratch_audit/nextgen/variants"
OUT = "/tmp/aerialvln_audit/episode_cache.pkl"

FILES = {
    ("AerialVLN", "train"): f"{ORIG}/train.json",
    ("AerialVLN", "val_seen"): f"{ORIG}/val_seen.json",
    ("AerialVLN", "val_unseen"): f"{ORIG}/val_unseen.json",
    ("AerialVLN", "test"): f"{ORIG}/test.json",
    ("AerialVLN-S", "train"): f"{VAR}/AerialVLN-S_train.json",
    ("AerialVLN-S", "val_seen"): f"{VAR}/AerialVLN-S_val_seen.json",
    ("AerialVLN-S", "val_unseen"): f"{VAR}/AerialVLN-S_val_unseen.json",
    ("AerialVLN-S", "test"): f"{VAR}/AerialVLN-S_test.json",
    ("AerialVLN-Verified", "train"): f"{VAR}/AerialVLN-Verified_train.json",
    ("AerialVLN-Verified", "val_seen"): f"{VAR}/AerialVLN-Verified_val_seen.json",
    ("AerialVLN-Verified", "val_unseen"): f"{VAR}/AerialVLN-Verified_val_unseen.json",
    ("AerialVLN-Verified", "test"): f"{VAR}/AerialVLN-Verified_test.json",
    ("AerialVLN-S-Verified", "train"): f"{VAR}/AerialVLN-S-Verified_train.json",
    ("AerialVLN-S-Verified", "val_seen"): f"{VAR}/AerialVLN-S-Verified_val_seen.json",
    ("AerialVLN-S-Verified", "val_unseen"): f"{VAR}/AerialVLN-S-Verified_val_unseen.json",
    ("AerialVLN-S-Verified", "test"): f"{VAR}/AerialVLN-S-Verified_test.json",
}


def maybe_literal(value):
    """The released files use native JSON, but tolerate stringified fields."""
    if isinstance(value, str):
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value
    return value


def instruction_text(ins):
    ins = maybe_literal(ins)
    if isinstance(ins, dict):
        return ins.get("instruction_text", "")
    return str(ins)


def goal_position(goals):
    goals = maybe_literal(goals)
    if isinstance(goals, list) and goals:
        g = goals[0]
        if isinstance(g, dict):
            return tuple(g.get("position", []))
        return tuple(g)
    return ()


def path_key(start, goal):
    return (tuple(round(float(x), 3) for x in start),
            tuple(round(float(x), 3) for x in goal))


def short_hash(obj):
    return hashlib.sha1(repr(obj).encode("utf-8")).hexdigest()[:16]


def main():
    cache = {}
    for (version, split), path in FILES.items():
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        eps = data["episodes"]
        is_test = split == "test"
        out = []
        for e in eps:
            start = tuple(round(float(x), 6) for x in e.get("start_position", []))
            row = {
                "episode_id": e.get("episode_id"),
                "trajectory_id": e.get("trajectory_id"),
                "scene_id": e.get("scene_id"),
                "start": start,
            }
            if is_test:
                ins = instruction_text(e.get("instruction", ""))
                row["instr_len"] = len(ins)
                row["instr_hash"] = short_hash(ins)
            else:
                goals = maybe_literal(e.get("goals", []))
                goal = goal_position(goals)
                actions = maybe_literal(e.get("actions", []))
                actions = [int(a) for a in actions] if isinstance(actions, list) else []
                ref = maybe_literal(e.get("reference_path", []))
                row.update({
                    "instr": instruction_text(e.get("instruction", "")),
                    "goal": goal,
                    "actions": tuple(actions),
                    "n_actions": len(actions),
                    "ref_n": len(ref) if isinstance(ref, list) else 0,
                    "ref_hash": short_hash(ref),
                    "path_key": list(start) + list(goal),
                })
            out.append(row)
        cache[(version, split)] = out
        print(f"{version:24s} {split:10s} {len(out):6d}", flush=True)
    with open(OUT, "wb") as fh:
        pickle.dump(cache, fh, protocol=4)
    print(f"wrote {OUT} ({os.path.getsize(OUT)} bytes)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] != "--help":
        OUT = sys.argv[1]
    main()
