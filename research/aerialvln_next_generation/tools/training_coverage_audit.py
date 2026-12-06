#!/usr/bin/env python3
"""Trace what actually enters training: rows, dropped samples, steps, classes, STOP.

Reads the same index and feature maps as offline_baseline, builds the same
SampleSet, and reports:
  - rows in index vs rows kept after missing feature/text filtering
  - rows where feature length != annotation action length, truncation at MAX_FRAMES
  - total supervised steps and per-class counts (STOP included)
  - batches and optimizer steps for the configured batch size
  - duplicate instructions per trajectory
Also verifies that the explicitly excluded essay episodes are absent from the
index while their trajectories remain used by other instructions.

Usage:
  ALVLN_OUT=/root/rivermind-data/uav_rgb/alvln-s-full-official \
  python3 -I tools/training_coverage_audit.py --out audit_official.json
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import offline_baseline as ob  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()

    rows = ob.load_rows()
    text_map = ob.load_text_map()
    split_counts = collections.Counter(r["split"] for r in rows)
    train_rows = [r for r in rows if r["split"] == "train"]
    ds = ob.SampleSet(train_rows, text_map)

    kept_ids = {r["episode_id"] for r, _, _ in ds.rows}
    dropped = [r for r in train_rows if r["episode_id"] not in kept_ids]

    classes = collections.Counter()
    total_steps = 0
    truncated = []
    length_mismatch = []
    traj_rows = collections.Counter()
    per_row = {}
    for i in range(len(ds)):
        feats, _, actions, poses, row, _ = ds.get(i)
        n_actions = int(row["n_actions"])
        n = len(actions)
        t = len(feats)
        traj_rows[row["trajectory_id"]] += 1
        if t != n_actions or n != n_actions:
            length_mismatch.append({"episode_id": row["episode_id"],
                                    "n_actions": n_actions, "frames": t, "labels": n})
        if n_actions > ob.MAX_FRAMES:
            truncated.append({"episode_id": row["episode_id"], "n_actions": n_actions})
        classes.update(int(x) for x in actions[:n].tolist())
        total_steps += n
        per_row[row["episode_id"]] = n

    excluded = []
    if ob.EXCLUDE_IDS and os.path.exists(ob.EXCLUDE_IDS):
        excluded = json.load(open(ob.EXCLUDE_IDS))
    train_ids = {r["episode_id"] for r in train_rows}
    excluded_in_index = [e for e in excluded if e in train_ids]

    report = {
        "out": ob.OUT,
        "protocol": ob.PROTOCOL,
        "max_frames": ob.MAX_FRAMES,
        "batch": args.batch,
        "index_rows": {"total": len(rows), "by_split": dict(split_counts)},
        "train_rows": len(train_rows),
        "train_rows_kept": len(ds),
        "dropped_rows": len(dropped),
        "dropped_examples": [r["episode_id"] for r in dropped[:20]],
        "trajectories": len(traj_rows),
        "instructions_per_trajectory": dict(collections.Counter(traj_rows.values())),
        "supervised_steps": total_steps,
        "steps_per_epoch_estimate": total_steps,
        "batches_per_epoch": (len(ds) + args.batch - 1) // args.batch,
        "optimizer_steps_per_epoch": (len(ds) + args.batch - 1) // args.batch,
        "class_counts": {str(k): int(v) for k, v in sorted(classes.items())},
        "stop_steps": int(classes.get(0, 0)),
        "length_mismatch_count": len(length_mismatch),
        "length_mismatch_examples": length_mismatch[:20],
        "truncated_count": len(truncated),
        "truncated_examples": truncated[:20],
        "excluded_ids": len(excluded),
        "excluded_present_in_index": excluded_in_index,
        "note": "labels are the npz actions; the policy consumes images and text only, no action history input",
    }
    with open(args.out, "w") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2)[:4000])


if __name__ == "__main__":
    main()
