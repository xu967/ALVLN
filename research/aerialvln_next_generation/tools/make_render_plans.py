#!/usr/bin/env python3
"""把待渲染轨迹拆成两批：先 val（评估要用），再 train-only。

同一 trajectory 只出现一次。val 批包含 val_seen 与 val_unseen 的全部轨迹
（含与 train 共享的 293 条），train 批只包含 train 独有的轨迹。

  /root/rivermind-data/uav_rgb/envs/airvln/bin/python -I tools/make_render_plans.py \\
    --out /root/rivermind-data/uav_rgb/alvln-data-audit
"""
from __future__ import annotations

import argparse
import collections
import json
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--s-dir", default="/root/rivermind-data/scratch_audit/nextgen/variants")
    parser.add_argument("--audit", default="/root/rivermind-data/uav_rgb/alvln-data-audit/audit.json")
    parser.add_argument("--out", default="/root/rivermind-data/uav_rgb/alvln-data-audit")
    args = parser.parse_args()

    missing = set()
    with open(os.path.join(args.out, "render_plan.json")) as handle:
        full_plan = json.load(handle)
    for entries in full_plan.values():
        for entry in entries:
            missing.add(entry["trajectory_id"])

    episodes = {}
    for split in ("train", "val_seen", "val_unseen"):
        with open(os.path.join(args.s_dir, f"AerialVLN-S_{split}.json")) as handle:
            episodes[split] = json.load(handle)["episodes"]

    def traj_info(eps):
        out = {}
        for ep in eps:
            out.setdefault(ep["trajectory_id"], {
                "trajectory_id": ep["trajectory_id"],
                "scene": int(ep["scene_id"]),
                "steps": len(ep["actions"]),
                "instructions": 0,
            })
        for ep in eps:
            out[ep["trajectory_id"]]["instructions"] += 1
        return out

    info = {}
    for split in episodes:
        for tid, rec in traj_info(episodes[split]).items():
            info[tid] = rec

    val_tids = set(traj_info(episodes["val_seen"])) | set(traj_info(episodes["val_unseen"]))
    train_tids = set(traj_info(episodes["train"]))

    val_plan = collections.defaultdict(list)
    train_plan = collections.defaultdict(list)
    skipped = 0
    for tid in sorted(missing):
        if tid not in info:
            skipped += 1  # test 轨迹没有动作，无法渲染
            continue
        rec = info[tid]
        entry = {"trajectory_id": tid, "steps": rec["steps"], "instructions": rec["instructions"]}
        if tid in val_tids:
            val_plan[str(rec["scene"])].append(entry)
        elif tid in train_tids:
            train_plan[str(rec["scene"])].append(entry)

    for name, plan in (("render_plan_val.json", val_plan), ("render_plan_train.json", train_plan)):
        with open(os.path.join(args.out, name), "w") as handle:
            json.dump({k: sorted(v, key=lambda x: x["trajectory_id"]) for k, v in sorted(plan.items())},
                      handle, indent=2)
        steps = sum(e["steps"] for entries in plan.values() for e in entries)
        print(name, "scenes", len(plan), "trajs", sum(len(v) for v in plan.values()), "steps", steps)


if __name__ == "__main__":
    main()
