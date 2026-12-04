#!/usr/bin/env python3
"""Extract complete per-step trajectories for each actually observed endpoint type.

Types:
  normal_success   t5_640_val tr_1_1 (agent_stop, within radius)
  budget_far      t5_640_val tr_5_5 (budget_exhausted, min distance 1.845 m)
  budget_in_radius_unlabeled t5_640_train 841012/tr_19_8 (last pose < 1 m, no STOP row)
  collision       t5_640_train 841150/tr_5_17 (truncated_on_collision)
  closed_loop_budget task73 (75 steps, no FORWARD, no STOP)
No timeout terminal exists in these artifacts; the script records that fact.

Read-only; writes terminal_examples.json in work/stop.
"""
import json
import math
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VAL = "/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/collect_val"
TRAIN = "/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/collect_train"
TASK73 = "/root/rivermind-data/uav_rgb/task73-v1-cfsitl-Yqw7XH/episode/sage3d_839992/tr_1_0"

EXAMPLES = [
    ("normal_success", VAL, "sage3d_839992/tr_1_1"),
    ("budget_far", VAL, "sage3d_839992/tr_5_5"),
    ("budget_in_radius_unlabeled", TRAIN, "sage3d_841012/tr_19_8"),
    ("collision", TRAIN, "sage3d_841150/tr_5_17"),
]


def collect(ep_dir, task73=False):
    if task73:
        manifest_path = os.path.join(ep_dir, "episode_manifest.json")
    else:
        manifest_path = os.path.join(ep_dir, "episode_manifest.json")
    manifest = json.load(open(manifest_path))
    rows = [json.loads(line) for line in open(os.path.join(ep_dir, "actions.jsonl")) if line.strip()]
    waypoint = manifest.get("waypoint") or {}
    stop_radius = manifest.get("stop_radius")
    steps = []
    for row in rows:
        pose = row.get("pose_before") or {}
        after = row.get("pose_gt") or {}
        dist = (math.hypot(pose["x"] - waypoint["x"], pose["y"] - waypoint["y"])
                if waypoint and "x" in pose else None)
        dist_after = (math.hypot(after["x"] - waypoint["x"], after["y"] - waypoint["y"])
                      if waypoint and "x" in after else None)
        steps.append({
            "step": row.get("step"),
            "action_expert": row.get("action_expert"),
            "action_executed": row.get("action_executed"),
            "stop_requested": row.get("stop_requested"),
            "stop_expert": row.get("stop_expert"),
            "near_goal": row.get("near_goal"),
            "collision": row.get("collision"),
            "frame": row.get("frame"),
            "pose_before": pose,
            "yaw_before": row.get("yaw_before"),
            "pose_gt": after,
            "displacement_m": row.get("displacement_m"),
            "distance_to_waypoint_m": dist,
            "distance_after_m": dist_after,
        })
    return {
        "path": ep_dir,
        "vln": manifest.get("vln"),
        "waypoint": waypoint,
        "stop_radius": stop_radius,
        "teacher": manifest.get("teacher"),
        "teacher_version": manifest.get("teacher_version"),
        "teacher_clearance": manifest.get("teacher_clearance"),
        "terminal_reason": manifest.get("terminal_reason"),
        "stopped_by_agent": manifest.get("stopped_by_agent"),
        "stopped_on_collision": manifest.get("stopped_on_collision"),
        "truncated_on_collision": manifest.get("truncated_on_collision"),
        "completed": manifest.get("completed"),
        "requested_steps": manifest.get("requested_steps"),
        "num_steps": manifest.get("num_steps"),
        "post_stop_records": "none: run_episode breaks immediately after the STOP step; actions.jsonl ends at the STOP row",
        "steps": steps,
    }


def main():
    report = {"timeout_terminal": "not present in t5-640 or task73 artifacts; timeout is only a policy-failure path (invalid/timeout) and an external runner wall clock",
              "examples": {}}
    for label, root, key in EXAMPLES:
        report["examples"][label] = collect(os.path.join(root, key))
    report["examples"]["closed_loop_budget"] = collect(TASK73, task73=True)
    with open(os.path.join(HERE, "terminal_examples.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=1)
    for label, ep in report["examples"].items():
        print(label, ep["terminal_reason"], "steps", len(ep["steps"]),
              "stop_rows", sum(1 for row in ep["steps"] if row["stop_requested"]))


if __name__ == "__main__":
    main()
