#!/usr/bin/env python3
"""Closed-loop path check for instruction-swap runs.

For each prediction, the reference goal is the goal of the episode whose
instruction was actually fed to the policy (`instruction_episode_id`). For the
true and empty conditions it is the episode's own goal. Reported per condition:

  final_distance_to_instructed_goal   final XY distance to that goal
  min_distance_to_instructed_goal     closest approach
  progress                            (initial - final) / initial
  toward_rate                         15-90 degree bearing frames where the
                                      predicted LEFT/RIGHT matches the bearing sign
  final_distance_to_true_goal         whether the path moved to the instructed
                                      goal at the cost of the true goal

Yaw is rebuilt from the start rotation and the 15-degree turn actions, matching
the simulator's action semantics.

Usage:
  python3 -I tools/instruction_path_analysis.py --gt ... --preds "cl_A_*.jsonl" --out a_path.json
"""
import argparse
import glob
import json
import math
import os

TURN_RAD = math.radians(15.0)


def yaw_from_wxyz(w, x, y, z):
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def dist2(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def analyse_one(gt, pred, goals):
    positions = pred.get("positions") or []
    actions = pred.get("actions") or []
    if not positions:
        return None
    mode = pred.get("instruction_mode", "true")
    if mode in ("true", "empty"):
        ref_goal = gt["goals"][0]["position"]
    elif pred.get("partner_goal"):
        ref_goal = pred["partner_goal"]
    else:
        other = goals.get(pred.get("instruction_episode_id"))
        ref_goal = other["goals"][0]["position"] if other else gt["goals"][0]["position"]
    true_goal = gt["goals"][0]["position"]
    yaw = yaw_from_wxyz(*gt["start_rotation"])
    d0 = dist2(positions[0], ref_goal)
    toward = away = turn_frames = 0
    for t, action in enumerate(actions):
        if t:
            a = actions[t - 1]
            if a == 3:
                yaw += TURN_RAD
            elif a == 2:
                yaw -= TURN_RAD
        if t >= len(positions):
            break
        bearing = (math.atan2(ref_goal[1] - positions[t][1],
                              ref_goal[0] - positions[t][0]) - yaw + math.pi) % (
            2 * math.pi) - math.pi
        if math.radians(15) <= abs(bearing) <= math.radians(90):
            turn_frames += 1
            if (action == 2 and bearing < 0) or (action == 3 and bearing > 0):
                toward += 1
            elif (action == 2 and bearing > 0) or (action == 3 and bearing < 0):
                away += 1
    final = positions[-1]
    ref_final = dist2(final, ref_goal)
    min_ref = min(dist2(p, ref_goal) for p in positions)
    return {
        "episode_id": gt["episode_id"],
        "instruction_mode": mode,
        "instruction_episode_id": pred.get("instruction_episode_id"),
        "steps": len(actions),
        "stopped": bool(pred.get("stopped")),
        "initial_distance_m": round(d0, 4),
        "final_distance_to_instructed_goal_m": round(ref_final, 4),
        "min_distance_to_instructed_goal_m": round(min_ref, 4),
        "progress": round((d0 - ref_final) / d0, 6) if d0 > 0 else None,
        "final_distance_to_true_goal_m": round(dist2(final, true_goal), 4),
        "turn_frames": turn_frames,
        "toward_steps": toward,
        "away_steps": away,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True)
    parser.add_argument("--preds", required=True, help="comma-separated globs")
    parser.add_argument("--scene", type=int, default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    with open(args.gt) as handle:
        episodes = [e for e in json.load(handle)["episodes"]
                    if args.scene is None or e["scene_id"] == args.scene]
    gt_by_id = {e["episode_id"]: e for e in episodes}
    goals = gt_by_id

    rows = []
    for chunk in args.preds.split(","):
        for path in sorted(glob.glob(chunk)):
            with open(path) as handle:
                for line in handle:
                    pred = json.loads(line)
                    gt = gt_by_id.get(pred["episode_id"])
                    if gt is None:
                        continue
                    row = analyse_one(gt, pred, goals)
                    if row is not None:
                        row["file"] = os.path.basename(path)
                        rows.append(row)

    groups = {}
    for row in rows:
        groups.setdefault(row["instruction_mode"], []).append(row)
    summary = {}
    for mode, rs in groups.items():
        n = len(rs)
        agg = {
            "rows": n,
            "episodes_per_run": len({r["episode_id"] for r in rs}),
            "steps": round(sum(r["steps"] for r in rs) / n, 4),
            "stopped_rate": round(sum(r["stopped"] for r in rs) / n, 6),
            "initial_distance_m": round(sum(r["initial_distance_m"] for r in rs) / n, 4),
            "final_distance_to_instructed_goal_m": round(
                sum(r["final_distance_to_instructed_goal_m"] for r in rs) / n, 4),
            "min_distance_to_instructed_goal_m": round(
                sum(r["min_distance_to_instructed_goal_m"] for r in rs) / n, 4),
            "progress": round(sum(r["progress"] for r in rs) / n, 6),
            "final_distance_to_true_goal_m": round(
                sum(r["final_distance_to_true_goal_m"] for r in rs) / n, 4),
            "toward_rate": round(
                sum(r["toward_steps"] for r in rs)
                / max(sum(r["turn_frames"] for r in rs), 1), 6),
            "away_rate": round(
                sum(r["away_steps"] for r in rs)
                / max(sum(r["turn_frames"] for r in rs), 1), 6),
            "turn_frames": sum(r["turn_frames"] for r in rs),
            "per_row": rs,
        }
        summary[mode] = agg
    report = {
        "schema": "alvln.instruction_path_analysis.v1",
        "gt": args.gt,
        "scene": args.scene,
        "note": ("reference goal is the goal of the instruction actually used; "
                 "progress = (initial - final) / initial distance to that goal"),
        "groups": summary,
    }
    with open(args.out, "w") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_row"}
                      for k, v in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
