#!/usr/bin/env python3
"""Closed-loop metrics with explicit STOP categories and oscillation.

The official SR counts any ended run within 20 m as success. This tool also
separates:
  success_stopped      stopped and final distance <= 20 m (correct active STOP)
  early_stop           stopped and final distance > 20 m
  wrong_goal_stop      stopped far from the true goal but within 20 m of the
                       same-start partner goal
  arrival_no_stop      came within 20 m at some point but never stopped
  final_success_no_stop ended within 20 m without STOP (max steps or collision)

Oscillation counts LEFT<->RIGHT (and MOVE_LEFT<->MOVE_RIGHT) sign flips per 100
actions. Runs are repeated because AirSim rendering is not deterministic.

Usage:
  python3 -I tools/closed_loop_analysis.py --gt .../AerialVLN-S_val_seen.json \
    --preds name=path.jsonl,name_r2=path2.jsonl --scene 3 --out result.json
"""
import argparse
import glob
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_metrics as em  # noqa: E402


def partner_goals(episodes, max_start_m=1.0, min_goal_m=10.0):
    out = {}
    for a in episodes:
        best = None
        for b in episodes:
            if b["episode_id"] == a["episode_id"]:
                continue
            if math.dist(a["start_position"], b["start_position"]) > max_start_m:
                continue
            gap = math.dist(a["goals"][0]["position"], b["goals"][0]["position"])
            if gap >= min_goal_m and (best is None or gap > best[0]):
                best = (gap, b)
        if best:
            out[a["episode_id"]] = (best[1]["goals"][0]["position"], best[0])
    return out


def flips(actions, pair):
    count = 0
    for a, b in zip(actions, actions[1:]):
        if a in pair and b in pair and a != b:
            count += 1
    return count


def analyse_file(path, gt_by_id, partners):
    preds = {}
    with open(path) as handle:
        for line in handle:
            row = json.loads(line)
            preds[row["episode_id"]] = row
    per = []
    for eid, pred in preds.items():
        gt = gt_by_id.get(eid)
        if gt is None:
            continue
        m = em.episode_metrics(gt, pred)
        positions = pred.get("positions") or []
        actions = pred.get("actions") or []
        stopped = bool(pred.get("stopped"))
        collision = bool(pred.get("collision"))
        goal = gt["goals"][0]["position"]
        ne = m["ne"]
        min_ne = min((em.distance_2d(p, goal) for p in positions), default=None)
        partner = partners.get(eid)
        partner_ne = (em.distance_2d(positions[-1], partner[0])
                      if partner and positions else None)
        n_turn = len(actions) or 1
        per.append({
            "episode_id": eid,
            "steps": len(actions),
            "stopped": stopped,
            "collision": collision,
            "ended": bool(pred.get("ended")),
            "ne": ne,
            "min_ne": None if min_ne is None else round(min_ne, 6),
            "osr": int(min_ne is not None and min_ne <= em.SUCCESS_RADIUS_M),
            "success_official": int(m["success_official"]),
            "success_stopped": int(stopped and ne is not None and ne <= em.SUCCESS_RADIUS_M),
            "early_stop": int(stopped and ne is not None and ne > em.SUCCESS_RADIUS_M),
            "wrong_goal_stop": int(stopped and ne is not None and ne > em.SUCCESS_RADIUS_M
                                   and partner_ne is not None
                                   and partner_ne <= em.SUCCESS_RADIUS_M),
            "arrival_no_stop": int((not stopped) and min_ne is not None
                                   and min_ne <= em.SUCCESS_RADIUS_M),
            "final_success_no_stop": int((not stopped) and ne is not None
                                         and ne <= em.SUCCESS_RADIUS_M),
            "strict_success": int(stopped and not collision and ne is not None
                                  and ne <= em.SUCCESS_RADIUS_M),
            "passed_near": int(min_ne is not None and min_ne <= em.SUCCESS_RADIUS_M
                               and ne is not None and ne > em.SUCCESS_RADIUS_M),
            "timeout_no_stop": int((not stopped) and (not collision)),
            "ndtw": m["ndtw"],
            "spl_gt_path": m["spl_gt_path"],
            "path_length_m": m["path_length_m"],
            "turn_flips": flips(actions, {2, 3}),
            "lateral_flips": flips(actions, {6, 7}),
            "turn_flips_per_100": round(flips(actions, {2, 3}) * 100.0 / n_turn, 4),
            "left_steps": actions.count(2),
            "right_steps": actions.count(3),
            "forward_steps": actions.count(1),
            "stop_actions": actions.count(0),
        })
    n = len(per)
    if n == 0:
        return {"path": path, "episodes": 0}
    mean = lambda key: round(sum(r[key] for r in per) / n, 6)
    return {
        "path": path,
        "episodes": n,
        "sr": mean("success_official"),
        "sr_stopped": mean("success_stopped"),
        "osr": mean("osr"),
        "ne": mean("ne"),
        "ndtw": mean("ndtw"),
        "spl_gt_path": mean("spl_gt_path"),
        "stopped_rate": mean("stopped"),
        "collision_rate": mean("collision"),
        "early_stop_rate": mean("early_stop"),
        "wrong_goal_stop_rate": mean("wrong_goal_stop"),
        "arrival_no_stop_rate": mean("arrival_no_stop"),
        "final_success_no_stop_rate": mean("final_success_no_stop"),
        "stop_correct_rate": round(
            sum(r["success_stopped"] for r in per)
            / max(sum(r["stopped"] for r in per), 1), 6),
        "strict_sr": mean("strict_success"),
        "stop_precision": round(
            sum(r["strict_success"] for r in per)
            / max(sum(r["stopped"] for r in per), 1), 6),
        "stop_recall": round(
            sum(r["strict_success"] for r in per)
            / max(sum(1 for r in per if r["osr"]), 1), 6),
        "stop_f1": round(
            2 * sum(r["strict_success"] for r in per)
            / max(sum(r["stopped"] for r in per) + sum(1 for r in per if r["osr"]), 1), 6),
        "passed_near_rate": mean("passed_near"),
        "timeout_no_stop_rate": mean("timeout_no_stop"),
        "turn_flips_per_100": mean("turn_flips_per_100"),
        "lateral_flips_per_100": round(
            sum(r["lateral_flips"] for r in per) * 100.0
            / max(sum(r["steps"] for r in per), 1), 4),
        "steps": round(sum(r["steps"] for r in per) / n, 2),
        "per_episode": per,
    }


def group_name(path):
    stem = os.path.basename(path)
    stem = re.sub(r"\.jsonl$", "", stem)
    stem = re.sub(r"_r\d+$", "", stem)
    return stem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True)
    parser.add_argument("--preds", required=True,
                        help="comma-separated name=path pairs, or a glob")
    parser.add_argument("--scene", type=int, default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    with open(args.gt) as handle:
        episodes = [e for e in json.load(handle)["episodes"]
                    if args.scene is None or e["scene_id"] == args.scene]
    gt_by_id = {e["episode_id"]: e for e in episodes}
    partners = partner_goals(episodes)

    items = []
    for chunk in args.preds.split(","):
        if "=" in chunk:
            name, path = chunk.split("=", 1)
            items.append((name, path))
        else:
            for path in sorted(glob.glob(chunk)):
                items.append((group_name(path), path))

    runs = []
    for name, path in items:
        result = analyse_file(path, gt_by_id, partners)
        result["name"] = name
        result["group"] = group_name(path)
        runs.append(result)

    groups = {}
    for r in runs:
        if r.get("episodes", 0) == 0:
            continue
        groups.setdefault(r["group"], []).append(r)
    summary = {}
    for group, rs in groups.items():
        keys = ["sr", "sr_stopped", "osr", "ne", "ndtw", "spl_gt_path", "stopped_rate",
                "early_stop_rate", "wrong_goal_stop_rate", "arrival_no_stop_rate",
                "final_success_no_stop_rate", "stop_correct_rate", "turn_flips_per_100",
                "steps"]
        summary[group] = {
            "runs": len(rs),
            "episodes_per_run": rs[0]["episodes"],
            **{k: {"mean": round(sum(r[k] for r in rs) / len(rs), 6),
                   "values": [r[k] for r in rs]} for k in keys},
        }
    report = {
        "schema": "alvln.closed_loop_analysis.v1",
        "gt": args.gt,
        "scene": args.scene,
        "note": ("official SR = ended and final XY <= 20 m; stopped SR requires an explicit "
                 "STOP; repeated runs are reported as mean and spread, never best-of"),
        "runs": runs,
        "groups": summary,
    }
    with open(args.out, "w") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({g: {k: v["mean"] for k, v in s.items() if isinstance(v, dict)}
                      for g, s in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
