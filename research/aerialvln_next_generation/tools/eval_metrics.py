#!/usr/bin/env python3
"""Official-style AerialVLN metrics, independent of the simulator.

This module scores predicted trajectories against AerialVLN annotations. It does
not run a simulator and does not train a policy. Two protocols are kept separate:

  official: success = ended (is_end) and final XY distance <= 20 m
  deployment: success = stopped and not collision and final XY distance <= radius
              and stable_termination is not False

The official protocol follows AirVLN's code (`is_end and distance <= 20`), not
the paper's prose. `ended` may come from STOP, collision, or max steps; the
caller must record which one. SDTW uses 3D DTW and the official 20 m constant.

Input GT: AerialVLN/AerialVLN-S episode JSON, or unified JSONL.
Input predictions: JSONL with
  {"episode_id": "...", "positions": [[x,y,z], ...], "actions": [...],
   "stopped": bool, "ended": bool, "collision": bool,
   "stable_termination": bool|null, "failure_reason": "..."}
"""
import argparse
import json
import math
import os
import sys
from collections import Counter

SUCCESS_RADIUS_M = 20.0


def distance_2d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def distance_3d(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def dtw_distance(seq_a, seq_b):
    """Exact DTW with Euclidean 3D cost; returns unnormalized distance."""
    if not seq_a or not seq_b:
        return float("inf")
    prev = [float("inf")] * (len(seq_b) + 1)
    prev[0] = 0.0
    for a in seq_a:
        cur = [float("inf")] * (len(seq_b) + 1)
        for j, b in enumerate(seq_b, start=1):
            cost = distance_3d(a, b)
            cur[j] = cost + min(prev[j], cur[j - 1], prev[j - 1])
        prev = cur
    return prev[-1]


def ndtw(pred_positions, gt_positions, success_radius=SUCCESS_RADIUS_M):
    if not pred_positions or not gt_positions:
        return 0.0
    raw = dtw_distance(pred_positions, gt_positions)
    return math.exp(-raw / (len(gt_positions) * success_radius))


def path_coverage(pred_positions, gt_positions, radius=SUCCESS_RADIUS_M):
    """Path coverage PC in [0, 1]: mean exp(-min_dist(r, pred) / radius) over reference points."""
    if not pred_positions or not gt_positions:
        return 0.0
    scores = []
    for ref_pt in gt_positions:
        d_min = min(distance_3d(p, ref_pt[:3]) for p in pred_positions)
        scores.append(math.exp(-d_min / radius))
    return sum(scores) / len(scores)


def episode_metrics(gt, pred, protocol="official", radius=SUCCESS_RADIUS_M,
                    require_stop_for_paper=False):
    goal = gt["goals"][0]["position"]
    ref = gt["reference_path"]
    positions = pred.get("positions") or []
    actions = pred.get("actions") or []
    stopped = bool(pred.get("stopped"))
    collision = bool(pred.get("collision"))
    ended = pred.get("ended")
    if ended is None:
        ended = stopped or collision

    result = {
        "episode_id": gt["episode_id"],
        "requested": True,
        "scored": bool(positions),
        "num_positions": len(positions),
        "num_actions": len(actions),
        "stopped": stopped,
        "collision": collision,
        "ended": bool(ended),
        "failure_reason": pred.get("failure_reason"),
    }
    if not positions:
        result.update({
            "ne": None, "ne_3d": None, "osr": 0, "sr": 0, "ndtw": 0.0, "sdtw": 0.0, "cls": 0.0,
            "success_official": 0, "success_paper_stop": 0, "success_strict": 0, "success_deployment": 0,
            "path_length_m": None, "spl_gt_path": None,
        })
        return result

    final = positions[-1]
    ne = distance_2d(final, goal)
    ne_3d = distance_3d(final, goal[:3])
    osr = float(any(distance_2d(p, goal) <= radius for p in positions))
    success_official = float(bool(ended) and ne <= radius)
    success_paper = float(stopped and ne <= radius)
    success_strict = float(stopped and not collision and ne <= radius and abs(final[2] - goal[2]) <= 5.0)
    deployment_radius = pred.get("deployment_radius_m", 1.5)
    stable = pred.get("stable_termination")
    success_deployment = float(
        stopped and not collision and ne <= deployment_radius and stable is not False
    )
    n = ndtw(positions, ref, success_radius=radius)
    pc = path_coverage(positions, ref, radius=radius)
    path_len = sum(distance_3d(positions[i], positions[i - 1]) for i in range(1, len(positions)))
    gt_len = sum(distance_3d(ref[i][:3], ref[i - 1][:3]) for i in range(1, len(ref)))
    denom = max(path_len, gt_len)
    spl = success_official * (gt_len / denom) if denom > 0 else float(success_official)
    epl = pc * gt_len
    cls_denom = epl + abs(epl - path_len)
    cls_score = pc * (epl / cls_denom) if cls_denom > 0 else 0.0
    first_ring = next((i for i, p in enumerate(positions) if distance_2d(p, goal) <= radius), None)

    result.update({
        "ne": round(ne, 6),
        "ne_3d": round(ne_3d, 6),
        "osr": osr,
        "sr": success_official if protocol == "official" else success_deployment,
        "success_official": success_official,
        "success_paper_stop": success_paper,
        "success_strict": success_strict,
        "success_deployment": success_deployment,
        "ndtw": round(n, 6),
        "sdtw": round(success_official * n, 6),
        "cls": round(cls_score, 6),
        "path_length_m": round(path_len, 6),
        "gt_path_length_m": round(gt_len, 6),
        "spl_gt_path": round(spl, 6),
        "first_ring_step": first_ring,
        "stop_distance_2d_m": round(ne, 6),
    })
    if require_stop_for_paper:
        result["sr"] = success_paper
    return result


def load_gt(path, fmt="alvln"):
    episodes = {}
    if fmt == "unified":
        with open(path) as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    episodes[row["episode_id"]] = {
                        "episode_id": row["episode_id"],
                        "goals": row["goals"],
                        "reference_path": row["reference_path"]["points_xyz_rpy"],
                    }
    else:
        with open(path) as handle:
            data = json.load(handle)
        for row in data["episodes"]:
            episodes[row["episode_id"]] = {
                "episode_id": row["episode_id"],
                "goals": row["goals"],
                "reference_path": row["reference_path"],
            }
    return episodes


def load_predictions(path):
    predictions = {}
    duplicates = []
    with open(path) as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            eid = row["episode_id"]
            if eid in predictions:
                duplicates.append(eid)
            predictions[eid] = row
    return predictions, duplicates


def aggregate(rows, requested_ids, missing_ids, duplicate_ids, protocol):
    scored = [r for r in rows if r["scored"]]
    requested = len(requested_ids)

    def mean_scored(key):
        vals = [r[key] for r in scored if r.get(key) is not None]
        return round(sum(vals) / len(vals), 6) if vals else None

    def mean_requested(key):
        # Missing predictions are failures, not excluded from the denominator.
        if not requested:
            return None
        return round(sum(r.get(key, 0) or 0 for r in rows) / requested, 6)

    return {
        "protocol": protocol,
        "requested": requested,
        "scored": len(scored),
        "missing": len(missing_ids),
        "duplicates": len(duplicate_ids),
        "missing_episode_ids": sorted(missing_ids),
        "duplicate_episode_ids": sorted(duplicate_ids),
        "sr": mean_requested("sr"),
        "sr_scored": mean_scored("sr"),
        "osr": mean_requested("osr"),
        "ne": mean_scored("ne"),
        "ndtw": mean_scored("ndtw"),
        "sdtw": mean_requested("sdtw"),
        "cls": mean_scored("cls"),
        "spl_gt_path": mean_requested("spl_gt_path"),
        "collision_rate": mean_scored("collision"),
        "stopped_rate": mean_scored("stopped"),
        "official_success": mean_requested("success_official"),
        "paper_stop_success": mean_requested("success_paper_stop"),
        "strict_success": mean_requested("success_strict"),
        "deployment_success": mean_requested("success_deployment"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True)
    parser.add_argument("--gt-format", choices=["alvln", "unified"], default="alvln")
    parser.add_argument("--pred", required=True)
    parser.add_argument("--protocol", choices=["official", "deployment"], default="official")
    parser.add_argument("--radius", type=float, default=SUCCESS_RADIUS_M)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    gt = load_gt(args.gt, args.gt_format)
    preds, duplicates = load_predictions(args.pred)
    missing = set(gt) - set(preds)
    rows = []
    for eid, episode in gt.items():
        if eid in preds:
            rows.append(episode_metrics(episode, preds[eid], protocol=args.protocol, radius=args.radius))
    summary = aggregate(rows, list(gt), missing, duplicates, args.protocol)
    summary["per_episode"] = rows
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as handle:
            json.dump(summary, handle, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_episode"}, indent=2))
    return 0 if not missing and not duplicates else 1


if __name__ == "__main__":
    raise SystemExit(main())
