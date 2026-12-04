#!/usr/bin/env python3
"""Read-only STOP label audit for ALVLN T05 datasets.

Recomputes the teacher/collector stop condition (euclidean distance in the xy
plane from the action-time pose to the episode waypoint <= manifest stop_radius)
and compares it with the recorded actions.jsonl field stop_requested.

No model inference, no GPU, no writes outside the directory passed via --out.

Usage:
  python3 -I scan_stop_labels.py \
      --dataset t5_640_val=/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/collect_val \
      --dataset t5_640_train=/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/collect_train \
      --dataset t5_full_val=/root/rivermind-data/uav_rgb/t5-full-1155/val \
      --out /root/.../work/stop
"""
import argparse
import json
import math
import os
import sys

STOP_ACTION_NAMES = ["SAFE_NEUTRAL", "FORWARD_SLOW", "YAW_LEFT", "YAW_RIGHT"]


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def dist_xy(pose, waypoint):
    return math.hypot(float(pose["x"]) - float(waypoint["x"]),
                      float(pose["y"]) - float(waypoint["y"]))


def find_episodes(root):
    found = []
    for dirpath, _dirnames, filenames in os.walk(root):
        if "episode_manifest.json" in filenames:
            found.append(dirpath)
    return sorted(found)


def resolve_waypoint(manifest, ep_dir):
    wp = manifest.get("waypoint")
    if isinstance(wp, dict) and "x" in wp and "y" in wp:
        return wp, "manifest.waypoint"
    scene_path = os.path.join(ep_dir, "scene.json")
    if os.path.isfile(scene_path):
        try:
            scene = load_json(scene_path)
        except (OSError, ValueError):
            scene = {}
        for key in ("waypoint", "goal_waypoint", "goal"):
            cand = scene.get(key) if isinstance(scene, dict) else None
            if isinstance(cand, dict) and "x" in cand and "y" in cand:
                return cand, "scene.json:" + key
        routes = scene.get("routes") if isinstance(scene, dict) else None
        if isinstance(routes, list) and routes:
            cand = routes[0].get("waypoint")
            if isinstance(cand, dict) and "x" in cand and "y" in cand:
                return cand, "scene.json:routes[0].waypoint"
    return None, None


def analyze_episode(ep_dir, dataset, split):
    manifest = load_json(os.path.join(ep_dir, "episode_manifest.json"))
    actions_path = os.path.join(ep_dir, "actions.jsonl")
    rows = read_jsonl(actions_path) if os.path.isfile(actions_path) else []
    wp, wp_source = resolve_waypoint(manifest, ep_dir)
    stop_radius = manifest.get("stop_radius")
    has_label_field = any("stop_requested" in row for row in rows)
    has_expert_field = any("stop_expert" in row for row in rows)

    per_step = []
    mismatches = []
    near_negatives = []
    positives = []
    label_pos = 0
    recomputed_pos = 0
    for index, row in enumerate(rows):
        pose_before = row.get("pose_before")
        pose_gt = row.get("pose_gt")
        rec = None
        rec_after = None
        if wp is not None and isinstance(pose_before, dict) and "x" in pose_before:
            rec = dist_xy(pose_before, wp)
        if wp is not None and isinstance(pose_gt, dict) and "x" in pose_gt:
            rec_after = dist_xy(pose_gt, wp)
        label = row.get("stop_requested")
        expert = row.get("stop_expert")
        pred = None
        if rec is not None and isinstance(stop_radius, (int, float)):
            pred = rec <= float(stop_radius)
        item = {
            "dataset": dataset,
            "split": split,
            "episode_key": os.path.relpath(ep_dir, os.path.dirname(os.path.dirname(ep_dir))),
            "episode_path": ep_dir,
            "step": row.get("step", index),
            "label_stop_requested": label,
            "label_stop_expert": expert,
            "near_goal": row.get("near_goal"),
            "action_expert": row.get("action_expert"),
            "action_executed": row.get("action_executed"),
            "dist_before_m": rec,
            "dist_after_m": rec_after,
            "recomputed_stop": pred,
            "frame": row.get("frame"),
            "displacement_m": row.get("displacement_m"),
            "pose_before": pose_before,
            "pose_gt": pose_gt,
        }
        per_step.append(item)
        if label is True:
            label_pos += 1
            positives.append(item)
        if pred is True:
            recomputed_pos += 1
            if has_label_field and label is not True:
                near_negatives.append(item)
        if pred is not None and has_label_field and pred != bool(label):
            mismatches.append(item)

    stop_rows = [item for item in per_step if item["label_stop_requested"] is True]
    final = per_step[-1] if per_step else None
    stop_is_final = bool(stop_rows) and bool(final) and stop_rows[-1]["step"] == final["step"]
    rows_after_stop = (len(per_step) - 1 - per_step.index(stop_rows[0])) if stop_rows else None
    min_dist = min((item["dist_before_m"] for item in per_step
                    if item["dist_before_m"] is not None), default=None)
    final_dist = None
    if per_step:
        final_dist = per_step[-1]["dist_after_m"]
        if final_dist is None:
            final_dist = per_step[-1]["dist_before_m"]

    episode = {
        "dataset": dataset,
        "split": split,
        "key": os.path.relpath(ep_dir, os.path.dirname(os.path.dirname(ep_dir))),
        "path": ep_dir,
        "scene_id": manifest.get("scene_id"),
        "teacher": manifest.get("teacher"),
        "teacher_version": manifest.get("teacher_version"),
        "teacher_clearance": manifest.get("teacher_clearance"),
        "hold_s": manifest.get("hold_s"),
        "stop_radius": stop_radius,
        "waypoint_source": wp_source,
        "waypoint": wp,
        "reach_radius_m": manifest.get("reach_radius_m"),
        "terminal_reason": manifest.get("terminal_reason"),
        "stopped_by_agent": manifest.get("stopped_by_agent"),
        "stopped_on_goal": manifest.get("stopped_on_goal"),
        "num_steps_declared": manifest.get("num_steps"),
        "requested_steps": manifest.get("requested_steps"),
        "frames": len(rows),
        "has_stop_requested_field": has_label_field,
        "has_stop_expert_field": has_expert_field,
        "label_stop_positive": label_pos,
        "recomputed_stop_positive": recomputed_pos,
        "stop_is_final": stop_is_final,
        "rows_after_first_stop": rows_after_stop,
        "min_dist_before_m": min_dist,
        "final_pose_dist_m": final_dist,
        "vln_text": (manifest.get("vln") or {}).get("text"),
        "vln_goal_object": (manifest.get("vln") or {}).get("goal_object"),
        "vln_key": (manifest.get("vln") or {}).get("key"),
        "mismatch_count": len(mismatches),
        "near_goal_negative_count": len(near_negatives),
        "positives": positives,
        "mismatches": mismatches,
        "near_goal_negatives": near_negatives,
        "final_step": final,
        "_per_step": per_step,
    }
    return episode


def summarize(episodes):
    labeled = [ep for ep in episodes if ep["has_stop_requested_field"]]
    total_rows = sum(ep["frames"] for ep in labeled)
    label_pos = sum(ep["label_stop_positive"] for ep in labeled)
    recomputed_pos = sum(ep["recomputed_stop_positive"] for ep in labeled)
    tp = sum(1 for ep in labeled for item in ep["positives"] if item["recomputed_stop"] is True)
    fn = sum(1 for ep in labeled for item in ep["positives"] if item["recomputed_stop"] is False)
    fp = sum(len(ep["near_goal_negatives"]) for ep in labeled)
    tn = total_rows - tp - fn - fp
    mismatches = sum(ep["mismatch_count"] for ep in labeled)
    return {
        "episodes": len(episodes),
        "labeled_episodes": len(labeled),
        "labeled_rows": total_rows,
        "label_stop_positive": label_pos,
        "recomputed_stop_positive": recomputed_pos,
        "true_positive": tp,
        "false_negative": fn,
        "false_positive": fp,
        "true_negative": tn,
        "mismatch_rows": mismatches,
        "agreement": ((total_rows - mismatches) / total_rows) if total_rows else None,
        "stop_positive_rate": (label_pos / total_rows) if total_rows else None,
        "near_goal_negative_rate_among_nonstop": (fp / (total_rows - label_pos)) if total_rows > label_pos else None,
        "stop_is_final_rate": (sum(1 for ep in labeled if ep["stop_is_final"]) /
                               sum(1 for ep in labeled if ep["label_stop_positive"]))
                              if label_pos else None,
        "terminal_reason_counts": {},
        "stop_radius_counts": {},
        "teacher_version_counts": {},
    }


def enrich_summary(summary, episodes):
    from collections import Counter
    summary["terminal_reason_counts"] = dict(Counter(
        ep["terminal_reason"] for ep in episodes))
    summary["stop_radius_counts"] = dict(Counter(
        str(ep["stop_radius"]) for ep in episodes))
    summary["teacher_version_counts"] = dict(Counter(
        str(ep["teacher_version"]) for ep in episodes))
    summary["labeled_terminal_reason_counts"] = dict(Counter(
        ep["terminal_reason"] for ep in episodes if ep["has_stop_requested_field"]))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", action="append", required=True,
                        help="name=root, repeatable")
    parser.add_argument("--out", required=True, help="output directory")
    args = parser.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    all_episodes = []
    report = {"datasets": {}, "generated_by": os.path.abspath(__file__)}
    for spec in args.dataset:
        if "=" not in spec:
            raise SystemExit("--dataset must be name=root")
        name, root = spec.split("=", 1)
        if not os.path.isdir(root):
            raise SystemExit("missing root: " + root)
        episodes = []
        for ep_dir in find_episodes(root):
            manifest = load_json(os.path.join(ep_dir, "episode_manifest.json"))
            split = manifest.get("split") or os.path.basename(os.path.dirname(ep_dir))
            episodes.append(analyze_episode(ep_dir, name, split))
        summary = enrich_summary(summarize(episodes), episodes)
        summary["root"] = root
        report["datasets"][name] = summary
        all_episodes.extend(episodes)
        print(f"[{name}] episodes={len(episodes)} labeled={summary['labeled_episodes']} "
              f"label_pos={summary['label_stop_positive']} recomputed_pos={summary['recomputed_stop_positive']} "
              f"mismatch={summary['mismatch_rows']}/{summary['labeled_rows']}", file=sys.stderr)

    with open(os.path.join(args.out, "stop_label_scan.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=1)
    with open(os.path.join(args.out, "stop_episodes.jsonl"), "w", encoding="utf-8") as handle:
        for episode in all_episodes:
            handle.write(json.dumps({key: value for key, value in episode.items()
                                     if key != "_per_step"}, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, "stop_steps.jsonl"), "w", encoding="utf-8") as handle:
        for episode in all_episodes:
            for item in episode.get("_per_step", []):
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, "stop_positive_samples.jsonl"), "w", encoding="utf-8") as handle:
        for episode in all_episodes:
            for item in episode["positives"]:
                handle.write(json.dumps({
                    "dataset": episode["dataset"], "split": episode["split"],
                    "key": episode["key"], "path": episode["path"],
                    "vln_text": episode["vln_text"], "vln_goal_object": episode["vln_goal_object"],
                    "waypoint": episode["waypoint"], "stop_radius": episode["stop_radius"],
                    "terminal_reason": episode["terminal_reason"],
                    **item}, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
