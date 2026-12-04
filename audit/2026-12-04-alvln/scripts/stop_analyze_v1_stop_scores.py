#!/usr/bin/env python3
"""Recompute per-sample STOP statistics from the frozen-v1 per_step.csv.

Read-only inputs:
  - exp-memory-ablation-v1-best-20261204-182700/per_step.csv
  - work/stop/stop_steps.jsonl (distance/pose recomputation)
  - work/stop/goal_visibility_independent.json (optional visibility grouping)

Outputs work/stop/v1_stop_scores.json. No model inference, no GPU.
"""
import csv
import json
import math
import os
import statistics

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PER_STEP = "/root/rivermind-data/uav_rgb/exp-memory-ablation-v1-best-20261204-182700/per_step.csv"
THRESHOLDS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4,
              0.5, 0.6, 0.7, 0.8, 0.9]


def auc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return wins / (len(pos) * len(neg))


def threshold_row(scores, labels, threshold):
    tp = sum(1 for s, y in zip(scores, labels) if s >= threshold and y == 1)
    fp = sum(1 for s, y in zip(scores, labels) if s >= threshold and y == 0)
    fn = sum(1 for s, y in zip(scores, labels) if s < threshold and y == 1)
    tn = sum(1 for s, y in zip(scores, labels) if s < threshold and y == 0)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return {"threshold": threshold, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1}


def main():
    rows = list(csv.DictReader(open(PER_STEP)))
    steps = [json.loads(line) for line in open(os.path.join(HERE, "stop_steps.jsonl"))
             if json.loads(line)["dataset"] == "t5_640_val"]
    by_step = {(row["episode_key"], int(row["step"])): row for row in steps}
    merged = []
    for row in rows:
        key = row["episode_key"]
        step = int(row["step"])
        source = by_step[(key, step)]
        merged.append({
            "episode_key": key, "step": step,
            "gold_action": int(row["gold_action"]), "gold_stop": int(row["gold_stop"]),
            "distance_m": source["dist_before_m"],
            "pose": source["pose_before"], "frame": source["frame"],
            "reset16_action": int(row["reset16_action"]),
            "reset16_stop_score": float(row["reset16_stop_score"]),
            "carry_episode_action": int(row["carry_episode_action"]),
            "carry_episode_stop_score": float(row["carry_episode_stop_score"]),
        })
    labels = [row["gold_stop"] for row in merged]
    out = {
        "source": PER_STEP,
        "rows": len(merged),
        "positives": sum(labels),
        "negatives": len(labels) - sum(labels),
        "frozen_v1_checkpoint_sha256": "0cea7cf67e32b0f99e632964e0e05509944c6ea08ffe947a18f04190ffa705a0",
        "note": "per_step.csv was produced by evaluate_memory_ablation.py (v1 checkpoint, frozen DINO features); no model inference here",
        "arms": {},
        "positive_rows": [row for row in merged if row["gold_stop"] == 1],
        "per_episode_last_frame": {},
    }
    for arm in ("reset16", "carry_episode"):
        scores = [row[arm + "_stop_score"] for row in merged]
        pos = [row[arm + "_stop_score"] for row in merged if row["gold_stop"] == 1]
        neg = [row[arm + "_stop_score"] for row in merged if row["gold_stop"] == 0]
        out["arms"][arm] = {
            "positive_scores": pos,
            "positive_min": min(pos), "positive_median": statistics.median(pos),
            "positive_max": max(pos),
            "negative_max": max(neg),
            "negative_p99": sorted(neg)[int(0.99 * len(neg))],
            "negative_p999": sorted(neg)[int(0.999 * len(neg))],
            "auc": auc(scores, labels),
            "threshold_sweep": [threshold_row(scores, labels, t) for t in THRESHOLDS],
            "confusion_at_0_5": threshold_row(scores, labels, 0.5),
        }
    for row in merged:
        if row["step"] == max(r["step"] for r in merged if r["episode_key"] == row["episode_key"]):
            out["per_episode_last_frame"][row["episode_key"]] = {
                "gold_stop": row["gold_stop"], "distance_m": row["distance_m"],
                "reset16_stop_score": row["reset16_stop_score"],
                "carry_episode_stop_score": row["carry_episode_stop_score"],
                "frame": row["frame"],
            }
    # distance bins
    out["distance_bins"] = []
    for low, high in [(0, 1), (1, 1.05), (1.05, 1.1), (1.1, 1.2), (1.2, 1.5),
                      (1.5, 2), (2, 3), (3, 99)]:
        subset = [row for row in merged if low <= row["distance_m"] < high]
        if subset:
            out["distance_bins"].append({
                "range_m": [low, high], "n": len(subset),
                "positives": sum(row["gold_stop"] for row in subset),
                "reset16_score_mean": statistics.mean(row["reset16_stop_score"] for row in subset),
                "reset16_score_median": statistics.median(row["reset16_stop_score"] for row in subset),
                "carry_score_mean": statistics.mean(row["carry_episode_stop_score"] for row in subset),
            })
    with open(os.path.join(HERE, "v1_stop_scores.json"), "w", encoding="utf-8") as handle:
        json.dump(out, handle, ensure_ascii=False, indent=1)
    for arm in ("reset16", "carry_episode"):
        c = out["arms"][arm]["confusion_at_0_5"]
        print(arm, "auc", round(out["arms"][arm]["auc"], 4),
              "tp/fp/fn/tn", c["tp"], c["fp"], c["fn"], c["tn"],
              "pos scores", [round(x, 4) for x in out["arms"][arm]["positive_scores"]])


if __name__ == "__main__":
    main()
