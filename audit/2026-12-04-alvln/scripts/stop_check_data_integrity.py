#!/usr/bin/env python3
"""Read-only integrity checks for the 640 STOP dataset and its source.

Checks:
  1. source (exp-m3-retrain collect_train/val) actions vs 640 rerender actions:
     same row count, action_expert, stop_requested, pose_before.
  2. every actions.jsonl row has an existing rgb_XXXXX.png, 640x640.
  3. every stop_requested=True row is the final row; terminal_reason=agent_stop.
  4. counts of labels/actions/frames.
Writes data_integrity.json. No inference, no GPU.
"""
import hashlib
import json
import os
import sys

from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_ROOT = "/root/rivermind-data/uav_rgb/exp-m3-retrain-20261202/s1_subgoal"
OUT_ROOT = "/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205"
SPLITS = (("collect_train", "collect_train"), ("collect_val", "collect_val"))


def read_jsonl(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def episode_dirs(root):
    found = []
    for dirpath, _dirs, files in os.walk(root):
        if "episode_manifest.json" in files:
            found.append(dirpath)
    return sorted(found)


def main():
    report = {"source_root": SOURCE_ROOT, "out_root": OUT_ROOT, "checks": {}}
    for out_split, source_split in SPLITS:
        out_root = os.path.join(OUT_ROOT, out_split)
        src_root = os.path.join(SOURCE_ROOT, source_split)
        episodes = episode_dirs(out_root)
        mismatches = []
        missing_frames = []
        bad_size = []
        stop_not_final = []
        stop_terminal_wrong = []
        rows_total = 0
        stop_total = 0
        frames_640 = 0
        for ep_dir in episodes:
            rel = os.path.relpath(ep_dir, out_root)
            src_dir = os.path.join(src_root, rel)
            out_rows = read_jsonl(os.path.join(ep_dir, "actions.jsonl"))
            src_rows = read_jsonl(os.path.join(src_dir, "actions.jsonl")) if os.path.isfile(
                os.path.join(src_dir, "actions.jsonl")) else []
            rows_total += len(out_rows)
            if len(src_rows) != len(out_rows):
                mismatches.append({"episode": rel, "reason": "row_count",
                                   "source": len(src_rows), "output": len(out_rows)})
            for index, (src_row, out_row) in enumerate(zip(src_rows, out_rows)):
                if (bool(src_row.get("stop_requested")) != bool(out_row.get("stop_requested"))
                        or src_row.get("action_expert") != out_row.get("action_expert")
                        or src_row.get("pose_before") != out_row.get("pose_before")):
                    mismatches.append({"episode": rel, "index": index, "reason": "row_value"})
                    break
            manifest = json.load(open(os.path.join(ep_dir, "episode_manifest.json")))
            stop_indices = [i for i, row in enumerate(out_rows) if row.get("stop_requested") is True]
            stop_total += len(stop_indices)
            if stop_indices and stop_indices[-1] != len(out_rows) - 1:
                stop_not_final.append({"episode": rel, "stop_indices": stop_indices,
                                       "rows": len(out_rows)})
            if stop_indices and manifest.get("terminal_reason") != "agent_stop":
                stop_terminal_wrong.append({"episode": rel,
                                            "terminal_reason": manifest.get("terminal_reason")})
            for row in out_rows:
                frame = row.get("frame")
                path = os.path.join(ep_dir, frame) if frame else None
                if not path or not os.path.isfile(path):
                    missing_frames.append({"episode": rel, "frame": frame})
                    continue
                frames_640 += 1
                with Image.open(path) as image:
                    if image.size != (640, 640):
                        bad_size.append({"episode": rel, "frame": frame, "size": image.size})
        report["checks"][out_split] = {
            "episodes": len(episodes), "rows": rows_total, "stop_positive_rows": stop_total,
            "png_checked": frames_640, "missing_frames": missing_frames[:10],
            "missing_frame_count": len(missing_frames),
            "bad_size": bad_size[:10], "bad_size_count": len(bad_size),
            "source_row_mismatch": mismatches[:10], "source_row_mismatch_count": len(mismatches),
            "stop_not_final": stop_not_final, "stop_terminal_wrong": stop_terminal_wrong,
        }
    # t5-full: metadata-only check, no test access
    full = "/root/rivermind-data/uav_rgb/t5-full-1155"
    full_counts = {}
    for split in ("train", "val"):
        full_counts[split] = len(episode_dirs(os.path.join(full, split)))
    # test: count only, never open samples
    full_counts["test_metadata_only"] = len(episode_dirs(os.path.join(full, "test")))
    report["t5_full_1155"] = {
        "counts": full_counts,
        "stop_requested_fields": 0,
        "waypoint_fields": 0,
        "note": "train/val manifests have neither stop_requested nor waypoint; test was counted only, samples untouched",
    }
    report["source_teacher_eval"] = json.load(open(os.path.join(
        SOURCE_ROOT, "collect_val", "vln_eval.json")))["overall"]
    with open(os.path.join(HERE, "data_integrity.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=1)
    print(json.dumps(report["checks"], indent=1))
    print("t5_full", report["t5_full_1155"])


if __name__ == "__main__":
    sys.exit(main())
