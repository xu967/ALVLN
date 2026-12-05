#!/usr/bin/env python3
"""Convert AerialVLN-S annotations to the candidate unified schema.

Read-only with respect to source annotations. Writes a manifest and, optionally,
a JSONL table. Test split is counted only; its per-sample labels are not used.

Usage:
  python3 -I EVIDENCE/scripts/convert_alvln.py \
    --data-root /root/rivermind-data/scratch_audit/nextgen/variants \
    --dataset AerialVLN-S \
    --manifest EVIDENCE/json/unified_schema_manifest.json \
    --sample EVIDENCE/samples/unified_episode_sample.json \
    --out-jsonl /tmp/aerialvln_s_unified.jsonl
"""
import argparse
import hashlib
import json
import math
import os
import statistics
from collections import Counter, defaultdict

ACTION_NAMES = {
    0: "STOP",
    1: "MOVE_FORWARD",
    2: "TURN_LEFT",
    3: "TURN_RIGHT",
    4: "GO_UP",
    5: "GO_DOWN",
    6: "MOVE_LEFT",
    7: "MOVE_RIGHT",
}
STEP_SEMANTICS = {
    "forward_m": 5.0,
    "up_down_m": 2.0,
    "left_right_m": 5.0,
    "turn_deg": 15.0,
}
SPLITS = ["train", "val_seen", "val_unseen", "test"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split(root, dataset, split):
    path = os.path.join(root, dataset, f"{split}.json")
    if not os.path.exists(path):
        path = os.path.join(root, f"{dataset}_{split}.json")
    if not os.path.exists(path):
        path = os.path.join(root, f"{split}.json")
    if not os.path.exists(path):
        return None, None
    with open(path) as handle:
        return path, json.load(handle)["episodes"]


def d2(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def d3(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def path_length(points):
    return sum(d3(points[i], points[i - 1]) for i in range(1, len(points)))


def quantiles(values, qs=(0.5, 0.9, 0.95)):
    values = sorted(values)
    return {f"p{int(q * 100)}": values[int(q * (len(values) - 1))] for q in qs}


def action_runs(actions):
    runs = []
    start = 0
    for i in range(1, len(actions)):
        if actions[i] != actions[i - 1]:
            runs.append((start, i, actions[start]))
            start = i
    if actions:
        runs.append((start, len(actions), actions[start]))
    return runs


def build_record(episode, split, dataset, source_meta, train_path_hashes, train_traj_ids,
                 original_test_ids):
    actions = episode.get("actions")
    goals = episode.get("goals")
    ref = episode.get("reference_path")
    instruction = episode.get("instruction")
    text = instruction.get("instruction_text", "") if isinstance(instruction, dict) else str(instruction)

    quality = {
        "illegal_action": False,
        "stop_only_trajectory": False,
        "short_trajectory": False,
        "last_action_not_stop": False,
        "path_length_mismatch": ref is not None and actions is not None and len(ref) != len(actions),
        "missing_instruction": not bool(text.strip()),
        "multi_goal": bool(goals) and len(goals) > 1,
        "original_test_overlap": episode["episode_id"] in original_test_ids if original_test_ids else False,
        "path_overlap_with_train": False,
        "trajectory_overlap_with_train": False,
    }
    supervision = {
        "action_next": {"available": actions is not None, "source": "actions", "status": "exact"},
        "stop_terminal": {"available": actions is not None, "source": "actions[-1]==0", "status": "exact"},
        "success_at_stop": {"available": False, "status": "derived"},
        "progress": {"available": False, "status": "derived"},
        "subgoal_index": {"available": False, "status": "weak"},
        "instruction_span": {"available": False, "status": "unavailable"},
        "goal_visibility": {"available": False, "status": "unavailable_without_rendering"},
        "landmark_box": {"available": False, "status": "unavailable"},
    }
    stats = {}

    if actions is not None:
        quality["illegal_action"] = any(a not in ACTION_NAMES for a in actions)
        quality["stop_only_trajectory"] = len(actions) == 1 and actions[0] == 0
        quality["short_trajectory"] = len(actions) < 3
        quality["last_action_not_stop"] = bool(actions) and actions[-1] != 0
        runs = action_runs(actions)
        stats = {
            "num_steps": len(actions),
            "action_run_count": len(runs),
            "turn_action_count": sum(1 for a in actions if a in (2, 3)),
            "vertical_action_count": sum(1 for a in actions if a in (4, 5)),
            "lateral_action_count": sum(1 for a in actions if a in (6, 7)),
            "first_action": actions[0] if actions else None,
            "last_non_stop_action": next((a for a in reversed(actions) if a != 0), None),
            "run_lengths": [end - start for start, end, _ in runs],
        }
        supervision["action_next"]["count"] = len(actions)

    if actions is not None and ref is not None and goals:
        points = [p[:3] for p in ref]
        goal = goals[0]["position"]
        stop_distance = d2(points[-1], goal)
        supervision["success_at_stop"] = {
            "available": True,
            "source": "distance(goals[0], reference_path[-1]) <= 20",
            "status": "derived",
            "value": bool(stop_distance <= 20.0),
            "stop_distance_2d_m": round(stop_distance, 6),
        }
        supervision["progress"] = {
            "available": True,
            "source": "reference_path arc length",
            "status": "derived",
            "definition": "cumulative 3D path length / total 3D path length",
            "start": 0.0,
            "end": 1.0,
        }
        supervision["subgoal_index"] = {
            "available": True,
            "source": "action change boundaries",
            "status": "weak",
            "indices": [start for start, _, _ in action_runs(actions)][1:],
        }
        stats.update({
            "path_length_m": round(path_length(points), 3),
            "net_displacement_m": round(d3(points[-1], points[0]), 3),
            "stop_distance_2d_m": round(stop_distance, 6),
        })
        if quality["path_length_mismatch"]:
            quality["stop_only_trajectory"] = False

    path_hash = None
    if ref is not None:
        path_hash = hashlib.sha1(json.dumps(ref).encode()).hexdigest()
        quality["path_overlap_with_train"] = split == "val_seen" and path_hash in train_path_hashes
    quality["trajectory_overlap_with_train"] = split == "val_seen" and episode.get("trajectory_id") in train_traj_ids

    record = {
        "schema_version": "alvln.unified.v1",
        "source": source_meta,
        "episode_id": episode["episode_id"],
        "trajectory_id": episode.get("trajectory_id"),
        "scene_id": episode.get("scene_id"),
        "instruction": {
            "text": text,
            "language": "en",
            "num_words": len(text.split()),
            "source_field": "instruction.instruction_text",
        },
        "start": {
            "position_xyz": episode.get("start_position"),
            "rotation_wxyz": episode.get("start_rotation"),
            "frame": "airsim_world_ned",
            "yaw_deg": None,
        },
        "goals": [
            {"position_xyz": g["position"], "frame": "airsim_world_ned", "radius_m": 20.0}
            for g in (goals or [])
        ],
        "reference_path": {
            "points_xyz_rpy": ref,
            "frame": "airsim_world_ned",
            "yaw_unit": "rad",
            "num_points": len(ref) if ref is not None else 0,
        },
        "actions": {
            "space": "aerialvln8",
            "values": actions,
            "step_semantics": STEP_SEMANTICS,
        },
        "supervision": supervision,
        "stats": stats,
        "media": {
            "rgb": {"available": False, "reason": "official annotation has no rendered frames"},
            "depth": {"available": False, "reason": "not an inference input"},
        },
        "quality": quality,
        "provenance": {
            "converter": "EVIDENCE/scripts/convert_alvln.py",
            "created_at": source_meta.get("created_at"),
        },
    }
    return record, path_hash


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="/root/rivermind-data/scratch_audit/nextgen/variants")
    parser.add_argument("--dataset", default="AerialVLN-S")
    parser.add_argument("--manifest", default="EVIDENCE/json/unified_schema_manifest.json")
    parser.add_argument("--sample", default="EVIDENCE/samples/unified_episode_sample.json")
    parser.add_argument("--out-jsonl", default=None)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--original-test", default="/root/rivermind-data/uav_rgb/downloads/AerialVLN/test.json")
    args = parser.parse_args()

    created_at = "2026-12-05T00:00:00Z"
    source_files = {}
    split_episodes = {}
    for split in SPLITS:
        path, episodes = load_split(args.data_root, args.dataset, split)
        if path is None:
            raise SystemExit(f"missing split {split} under {args.data_root}/{args.dataset}")
        source_files[split] = {
            "path": path,
            "bytes": os.path.getsize(path),
            "sha256": sha256_file(path),
        }
        split_episodes[split] = episodes

    train = split_episodes["train"]
    train_path_hashes = {
        hashlib.sha1(json.dumps(e["reference_path"]).encode()).hexdigest()
        for e in train if "reference_path" in e
    }
    train_traj_ids = {e.get("trajectory_id") for e in train}
    original_test_ids = set()
    if os.path.exists(args.original_test):
        with open(args.original_test) as handle:
            original_test_ids = {e["episode_id"] for e in json.load(handle)["episodes"]}

    manifest = {
        "schema": "alvln.unified_manifest.v1",
        "dataset": args.dataset,
        "data_root": args.data_root,
        "created_at": created_at,
        "source_files": source_files,
        "splits": {},
        "split_overlap": {},
        "quality_summary": {},
        "hard_errors": [],
    }
    sample_record = None
    out_handle = open(args.out_jsonl, "w") if args.out_jsonl else None
    seen_ids = set()
    path_hashes_by_split = defaultdict(set)
    traj_ids_by_split = defaultdict(set)
    episode_ids_by_split = defaultdict(set)

    try:
        for split in SPLITS:
            episodes = split_episodes[split]
            if args.max_episodes is not None:
                episodes = episodes[: args.max_episodes]
            action_counter = Counter()
            lengths = []
            word_lengths = []
            quality_counter = Counter()
            records = []
            source_meta = {
                "dataset": args.dataset,
                "version": "official-kaggle-mirror",
                "split": split,
                "revision": "0fd2601d677b67c37e7394c134bafd557f55e0ca"
                if args.dataset == "AerialVLN-S" else None,
                "file": os.path.basename(source_files[split]["path"]),
                "file_sha256": source_files[split]["sha256"],
                "license": "apache-2.0 (dataset card); original AerialVLN academic terms",
                "created_at": created_at,
            }
            for episode in episodes:
                if episode["episode_id"] in seen_ids:
                    manifest["hard_errors"].append(f"duplicate episode_id {episode['episode_id']}")
                seen_ids.add(episode["episode_id"])
                episode_ids_by_split[split].add(episode["episode_id"])
                if episode.get("trajectory_id"):
                    traj_ids_by_split[split].add(episode["trajectory_id"])
                if "reference_path" in episode:
                    path_hashes_by_split[split].add(
                        hashlib.sha1(json.dumps(episode["reference_path"]).encode()).hexdigest()
                    )
                record, path_hash = build_record(
                    episode, split, args.dataset, source_meta,
                    train_path_hashes, train_traj_ids, original_test_ids,
                )
                if sample_record is None and split == "val_seen":
                    sample_record = record
                if split != "test":
                    if record["actions"]["values"] is None or not record["actions"]["values"]:
                        manifest["hard_errors"].append(f"missing actions {episode['episode_id']}")
                    for key in ["illegal_action", "missing_instruction", "path_length_mismatch"]:
                        if record["quality"].get(key):
                            manifest["hard_errors"].append(f"{key} {episode['episode_id']}")
                for key, value in record["quality"].items():
                    if value:
                        quality_counter[key] += 1
                if record["actions"]["values"] is not None:
                    action_counter.update(record["actions"]["values"])
                    lengths.append(len(record["actions"]["values"]))
                word_lengths.append(record["instruction"]["num_words"])
                if out_handle:
                    out_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                records.append(record)

            manifest["splits"][split] = {
                "episodes": len(episodes),
                "labels_available": split != "test",
                "action_steps": sum(lengths),
                "action_length": {
                    "min": min(lengths) if lengths else None,
                    "median": statistics.median(lengths) if lengths else None,
                    "mean": round(statistics.mean(lengths), 3) if lengths else None,
                    "max": max(lengths) if lengths else None,
                    **(quantiles(lengths) if lengths else {}),
                },
                "instruction_words": {
                    "min": min(word_lengths) if word_lengths else None,
                    "median": statistics.median(word_lengths) if word_lengths else None,
                    "max": max(word_lengths) if word_lengths else None,
                    **(quantiles(word_lengths) if word_lengths else {}),
                },
                "action_vocab": dict(sorted(action_counter.items())),
                "quality_counts": dict(sorted(quality_counter.items())),
                "scenes": sorted({str(e.get("scene_id")) for e in episodes}, key=lambda x: int(x)),
            }

        for a in SPLITS:
            for b in SPLITS:
                if a >= b:
                    continue
                manifest["split_overlap"][f"{a}__{b}"] = {
                    "episode_ids": len(episode_ids_by_split[a] & episode_ids_by_split[b]),
                    "trajectory_ids": len(traj_ids_by_split[a] & traj_ids_by_split[b]),
                    "reference_paths": len(path_hashes_by_split[a] & path_hashes_by_split[b]),
                }
        manifest["quality_summary"] = {
            key: sum(row["quality_counts"].get(key, 0) for row in manifest["splits"].values())
            for key in [
                "illegal_action", "stop_only_trajectory", "short_trajectory",
                "last_action_not_stop", "path_length_mismatch", "missing_instruction",
                "multi_goal", "original_test_overlap", "path_overlap_with_train",
                "trajectory_overlap_with_train",
            ]
        }
        manifest["hard_errors"] = sorted(set(manifest["hard_errors"]))
        manifest["status"] = "fail" if manifest["hard_errors"] else "pass"
    finally:
        if out_handle:
            out_handle.close()

    os.makedirs(os.path.dirname(args.manifest) or ".", exist_ok=True)
    with open(args.manifest, "w") as handle:
        json.dump(manifest, handle, indent=2)
    if sample_record is not None:
        os.makedirs(os.path.dirname(args.sample) or ".", exist_ok=True)
        with open(args.sample, "w") as handle:
            json.dump(sample_record, handle, indent=2, ensure_ascii=False)

    print(json.dumps({
        "manifest": args.manifest,
        "sample": args.sample,
        "status": manifest["status"],
        "splits": {k: v["episodes"] for k, v in manifest["splits"].items()},
        "hard_errors": manifest["hard_errors"],
    }, indent=2))
    raise SystemExit(0 if manifest["status"] == "pass" else 1)


if __name__ == "__main__":
    main()
