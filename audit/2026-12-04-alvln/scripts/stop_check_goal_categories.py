#!/usr/bin/env python3
"""Check whether val-positive goal categories appear in training goals or only
as non-goal InteriorGS labels in the training scenes.

Read-only. Writes goal_category_coverage.json.
"""
import collections
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = "/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/collect_train"
VAL = "/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/collect_val"
LABELS_ROOT = "/root/rivermind-data/uav_rgb/pubdata/sage3d/interiorgs_labels"
TRAIN_LABELS = {
    "sage3d_840139": os.path.join(LABELS_ROOT, "0199_840139", "labels.json"),
    "sage3d_841012": os.path.join(LABELS_ROOT, "0247_841012", "labels.json"),
    "sage3d_841150": os.path.join(LABELS_ROOT, "0590_841150", "labels.json"),
}
LABEL_NAME = {
    "decorative_painting": "decorative painting",
    "track_light": "track light",
    "downlights": "downlights",
    "wall_design": "wall design",
    "bulkhead": "bulkhead",
    "box": "box",
    "decorative_pendant": "decorative pendant",
    "display_stand": "display stand",
}


def base(name):
    return re.sub(r"_\d+$", "", name or "")


def main():
    train_goal_types = collections.Counter()
    for manifest_path in glob.glob(os.path.join(TRAIN, "*", "*", "episode_manifest.json")):
        manifest = json.load(open(manifest_path))
        train_goal_types[base((manifest.get("vln") or {}).get("goal_object"))] += 1

    val_positive_types = collections.Counter()
    val_positive_episodes = []
    for manifest_path in glob.glob(os.path.join(VAL, "*", "*", "episode_manifest.json")):
        manifest = json.load(open(manifest_path))
        rows = [json.loads(line) for line in open(
            os.path.join(os.path.dirname(manifest_path), "actions.jsonl")) if line.strip()]
        if any(row.get("stop_requested") is True for row in rows):
            goal = (manifest.get("vln") or {}).get("goal_object")
            val_positive_types[base(goal)] += 1
            val_positive_episodes.append({
                "episode_key": (manifest.get("vln") or {}).get("key"),
                "goal_object": goal,
                "goal_base": base(goal),
            })

    scene_label_counts = {}
    for scene, path in TRAIN_LABELS.items():
        labels = json.load(open(path))
        counts = collections.Counter(str(obj.get("label")).casefold() for obj in labels)
        scene_label_counts[scene] = counts

    coverage = {}
    for goal_base, episodes in val_positive_types.items():
        label_name = LABEL_NAME.get(goal_base)
        coverage[goal_base] = {
            "val_positive_episodes": episodes,
            "train_goal_episodes": train_goal_types.get(goal_base, 0),
            "train_scene_label_counts": {
                scene: (scene_label_counts[scene].get(label_name.casefold(), 0) if label_name else 0)
                for scene in TRAIN_LABELS
            },
            "appears_as_non_goal_label_in_train_scene": bool(label_name) and any(
                scene_label_counts[scene].get(label_name.casefold(), 0) > 0 for scene in TRAIN_LABELS),
        }
    result = {
        "train_goal_types": dict(train_goal_types),
        "val_positive_goal_types": dict(val_positive_types),
        "coverage": coverage,
        "n_val_positives": sum(val_positive_types.values()),
        "n_val_positive_types_not_used_as_train_goal": sum(
            1 for goal_base, count in val_positive_types.items()
            if train_goal_types.get(goal_base, 0) == 0 for _ in range(count)),
        "note": "Category present as a non-goal label in a training scene is not the same as supervised STOP examples on that category.",
    }
    json.dump(result, open(os.path.join(HERE, "goal_category_coverage.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
