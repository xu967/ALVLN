#!/usr/bin/env python3
"""构造语言诊断集：同起点、共同前缀、随后分叉的真实配对。

只在标注上计算，不需要图像。每条配对给出分叉步 fork，分叉前两条轨迹的动作
完全一致，因此在 fork 帧上两条指令有各自唯一的参考动作，可以做固定帧反事实
动作检验，而不是用整条路径稀释。

同时统计：
  - 同起点配对的数量、起点距离、目标距离、分叉步；
  - 同目标不同表达的配对（目标 <= tol 且指令文本不同）；
  - 指令是否包含方向、地标、空间关系、动作顺序、高度、终止等要素。

跑法：
  /root/rivermind-data/uav_rgb/envs/airvln/bin/python -I tools/language_diagnostic_set.py \\
    --out /root/rivermind-data/uav_rgb/alvln-diagnostics
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import time

S_DIR_DEFAULT = "/root/rivermind-data/scratch_audit/nextgen/variants"
SPLITS = ["train", "val_seen", "val_unseen"]

TAGS = {
    "turn": r"\b(turn|rotate|rotateing|rotating|bank|spin)\b",
    "left": r"\bleft\b",
    "right": r"\bright\b",
    "up": r"\b(up|ascend|rise|climb|higher|above)\b",
    "down": r"\b(down|descend|lower|drop|below|street level)\b",
    "forward": r"\b(forward|straight|ahead)\b",
    "landmark": r"\b(building|roof|bridge|street|road|river|water|park|mural|painting|tree|wall|tower)\b",
    "color": r"\b(red|white|black|orange|yellow|green|blue|gray|grey|brown)\b",
    "spatial": r"\b(over|under|next to|beside|between|across|along|toward|towards|near|behind|front of)\b",
    "order": r"\b(first|second|third|next|then|after|before|finally|until)\b",
    "height": r"\b(height|altitude|level|meter|meters|feet)\b",
    "stop": r"\b(stop|land|hover|arrive|reach|end)\b",
    "quant": r"\b(90|180|45|degrees|degree)\b",
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_episodes(s_dir):
    out = {}
    for split in SPLITS:
        with open(os.path.join(s_dir, f"AerialVLN-S_{split}.json")) as handle:
            out[split] = json.load(handle)["episodes"]
    return out


def tag_instruction(text):
    low = text.lower()
    return {name: bool(re.search(pattern, low)) for name, pattern in TAGS.items()}


def common_action_prefix(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--s-dir", default=S_DIR_DEFAULT)
    parser.add_argument("--out", default="/root/rivermind-data/uav_rgb/alvln-diagnostics")
    parser.add_argument("--max-start-m", type=float, default=0.5)
    parser.add_argument("--min-goal-m", type=float, default=10.0)
    parser.add_argument("--same-goal-m", type=float, default=5.0)
    parser.add_argument("--min-fork", type=int, default=1)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    episodes = load_episodes(args.s_dir)
    all_eps = [e for split in SPLITS for e in episodes[split]]
    ep_split = {e["episode_id"]: split for split in SPLITS for e in episodes[split]}
    log(f"episodes {len(all_eps)}")

    # trajectory-level canonical actions (same trajectory => same actions)
    traj_actions = {}
    traj_meta = {}
    for ep in all_eps:
        traj_actions.setdefault(ep["trajectory_id"], ep["actions"])
        traj_meta.setdefault(ep["trajectory_id"], {
            "scene": ep["scene_id"], "start": ep["start_position"],
            "goal": ep["goals"][0]["position"], "trajectory_id": ep["trajectory_id"]})

    # bucket by quantized start position
    buckets = collections.defaultdict(list)
    for ep in all_eps:
        key = tuple(round(float(v), 1) for v in ep["start_position"])
        buckets[key].append(ep)

    pairs = []
    seen = set()
    for key, group in buckets.items():
        group = sorted(group, key=lambda e: e["episode_id"])
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                if a["trajectory_id"] == b["trajectory_id"]:
                    continue
                start_gap = math.dist(a["start_position"], b["start_position"])
                if start_gap > args.max_start_m:
                    continue
                goal_gap = math.dist(a["goals"][0]["position"], b["goals"][0]["position"])
                if goal_gap < args.min_goal_m:
                    continue
                fork = common_action_prefix(a["actions"], b["actions"])
                if fork < args.min_fork or fork >= min(len(a["actions"]), len(b["actions"])):
                    continue
                pair_key = tuple(sorted([a["episode_id"], b["episode_id"]]))
                if pair_key in seen:
                    continue
                seen.add(pair_key)
                pairs.append({
                    "pair_id": f"{pair_key[0]}__{pair_key[1]}",
                    "scene": a["scene_id"],
                    "split": ep_split[a["episode_id"]],
                    "start_gap_m": round(start_gap, 4),
                    "goal_gap_m": round(goal_gap, 3),
                    "fork": int(fork),
                    "prefix_actions": [int(x) for x in a["actions"][:fork]],
                    "a": {"episode_id": a["episode_id"], "trajectory_id": a["trajectory_id"],
                          "instruction": a["instruction"]["instruction_text"],
                          "goal": a["goals"][0]["position"],
                          "actions": [int(x) for x in a["actions"]],
                          "fork_action": int(a["actions"][fork])},
                    "b": {"episode_id": b["episode_id"], "trajectory_id": b["trajectory_id"],
                          "instruction": b["instruction"]["instruction_text"],
                          "goal": b["goals"][0]["position"],
                          "actions": [int(x) for x in b["actions"]],
                          "fork_action": int(b["actions"][fork])},
                })

    # same goal, different instruction (paraphrase control)
    goal_buckets = collections.defaultdict(list)
    for ep in all_eps:
        key = tuple(round(float(v), 0) for v in ep["goals"][0]["position"])
        goal_buckets[key].append(ep)
    same_goal = []
    for key, group in goal_buckets.items():
        if len(group) < 2:
            continue
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                if a["instruction"]["instruction_text"] == b["instruction"]["instruction_text"]:
                    continue
                if math.dist(a["goals"][0]["position"], b["goals"][0]["position"]) > args.same_goal_m:
                    continue
                same_goal.append({
                    "a_episode_id": a["episode_id"], "b_episode_id": b["episode_id"],
                    "scene": a["scene_id"], "goal_gap_m": round(math.dist(
                        a["goals"][0]["position"], b["goals"][0]["position"]), 3),
                    "a_instruction": a["instruction"]["instruction_text"],
                    "b_instruction": b["instruction"]["instruction_text"],
                    "same_start": math.dist(a["start_position"], b["start_position"]) <= args.max_start_m,
                })

    tag_counts = collections.Counter()
    tagged = 0
    for ep in all_eps:
        tags = tag_instruction(ep["instruction"]["instruction_text"])
        for k, v in tags.items():
            if v:
                tag_counts[k] += 1
        if any(tags.values()):
            tagged += 1

    fork_actions = collections.Counter()
    for p in pairs:
        fork_actions[(p["a"]["fork_action"], p["b"]["fork_action"])] += 1

    summary = {
        "schema": "alvln.language_diagnostic_set.v1",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source": args.s_dir,
        "thresholds": {"max_start_m": args.max_start_m, "min_goal_m": args.min_goal_m,
                       "same_goal_m": args.same_goal_m, "min_fork": args.min_fork},
        "episodes": {s: len(episodes[s]) for s in SPLITS},
        "same_start_divergent_goal_pairs": len(pairs),
        "pairs_by_scene": dict(sorted(collections.Counter(p["scene"] for p in pairs).items())),
        "pairs_by_split": dict(collections.Counter(p["split"] for p in pairs)),
        "fork_position": {
            "min": min((p["fork"] for p in pairs), default=None),
            "median": sorted(p["fork"] for p in pairs)[len(pairs) // 2] if pairs else None,
            "max": max((p["fork"] for p in pairs), default=None),
        },
        "fork_action_pairs": {f"{a}->{b}": c for (a, b), c in fork_actions.most_common(20)},
        "same_goal_different_instruction_pairs": len(same_goal),
        "same_goal_same_start": sum(1 for p in same_goal if p["same_start"]),
        "instruction_tag_counts": dict(tag_counts.most_common()),
        "instruction_tag_coverage": round(tagged / max(len(all_eps), 1), 4),
    }

    with open(os.path.join(args.out, "diagnostic_set.json"), "w") as handle:
        json.dump({"summary": summary, "pairs": pairs, "same_goal_pairs": same_goal},
                  handle, ensure_ascii=False, indent=2)
    log(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
