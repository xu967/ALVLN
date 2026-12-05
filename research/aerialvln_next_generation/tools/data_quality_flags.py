#!/usr/bin/env python3
"""数据质量清单：把可追踪的异常样本单列，不删除原始数据。

规则：
  essay_text        指令是无人机随笔，不是导航指令（关键词判定）
  only_stop         动作序列只有 STOP
  very_long_text    >200 词，保留但标记
  no_navigation     不含任何导航关键词
  no_final_stop     动作末尾不是 STOP

产物：
  flags.json        每条异常的原因
  exclude_essay.json  只含 essay_text 的 episode_id，供 ALVLN_EXCLUDE_IDS 使用

跑法：
  /root/rivermind-data/uav_rgb/envs/airvln/bin/python -I tools/data_quality_flags.py \\
    --out /root/rivermind-data/uav_rgb/alvln-data-audit
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re

S_DIR = "/root/rivermind-data/scratch_audit/nextgen/variants"
SPLITS = ["train", "val_seen", "val_unseen", "test"]
ESSAY = re.compile(r"drones? and their role in our society|heres been a lot of discussion")
NAV = re.compile(r"\b(turn|go|fly|flying|over|left|right|stop|land|street|road|building|roof|"
                 r"up|down|forward|head|toward|towards)\b", re.I)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--s-dir", default=S_DIR)
    parser.add_argument("--out", default="/root/rivermind-data/uav_rgb/alvln-data-audit")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    flags = []
    essay_ids = []
    counts = collections.Counter()
    per_split = collections.Counter()
    for split in SPLITS:
        with open(os.path.join(args.s_dir, f"AerialVLN-S_{split}.json")) as handle:
            episodes = json.load(handle)["episodes"]
        per_split[split] = len(episodes)
        for ep in episodes:
            reasons = []
            text = ep["instruction"]["instruction_text"]
            actions = ep.get("actions", [])
            if ESSAY.search(text.lower()):
                reasons.append("essay_text")
                essay_ids.append(ep["episode_id"])
            if len(text.split()) > 200:
                reasons.append("very_long_text")
            if not NAV.search(text):
                reasons.append("no_navigation")
            if actions and len(set(actions)) == 1 and actions[0] == 0:
                reasons.append("only_stop")
            if actions and actions[-1] != 0:
                reasons.append("no_final_stop")
            if reasons:
                flags.append({
                    "split": split, "episode_id": ep["episode_id"],
                    "trajectory_id": ep["trajectory_id"], "scene_id": ep["scene_id"],
                    "n_actions": len(actions), "words": len(text.split()),
                    "reasons": reasons,
                })
                counts.update(reasons)
                for r in reasons:
                    per_split[f"{split}:{r}"] += 1

    summary = {
        "schema": "alvln.data_quality_flags.v1",
        "episodes_per_split": dict(per_split),
        "reason_counts": dict(counts),
        "per_split_reason": dict(per_split),
        "flagged_episodes": len(flags),
        "note": "flags are traceable exclusions or annotations; raw annotations are not modified",
    }
    with open(os.path.join(args.out, "flags.json"), "w") as handle:
        json.dump({"summary": summary, "flags": flags}, handle, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out, "exclude_essay.json"), "w") as handle:
        json.dump(sorted(set(essay_ids)), handle, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
