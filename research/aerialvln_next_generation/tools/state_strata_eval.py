#!/usr/bin/env python3
"""Per-state-class offline evaluation: runs, forks, near-goal, final step.

Aggregates action accuracy, correct-action probability and STOP predictions by
state type instead of one global number. Fork steps come from the same-start
diagnostic pairs; near-goal uses the expert distance (diagnostic only).

Usage:
  ALVLN_OUT=... python3 -I tools/state_strata_eval.py --ckpt ... --out strata.json
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import offline_baseline as ob  # noqa: E402

ACTION_NAMES = {0: "STOP", 1: "FORWARD", 2: "LEFT", 3: "RIGHT", 4: "UP", 5: "DOWN",
                6: "MOVE_LEFT", 7: "MOVE_RIGHT"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--splits", default="val_seen,val_unseen")
    parser.add_argument("--diagnostics", default="/root/rivermind-data/uav_rgb/alvln-diagnostics/diagnostic_set.json")
    args = parser.parse_args()

    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.ckpt, map_location="cpu")
    cfg = state.get("config", {})
    token_text = cfg.get("token_text", False)
    text_map = ob.load_text_map(token_text)
    model = ob.TemporalPolicy(d=cfg.get("d", 384), layers=cfg.get("layers", 4),
                              heads=cfg.get("heads", 8), aux=False, token_text=token_text,
                              max_len=int(state["model"]["pos.weight"].shape[0])).to(device).eval()
    model.load_state_dict(state["model"])

    pairs = json.load(open(args.diagnostics))["pairs"]
    forks = collections.defaultdict(set)
    for p in pairs:
        forks[p["a"]["episode_id"]].add(int(p["fork"]))
        forks[p["b"]["episode_id"]].add(int(p["fork"]))

    rows_all = ob.load_rows()
    report = {"ckpt": args.ckpt, "token_text": token_text, "splits": {}}
    for split in args.splits.split(","):
        subset = [r for r in rows_all if r["split"] == split]
        ds = ob.SampleSet(subset, text_map)
        strata = collections.defaultdict(lambda: {"steps": 0, "correct": 0, "prob": 0.0,
                                                  "stop_pred": 0, "stop_true": 0,
                                                  "pred": collections.Counter()})
        for start in range(0, len(ds), 8):
            items = [ds.get(i) for i in range(start, min(start + 8, len(ds)))]
            imgs, txts, labels, mask, *_rest = ob.collate(items)
            txt_mask = _rest[-1]
            imgs, txts, labels = imgs.to(device), txts.to(device), labels.to(device)
            mask = mask.to(device)
            if txt_mask is not None:
                txt_mask = txt_mask.to(device)
            with torch.no_grad():
                logits, _ = model(imgs, txts, key_padding_mask=mask,
                                  txt_mask=txt_mask if token_text else None)
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
            pred = logits.argmax(-1).cpu().numpy()
            for i, (feats, _, actions, poses, row, _) in enumerate(items):
                n = min(len(feats), len(actions))
                goal = row["goal"]
                for t in range(n):
                    a = int(actions[t])
                    if a < 0:
                        continue
                    kind = None
                    if t == n - 1:
                        kind = "final_step"
                    dist = math.hypot(float(goal[0]) - poses[t, 0], float(goal[1]) - poses[t, 1])
                    if t in forks[row["episode_id"]]:
                        kind = "fork"
                    elif kind is None and a in (2, 3) and t + 1 < n and int(actions[t + 1]) == a:
                        kind = "turn_run"
                    elif kind is None and a in (4, 5) and t + 1 < n and int(actions[t + 1]) == a:
                        kind = "vertical_run"
                    elif kind is None and a == 1 and t + 1 < n and int(actions[t + 1]) == 1:
                        kind = "forward_run"
                    elif kind is None and dist <= 20 and t < n - 1:
                        kind = "near_goal_not_end"
                    if kind is None:
                        kind = "other"
                    s = strata[kind]
                    s["steps"] += 1
                    s["correct"] += int(pred[i, t] == a)
                    s["prob"] += float(probs[i, t, a])
                    s["stop_pred"] += int(pred[i, t] == 0)
                    s["stop_true"] += int(a == 0)
                    s["pred"][ACTION_NAMES[int(pred[i, t])]] += 1
        out = {}
        for k, v in strata.items():
            n = v["steps"]
            out[k] = {"steps": n, "accuracy": round(v["correct"] / max(n, 1), 4),
                      "mean_correct_prob": round(v["prob"] / max(n, 1), 4),
                      "stop_pred_rate": round(v["stop_pred"] / max(n, 1), 4),
                      "stop_true_rate": round(v["stop_true"] / max(n, 1), 4),
                      "prediction_counts": dict(v["pred"].most_common(4))}
        report["splits"][split] = out
    with open(args.out, "w") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
