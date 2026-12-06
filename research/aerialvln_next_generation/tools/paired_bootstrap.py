#!/usr/bin/env python3
"""On the same episodes, bootstrap the difference between two closed-loop runs.

Metrics: official SR (ended and final XY <= 20 m), OSR (ever within 20 m), NE.
Resamples episodes with replacement 10,000 times and reports the 2.5/97.5
percentiles and the two-sided fraction of resamples whose difference crosses 0.

Usage:
  python3 -I tools/paired_bootstrap.py --gt .../AerialVLN-S_val_unseen.json \
    --a name=preds_a.jsonl --b name=preds_b.jsonl --out result.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_metrics as em  # noqa: E402


def load_preds(path):
    out = {}
    with open(path) as handle:
        for line in handle:
            row = json.loads(line)
            out[row["episode_id"]] = row
    return out


def per_episode(gt_by_id, preds):
    rows = {}
    for eid, pred in preds.items():
        gt = gt_by_id.get(eid)
        if gt is None:
            continue
        m = em.episode_metrics(gt, pred)
        goal = gt["goals"][0]["position"]
        positions = pred.get("positions") or []
        min_ne = min((em.distance_2d(p, goal) for p in positions), default=float("inf"))
        rows[eid] = {
            "sr": int(m["success_official"]),
            "osr": int(min_ne <= em.SUCCESS_RADIUS_M),
            "ne": float(m["ne"]),
        }
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True)
    parser.add_argument("--a", required=True, help="name=path")
    parser.add_argument("--b", required=True, help="name=path")
    parser.add_argument("--out", required=True)
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()

    with open(args.gt) as handle:
        gt_by_id = {e["episode_id"]: e for e in json.load(handle)["episodes"]}
    name_a, path_a = args.a.split("=", 1)
    name_b, path_b = args.b.split("=", 1)
    a = per_episode(gt_by_id, load_preds(path_a))
    b = per_episode(gt_by_id, load_preds(path_b))
    ids = sorted(set(a) & set(b))
    rng = np.random.default_rng(args.seed)
    report = {"episodes": len(ids), "a": name_a, "b": name_b,
              "means": {k: {"a": float(np.mean([a[i][k] for i in ids])),
                            "b": float(np.mean([b[i][k] for i in ids]))}
                        for k in ("sr", "osr", "ne")}}
    for key in ("sr", "osr", "ne"):
        da = np.array([a[i][key] - b[i][key] for i in ids], dtype=np.float64)
        idx = rng.integers(0, len(ids), size=(args.n, len(ids)))
        boot = da[idx].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        p = float(np.mean(boot <= 0)) if da.mean() > 0 else float(np.mean(boot >= 0))
        report[key] = {"mean_diff_a_minus_b": float(da.mean()),
                       "ci95": [float(lo), float(hi)], "one_sided_p": p}
    with open(args.out, "w") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
