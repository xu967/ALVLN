#!/usr/bin/env python3
"""Counterfactual instruction analysis for closed-loop AerialVLN runs.

Compares two runs on the same episodes and start poses:
  baseline: the episode's own instruction
  swap:     the instruction of a same-start episode whose goal is far away

If the policy uses language, the swap run should move toward the partner goal
and away from the true goal. If the two runs produce identical actions, the
policy provably ignores the instruction in the loop.

Usage:
  python3 -I tools/counterfactual_analysis.py \
    --gt /path/AerialVLN-S_val_seen.json --scene 3 \
    --baseline pred_true.jsonl --swap pred_swap.jsonl \
    --out counterfactual.json
"""
import argparse
import json
import math
from collections import Counter


def load_pred(path):
    out = {}
    with open(path) as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                out[row["episode_id"]] = row
    return out


def sign_test_p(n, k):
    """Two-sided exact binomial p-value for k successes out of n, p=0.5."""
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def first_divergence(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True, help="AerialVLN-S split JSON")
    parser.add_argument("--scene", type=int, default=None)
    parser.add_argument("--baseline", required=True, help="JSONL from the true-instruction run")
    parser.add_argument("--swap", required=True, help="JSONL from the swap-instruction run")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    with open(args.gt) as handle:
        episodes = {e["episode_id"]: e for e in json.load(handle)["episodes"]}
    if args.scene is not None:
        episodes = {k: v for k, v in episodes.items() if v["scene_id"] == args.scene}
    base = load_pred(args.baseline)
    swap = load_pred(args.swap)

    rows = []
    missing_baseline = []
    for eid, pred in sorted(swap.items()):
        gt = episodes.get(eid)
        if gt is None or eid not in base:
            missing_baseline.append(eid)
            continue
        true_goal = gt["goals"][0]["position"]
        partner_goal = pred["partner_goal"]
        bpred = base[eid]

        def final(rec):
            pos = rec.get("positions") or []
            return pos[-1] if pos else None

        b_final, s_final = final(bpred), final(pred)
        if b_final is None or s_final is None:
            continue
        d_true_base = math.dist(b_final[:2], true_goal[:2])
        d_true_swap = math.dist(s_final[:2], true_goal[:2])
        d_partner_swap = math.dist(s_final[:2], partner_goal[:2])
        mins = {
            "min_true_base": min((math.dist(p[:2], true_goal[:2]) for p in bpred["positions"]),
                                 default=float("inf")),
            "min_true_swap": min((math.dist(p[:2], true_goal[:2]) for p in pred["positions"]),
                                 default=float("inf")),
            "min_partner_swap": min((math.dist(p[:2], partner_goal[:2]) for p in pred["positions"]),
                                    default=float("inf")),
        }
        acts_equal = bpred["actions"] == pred["actions"]
        rows.append({
            "episode_id": eid,
            "partner_episode_id": pred.get("partner_episode_id"),
            "goal_gap_m": pred.get("partner_goal_gap_m"),
            "start_gap_m": pred.get("partner_start_gap_m"),
            "steps_baseline": len(bpred["actions"]),
            "steps_swap": len(pred["actions"]),
            "d_true_baseline_end": round(d_true_base, 4),
            "d_true_swap_end": round(d_true_swap, 4),
            "d_partner_swap_end": round(d_partner_swap, 4),
            **{k: round(v, 4) for k, v in mins.items()},
            "actions_identical": acts_equal,
            "first_divergence_step": None if acts_equal else first_divergence(
                bpred["actions"], pred["actions"]),
            "identical_instruction": bpred.get("instruction_used") == pred.get("instruction_used"),
        })

    n = len(rows)
    identical = sum(1 for r in rows if r["actions_identical"])
    divergent = [r for r in rows if not r["actions_identical"]]
    # Only episodes whose actions actually changed can carry information about
    # instruction use; with identical actions the goal distances just restate
    # the geometry of the two goals.
    diffs = [r["d_partner_swap_end"] - r["d_true_swap_end"] for r in divergent]
    closer_partner = sum(1 for d in diffs if d < 0)
    true_shift = [r["d_true_swap_end"] - r["d_true_baseline_end"] for r in rows]
    summary = {
        "schema": "alvln.counterfactual_instruction.v1",
        "scene": args.scene,
        "episodes_compared": n,
        "missing_baseline": missing_baseline,
        "identical_actions": identical,
        "identical_instructions": sum(1 for r in rows if r["identical_instruction"]),
        "first_divergence_steps": ({str(k): v for k, v in Counter(
            r["first_divergence_step"] for r in rows
            if r["first_divergence_step"] is not None).most_common()}),
        "mean_d_true_baseline_end": round(sum(r["d_true_baseline_end"] for r in rows) / n, 4) if n else None,
        "mean_d_true_swap_end": round(sum(r["d_true_swap_end"] for r in rows) / n, 4) if n else None,
        "mean_d_partner_swap_end": round(sum(r["d_partner_swap_end"] for r in rows) / n, 4) if n else None,
        "mean_shift_to_true_goal": round(sum(true_shift) / n, 4) if n else None,
        "action_divergent_episodes": len(divergent),
        "episodes_partner_closer_than_true": closer_partner,
        "sign_test_two_sided_p": (round(sign_test_p(len(divergent), closer_partner), 6)
                                  if divergent else None),
        "interpretation": (
            "identical actions under swapped instruction means the policy ignores language; "
            "the sign test uses only episodes whose action sequences diverged"),
        "per_episode": rows,
    }
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(summary, handle, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_episode"}, indent=2))


if __name__ == "__main__":
    main()
