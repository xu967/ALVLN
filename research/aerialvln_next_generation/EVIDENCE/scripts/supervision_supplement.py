#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Supplementary stats: action-run capping cost, turn-run geometry, STOP ring lead.

Reads the existing supervision_feasibility.json only to get source paths, then
re-reads the annotation files. Appends a "supplement" section in place.
Run: python3 -I EVIDENCE/scripts/supervision_supplement.py
"""
import json
import math
import os
import re
from collections import Counter, defaultdict

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(BASE, "..", "json", "supervision_feasibility.json")
SRC = {
    "AerialVLN": "/root/rivermind-data/uav_rgb/downloads/AerialVLN",
    "AerialVLN-S": "/root/rivermind-data/uav_rgb/research-next-20261205/sources/AerialVLN-S",
    "AerialVLN-Verified": "/root/rivermind-data/uav_rgb/research-next-20261205/sources/AerialVLN-Verified",
    "AerialVLN-S-Verified": "/root/rivermind-data/uav_rgb/research-next-20261205/sources/AerialVLN-S-Verified",
}


def runs_of(actions):
    out = []
    if not actions:
        return out
    prev, n = actions[0], 1
    for a in actions[1:]:
        if a == prev:
            n += 1
        else:
            out.append((prev, n))
            prev, n = a, 1
    out.append((prev, n))
    return out


def cap_tokens(actions, K):
    return sum(int(math.ceil(r / K)) for _, r in runs_of(actions))


def turn_run_stats(episodes):
    n = len(episodes)
    all_run_len = []
    run_ge30 = run_ge60 = run_ge90 = run_ge120 = 0
    n_runs = n_runs_nonzero = 0
    ep_ge60 = ep_ge90 = ep_ge120 = 0
    reversal = 0
    per_ep_ge90 = []
    for e in episodes:
        a = e["actions"]
        r = np.asarray(e["reference_path"], dtype=np.float64)
        yaw = np.unwrap(r[:, 5]) if len(r) else np.asarray([0.0])
        ep_ge = {30: 0, 60: 0, 90: 0, 120: 0}
        # contiguous turn-action runs; use yaw change over the run indices
        i = 0
        T = len(a)
        while i < T:
            if a[i] in (2, 3):
                j = i
                while j + 1 < T and a[j + 1] == a[i]:
                    j += 1
                # ref[j] is pose before action j, ref[j+1] after; guard end
                hi = min(j + 1, len(yaw) - 1)
                delta = abs(math.degrees(yaw[hi] - yaw[i]))
                n_runs += 1
                n_runs_nonzero += int(delta > 1e-6)
                all_run_len.append(j - i + 1)
                for th in (30, 60, 90, 120):
                    if delta >= th:
                        ep_ge[th] += 1
                run_ge30 += int(delta >= 30)
                run_ge60 += int(delta >= 60)
                run_ge90 += int(delta >= 90)
                run_ge120 += int(delta >= 120)
                # reversal: >=90 deg turn, later cumulative heading returns to pre-turn +/-30
                if delta >= 90:
                    pre = yaw[i]
                    hi2 = min(len(yaw), hi + 21)
                    seg = [abs(math.degrees((yaw[k] - pre + math.pi) % (2 * math.pi) - math.pi))
                           for k in range(hi + 1, hi2)]
                    if any(x <= 30 for x in seg):
                        reversal += 1
                        break
                i = j + 1
            else:
                i += 1
        ep_ge60 += int(ep_ge[60] > 0)
        ep_ge90 += int(ep_ge[90] > 0)
        ep_ge120 += int(ep_ge[120] > 0)
        per_ep_ge90.append(ep_ge[90])
    return {
        "n_episodes": n,
        "turn_runs": n_runs,
        "turn_runs_with_nonzero_heading_change": n_runs_nonzero,
        "turn_run_len_mean": round(float(np.mean(all_run_len)), 3) if all_run_len else None,
        "turn_run_len_p90": float(np.percentile(all_run_len, 90)) if all_run_len else None,
        "turn_runs_ge_30deg_pct": round(run_ge30 / max(1, n_runs), 4),
        "turn_runs_ge_60deg_pct": round(run_ge60 / max(1, n_runs), 4),
        "turn_runs_ge_90deg_pct": round(run_ge90 / max(1, n_runs), 4),
        "turn_runs_ge_120deg_pct": round(run_ge120 / max(1, n_runs), 4),
        "pct_ep_has_turn_ge_60": round(ep_ge60 / n, 4),
        "pct_ep_has_turn_ge_90": round(ep_ge90 / n, 4),
        "pct_ep_has_turn_ge_120": round(ep_ge120 / n, 4),
        "turns_ge_90_per_ep_mean": round(float(np.mean(per_ep_ge90)), 3),
        "heading_return_after_ge90_turn_pct": round(reversal / n, 4),
        "note": "turn run = maximal contiguous run of action 2/3; heading delta from "
                "reference_path yaw over the same indices; a single action is 15 deg",
    }


def merge_cap_stats(episodes):
    n = len(episodes)
    steps = [len(e["actions"]) for e in episodes]
    out = {"n_episodes": n,
           "step_total": int(sum(steps)),
           "run_count_total": int(sum(len(runs_of(e["actions"])) for e in episodes))}
    for K in (2, 3, 5):
        tok = [cap_tokens(e["actions"], K) for e in episodes]
        out["K%d" % K] = {
            "token_total": int(sum(tok)),
            "token_per_step": round(sum(tok) / max(1, sum(steps)), 4),
            "reduction_vs_step_pct": round(1.0 - sum(tok) / max(1, sum(steps)), 4),
            "token_per_ep_mean": round(float(np.mean(tok)), 2),
            "pct_ep_tokens_le_64": round(float(np.mean(np.asarray(tok) <= 64)), 4),
            "pct_ep_tokens_le_128": round(float(np.mean(np.asarray(tok) <= 128)), 4),
        }
    # runs and steps in short runs
    rl = [r for e in episodes for _, r in runs_of(e["actions"])]
    out["run_len_le_3_pct_runs"] = round(float(np.mean(np.asarray(rl) <= 3)), 4)
    out["run_len_le_5_pct_runs"] = round(float(np.mean(np.asarray(rl) <= 5)), 4)
    out["steps_in_runs_le_3_pct"] = round(float(np.sum([r for r in rl if r <= 3]) / max(1, sum(rl))), 4)
    out["run_len_hist"] = {str(k): int(v) for k, v in sorted(Counter(rl).items()) if k <= 10}
    out["run_len_gt_10_pct"] = round(float(np.mean(np.asarray(rl) > 10)), 4)
    return out


def ring_lead_stats(episodes):
    n = len(episodes)
    lead, rel, early, lead_ge10, lead_ge20, lead_ge50 = [], [], 0, 0, 0, 0
    frac_in = []
    for e in episodes:
        r = np.asarray(e["reference_path"], dtype=np.float64)
        g = np.asarray(e["goals"][0]["position"], dtype=np.float64)
        T = r.shape[0]
        if T < 2:
            continue
        d = np.linalg.norm(r[:, :2] - g[:2], axis=1)
        idx = np.where(d <= 20.0)[0]
        if not len(idx):
            continue
        j = int(idx[0])
        rem = T - 1 - j
        lead.append(rem)
        rel.append(j / (T - 1))
        frac_in.append(float((d <= 20.0).mean()))
        early += int(j / (T - 1) <= 0.8)
        lead_ge10 += int(rem >= 10)
        lead_ge20 += int(rem >= 20)
        lead_ge50 += int(rem >= 50)
    return {
        "n_episodes": n,
        "n_enter_ring": len(lead),
        "first_entry_lead_steps": {"mean": round(float(np.mean(lead)), 2),
                                   "median": float(np.median(lead)),
                                   "p10": float(np.percentile(lead, 10)),
                                   "p90": float(np.percentile(lead, 90)),
                                   "max": int(max(lead))},
        "first_entry_relative_time": {"mean": round(float(np.mean(rel)), 3),
                                      "median": float(np.median(rel))},
        "pct_enter_before_80pct_path": round(early / n, 4),
        "pct_lead_ge_10_steps": round(lead_ge10 / n, 4),
        "pct_lead_ge_20_steps": round(lead_ge20 / n, 4),
        "pct_lead_ge_50_steps": round(lead_ge50 / n, 4),
        "frac_path_inside_ring_mean": round(float(np.mean(frac_in)), 4),
        "note": "lead = number of non-STOP expert actions remaining when the 20 m ring is first entered; "
                "lead >= 20 means a STOP there would be premature yet would still be scored as "
                "success by env.py if the agent stopped (2-D distance <= 20)",
    }


def stop_final_approach(episodes):
    n = len(episodes)
    last_nz = Counter()
    d2p, d3p = [], []
    vertical_only = 0
    final_dz = []
    for e in episodes:
        a = e["actions"]
        nz = [x for x in a if x != 0]
        if nz:
            last_nz[nz[-1]] += 1
        r = np.asarray(e["reference_path"], dtype=np.float64)
        g = np.asarray(e["goals"][0]["position"], dtype=np.float64)
        if len(r) >= 2:
            p2 = float(np.linalg.norm(r[-2, :2] - g[:2]))
            p3 = float(np.linalg.norm(r[-2, :3] - g[:3]))
            d2p.append(p2)
            d3p.append(p3)
            vertical_only += int(p2 <= 1e-6 and p3 > 0.1)
            final_dz.append(float(r[-1, 2] - r[-2, 2]))
    names = {0: "STOP", 1: "FORWARD", 2: "TURN_LEFT", 3: "TURN_RIGHT",
             4: "GO_UP", 5: "GO_DOWN", 6: "MOVE_LEFT", 7: "MOVE_RIGHT"}
    tot = sum(last_nz.values())
    return {
        "n_episodes": n,
        "last_nonstop_action_pct": {names[k]: round(v / tot, 4) for k, v in sorted(last_nz.items())},
        "penultimate_2d_m": {"mean": round(float(np.mean(d2p)), 3),
                             "median": float(np.median(d2p)),
                             "p90": float(np.percentile(d2p, 90))},
        "penultimate_3d_m": {"mean": round(float(np.mean(d3p)), 3),
                             "median": float(np.median(d3p)),
                             "p90": float(np.percentile(d3p, 90))},
        "pct_2d_zero_3d_gt_0p1": round(vertical_only / max(1, len(d2p)), 4),
        "final_dz_mean_m": round(float(np.mean(final_dz)), 3) if final_dz else None,
        "note": "2-D is the official DistanceToGoal; 3-D is diagnostic. "
                "A nonzero pct_2d_zero_3d_gt_0p1 means the expert descended only in z.",
    }


def instruction_mode(episodes):
    n = len(episodes)
    multi, process, goal_only, stop_final, takeoff = 0, 0, 0, 0, 0
    sents = []
    for e in episodes:
        t = e["instruction"]["instruction_text"].lower()
        ss = [s for s in re.split(r"[.!?]+", t) if s.strip()]
        sents.append(len(ss))
        toks = re.findall(r"[a-z']+", t)
        seq = any(w in toks for w in ["then", "after", "until", "when", "next",
                                      "finally", "before", "while", "once"])
        has_turn = "turn" in toks
        multi += int(len(ss) >= 2)
        process += int((seq and len(ss) >= 2) or (has_turn and len(toks) >= 30))
        goal_only += int((not seq) and (not has_turn) and len(toks) < 25)
        final_toks = re.findall(r"[a-z']+", ss[-1]) if ss else []
        stop_final += int(any(w in final_toks for w in
                               ["stop", "land", "hover", "arrive", "end", "destination"]))
        takeoff += int(any(w in toks for w in ["take", "takeoff", "rise", "lift", "ascend"]))
    return {
        "n_episodes": n,
        "multi_sentence_pct": round(multi / n, 4),
        "process_like_pct": round(process / n, 4),
        "goal_only_proxy_pct": round(goal_only / n, 4),
        "stop_word_in_final_sentence_pct": round(stop_final / n, 4),
        "takeoff_word_pct": round(takeoff / n, 4),
        "sentence_count_median": float(np.median(sents)),
        "sentence_count_max": int(max(sents)),
        "note": "process_like and goal_only are heuristic proxies, not human labels.",
    }


def split_overlap(ver, splits):
    eps = {}
    for sp in splits:
        p = os.path.join(SRC[ver], sp + ".json")
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                eps[sp] = json.load(f)["episodes"]
    out = {}
    if "train" not in eps:
        return out
    tr = eps["train"]
    tr_by = defaultdict(list)
    for e in tr:
        tr_by[e["trajectory_id"]].append(e)
    tr_traj = set(tr_by)
    tr_instr = set(e["instruction"]["instruction_text"] for e in tr)
    for sp, rows in eps.items():
        if sp == "train":
            continue
        hit = [e for e in rows if e["trajectory_id"] in tr_by]
        same_a = sum(1 for e in hit if any(x["actions"] == e["actions"] for x in tr_by[e["trajectory_id"]]))
        same_r = sum(1 for e in hit if any(x["reference_path"] == e["reference_path"] for x in tr_by[e["trajectory_id"]]))
        same_g = sum(1 for e in hit if any(x["goals"] == e["goals"] for x in tr_by[e["trajectory_id"]]))
        out[sp] = {
            "n_episodes": len(rows),
            "n_unique_trajectory": len(set(e["trajectory_id"] for e in rows)),
            "episodes_with_train_trajectory": len(hit),
            "pct_episodes_with_train_trajectory": round(len(hit) / len(rows), 4),
            "unique_shared_trajectory": len(set(e["trajectory_id"] for e in hit)),
            "shared_with_identical_actions": same_a,
            "shared_with_identical_reference_path": same_r,
            "shared_with_identical_goals": same_g,
            "shared_with_exact_instruction_text": sum(1 for e in hit if e["instruction"]["instruction_text"] in tr_instr),
            "note": "val_seen/val_unseen/test compared against this version's train by trajectory_id.",
        }
    return out


def main():
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["supplement"] = {}
    plan = [
        ("AerialVLN", ["train", "val_seen", "val_unseen"]),
        ("AerialVLN-S", ["train", "val_seen", "val_unseen"]),
        ("AerialVLN-Verified", ["train", "val_seen"]),
        ("AerialVLN-S-Verified", ["train", "val_seen"]),
    ]
    for ver, splits in plan:
        data["supplement"].setdefault(ver, {})
        all_splits = ["train", "val_seen", "val_unseen"]
        data["supplement"][ver]["split_overlap"] = split_overlap(ver, all_splits)
        for sp in splits:
            p = os.path.join(SRC[ver], sp + ".json")
            if not os.path.exists(p):
                continue
            with open(p, "r", encoding="utf-8") as f:
                eps = json.load(f)["episodes"]
            key = ver + "/" + sp
            print("supplement", key, flush=True)
            data["supplement"][ver][sp] = {
                "action_runs": merge_cap_stats(eps),
                "turn_runs": turn_run_stats(eps),
                "stop_ring_lead": ring_lead_stats(eps),
                "stop_final_approach": stop_final_approach(eps),
                "instruction_mode": instruction_mode(eps),
            }
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    print("updated", JSON_PATH)


if __name__ == "__main__":
    main()
