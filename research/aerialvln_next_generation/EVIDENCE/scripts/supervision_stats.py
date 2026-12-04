#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Supervision statistics for AerialVLN action / instruction / memory / STOP labels.

Reads only the public annotation JSONs (episodes list with actions, goals,
reference_path, instruction). Does not render, train or touch test labels
(AerialVLN test has no actions). Writes EVIDENCE/json/supervision_feasibility.json.

Run: python3 -I EVIDENCE/scripts/supervision_stats.py
"""
import json
import math
import os
import re
from collections import Counter

import numpy as np

ROOT = "/root/rivermind-data"
SRC = {
    "AerialVLN": os.path.join(ROOT, "uav_rgb/downloads/AerialVLN"),
    "AerialVLN-S": os.path.join(ROOT, "uav_rgb/research-next-20261205/sources/AerialVLN-S"),
    "AerialVLN-Verified": os.path.join(ROOT, "uav_rgb/research-next-20261205/sources/AerialVLN-Verified"),
    "AerialVLN-S-Verified": os.path.join(ROOT, "uav_rgb/research-next-20261205/sources/AerialVLN-S-Verified"),
}
OUT = os.path.join(os.path.dirname(__file__), "..", "json", "supervision_feasibility.json")

ACTION_NAMES = {
    0: "STOP", 1: "FORWARD", 2: "TURN_LEFT", 3: "TURN_RIGHT",
    4: "GO_UP", 5: "GO_DOWN", 6: "MOVE_LEFT", 7: "MOVE_RIGHT",
}


def load_eps(version, split):
    path = os.path.join(SRC[version], split + ".json")
    if not os.path.exists(path):
        return None, path
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["episodes"], path


def quantiles(x, qs=(10, 50, 90, 95)):
    if len(x) == 0:
        return {str(q): None for q in qs}
    a = np.asarray(x, dtype=np.float64)
    return {("p%d" % q): float(np.percentile(a, q)) for q in qs}


def runs_of(actions):
    """Yield (action, run_length) for consecutive identical actions."""
    if not actions:
        return []
    out = []
    prev, n = actions[0], 1
    for a in actions[1:]:
        if a == prev:
            n += 1
        else:
            out.append((prev, n))
            prev, n = a, 1
    out.append((prev, n))
    return out


def wrap_pi(x):
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def action_part(episodes):
    n = len(episodes)
    steps = 0
    cnt = Counter()
    traj_lens = []
    run_lens = {k: [] for k in ACTION_NAMES}
    n_runs_total = 0
    max_run_per_ep = []
    last_stop = 0
    no_stop = 0
    stop_only = 0
    stop_not_last = 0
    illegal_89 = 0
    illegal_89_eps = 0
    first_action = Counter()
    lr_sw = 0
    ud_sw = 0
    lat_sw = 0
    ep_lr_sw = []
    longest_alt = []
    goal_eq_last = 0
    scene_ids = set()
    traj_ids = set()
    for e in episodes:
        a = e["actions"]
        T = len(a)
        steps += T
        cnt.update(a)
        traj_lens.append(T)
        if T:
            first_action[a[0]] += 1
            last_stop += int(a[-1] == 0)
            stop_only += int(all(x == 0 for x in a))
            stop_not_last += sum(1 for i, x in enumerate(a) if x == 0 and i != T - 1)
        else:
            no_stop += 1
        if any(x in (8, 9) for x in a):
            illegal_89_eps += 1
            illegal_89 += sum(1 for x in a if x in (8, 9))
        rr = runs_of(a)
        n_runs_total += len(rr)
        max_run_per_ep.append(max([r for _, r in rr], default=0))
        for act, r in rr:
            if act in run_lens:
                run_lens[act].append(r)
        ep_sw = 0
        run_alt = 1
        for i in range(1, T):
            p, c = a[i - 1], a[i]
            if {p, c} == {2, 3}:
                lr_sw += 1
                ep_sw += 1
                if p != c:
                    run_alt += 1
            else:
                longest_alt.append(run_alt)
                run_alt = 1
            if {p, c} == {4, 5}:
                ud_sw += 1
            if {p, c} == {6, 7}:
                lat_sw += 1
        longest_alt.append(run_alt)
        ep_lr_sw.append(ep_sw)
        scene_ids.add(e.get("scene_id"))
        traj_ids.add(e.get("trajectory_id"))
        r = np.asarray(e["reference_path"], dtype=np.float64)
        g = np.asarray(e["goals"][0]["position"], dtype=np.float64)
        if r.shape[0] and np.linalg.norm(r[-1, :3] - g) <= 1e-6:
            goal_eq_last += 1
    runs_all = [x for v in run_lens.values() for x in v]
    return {
        "n_episodes": n,
        "n_unique_trajectory_id": len(traj_ids),
        "scenes": len(scene_ids),
        "n_steps": int(steps),
        "action_count": {ACTION_NAMES[k]: int(cnt.get(k, 0)) for k in range(8)},
        "action_pct": {ACTION_NAMES[k]: round(cnt.get(k, 0) / steps, 4) for k in range(8)},
        "traj_len": {"mean": round(float(np.mean(traj_lens)), 2),
                     "median": float(np.median(traj_lens)),
                     "min": int(min(traj_lens)), "max": int(max(traj_lens)),
                     **quantiles(traj_lens),
                     "pct_gt_100": round(float(np.mean(np.asarray(traj_lens) > 100)), 4),
                     "pct_gt_200": round(float(np.mean(np.asarray(traj_lens) > 200)), 4),
                     "pct_gt_500": round(float(np.mean(np.asarray(traj_lens) > 500)), 4)},
        "stop": {
            "episodes_last_action_stop": last_stop,
            "pct_last_action_stop": round(last_stop / n, 4),
            "episodes_without_stop": no_stop,
            "episodes_stop_only": stop_only,
            "stop_tokens_not_at_last": int(stop_not_last),
            "illegal_action_8_or_9_count": int(illegal_89),
            "episodes_with_illegal_8_or_9": illegal_89_eps,
            "pct_ep_goal_equals_last_ref": round(goal_eq_last / n, 4),
        },
        "runs": {
            "n_runs": int(n_runs_total),
            "compression_ratio_runs_per_step": round(n_runs_total / steps, 4),
            "run_len_mean": round(float(np.mean(runs_all)), 3),
            "run_len_median": float(np.median(runs_all)),
            "run_len_p90": float(np.percentile(runs_all, 90)),
            "run_len_max": int(max(runs_all)),
            "by_action_mean": {ACTION_NAMES[k]: (round(float(np.mean(run_lens[k])), 3)
                                                 if run_lens[k] else None) for k in ACTION_NAMES},
            "by_action_p90": {ACTION_NAMES[k]: (float(np.percentile(run_lens[k], 90))
                                               if run_lens[k] else None) for k in ACTION_NAMES},
        },
        "merge": {
            "pct_ep_all_runs_le_2": round(float(np.mean(np.asarray(max_run_per_ep) <= 2)), 4),
            "pct_ep_all_runs_le_3": round(float(np.mean(np.asarray(max_run_per_ep) <= 3)), 4),
            "pct_ep_all_runs_le_5": round(float(np.mean(np.asarray(max_run_per_ep) <= 5)), 4),
            "max_run_len_p90": float(np.percentile(max_run_per_ep, 90)),
            "max_run_len_max": int(max(max_run_per_ep)),
        },
        "switch": {
            "lr_adjacent_switches": int(lr_sw),
            "lr_switches_per_episode_mean": round(float(np.mean(ep_lr_sw)), 3),
            "pct_ep_lr_switch_ge1": round(float(np.mean(np.asarray(ep_lr_sw) >= 1)), 4),
            "pct_ep_lr_switch_ge5": round(float(np.mean(np.asarray(ep_lr_sw) >= 5)), 4),
            "lr_switch_per_turn_action": round(lr_sw / max(1, cnt.get(2, 0) + cnt.get(3, 0)), 4),
            "ud_adjacent_switches": int(ud_sw),
            "lateral_adjacent_switches": int(lat_sw),
            "longest_lr_alternation_mean": round(float(np.mean(longest_alt)), 3),
            "longest_lr_alternation_max": int(max(longest_alt)),
            "pct_ep_longest_alternation_ge6": round(float(np.mean(np.asarray(longest_alt) >= 6)), 4),
        },
        "first_action_count": {ACTION_NAMES[k]: int(first_action.get(k, 0)) for k in range(8)},
    }


TOK = re.compile(r"[a-z']+")
SEQ = ["then", "after", "until", "when", "next", "finally", "before",
       "while", "once", "meanwhile"]
VERBS = ["take", "fly", "go", "turn", "move", "rise", "ascend", "descend",
         "head", "proceed", "follow", "reach", "approach", "pass", "cross",
         "enter", "leave", "land", "stop", "hover", "look", "see", "capture",
         "show", "zoom", "rotate", "continue", "make", "get", "come", "walk",
         "pitched", "climb", "drop", "back"]
LANDMARKS = ["building", "house", "street", "road", "tree", "park", "lake",
             "water", "river", "tower", "wall", "bridge", "roof", "truck",
             "car", "sign", "signage", "advertisement", "postbox", "lamp",
             "light", "fountain", "bank", "store", "shop", "structure",
             "exit", "rocket", "stairs", "statue", "fence", "field", "pool",
             "bus", "train", "station", "church", "school", "mall", "block"]
DIRS = ["left", "right", "up", "down", "forward", "straight", "north",
        "south", "east", "west", "behind", "above", "below", "over", "under",
        "front", "top", "high", "low", "around", "back"]
STOPWORDS = ["stop", "land", "hover", "arrive", "destination", "finish", "end"]
SPATIAL = ["beside", "next", "between", "across", "near", "along", "around",
           "past", "front", "behind", "top", "corner", "middle", "center",
           "side", "through", "until", "toward", "towards"]
LEFTWORDS = ["left"]
RIGHTWORDS = ["right"]
UPWORDS = ["up", "above", "top", "high", "rise", "ascend", "climb"]
DOWNWORDS = ["down", "below", "low", "descend", "drop", "fall"]


def count_words(toks, words):
    w = set(words)
    return sum(1 for t in toks if t in w)


def instruction_part(episodes):
    n = len(episodes)
    words = []
    chars = []
    sents = []
    has_seq = 0
    seq_n = []
    verb_any = 0
    landmark_any = 0
    dir_any = 0
    left_any = right_any = both_lr = 0
    up_any = down_any = both_ud = 0
    stop_any = 0
    spatial_any = 0
    kw_ep = Counter()
    kw_tok = Counter()
    n_left_tok = []
    n_turn_tok = []
    for e in episodes:
        text = e["instruction"]["instruction_text"]
        low = text.lower()
        toks = TOK.findall(low)
        words.append(len(toks))
        chars.append(len(text))
        sents.append(len([s for s in re.split(r"[.!?]+", text) if s.strip()]))
        if any(t in SEQ for t in toks):
            has_seq += 1
        seq_n.append(count_words(toks, SEQ))
        if count_words(toks, VERBS):
            verb_any += 1
        if count_words(toks, LANDMARKS):
            landmark_any += 1
        if count_words(toks, DIRS):
            dir_any += 1
        l = count_words(toks, LEFTWORDS)
        r = count_words(toks, RIGHTWORDS)
        u = count_words(toks, UPWORDS)
        d = count_words(toks, DOWNWORDS)
        left_any += int(l > 0)
        right_any += int(r > 0)
        both_lr += int(l > 0 and r > 0)
        up_any += int(u > 0)
        down_any += int(d > 0)
        both_ud += int(u > 0 and d > 0)
        stop_any += int(count_words(toks, STOPWORDS) > 0)
        spatial_any += int(count_words(toks, SPATIAL) > 0)
        n_left_tok.append(l + r)
        n_turn_tok.append(low.count("turn"))
        for w in set(VERBS + LANDMARKS + DIRS + STOPWORDS + SPATIAL):
            if w in toks:
                kw_ep[w] += 1
        for t in toks:
            if t in set(VERBS + LANDMARKS + DIRS + STOPWORDS + SPATIAL):
                kw_tok[t] += 1
    # correlations with trajectory length / turn actions
    tl = np.asarray([len(e["actions"]) for e in episodes], dtype=np.float64)
    turn_actions = np.asarray([sum(1 for a in e["actions"] if a in (2, 3))
                               for e in episodes], dtype=np.float64)
    wl = np.asarray(words, dtype=np.float64)
    lr_tok = np.asarray(n_left_tok, dtype=np.float64)
    turn_tok = np.asarray(n_turn_tok, dtype=np.float64)

    def corr(x, y):
        if x.std() < 1e-9 or y.std() < 1e-9:
            return None
        return round(float(np.corrcoef(x, y)[0, 1]), 4)

    return {
        "n_episodes": n,
        "word_count": {"mean": round(float(np.mean(words)), 2),
                       "median": float(np.median(words)),
                       **quantiles(words)},
        "char_count_mean": round(float(np.mean(chars)), 1),
        "sentence_count": {"mean": round(float(np.mean(sents)), 3),
                           "median": float(np.median(sents)),
                           "pct_eq_1": round(float(np.mean(np.asarray(sents) == 1)), 4),
                           "max": int(max(sents))},
        "has_sequential_marker_pct": round(has_seq / n, 4),
        "sequential_markers_per_ep_mean": round(float(np.mean(seq_n)), 3),
        "has_verb_pct": round(verb_any / n, 4),
        "has_landmark_pct": round(landmark_any / n, 4),
        "has_direction_pct": round(dir_any / n, 4),
        "has_left_pct": round(left_any / n, 4),
        "has_right_pct": round(right_any / n, 4),
        "has_both_left_right_pct": round(both_lr / n, 4),
        "has_up_pct": round(up_any / n, 4),
        "has_down_pct": round(down_any / n, 4),
        "has_both_up_down_pct": round(both_ud / n, 4),
        "has_stop_or_land_pct": round(stop_any / n, 4),
        "has_spatial_relation_pct": round(spatial_any / n, 4),
        "turn_mention_per_ep_mean": round(float(np.mean(n_turn_tok)), 3),
        "left_right_mention_per_ep_mean": round(float(np.mean(n_left_tok)), 3),
        "corr_wordcount_trajlen": corr(wl, tl),
        "corr_lr_mentions_turn_actions": corr(lr_tok, turn_actions),
        "corr_turn_mentions_turn_actions": corr(turn_tok, turn_actions),
        "top_keyword_episode_pct": {k: round(v / n, 4) for k, v in
                                    sorted(kw_ep.items(), key=lambda z: -z[1])[:30]},
    }


def stop_part(episodes):
    n = len(episodes)
    d_final, d_pen, d_half, d_90, d_min = [], [], [], [], []
    first_ring_rel = []
    frac_in_ring = []
    early_ring_80 = 0
    ring_then_leave = 0
    premature_success = 0
    min_at_final = 0
    min_before_final = []
    bearing_pen, elev_pen = [], []
    bearing_last_out, elev_last_out = [], []
    pen_dist = []
    for e in episodes:
        r = np.asarray(e["reference_path"], dtype=np.float64)
        g = np.asarray(e["goals"][0]["position"], dtype=np.float64)
        T = r.shape[0]
        if T < 2:
            continue
        d = np.linalg.norm(r[:, :2] - g[:2], axis=1)  # official DistanceToGoal is 2-D
        d_final.append(d[-1])
        d_pen.append(d[-2])
        d_half.append(d[int(0.5 * (T - 1))])
        d_90.append(d[int(0.9 * (T - 1))])
        d_min.append(d.min())
        in_ring = d <= 20.0
        fr = float(in_ring.mean())
        frac_in_ring.append(fr)
        idx = np.where(in_ring)[0]
        if len(idx):
            rel = idx[0] / (T - 1)
            first_ring_rel.append(rel)
            if rel <= 0.8:
                early_ring_80 += 1
            # ring entered, then left beyond 20 m, and final is back in ring
            if np.any(d[idx[0]:] > 20.0) and d[-1] <= 20.0:
                ring_then_leave += 1
        # an intermediate step inside the ring would already be marked success by env.py
        if np.any(in_ring[:-1]):
            premature_success += 1
        if int(np.argmin(d)) == T - 1:
            min_at_final += 1
        min_before_final.append(float(d[:-1].min()))
        # geometric goal bearing at penultimate pose (camera assumed level, +x at yaw=0)
        yaw = r[-2, 5]
        vec = g - r[-2, :3]
        rng = math.hypot(vec[0], vec[1])
        if rng > 1e-6:
            bearing = wrap_pi(math.atan2(vec[1], vec[0]) - yaw)
            bearing_pen.append(math.degrees(bearing))
            elev_pen.append(math.degrees(math.atan2(vec[2], rng)))
        pen_dist.append(float(d[-2]))
        # last pose strictly outside the 20 m ring
        out = np.where(d > 20.0)[0]
        if len(out):
            j = out[-1]
            yaw = r[j, 5]
            vec = g - r[j, :3]
            rng = math.hypot(vec[0], vec[1])
            if rng > 1e-6:
                bearing_last_out.append(math.degrees(wrap_pi(math.atan2(vec[1], vec[0]) - yaw)))
                elev_last_out.append(math.degrees(math.atan2(vec[2], rng)))

    def pct_abs_leq(arr, th):
        return round(float(np.mean(np.abs(np.asarray(arr)) <= th)), 4) if arr else None

    return {
        "n_episodes": n,
        "final_stop_distance_2d_m": {
            "max": float(np.max(d_final)), "mean": round(float(np.mean(d_final)), 4),
            "pct_le_20m": round(float(np.mean(np.asarray(d_final) <= 20)), 4),
            "note": "reference_path[-1] is exactly goals[0].position; expert STOP error is 0 by construction",
        },
        "penultimate_distance_2d_m": {
            "mean": round(float(np.mean(d_pen)), 3),
            "median": float(np.median(d_pen)),
            **quantiles(d_pen),
            "pct_le_20m": round(float(np.mean(np.asarray(d_pen) <= 20)), 4),
        },
        "distance_at_50pct_path_m": {"mean": round(float(np.mean(d_half)), 1),
                                     "median": float(np.median(d_half))},
        "distance_at_90pct_path_m": {"mean": round(float(np.mean(d_90)), 1),
                                     "median": float(np.median(d_90))},
        "min_distance_to_goal_2d_m": {"mean": round(float(np.mean(d_min)), 3),
                                      "median": float(np.median(d_min))},
        "pct_argmin_at_final": round(min_at_final / n, 4),
        "pct_episode_entering_20m_ring_before_80pct": round(early_ring_80 / n, 4),
        "pct_episode_ring_then_leave_then_return": round(ring_then_leave / n, 4),
        "pct_episode_intermediate_pose_within_20m": round(premature_success / n, 4),
        "frac_path_inside_20m_ring": {"mean": round(float(np.mean(frac_in_ring)), 4),
                                      "median": float(np.median(frac_in_ring))},
        "first_ring_entry_relative_time": {"mean": round(float(np.mean(first_ring_rel)), 3),
                                           "median": float(np.median(first_ring_rel)),
                                           "pct_within_20m_ever": round(len(first_ring_rel) / n, 4)},
        "goal_bearing_penultimate_deg": {
            "n": len(bearing_pen),
            "mean_abs": round(float(np.mean(np.abs(bearing_pen))), 2),
            "median_abs": float(np.median(np.abs(bearing_pen))),
            "pct_abs_le_30": pct_abs_leq(bearing_pen, 30),
            "pct_abs_le_45": pct_abs_leq(bearing_pen, 45),
            "pct_abs_le_60": pct_abs_leq(bearing_pen, 60),
            "note": "geometric bearing only; no occlusion, no object extent, no rendered frame",
        },
        "goal_elevation_penultimate_deg": {
            "mean_abs": round(float(np.mean(np.abs(elev_pen))), 2),
            "pct_abs_le_30": pct_abs_leq(elev_pen, 30),
            "pct_abs_le_45": pct_abs_leq(elev_pen, 45),
        },
        "goal_bearing_last_pose_outside_20m_deg": {
            "n": len(bearing_last_out),
            "mean_abs": round(float(np.mean(np.abs(bearing_last_out))), 2),
            "pct_abs_le_45": pct_abs_leq(bearing_last_out, 45),
            "pct_abs_le_60": pct_abs_leq(bearing_last_out, 60),
        },
    }


def memory_part(episodes):
    n = len(episodes)
    path_len, net_disp, straight = [], [], []
    n_turns, n_vert, n_lat = [], [], []
    turn_ge60, turn_ge120 = [], []
    reversal_ep = 0
    revisit_ep = 0
    revisit_min = []
    vertical_range, horizontal_range = [], []
    for e in episodes:
        r = np.asarray(e["reference_path"], dtype=np.float64)
        g = np.asarray(e["goals"][0]["position"], dtype=np.float64)
        a = e["actions"]
        P = r[:, :3]
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1) if len(P) > 1 else np.array([0.0])
        pl = float(seg.sum())
        net = float(np.linalg.norm(P[-1] - P[0]))
        path_len.append(pl)
        net_disp.append(net)
        straight.append(net / pl if pl > 1e-9 else 0.0)
        n_turns.append(sum(1 for x in a if x in (2, 3)))
        n_vert.append(sum(1 for x in a if x in (4, 5)))
        n_lat.append(sum(1 for x in a if x in (6, 7)))
        yaw = np.unwrap(r[:, 5]) if len(r) else np.array([0.0])
        dyaw = np.abs(np.diff(yaw)) if len(yaw) > 1 else np.array([0.0])
        turn_ge60.append(int(np.sum(dyaw >= math.radians(60))))
        turn_ge120.append(int(np.sum(dyaw >= math.radians(120))))
        # heading reversal proxy: >=120 deg turn, then heading within 30 deg of
        # pre-turn heading within the next 20 steps (re-orientation / look back)
        rev = 0
        for i in range(len(dyaw)):
            if dyaw[i] >= math.radians(120):
                target = yaw[i]
                hi = min(len(yaw), i + 22)
                if np.any(np.abs(np.asarray([wrap_pi(float(yaw[j] - target))
                                             for j in range(i + 1, hi)])) <= math.radians(30)):
                    rev = 1
                    break
        reversal_ep += rev
        vertical_range.append(float(P[:, 2].max() - P[:, 2].min()))
        horizontal_range.append(float(np.linalg.norm(P[:, :2].max(axis=0) - P[:, :2].min(axis=0))))
        # spatial revisit proxy on every 5th pose, excluding poses within 20 m of goal
        d_goal = np.linalg.norm(P[:, :2] - g[:2], axis=1)
        idx = np.arange(0, len(P), 5)
        idx = idx[d_goal[idx] > 20.0]
        Q = P[idx, :2]
        found = False
        mn = 1e9
        if len(Q) >= 5:
            for ii in range(len(Q)):
                if ii + 4 >= len(Q):
                    break
                dd = np.linalg.norm(Q[ii + 4:] - Q[ii], axis=1)
                if len(dd):
                    m = float(dd.min())
                    mn = min(mn, m)
                    if m < 5.0:
                        found = True
                        break
        revisit_ep += int(found)
        revisit_min.append(mn if mn < 1e8 else None)

    rm = [x for x in revisit_min if x is not None]
    return {
        "n_episodes": n,
        "path_length_3d_m": {"mean": round(float(np.mean(path_len)), 1),
                             "median": float(np.median(path_len)),
                             **quantiles(path_len)},
        "net_displacement_3d_m": {"mean": round(float(np.mean(net_disp)), 1),
                                  "median": float(np.median(net_disp))},
        "straightness_net_over_path": {"mean": round(float(np.mean(straight)), 3),
                                       "median": float(np.median(straight)),
                                       "pct_lt_0.5": round(float(np.mean(np.asarray(straight) < 0.5)), 4)},
        "turn_actions_per_ep": {"mean": round(float(np.mean(n_turns)), 2),
                                "median": float(np.median(n_turns)),
                                "pct_zero": round(float(np.mean(np.asarray(n_turns) == 0)), 4)},
        "vertical_actions_per_ep": {"mean": round(float(np.mean(n_vert)), 2),
                                    "pct_zero": round(float(np.mean(np.asarray(n_vert) == 0)), 4)},
        "lateral_actions_per_ep": {"mean": round(float(np.mean(n_lat)), 2),
                                   "pct_zero": round(float(np.mean(np.asarray(n_lat) == 0)), 4)},
        "turns_ge_60deg_per_ep": {"mean": round(float(np.mean(turn_ge60)), 2),
                                  "pct_zero": round(float(np.mean(np.asarray(turn_ge60) == 0)), 4)},
        "turns_ge_120deg_per_ep": {"mean": round(float(np.mean(turn_ge120)), 2),
                                   "pct_zero": round(float(np.mean(np.asarray(turn_ge120) == 0)), 4)},
        "heading_reversal_proxy_pct": round(reversal_ep / n, 4),
        "revisit_within_5m_proxy_pct": round(revisit_ep / n, 4),
        "revisit_min_dist_m": {"median": float(np.median(rm)) if rm else None,
                               "p10": float(np.percentile(rm, 10)) if rm else None},
        "vertical_range_m": {"mean": round(float(np.mean(vertical_range)), 1),
                             "median": float(np.median(vertical_range))},
        "horizontal_range_m": {"mean": round(float(np.mean(horizontal_range)), 1),
                               "median": float(np.median(horizontal_range))},
        "note": "revisit/heading-reversal are path-geometry proxies; no frames were rendered, "
                "so landmark leaving/re-entering the camera frustum is not directly observable here",
    }


def main():
    result = {"meta": {
        "date": "2026-12-05",
        "sources": SRC,
        "action_space_source": "AirVLN/airsim_plugin/airsim_settings.py:17-25 and :60-63",
        "success_source": "AirVLN/src/vlnce_src/env.py:674-683; utils/env_utils.py:26 (SUCCESS_DISTANCE=20); "
                          "DistanceToGoal uses goals[0].position[0:2] (2-D)",
        "fov_source": "AirVLN/airsim_plugin/AirVLNSimulatorServerTool.py:24-48 (front RGB 224x224, FOV_Degrees=90)",
        "reference_path_layout": "[x,y,z,roll,pitch,yaw]; verified forward step = ref[i+1]-ref[i] "
                                 "with |delta|=5 m and yaw from ref[:,5]",
    }, "action": {}, "instruction": {}, "stop": {}, "memory": {}}

    plan = [
        ("AerialVLN", ["train", "val_seen", "val_unseen"]),
        ("AerialVLN-S", ["train", "val_seen", "val_unseen"]),
        ("AerialVLN-Verified", ["train", "val_seen"]),
        ("AerialVLN-S-Verified", ["train", "val_seen"]),
    ]
    for ver, splits in plan:
        for sp in splits:
            eps, path = load_eps(ver, sp)
            if eps is None:
                continue
            key = ver + "/" + sp
            print("processing", key, len(eps), flush=True)
            result["action"][key] = action_part(eps)
            result["instruction"][key] = instruction_part(eps)
            result["stop"][key] = stop_part(eps)
            result["memory"][key] = memory_part(eps)
            result["action"][key]["source_file"] = path

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
