#!/usr/bin/env python3
"""Offline STOP diagnosis on expert frames.

Runs one checkpoint over the GeoECPT-covered val_seen / val_unseen episodes and
compares the STOP prediction with the geometric distance to the true goal. The
expert trajectory is used as the state distribution; no simulator is involved.

Reported per threshold:
  arrival_recall      P(stop | distance <= 20 m)
  false_stop_rate     P(stop | distance > 20 m)
  final_stop_rate     fraction of episodes whose last frame is predicted STOP
  final_early_stop    last frame predicted STOP while distance > 20 m
  final_missed_stop   last frame not predicted STOP while distance <= 20 m

A STOP at a frame where the expert is still far from the goal is an early stop
on the expert path, not proof that the closed-loop policy would stop there.

Usage (one process per run directory because text files differ):
  ALVLN_OUT=/root/rivermind-data/uav_rgb/alvln-offline-baseline-v5-token-nocf \
    python3 -I tools/stop_diagnosis.py --ckpt .../best.pt --out .../stop_diagnosis.json
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import offline_baseline as ob  # noqa: E402

THRESHOLDS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6,
              0.7, 0.8, 0.9, 0.95]
RADIUS = 20.0


def auc(scores, labels):
    """Rank-based AUC; labels 1 = arrival frame (distance <= 20 m)."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    n_pos = int(labels.sum())
    n_neg = int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--splits", default="val_seen,val_unseen")
    args = parser.parse_args()

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.ckpt, map_location="cpu")
    cfg = state.get("config", {})
    model = ob.TemporalPolicy(d=cfg.get("d", ob.D_MODEL), layers=cfg.get("layers", ob.N_LAYERS),
                              heads=cfg.get("heads", ob.N_HEADS),
                              aux=cfg.get("aux", False),
                              token_text=cfg.get("token_text", False)).to(device).eval()
    model.load_state_dict(state["model"])
    rows_all = ob.load_rows()
    text_map = ob.load_text_map(cfg.get("token_text", False))

    report = {
        "schema": "alvln.stop_diagnosis.v1",
        "ckpt": args.ckpt,
        "run": ob.OUT,
        "note": ("expert GeoECPT frames; distances from expert poses; offline diagnosis only, "
                 "not closed-loop success"),
        "thresholds": THRESHOLDS,
        "splits": {},
    }
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        subset = [r for r in rows_all if r["split"] == split]
        ds = ob.SampleSet(subset, text_map)
        episodes = []
        all_scores, all_labels = [], []
        arg_tp = arg_fp = arg_fn = 0
        for i in range(len(ds)):
            feats, txt, actions, poses, row, txt_mask = ds.get(i)
            t = len(actions)
            if t == 0:
                continue
            img = feats.unsqueeze(0).to(device)
            text = txt.unsqueeze(0).to(device)
            mask = txt_mask.unsqueeze(0).to(device) if txt_mask is not None else None
            with torch.no_grad():
                logits, stop_logit = model(img, text, txt_mask=mask)
            prob = torch.sigmoid(stop_logit[0]).cpu().numpy()
            pred = logits[0].argmax(-1).cpu().numpy()
            goal = row["goal"]
            dist = np.hypot(np.asarray(poses)[:, 0] - goal[0],
                            np.asarray(poses)[:, 1] - goal[1])
            dist = dist[:t]
            arrival = dist <= RADIUS
            all_scores.append(prob[:t])
            all_labels.append(arrival)
            stop_arg = pred[:t] == 0
            arg_tp += int((stop_arg & arrival).sum())
            arg_fp += int((stop_arg & ~arrival).sum())
            arg_fn += int((~stop_arg & arrival).sum())
            final_idx = t - 1
            rec = {
                "episode_id": row["episode_id"],
                "frames": t,
                "final_distance_m": round(float(dist[final_idx]), 4),
                "final_stop_prob": round(float(prob[final_idx]), 6),
                "final_argmax_stop": int(pred[final_idx] == 0),
                "first_stop_prob_0.5_step": (int(np.argmax(prob >= 0.5))
                                             if (prob >= 0.5).any() else None),
                "first_stop_argmax_step": (int(np.argmax(pred == 0))
                                           if (pred == 0).any() else None),
            }
            if rec["first_stop_prob_0.5_step"] is not None:
                s = rec["first_stop_prob_0.5_step"]
                rec["first_stop_prob_0.5_distance_m"] = round(float(dist[s]), 4)
            if rec["first_stop_argmax_step"] is not None:
                s = rec["first_stop_argmax_step"]
                rec["first_stop_argmax_distance_m"] = round(float(dist[s]), 4)
            episodes.append(rec)
        if not episodes:
            continue
        scores = np.concatenate(all_scores)
        labels = np.concatenate(all_labels)
        n_pos = int(labels.sum())
        n_neg = int((~labels).sum())
        sweep = []
        for th in THRESHOLDS:
            dec = scores >= th
            tp = int((dec & labels).sum())
            fp = int((dec & ~labels).sum())
            fn = int((~dec & labels).sum())
            final_stop = [e["final_stop_prob"] >= th for e in episodes]
            final_early = sum(1 for e, s in zip(episodes, final_stop)
                              if s and e["final_distance_m"] > RADIUS)
            final_missed = sum(1 for e, s in zip(episodes, final_stop)
                               if not s and e["final_distance_m"] <= RADIUS)
            sweep.append({
                "threshold": th,
                "arrival_recall": round(tp / max(n_pos, 1), 6),
                "false_stop_rate": round(fp / max(n_neg, 1), 6),
                "precision": round(tp / max(tp + fp, 1), 6),
                "f1": round(2 * tp / max(2 * tp + fp + fn, 1), 6),
                "final_stop_rate": round(sum(final_stop) / len(episodes), 6),
                "final_early_stop_rate": round(final_early / len(episodes), 6),
                "final_missed_stop_rate": round(final_missed / len(episodes), 6),
            })
        auc_value = auc(scores, labels)
        n_final = len(episodes)
        arg_final_stop = sum(e["final_argmax_stop"] for e in episodes)
        arg_final_early = sum(1 for e in episodes
                              if e["final_argmax_stop"] and e["final_distance_m"] > RADIUS)
        arg_final_missed = sum(1 for e in episodes
                               if not e["final_argmax_stop"] and e["final_distance_m"] <= RADIUS)
        report["splits"][split] = {
            "episodes": len(episodes),
            "frames": int(len(scores)),
            "arrival_frames": n_pos,
            "non_arrival_frames": n_neg,
            "arrival_frame_rate": round(n_pos / max(len(scores), 1), 6),
            "stop_prob_auc_arrival": (round(auc_value, 6) if auc_value is not None else None),
            "argmax_stop": {
                "arrival_recall": round(arg_tp / max(n_pos, 1), 6),
                "false_stop_rate": round(arg_fp / max(n_neg, 1), 6),
                "precision": round(arg_tp / max(arg_tp + arg_fp, 1), 6),
                "f1": round(2 * arg_tp / max(2 * arg_tp + arg_fp + arg_fn, 1), 6),
                "final_stop_rate": round(arg_final_stop / max(n_final, 1), 6),
                "final_early_stop_rate": round(arg_final_early / max(n_final, 1), 6),
                "final_missed_stop_rate": round(arg_final_missed / max(n_final, 1), 6),
            },
            "sweep": sweep,
            "per_episode": episodes,
        }
    with open(args.out, "w") as handle:
        json.dump(report, handle, indent=2)
    for split, s in report["splits"].items():
        best = max(s["sweep"], key=lambda x: x["f1"])
        print(json.dumps({"split": split, "episodes": s["episodes"], "frames": s["frames"],
                          "auc": s["stop_prob_auc_arrival"],
                          "best_threshold": best["threshold"], "best_f1": best["f1"],
                          "arrival_recall": best["arrival_recall"],
                          "false_stop_rate": best["false_stop_rate"],
                          "final_early_stop_rate": best["final_early_stop_rate"],
                          "final_missed_stop_rate": best["final_missed_stop_rate"]}), flush=True)


if __name__ == "__main__":
    main()
