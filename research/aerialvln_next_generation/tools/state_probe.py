#!/usr/bin/env python3
"""Linear probes on policy hidden states.

Question: is the goal direction (and arrival) linearly decodable from the
transformer state, even when the action head ignores it? The probe is trained
and tested with trajectory-disjoint folds, so it does not measure memorisation
of the same trajectory.

Targets per frame, from expert poses (labels only, never model input):
  bearing sin/cos, log1p distance, path progress, arrival (distance <= 20 m)

Feature sets:
  state   final LayerNorm output of the policy trunk (384-d)
  clip    frozen CLIP image feature (512-d), as a representation baseline

Reported out-of-fold: bearing angular MAE, distance R^2 in log space,
progress MAE, arrival AUC.

Usage:
  ALVLN_OUT=... ALVLN_TEXT_FILE=... python3 -I tools/state_probe.py \
    --ckpt .../best.pt --out .../probe.json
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


def auc(scores, labels):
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


def ridge_fit(X, y, lam):
    """Closed-form ridge with an unpenalised bias column."""
    X = np.concatenate([X, np.ones((len(X), 1), dtype=X.dtype)], axis=1)
    dim = X.shape[1]
    reg = np.eye(dim, dtype=X.dtype) * lam
    reg[-1, -1] = 0.0
    return np.linalg.solve(X.T @ X + reg, X.T @ y)


def ridge_pred(X, w):
    X = np.concatenate([X, np.ones((len(X), 1), dtype=X.dtype)], axis=1)
    return X @ w


def angular_mae_deg(pred, target):
    ang_p = np.arctan2(pred[:, 0], pred[:, 1])
    ang_t = np.arctan2(target[:, 0], target[:, 1])
    diff = (ang_p - ang_t + math.pi) % (2 * math.pi) - math.pi
    return float(np.abs(diff).mean() * 180.0 / math.pi)


def r2(pred, target):
    ss_res = float(((pred - target) ** 2).sum())
    ss_tot = float(((target - target.mean()) ** 2).sum())
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--splits", default="val_seen,val_unseen")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--lam", type=float, default=10.0)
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
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    feats_state, feats_clip, labels, dists, groups = [], [], [], [], []
    for split in splits:
        subset = [r for r in rows_all if r["split"] == split]
        ds = ob.SampleSet(subset, text_map)
        for i in range(len(ds)):
            feats, txt, actions, poses, row, txt_mask = ds.get(i)
            t = len(actions)
            if t == 0:
                continue
            img = feats.unsqueeze(0).to(device)
            text = txt.unsqueeze(0).to(device)
            mask = txt_mask.unsqueeze(0).to(device) if txt_mask is not None else None
            with torch.no_grad():
                _, _, hidden = model(img, text, txt_mask=mask, return_state=True)
            feats_state.append(hidden[0].float().cpu().numpy()[:t])
            feats_clip.append(feats.numpy()[:t])
            lab = ob.aux_labels(poses, row["goal"])[:t]
            labels.append(lab)
            goal = row["goal"]
            dist = np.hypot(np.asarray(poses)[:t, 0] - goal[0],
                            np.asarray(poses)[:t, 1] - goal[1])
            dists.append(dist)
            groups.append(np.array([row["trajectory_id"]] * t))

    X_state = np.concatenate(feats_state).astype(np.float64)
    X_clip = np.concatenate(feats_clip).astype(np.float64)
    Y = np.concatenate(labels).astype(np.float64)
    D = np.concatenate(dists).astype(np.float64)
    G = np.concatenate(groups)

    unique = sorted(set(G.tolist()))
    rng = np.random.RandomState(0)
    rng.shuffle(unique)
    fold_of = {g: i % args.folds for i, g in enumerate(unique)}
    fold = np.array([fold_of[g] for g in G])

    report = {
        "schema": "alvln.state_probe.v1",
        "ckpt": args.ckpt,
        "splits": splits,
        "episodes": int(len(unique)),
        "frames": int(len(Y)),
        "folds": args.folds,
        "note": "trajectory-disjoint out-of-fold linear probes; labels from expert poses",
        "probes": {},
    }
    for name, X in (("state", X_state), ("clip", X_clip)):
        pred_bearing = np.zeros((len(X), 2))
        pred_logdist = np.zeros(len(X))
        pred_progress = np.zeros(len(X))
        pred_arrival = np.zeros(len(X))
        for f in range(args.folds):
            tr = fold != f
            te = ~tr
            mu = X[tr].mean(0, keepdims=True)
            sd = X[tr].std(0, keepdims=True) + 1e-6
            Xtr = (X[tr] - mu) / sd
            Xte = (X[te] - mu) / sd
            w = ridge_fit(Xtr, Y[tr, :2], args.lam)
            pred_bearing[te] = ridge_pred(Xte, w)
            wd = ridge_fit(Xtr, Y[tr, 2], args.lam)
            pred_logdist[te] = ridge_pred(Xte, wd)
            wp = ridge_fit(Xtr, Y[tr, 3], args.lam)
            pred_progress[te] = ridge_pred(Xte, wp)
            wa = ridge_fit(Xtr, (D[tr] <= 20).astype(np.float64), args.lam)
            pred_arrival[te] = ridge_pred(Xte, wa)
        report["probes"][name] = {
            "bearing_mae_deg": round(angular_mae_deg(pred_bearing, Y[:, :2]), 4),
            "log_distance_r2": round(r2(pred_logdist, Y[:, 2]), 6),
            "progress_mae": round(float(np.abs(pred_progress - Y[:, 3]).mean()), 6),
            "arrival_auc": (round(auc(pred_arrival, D <= 20), 6)
                            if auc(pred_arrival, D <= 20) is not None else None),
        }
    with open(args.out, "w") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "probes"}, indent=2))
    print(json.dumps(report["probes"], indent=2))


if __name__ == "__main__":
    main()
