#!/usr/bin/env python3
"""Can CLIP text embeddings tell same-start instructions with different goals apart?

For every same-start cell with more than one goal, instructions from the same
trajectory share a goal; instructions from other trajectories point elsewhere.
We train a small projection with a contrastive objective on train cells and
evaluate retrieval on held-out cells. Raw CLIP is the baseline.

If raw and adapted retrieval are both near chance, the text encoder does not
carry goal-discriminative information and no downstream policy can recover it.
"""
import argparse
import collections
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load(path):
    with open(path) as handle:
        return json.load(handle)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/root/rivermind-data/uav_rgb/alvln-offline-baseline")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    rows = {r["episode_id"]: r for r in
            (json.loads(line) for line in open(os.path.join(args.root, "index", "samples.jsonl")))}
    ids = load(os.path.join(args.root, "feats", "text_ids.json"))
    vecs = np.load(os.path.join(args.root, "feats", "text.npy")).astype(np.float32)
    text = {eid: vecs[i] for i, eid in enumerate(ids)}

    cells = collections.defaultdict(list)
    for r in rows.values():
        sp = r["start_position"]
        cells[(r["scene_id"], round(sp[0], 1), round(sp[1], 1), round(sp[2], 1))].append(r)

    def goal_key(r):
        return (round(r["goal"][0], 1), round(r["goal"][1], 1), round(r["goal"][2], 1))

    def build(cell_rows):
        """(anchor, positive, negatives) triples by goal identity."""
        triples = []
        for a in cell_rows:
            pos = [b for b in cell_rows if b["episode_id"] != a["episode_id"]
                   and math.dist(a["goal"], b["goal"]) <= 1.0]
            neg = [b for b in cell_rows if math.dist(a["goal"], b["goal"]) > 5.0]
            if pos and neg:
                triples.append((a, pos, neg))
        return triples

    import zlib
    train_x, test_cells, chance_num, chance_den = [], [], 0.0, 0
    for key, group in cells.items():
        if len({goal_key(r) for r in group}) < 2:
            continue
        triples = build(group)
        if not triples:
            continue
        if zlib.crc32(repr(key).encode()) % 5 == 0:
            test_cells.append((key, group, triples))
            for a in group:
                others = [b for b in group if b["episode_id"] != a["episode_id"]]
                if others:
                    same = sum(1 for b in others if math.dist(a["goal"], b["goal"]) <= 1.0)
                    chance_num += same / len(others)
                    chance_den += 1
        else:
            train_x.extend(triples)

    chance = chance_num / max(chance_den, 1)
    print(f"train triples {len(train_x)}, held-out cells {len(test_cells)}, "
          f"chance {chance:.4f}")

    class Proj(nn.Module):
        def __init__(self, d=512, h=256):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, 128))

        def forward(self, x):
            return F.normalize(self.net(x), dim=-1)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Proj().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    rng = np.random.default_rng(0)

    def vec(eid):
        return torch.from_numpy(text[eid]).to(dev)

    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train_x)
        total = 0.0
        for a, pos, neg in train_x:
            anchor = model(vec(a["episode_id"]).unsqueeze(0))
            positives = model(torch.stack([vec(p["episode_id"]) for p in pos]))
            negatives = model(torch.stack([vec(n["episode_id"]) for n in neg[:16]]))
            logits = anchor @ torch.cat([positives, negatives]).T * 10.0
            target = torch.zeros(1, dtype=torch.long, device=dev)
            loss = F.cross_entropy(logits, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss)
        if epoch % 5 == 0:
            print(f"epoch {epoch} loss {total / len(train_x):.4f}")

    def retrieval(triples, project=None):
        correct = total = 0
        for _, group, _ in triples:
            for a in group:
                others = [b for b in group if b["episode_id"] != a["episode_id"]]
                if not others:
                    continue
                if project is None:
                    base = text[a["episode_id"]]
                    sims = [float(base @ text[b["episode_id"]]
                                  / (np.linalg.norm(base) * np.linalg.norm(text[b["episode_id"]])))
                            for b in others]
                else:
                    with torch.no_grad():
                        base = project(vec(a["episode_id"]).unsqueeze(0))
                        cand = project(torch.stack([vec(b["episode_id"]) for b in others]))
                        sims = (base @ cand.T)[0].cpu().numpy().tolist()
                best = others[int(np.argmax(sims))]
                correct += int(math.dist(a["goal"], best["goal"]) <= 1.0)
                total += 1
        return correct / max(total, 1), total

    raw_acc, n = retrieval(test_cells, None)
    adapted_acc, _ = retrieval(test_cells, model)
    report = {
        "schema": "alvln.text_goal_probe.v1",
        "note": "same-start cells with >1 goal; nearest neighbor should share the goal",
        "train_triples": len(train_x),
        "heldout_cells": len(test_cells),
        "chance_accuracy": round(chance, 4),
        "raw_clip_retrieval": round(raw_acc, 4),
        "adapted_retrieval": round(adapted_acc, 4),
        "evaluated_anchors": n,
    }
    print(json.dumps(report, indent=2))
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(report, handle, indent=2)


if __name__ == "__main__":
    main()
