#!/usr/bin/env python3
"""Token-attention text adapter for goal discrimination.

The pooled probe reached 36.9% retrieval against 28.8% chance on held-out
same-start cells. This variant attends over the 77 CLIP text tokens instead of
using a pooled vector, to test whether landmark words carry more signal than
the mean embedding.
"""
import argparse
import collections
import json
import math
import os
import zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TokenAdapter(nn.Module):
    def __init__(self, d=256, layers=2, heads=4):
        super().__init__()
        self.proj = nn.Linear(512, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1, norm_first=True,
                                           batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.pool = nn.Linear(d, 1)
        self.out = nn.Linear(d, 128)

    def forward(self, x, mask):
        h = self.encoder(self.proj(x), src_key_padding_mask=~mask)
        logits = self.pool(h).squeeze(-1).masked_fill(~mask, -1e9)
        w = torch.softmax(logits, dim=1)
        return F.normalize(self.out((h * w.unsqueeze(-1)).sum(1)), dim=-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/root/rivermind-data/uav_rgb/alvln-offline-baseline")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    rows = {r["episode_id"]: r for r in
            (json.loads(line) for line in open(os.path.join(args.root, "index", "samples.jsonl")))}
    ids = json.load(open(os.path.join(args.root, "feats", "text_ids.json")))
    tokens = np.load(os.path.join(args.root, "feats", "text_tokens.npy"))
    masks = np.load(os.path.join(args.root, "feats", "text_token_mask.npy"))
    index = {eid: i for i, eid in enumerate(ids)}

    cells = collections.defaultdict(list)
    for r in rows.values():
        sp = r["start_position"]
        cells[(r["scene_id"], round(sp[0], 1), round(sp[1], 1), round(sp[2], 1))].append(r)

    def build(group):
        triples = []
        for a in group:
            pos = [b for b in group if b["episode_id"] != a["episode_id"]
                   and math.dist(a["goal"], b["goal"]) <= 1.0]
            neg = [b for b in group if math.dist(a["goal"], b["goal"]) > 5.0]
            if pos and neg:
                triples.append((a, pos, neg))
        return triples

    train_x, test_cells, chance_num, chance_den = [], [], 0.0, 0
    for key, group in cells.items():
        if len({(round(r["goal"][0], 1), round(r["goal"][1], 1), round(r["goal"][2], 1))
                for r in group}) < 2:
            continue
        triples = build(group)
        if not triples:
            continue
        if zlib.crc32(repr(key).encode()) % 5 == 0:
            test_cells.append((key, group))
            for a in group:
                others = [b for b in group if b["episode_id"] != a["episode_id"]]
                if others:
                    same = sum(1 for b in others if math.dist(a["goal"], b["goal"]) <= 1.0)
                    chance_num += same / len(others)
                    chance_den += 1
        else:
            train_x.extend(triples)
    chance = chance_num / max(chance_den, 1)
    print(f"train triples {len(train_x)}, held-out cells {len(test_cells)}, chance {chance:.4f}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TokenAdapter().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    rng = np.random.default_rng(0)

    def batch(eids):
        i = [index[e] for e in eids]
        return (torch.from_numpy(tokens[i].astype(np.float32)).to(dev),
                torch.from_numpy(masks[i].astype(bool)).to(dev))

    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train_x)
        total = 0.0
        for a, pos, neg in train_x:
            ta, ma = batch([a["episode_id"]])
            zp = model(*batch([p["episode_id"] for p in pos]))
            zn = model(*batch([n["episode_id"] for n in neg[:16]]))
            za = model(ta, ma)
            logits = za @ torch.cat([zp, zn]).T * 10.0

            loss = F.cross_entropy(logits, torch.zeros(1, dtype=torch.long, device=dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss)
        if epoch % 2 == 0:
            print(f"epoch {epoch} loss {total / len(train_x):.4f}")

    def retrieval():
        correct = total = 0
        for _, group in test_cells:
            for a in group:
                others = [b for b in group if b["episode_id"] != a["episode_id"]]
                if not others:
                    continue
                with torch.no_grad():
                    za = model(*batch([a["episode_id"]]))
                    zb = model(*batch([b["episode_id"] for b in others]))
                    sims = (za @ zb.T)[0].cpu().numpy()
                best = others[int(np.argmax(sims))]
                correct += int(math.dist(a["goal"], best["goal"]) <= 1.0)
                total += 1
        return correct / max(total, 1), total

    acc, n = retrieval()
    report = {
        "schema": "alvln.text_goal_adapter.v1",
        "train_triples": len(train_x),
        "heldout_cells": len(test_cells),
        "chance_accuracy": round(chance, 4),
        "token_adapter_retrieval": round(acc, 4),
        "evaluated_anchors": n,
    }
    print(json.dumps(report, indent=2))
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(report, handle, indent=2)


if __name__ == "__main__":
    main()
