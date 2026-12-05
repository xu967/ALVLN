#!/usr/bin/env python3
"""Fine-tune the last CLIP text layer on goal discrimination.

The pooled adapter reached 36.9% retrieval against 28.8% chance; the token
adapter did not learn. This script unfreezes only the last text transformer
layer, its final norm and the text projection, and trains with in-batch
contrastive negatives. Retrieval is evaluated on held-out same-start cells.
"""
import argparse
import collections
import json
import math
import os
import zlib

import numpy as np
import torch
import torch.nn.functional as F


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/root/rivermind-data/uav_rgb/alvln-offline-baseline")
    parser.add_argument("--clip-dir", default="/root/rivermind-data/uav_rgb/baselines/clip-vit-base-patch32/"
                                              "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--out", default=None)
    parser.add_argument("--save", default=None)
    args = parser.parse_args()

    from transformers import CLIPModel, CLIPProcessor

    rows = {r["episode_id"]: r for r in
            (json.loads(line) for line in open(os.path.join(args.root, "index", "samples.jsonl")))}
    eids = list(rows)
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

    train_pairs, test_cells, chance_num, chance_den = [], [], 0.0, 0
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
            for a, pos, neg in triples:
                train_pairs.append((a["episode_id"], pos[0]["episode_id"]))
    chance = chance_num / max(chance_den, 1)
    print(f"train pairs {len(train_pairs)}, held-out cells {len(test_cells)}, chance {chance:.4f}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = CLIPProcessor.from_pretrained(args.clip_dir)
    clip = CLIPModel.from_pretrained(args.clip_dir).to(dev)
    for p in clip.parameters():
        p.requires_grad = False
    for p in clip.text_model.encoder.layers[-1].parameters():
        p.requires_grad = True
    for p in clip.text_model.final_layer_norm.parameters():
        p.requires_grad = True
    for p in clip.text_projection.parameters():
        p.requires_grad = True

    # Tokenize once; instructions are short and reused every epoch.
    cpu_ids, cpu_mask = {}, {}
    with torch.no_grad():
        for start in range(0, len(eids), 256):
            batch = eids[start:start + 256]
            inputs = processor(text=[rows[e]["instruction"] for e in batch], return_tensors="pt",
                               padding="max_length", truncation=True, max_length=77)
            for i, e in enumerate(batch):
                cpu_ids[e] = inputs["input_ids"][i]
                cpu_mask[e] = inputs["attention_mask"][i]

    def embed(batch):
        ids = torch.stack([cpu_ids[e] for e in batch]).to(dev)
        mask = torch.stack([cpu_mask[e] for e in batch]).to(dev)
        out = clip.text_model(input_ids=ids, attention_mask=mask)
        return F.normalize(clip.text_projection(out.pooler_output), dim=-1)

    def retrieval():
        correct = total = 0
        with torch.no_grad():
            for _, group in test_cells:
                embs = embed([r["episode_id"] for r in group])
                for i, a in enumerate(group):
                    others = [j for j in range(len(group)) if j != i]
                    sims = (embs[i] @ embs[others].T).cpu().numpy()
                    best = group[others[int(np.argmax(sims))]]
                    correct += int(math.dist(a["goal"], best["goal"]) <= 1.0)
                    total += 1
        return correct / max(total, 1), total

    best_acc = -1.0
    opt = torch.optim.AdamW([p for p in clip.parameters() if p.requires_grad], lr=args.lr)
    rng = np.random.default_rng(0)
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train_pairs)
        total = 0.0
        for start in range(0, len(train_pairs), args.batch):
            batch = train_pairs[start:start + args.batch]
            anchors = [a for a, _ in batch]
            positives = [p for _, p in batch]
            z = embed(anchors + positives)
            b = len(batch)
            logits = z @ z.T / 0.07
            target = torch.arange(b, device=dev)
            loss = F.cross_entropy(logits[:b], target + b) + F.cross_entropy(logits[b:], target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss)
        print(f"epoch {epoch} loss {total / max(len(train_pairs) // args.batch, 1):.4f}")
        if epoch % 5 == 0:
            acc_now, _ = retrieval()
            print(f"epoch {epoch} held-out retrieval {acc_now:.4f}")
            if acc_now > best_acc:
                best_acc = acc_now
                if args.save:
                    torch.save({"text_model": clip.text_model.state_dict(),
                                "text_projection": clip.text_projection.state_dict()}, args.save)

    acc, n = retrieval()
    report = {
        "schema": "alvln.text_goal_finetune.v1",
        "train_pairs": len(train_pairs),
        "heldout_cells": len(test_cells),
        "chance_accuracy": round(chance, 4),
        "finetuned_retrieval": round(acc, 4),
        "evaluated_anchors": n,
        "epochs": args.epochs,
        "lr": args.lr,
    }
    print(json.dumps(report, indent=2))
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(report, handle, indent=2)
if __name__ == "__main__":
    main()
