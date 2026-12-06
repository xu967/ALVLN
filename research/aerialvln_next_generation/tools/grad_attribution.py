#!/usr/bin/env python3
"""Gradient of the action loss with respect to text and image projections.

Fixed checkpoint, real validation batches. Reports L2 grad norms for txt_proj,
img_proj, the transformer, and the action head, plus the ratio of text to image
gradient. This is an implementation check (are language parameters receiving
gradient at all), not semantic evidence on its own.

Usage:
  ALVLN_OUT=... python3 -I tools/grad_attribution.py --ckpt ... --out grad.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import offline_baseline as ob  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", default="val_seen")
    parser.add_argument("--batches", type=int, default=20)
    args = parser.parse_args()

    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = [r for r in ob.load_rows() if r["split"] == args.split][: args.batches * 8]
    state = torch.load(args.ckpt, map_location="cpu")
    cfg = state.get("config", {})
    text_map = ob.load_text_map(cfg.get("token_text", False))
    model = ob.TemporalPolicy(d=cfg.get("d", 384), layers=cfg.get("layers", 4),
                              heads=cfg.get("heads", 8), aux=False,
                              token_text=cfg.get("token_text", False),
                              max_len=int(state["model"]["pos.weight"].shape[0])).to(device)
    model.load_state_dict(state["model"])
    model.train()
    ds = ob.SampleSet(rows, text_map)
    groups = {"txt_proj": 0.0, "img_proj": 0.0, "encoder": 0.0, "action_head": 0.0,
              "stop_head": 0.0, "text_pos": 0.0}
    for start in range(0, len(ds), 8):
        batch = [ds.get(i) for i in range(start, min(start + 8, len(ds)))]
        imgs, txts, labels, mask, *_ , rows_out, txt_mask = ob.collate(batch)[:10]
        imgs, txts, labels = imgs.to(device), txts.to(device), labels.to(device)
        mask = mask.to(device)
        if txt_mask is not None:
            txt_mask = txt_mask.to(device)
        logits, stop = model(imgs, txts, key_padding_mask=mask,
                             txt_mask=txt_mask if cfg.get("token_text") else None)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 8), labels.reshape(-1),
                                                 ignore_index=-100)
        if not torch.isfinite(loss):
            continue
        model.zero_grad(set_to_none=True)
        loss.backward()
        for name in groups:
            mod = getattr(model, name, None)
            if mod is None:
                continue
            total = 0.0
            for p in mod.parameters():
                if p.grad is not None:
                    total += float(p.grad.detach().norm() ** 2)
            groups[name] += total ** 0.5
    report = {"ckpt": args.ckpt, "split": args.split, "batches": max(1, len(ds) // 8),
              "grad_norms_summed": {k: round(v, 6) for k, v in groups.items()}}
    report["text_to_image_ratio"] = round(
        groups["txt_proj"] / groups["img_proj"], 4) if groups["img_proj"] else None
    with open(args.out, "w") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
