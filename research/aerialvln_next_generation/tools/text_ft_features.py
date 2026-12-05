#!/usr/bin/env python3
"""Extract CLIP text features with a fine-tuned text encoder.

Reads the checkpoint from text_goal_finetune.py and writes feats/text_ft.npy
aligned with feats/text_ids.json (same row order as the index).
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/root/rivermind-data/uav_rgb/alvln-offline-baseline")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--clip-dir", default="/root/rivermind-data/uav_rgb/baselines/clip-vit-base-patch32/"
                                              "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    from transformers import CLIPModel, CLIPProcessor

    rows = [json.loads(line) for line in open(os.path.join(args.root, "index", "samples.jsonl"))]
    ids = json.load(open(os.path.join(args.root, "feats", "text_ids.json")))
    assert [r["episode_id"] for r in rows] == ids, "index order and text_ids order differ"

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = CLIPProcessor.from_pretrained(args.clip_dir)
    clip = CLIPModel.from_pretrained(args.clip_dir).to(dev).eval()
    state = torch.load(args.ckpt, map_location="cpu")
    clip.text_model.load_state_dict(state["text_model"])
    clip.text_projection.load_state_dict(state["text_projection"])

    out = []
    with torch.no_grad():
        for start in range(0, len(rows), 128):
            batch = [r["instruction"] for r in rows[start:start + 128]]
            inputs = processor(text=batch, return_tensors="pt", padding="max_length",
                               truncation=True, max_length=77).to(dev)
            hidden = clip.text_model(input_ids=inputs["input_ids"],
                                     attention_mask=inputs["attention_mask"]).pooler_output
            out.append(F.normalize(clip.text_projection(hidden), dim=-1).cpu().numpy().astype(np.float16))
    feats = np.concatenate(out)
    path = args.out or os.path.join(args.root, "feats", "text_ft.npy")
    np.save(path, feats)
    print(json.dumps({"features": list(feats.shape), "out": path}, indent=2))


if __name__ == "__main__":
    main()
