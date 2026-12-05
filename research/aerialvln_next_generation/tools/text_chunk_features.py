#!/usr/bin/env python3
"""长指令分块编码：把超过 77 token 的指令切成重叠块，分别编码后取均值。

当前 V1/V5 用 CLIP 的 77 token 上限，50% 的指令被截断。本工具给出同编码器、
同维度的分块对照，用于把「文本长度」与「融合结构」的影响分开。

产物：OUT/feats/text_chunk.npy + text_chunk_ids.json，格式与 text.npy 一致。

跑法：
  ALVLN_OUT=/root/rivermind-data/uav_rgb/alvln-offline-baseline \\
  /root/rivermind-data/uav_rgb/envs/airvln/bin/python -I tools/text_chunk_features.py
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.environ.get(
        "ALVLN_OUT", "/root/rivermind-data/uav_rgb/alvln-offline-baseline"))
    parser.add_argument("--clip-dir", default="/root/rivermind-data/uav_rgb/baselines/"
                                               "clip-vit-base-patch32/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268")
    parser.add_argument("--chunk", type=int, default=75)
    parser.add_argument("--stride", type=int, default=70)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()

    import torch
    from transformers import CLIPModel, CLIPTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(args.clip_dir).to(device).eval()
    if device == "cuda":
        model = model.half()
    tok = CLIPTokenizer.from_pretrained(args.clip_dir)

    with open(os.path.join(args.out, "index", "samples.jsonl")) as handle:
        rows = [json.loads(line) for line in handle]
    ids = [r["episode_id"] for r in rows]
    texts = [r["instruction"] for r in rows]
    log(f"episodes {len(rows)}")

    # build chunks: each instruction -> list of token chunks (<=77 incl BOS/EOS)
    chunk_map = []
    total_chunks = 0
    bos, eos = tok.bos_token_id, tok.eos_token_id
    for text in texts:
        content = tok(text, truncation=False, add_special_tokens=False)["input_ids"][: 75 * 40]
        chunks = [[bos] + content[i:i + args.chunk] + [eos]
                  for i in range(0, max(len(content), 1), args.stride)]
        chunk_map.append(chunks)
        total_chunks += len(chunks)
    log(f"chunks total {total_chunks}, mean {total_chunks / max(len(rows), 1):.2f}")

    feats = []
    with torch.no_grad():
        for i, (text, chunks) in enumerate(zip(texts, chunk_map)):
            piece_feats = []
            for start in range(0, len(chunks), args.batch):
                batch = chunks[start:start + args.batch]
                maxlen = max(len(c) for c in batch)
                input_ids = torch.full((len(batch), maxlen), tok.pad_token_id, dtype=torch.long)
                mask = torch.zeros((len(batch), maxlen), dtype=torch.long)
                for j, c in enumerate(batch):
                    input_ids[j, :len(c)] = torch.tensor(c)
                    mask[j, :len(c)] = 1
                out = model.get_text_features(input_ids=input_ids.to(device),
                                              attention_mask=mask.to(device))
                piece_feats.append(out.float().cpu())
            feat = torch.cat(piece_feats).mean(0)
            feat = feat / feat.norm().clamp_min(1e-6)
            feats.append(feat.numpy().astype(np.float16))
            if (i + 1) % 200 == 0:
                log(f"encoded {i+1}/{len(rows)}")
    arr = np.stack(feats)
    np.save(os.path.join(args.out, "feats", "text_chunk.npy"), arr)
    with open(os.path.join(args.out, "feats", "text_chunk_ids.json"), "w") as handle:
        json.dump(ids, handle)
    log(f"wrote {arr.shape}")


if __name__ == "__main__":
    main()
