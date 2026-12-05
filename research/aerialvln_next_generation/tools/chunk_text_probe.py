#!/usr/bin/env python3
"""分块文本能否在分叉帧上选对动作：与 77 token 截断的池化文本直接对照。

只做文本侧。复用 language_diagnostic_set 的配对与 text_encoder_audit 的线性
分类器；把指令切成 75 token 重叠块，分别编码后取均值，其余流程完全一致。

跑法：
  /root/rivermind-data/uav_rgb/envs/airvln/bin/python -I tools/chunk_text_probe.py \\
    --out /root/rivermind-data/uav_rgb/alvln-diagnostics
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import text_encoder_audit as tea  # noqa: E402


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def encode_chunked(model, tok, texts, torch, device, chunk=75, stride=70, batch=64):
    bos, eos = tok.bos_token_id, tok.eos_token_id
    flat, owner = [], []
    for i, text in enumerate(texts):
        content = tok(text, truncation=False, add_special_tokens=False)["input_ids"][: 75 * 40]
        for start in range(0, max(len(content), 1), stride):
            flat.append([bos] + content[start:start + chunk] + [eos])
            owner.append(i)
    log(f"chunks {len(flat)}")
    out_feats = np.zeros((len(texts), 512), dtype=np.float32)
    counts = np.zeros(len(texts), dtype=np.int32)
    with torch.no_grad():
        for start in range(0, len(flat), batch):
            rows = flat[start:start + batch]
            maxlen = max(len(c) for c in rows)
            input_ids = torch.full((len(rows), maxlen), tok.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(rows), maxlen), dtype=torch.long)
            for j, c in enumerate(rows):
                input_ids[j, :len(c)] = torch.tensor(c)
                mask[j, :len(c)] = 1
            out = model.get_text_features(input_ids=input_ids.to(device),
                                          attention_mask=mask.to(device))
            out = out.float().cpu().numpy()
            for j, k in enumerate(owner[start:start + batch]):
                out_feats[k] += out[j]
                counts[k] += 1
            if (start // batch + 1) % 50 == 0:
                log(f"batch {start//batch+1}/{(len(flat)+batch-1)//batch}")
    counts = np.maximum(counts, 1)[:, None]
    out_feats /= counts
    norm = np.linalg.norm(out_feats, axis=1, keepdims=True)
    return out_feats / np.maximum(norm, 1e-6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostics", default="/root/rivermind-data/uav_rgb/alvln-diagnostics/diagnostic_set.json")
    parser.add_argument("--clip-dir", default="/root/rivermind-data/uav_rgb/baselines/clip-vit-base-patch32/"
                                               "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268")
    parser.add_argument("--out", default="/root/rivermind-data/uav_rgb/alvln-diagnostics")
    parser.add_argument("--max-train-pairs", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    with open(args.diagnostics) as handle:
        data = json.load(handle)
    pairs = data["pairs"]
    text_of = {}
    for p in pairs:
        for side in ("a", "b"):
            text_of[p[side]["episode_id"]] = p[side]["instruction"]
    ids = sorted(text_of)
    texts = [text_of[i] for i in ids]
    index = {ep: k for k, ep in enumerate(ids)}
    log(f"instructions {len(texts)}")

    model, tokenizer, torch = tea.load_clip(args.clip_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    feat = encode_chunked(model, tokenizer, texts, torch, device)
    np.save(os.path.join(args.out, "text_chunk_full.npy"), feat.astype(np.float32))
    log(f"encoded {feat.shape}")

    train_pairs = [p for p in pairs if p["split"] == "train"]
    rng.shuffle(train_pairs)
    train_pairs = train_pairs[:args.max_train_pairs]
    xs, ys = [], []
    for p in train_pairs:
        for side in ("a", "b"):
            xs.append(feat[index[p[side]["episode_id"]]])
            ys.append(p[side]["fork_action"])
    ys = np.asarray(ys)
    keep = np.isin(ys, tea.KEEP_ACTIONS)
    bundle = tea.fit_linear(torch, np.asarray(xs)[keep], ys[keep])

    results = {}
    for split in ("val_seen", "val_unseen"):
        subset = [p for p in pairs if p["split"] == split]
        fa = {p["pair_id"]: feat[index[p["a"]["episode_id"]]] for p in subset}
        fb = {p["pair_id"]: feat[index[p["b"]["episode_id"]]] for p in subset}
        metrics, rows = tea.eval_pairs(torch, bundle, subset, fa, fb)
        results[split] = metrics
        log(f"{split}: {metrics}")
    with open(os.path.join(args.out, "chunk_text_probe.json"), "w") as handle:
        json.dump({"schema": "alvln.chunk_text_probe.v1", "results": results,
                   "train_rows": int(keep.sum())}, handle, indent=2)


if __name__ == "__main__":
    main()
