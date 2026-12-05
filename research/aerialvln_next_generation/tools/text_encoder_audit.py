#!/usr/bin/env python3
"""文本编码诊断：CLIP 文本能否在分叉帧上区分两条指令各自的参考动作。

输入是 language_diagnostic_set.py 的配对。只做文本侧，不读图像，因此可以在
渲染完成前回答「语言信号是否进入文本表示」。

三组检验：
  1. tokenizer 截断：77 token 上限下有多少指令被截断，截断后是否丢掉方向词。
  2. 分叉动作预测：用 train 配对训练文本 -> 动作线性分类器，在 val_seen/
     val_unseen 配对上评单个动作准确率与配对正确率；对照字符 n-gram 哈希特征。
  3. 同义一致性：同目标不同表达的文本余弦，与随机配对的余弦比较。

不依赖 sklearn，线性分类器用 torch 实现，避免与现有环境冲突。

跑法：
  PY=/root/rivermind-data/uav_rgb/envs/airvln/bin/python
  $PY -I tools/text_encoder_audit.py \\
    --diagnostics /root/rivermind-data/uav_rgb/alvln-diagnostics/diagnostic_set.json \\
    --clip-dir /root/rivermind-data/uav_rgb/baselines/clip-vit-base-patch32/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268 \\
    --out /root/rivermind-data/uav_rgb/alvln-diagnostics
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import time
import zlib

import numpy as np


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


ACTION_NAMES = {0: "STOP", 1: "FORWARD", 2: "LEFT", 3: "RIGHT",
                4: "UP", 5: "DOWN", 6: "MOVE_LEFT", 7: "MOVE_RIGHT"}
KEEP_ACTIONS = [1, 2, 3, 4, 5]


def load_clip(clip_dir):
    import torch
    from transformers import CLIPModel, CLIPTokenizer

    model = CLIPModel.from_pretrained(clip_dir).eval()
    tokenizer = CLIPTokenizer.from_pretrained(clip_dir)
    return model, tokenizer, torch


def encode_texts(model, tokenizer, texts, torch, batch=64):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    feats = []
    for start in range(0, len(texts), batch):
        chunk = texts[start:start + batch]
        enc = tokenizer(chunk, padding="max_length", truncation=True, max_length=77,
                        return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.get_text_features(input_ids=enc["input_ids"],
                                          attention_mask=enc["attention_mask"])
        feats.append(out.float().cpu().numpy())
    return np.concatenate(feats)


def fit_linear(torch, x, y, epochs=300, lr=0.05):
    """Multinomial logistic regression via full-batch AdamW, class-balanced."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = np.asarray(x, dtype=np.float32)
    mu, sd = x.mean(0, keepdims=True), x.std(0, keepdims=True) + 1e-6
    xn = torch.tensor((x - mu) / sd, device=device)
    classes = np.asarray(sorted(set(y.tolist())))
    remap = {int(c): i for i, c in enumerate(classes)}
    yt = torch.tensor([remap[int(v)] for v in y], device=device)
    counts = np.bincount(yt.cpu().numpy(), minlength=len(classes)).astype(np.float32)
    weight = torch.tensor((counts.sum() / (len(classes) * np.maximum(counts, 1))).astype(np.float32),
                          device=device)
    model = torch.nn.Linear(xn.shape[1], len(classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(xn), yt)
        loss.backward()
        opt.step()
    model.eval()
    return {"model": model, "mu": mu, "sd": sd, "classes": classes, "device": device}


def predict_proba(torch, bundle, x):
    xn = torch.tensor((np.asarray(x, dtype=np.float32) - bundle["mu"]) / bundle["sd"],
                      device=bundle["device"])
    with torch.no_grad():
        return torch.softmax(bundle["model"](xn), dim=-1).cpu().numpy()


def eval_pairs(torch, bundle, pairs, feat_a, feat_b):
    rows = []
    classes = [int(c) for c in bundle["classes"]]
    for p in pairs:
        a, b = p["a"], p["b"]
        if a["fork_action"] == b["fork_action"]:
            continue
        if a["fork_action"] not in classes or b["fork_action"] not in classes:
            continue
        pa = predict_proba(torch, bundle, feat_a[p["pair_id"]][None, :])[0]
        pb = predict_proba(torch, bundle, feat_b[p["pair_id"]][None, :])[0]
        ia, ib = classes.index(a["fork_action"]), classes.index(b["fork_action"])
        rows.append({
            "pair_id": p["pair_id"], "scene": p["scene"],
            "a_correct": bool(classes[int(np.argmax(pa))] == a["fork_action"]),
            "b_correct": bool(classes[int(np.argmax(pb))] == b["fork_action"]),
            "a_margin": float(pa[ia] - pa[ib]),
            "b_margin": float(pb[ib] - pb[ia]),
        })
    n = len(rows)
    return {
        "pairs": n,
        "individual_accuracy": round((sum(r["a_correct"] for r in rows) +
                                      sum(r["b_correct"] for r in rows)) / (2 * max(n, 1)), 4),
        "pair_both_correct": round(sum(1 for r in rows if r["a_correct"] and r["b_correct"]) / max(n, 1), 4),
        "pair_any_correct": round(sum(1 for r in rows if r["a_correct"] or r["b_correct"]) / max(n, 1), 4),
        "mean_margin": round(float(np.mean([r["a_margin"] for r in rows] +
                                            [r["b_margin"] for r in rows])), 4),
    }, rows


def hashed_ngrams(texts, dim=1 << 13):
    """Sparse-ish char 2-4 gram + word unigram hash features, L2 normalized."""
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        low = " " + text.lower() + " "
        grams = []
        for n in (2, 3, 4):
            grams.extend(low[j:j + n] for j in range(len(low) - n + 1))
        grams.extend(low.split())
        for gram in grams:
            h = zlib.crc32(gram.encode("utf-8")) & (dim - 1)
            out[i, h] += 1.0
        norm = np.linalg.norm(out[i])
        if norm > 0:
            out[i] /= norm
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostics", default="/root/rivermind-data/uav_rgb/alvln-diagnostics/diagnostic_set.json")
    parser.add_argument("--clip-dir", default="/root/rivermind-data/uav_rgb/baselines/clip-vit-base-patch32/"
                                               "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268")
    parser.add_argument("--out", default="/root/rivermind-data/uav_rgb/alvln-diagnostics")
    parser.add_argument("--max-train-pairs", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)

    with open(args.diagnostics) as handle:
        data = json.load(handle)
    pairs = data["pairs"]
    log(f"pairs {len(pairs)}")

    text_of = {}
    for p in pairs:
        for side in ("a", "b"):
            text_of[p[side]["episode_id"]] = p[side]["instruction"]
    ids = sorted(text_of)
    texts = [text_of[i] for i in ids]
    index = {ep: k for k, ep in enumerate(ids)}
    log(f"unique instructions {len(ids)}")

    model, tokenizer, torch = load_clip(args.clip_dir)
    feat = encode_texts(model, tokenizer, texts, torch)
    np.save(os.path.join(args.out, "text_full.npy"), feat.astype(np.float32))
    with open(os.path.join(args.out, "text_full_ids.json"), "w") as handle:
        json.dump(ids, handle)
    log(f"encoded {feat.shape}")

    # ---- 1. token length / truncation
    lengths = [len(tokenizer(t, truncation=False)["input_ids"]) for t in texts]
    truncated = sum(1 for n in lengths if n > 77)
    tail_direction_lost = 0
    for t, n in zip(texts, lengths):
        if n <= 77:
            continue
        head = " ".join(t.split()[:40]).lower()
        low = t.lower()
        if any(w in low for w in ("left", "right", "up", "down", "stop", "land")) and \
           not any(w in head for w in ("left", "right", "up", "down", "stop", "land")):
            tail_direction_lost += 1

    # ---- 2. fork action prediction
    train_pairs = [p for p in pairs if p["split"] == "train"]
    rng.shuffle(train_pairs)
    train_pairs = train_pairs[:args.max_train_pairs]
    rows_x, rows_y = [], []
    for p in train_pairs:
        for side in ("a", "b"):
            rows_x.append(feat[index[p[side]["episode_id"]]])
            rows_y.append(p[side]["fork_action"])
    rows_y = np.asarray(rows_y)
    keep = np.isin(rows_y, KEEP_ACTIONS)
    bundle = fit_linear(torch, np.asarray(rows_x)[keep], rows_y[keep])
    majority = collections.Counter(rows_y[keep].tolist()).most_common(1)[0][1] / keep.sum()

    def pair_feats(subset):
        fa = {p["pair_id"]: feat[index[p["a"]["episode_id"]]] for p in subset}
        fb = {p["pair_id"]: feat[index[p["b"]["episode_id"]]] for p in subset}
        return fa, fb

    results = {}
    for split in ("val_seen", "val_unseen"):
        subset = [p for p in pairs if p["split"] == split]
        if not subset:
            continue
        fa, fb = pair_feats(subset)
        metrics, rows = eval_pairs(torch, bundle, subset, fa, fb)
        metrics["majority_baseline"] = round(float(majority), 4)
        metrics["train_rows"] = int(keep.sum())
        metrics["classes"] = [ACTION_NAMES[int(c)] for c in bundle["classes"]]
        results[split] = metrics
        with open(os.path.join(args.out, f"text_fork_pairs_{split}.json"), "w") as handle:
            json.dump({"metrics": metrics, "rows": rows}, handle, indent=2)
        log(f"{split}: {metrics}")

    # hashed n-gram control
    log("hashing n-grams")
    x_hash = hashed_ngrams(texts)
    hx, hy = [], []
    for p in train_pairs:
        for side in ("a", "b"):
            hx.append(x_hash[index[p[side]["episode_id"]]])
            hy.append(p[side]["fork_action"])
    hy = np.asarray(hy)
    keep2 = np.isin(hy, KEEP_ACTIONS)
    bundle2 = fit_linear(torch, np.asarray(hx)[keep2], hy[keep2], epochs=120, lr=0.05)
    hash_results = {}
    for split in ("val_seen", "val_unseen"):
        subset = [p for p in pairs if p["split"] == split]
        if not subset:
            continue
        fa = {p["pair_id"]: x_hash[index[p["a"]["episode_id"]]] for p in subset}
        fb = {p["pair_id"]: x_hash[index[p["b"]["episode_id"]]] for p in subset}
        metrics, _ = eval_pairs(torch, bundle2, subset, fa, fb)
        hash_results[split] = metrics
    log(f"hash: {hash_results}")

    # ---- 3. paraphrase consistency
    same_goal = data.get("same_goal_pairs", [])
    sample = rng.sample(same_goal, min(3000, len(same_goal))) if same_goal else []
    cos_same, cos_rand = [], []
    for p in sample:
        ia, ib = p["a_episode_id"], p["b_episode_id"]
        if ia not in index or ib not in index:
            continue
        a, b = feat[index[ia]], feat[index[ib]]
        cos_same.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))))
    for _ in range(min(3000, len(ids) // 2)):
        i, j = rng.sample(range(len(ids)), 2)
        a, b = feat[i], feat[j]
        cos_rand.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))))

    summary = {
        "schema": "alvln.text_encoder_audit.v1",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "instructions": len(texts),
        "token_length": {
            "max": int(max(lengths)),
            "p50": int(np.percentile(lengths, 50)),
            "p95": int(np.percentile(lengths, 95)),
            "over_77": int(truncated),
            "over_77_fraction": round(truncated / max(len(texts), 1), 4),
            "truncated_with_direction_only_in_tail": int(tail_direction_lost),
        },
        "fork_action_prediction": results,
        "fork_action_prediction_hashed_ngrams": hash_results,
        "paraphrase_cosine": {
            "same_goal_pairs": len(cos_same),
            "same_goal_mean": round(float(np.mean(cos_same)), 4) if cos_same else None,
            "random_mean": round(float(np.mean(cos_rand)), 4) if cos_rand else None,
        },
    }
    with open(os.path.join(args.out, "text_audit.json"), "w") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    log(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
