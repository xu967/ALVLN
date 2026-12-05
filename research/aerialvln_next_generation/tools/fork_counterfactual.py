#!/usr/bin/env python3
"""分叉帧反事实：同一段图像与历史动作，只换指令，看动作是否跟着指令走。

诊断集里每条配对在 fork 步之前动作完全一致，起点相同，因此两条轨迹在 fork
帧上的图像与历史是同一份。分别喂两条指令，比较预测动作与各自的参考动作。

指标：
  - 单边准确率：预测动作 == 该指令在 fork 步的参考动作
  - 配对双对：两条指令都预测对
  - 交换改变率：换指令后 argmax 改变的比例
  - 方向一致：参考动作是 LEFT/RIGHT 时，预测是否同向
按场景与分叉动作对分组报告。

跑法：
  PY=/root/rivermind-data/uav_rgb/envs/airvln/bin/python
  $PY -I tools/fork_counterfactual.py --split val_seen --samples 400 \\
    --render-root /root/rivermind-data/uav_rgb/alvln-render \\
    --ckpt /root/rivermind-data/uav_rgb/alvln-offline-baseline-v5-token-aligned/ckpt/best.pt \\
    --out /root/rivermind-data/uav_rgb/alvln-diagnostics/fork_v5_val_seen.json
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import random
import sys
import time

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import offline_baseline as ob  # noqa: E402

ACTION_NAMES = {0: "STOP", 1: "FORWARD", 2: "LEFT", 3: "RIGHT",
                4: "UP", 5: "DOWN", 6: "MOVE_LEFT", 7: "MOVE_RIGHT"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find_npz(render_roots, scene, tid):
    for root in render_roots:
        path = os.path.join(root, f"env_{scene}", f"{tid}.npz")
        if os.path.exists(path):
            return path
    return None


def stratified_sample(pairs, n, seed):
    rng = random.Random(seed)
    groups = collections.defaultdict(list)
    for p in pairs:
        key = (p["scene"], tuple(sorted([p["a"]["fork_action"], p["b"]["fork_action"]])))
        groups[key].append(p)
    keys = sorted(groups)
    picked = []
    per = max(1, n // max(len(keys), 1))
    for key in keys:
        group = groups[key]
        picked.extend(rng.sample(group, min(per, len(group))))
    rng.shuffle(picked)
    return picked[:n]


def load_model(ckpt, device):
    state = torch.load(ckpt, map_location="cpu")
    cfg = state.get("config", {})
    max_len = int(state["model"]["pos.weight"].shape[0])
    model = ob.TemporalPolicy(d=cfg.get("d", 384), layers=cfg.get("layers", 4),
                              heads=cfg.get("heads", 8), aux=cfg.get("aux", False),
                              token_text=cfg.get("token_text", False), max_len=max_len)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    log(f"model epoch {state.get('epoch')} token_text {cfg.get('token_text', False)}")
    return model, cfg


def encode_text(clip_model, tokenizer, texts, device, token_text):
    enc = tokenizer(texts, padding="max_length", truncation=True, max_length=77,
                    return_tensors="pt").to(device)
    with torch.no_grad():
        if token_text:
            out = clip_model.text_model(input_ids=enc["input_ids"],
                                        attention_mask=enc["attention_mask"]).last_hidden_state
            return out.float().cpu(), enc["attention_mask"].bool().cpu()
        out = clip_model.get_text_features(input_ids=enc["input_ids"],
                                           attention_mask=enc["attention_mask"])
    return out.float().cpu(), None


def image_features(clip_model, frames, device, batch=64):
    feats = []
    with torch.no_grad():
        for start in range(0, len(frames), batch):
            imgs = [np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))
                    for b in frames[start:start + batch]]
            pixel = ob.to_pixel_values(imgs).to(device)
            if device.type == "cuda":
                pixel = pixel.half()
            feats.append(clip_model.get_image_features(pixel_values=pixel).float().cpu())
    return torch.cat(feats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostics", default="/root/rivermind-data/uav_rgb/alvln-diagnostics/diagnostic_set.json")
    parser.add_argument("--split", choices=["val_seen", "val_unseen"], required=True)
    parser.add_argument("--samples", type=int, default=400)
    parser.add_argument("--render-root", default="/root/rivermind-data/uav_rgb/alvln-render")
    parser.add_argument("--extra-render-root", default="/root/rivermind-data/geoecpt_vln/compact_rgbd")
    parser.add_argument("--ckpt", default="/root/rivermind-data/uav_rgb/alvln-offline-baseline-v5-token-aligned/ckpt/best.pt")
    parser.add_argument("--clip-dir", default=ob.CLIP_DIR)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    roots = [args.render_root, args.extra_render_root]
    with open(args.diagnostics) as handle:
        data = json.load(handle)
    pairs = [p for p in data["pairs"] if p["split"] == args.split]
    pairs = stratified_sample(pairs, args.samples, args.seed)
    log(f"{args.split} sampled pairs {len(pairs)}")

    from transformers import CLIPModel, CLIPTokenizer
    clip_model = CLIPModel.from_pretrained(args.clip_dir).to(device).eval()
    if device.type == "cuda":
        clip_model = clip_model.half()
    tokenizer = CLIPTokenizer.from_pretrained(args.clip_dir)
    model, cfg = load_model(args.ckpt, device)
    token_text = cfg.get("token_text", False)

    rows = []
    missing = 0
    for i, p in enumerate(pairs):
        npz = find_npz(roots, p["scene"], p["a"]["trajectory_id"])
        if npz is None:
            missing += 1
            continue
        with np.load(npz, allow_pickle=True) as z:
            frames = z["rgb_jpeg"][: p["fork"] + 1]
        if len(frames) < p["fork"] + 1:
            missing += 1
            continue
        img = image_features(clip_model, frames, device).to(device).unsqueeze(0).expand(
            2, -1, -1).contiguous()
        texts = [p["a"]["instruction"], p["b"]["instruction"]]
        txt, txt_mask = encode_text(clip_model, tokenizer, texts, device, token_text)
        txt = txt.to(device)
        if token_text:
            logits, _ = model(img, txt, txt_mask=txt_mask.to(device))
        else:
            logits, _ = model(img, txt)
        pred = logits[:, -1].argmax(-1).tolist()
        probs = torch.softmax(logits[:, -1], dim=-1).tolist()
        la, lb = p["a"]["fork_action"], p["b"]["fork_action"]
        rows.append({
            "pair_id": p["pair_id"], "scene": p["scene"], "fork": p["fork"],
            "a_action": la, "b_action": lb, "a_pred": pred[0], "b_pred": pred[1],
            "a_ok": pred[0] == la, "b_ok": pred[1] == lb,
            "changed": pred[0] != pred[1],
            "a_margin": probs[0][la] - probs[0][lb],
            "b_margin": probs[1][lb] - probs[1][la],
        })
        if (i + 1) % 50 == 0:
            log(f"{i+1}/{len(pairs)}")

    n = len(rows)
    def acc(key):
        return round(sum(1 for r in rows if r[key]) / max(n, 1), 4)

    def group(sub):
        m = len(sub)
        if not m:
            return {"pairs": 0}
        return {
            "pairs": m,
            "individual_accuracy": round(sum(r["a_ok"] + r["b_ok"] for r in sub) / (2 * m), 4),
            "pair_both_correct": round(sum(1 for r in sub if r["a_ok"] and r["b_ok"]) / m, 4),
            "pair_any_correct": round(sum(1 for r in sub if r["a_ok"] or r["b_ok"]) / m, 4),
            "swap_change": round(sum(1 for r in sub if r["changed"]) / m, 4),
            "mean_margin": round(float(np.mean([r["a_margin"] for r in sub] + [r["b_margin"] for r in sub])), 4),
        }

    by_pair = collections.defaultdict(list)
    by_scene = collections.defaultdict(list)
    for r in rows:
        by_pair[f"{ACTION_NAMES[r['a_action']]}->{ACTION_NAMES[r['b_action']]}"].append(r)
        by_scene[str(r["scene"])].append(r)

    summary = {
        "schema": "alvln.fork_counterfactual.v1",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "split": args.split,
        "ckpt": args.ckpt,
        "sampled": len(pairs),
        "scored": n,
        "missing_frames": missing,
        "metrics": group(rows),
        "by_action_pair": {k: group(v) for k, v in sorted(by_pair.items())},
        "by_scene": {k: group(v) for k, v in sorted(by_scene.items())},
    }
    with open(args.out, "w") as handle:
        json.dump({"summary": summary, "rows": rows}, handle, indent=2)
    log(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
