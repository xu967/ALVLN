#!/usr/bin/env python3
"""Frame-matched instruction counterfactual on saved AirSim frames.

The simulator does not render the same pose to identical pixels across runs,
so closed-loop runs cannot be compared step by step. This tool removes that
noise: it takes one saved frame sequence (expert replay), computes CLIP features
once, and runs the same policy twice with the episode's own instruction and with
a same-start, different-goal partner instruction.

Usage:
  python3 -I tools/frame_counterfactual.py \
    --frames /root/rivermind-data/uav_rgb/airvln-smoke/frames_scene3 \
    --gt /root/rivermind-data/scratch_audit/nextgen/variants/AerialVLN-S_val_seen.json \
    --scene 3 --ckpt /path/best.pt --out /path/frame_cf.json
"""
import argparse
import glob
import json
import math
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import offline_baseline as ob  # noqa: E402


def load_frames(directory):
    paths = sorted(glob.glob(os.path.join(directory, "step_*.png")))
    from PIL import Image
    return [np.asarray(Image.open(p).convert("RGB")) for p in paths]


def partner_for(episode, episodes, max_start_m, min_goal_m):
    best = None
    for other in episodes:
        if other["episode_id"] == episode["episode_id"]:
            continue
        if math.dist(episode["start_position"], other["start_position"]) > max_start_m:
            continue
        gap = math.dist(episode["goals"][0]["position"], other["goals"][0]["position"])
        if gap >= min_goal_m and (best is None or gap > best[0]):
            best = (gap, other)
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True)
    parser.add_argument("--gt", required=True)
    parser.add_argument("--scene", type=int, default=None)
    parser.add_argument("--ckpt", default=os.path.join(ob.OUT, "ckpt", "best.pt"))
    parser.add_argument("--clip-dir", default=ob.CLIP_DIR)
    parser.add_argument("--max-start-m", type=float, default=1.0)
    parser.add_argument("--min-goal-m", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0, help="random-instruction control seed")
    parser.add_argument("--text-ft", default=None,
                        help="fine-tuned CLIP text checkpoint from text_goal_finetune.py")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    import torch
    from transformers import CLIPModel, CLIPProcessor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.ckpt, map_location="cpu")
    cfg = state.get("config", {})
    token_text = cfg.get("token_text", False)
    model = ob.TemporalPolicy(d=cfg.get("d", ob.D_MODEL), layers=cfg.get("layers", ob.N_LAYERS),
                              heads=cfg.get("heads", ob.N_HEADS),
                              aux=cfg.get("aux", False),
                              token_text=token_text).to(device).eval()
    model.load_state_dict(state["model"])
    clip = CLIPModel.from_pretrained(args.clip_dir).to(device).eval()
    if args.text_ft:
        state = torch.load(args.text_ft, map_location="cpu")
        clip.text_model.load_state_dict(state["text_model"])
        clip.text_projection.load_state_dict(state["text_projection"])
    if device.type == "cuda":
        clip = clip.half()
    processor = CLIPProcessor.from_pretrained(args.clip_dir)

    with open(args.gt) as handle:
        episodes = [e for e in json.load(handle)["episodes"]
                    if args.scene is None or e["scene_id"] == args.scene]
    by_id = {e["episode_id"]: e for e in episodes}

    rows = []
    rng = random.Random(args.seed)
    for eid in sorted(os.listdir(args.frames)):
        directory = os.path.join(args.frames, eid)
        if not os.path.isdir(directory):
            continue
        episode = by_id.get(eid)
        if episode is None:
            continue
        best = partner_for(episode, episodes, args.max_start_m, args.min_goal_m)
        if best is None:
            continue
        frames = load_frames(directory)[: len(episode["actions"])]
        if not frames:
            continue
        others = [e for e in episodes if e["scene_id"] == episode["scene_id"]
                  and e["episode_id"] not in (eid, best[1]["episode_id"])]
        rand_ep = rng.choice(others) if others else episode
        instructions = [episode["instruction"]["instruction_text"],
                        best[1]["instruction"]["instruction_text"],
                        rand_ep["instruction"]["instruction_text"]]
        with torch.no_grad():
            pixel = ob.to_pixel_values(frames).to(device)
            if device.type == "cuda":
                pixel = pixel.half()
            feats = []
            for start in range(0, len(frames), ob.IMG_BATCH):
                feats.append(clip.get_image_features(pixel_values=pixel[start:start + ob.IMG_BATCH]))
            feats = torch.cat(feats).float().unsqueeze(0)
            if token_text:
                texts = processor(text=instructions, return_tensors="pt", padding="max_length",
                                  truncation=True, max_length=77).to(device)
                txt = clip.text_model(input_ids=texts["input_ids"],
                                      attention_mask=texts["attention_mask"]).last_hidden_state.float()
                txt_mask = texts["attention_mask"].bool()
                logits_a = model(feats, txt[0:1], txt_mask=txt_mask[0:1])[0]
                logits_b = model(feats, txt[1:2], txt_mask=txt_mask[1:2])[0]
                logits_r = model(feats, txt[2:3], txt_mask=txt_mask[2:3])[0]
            else:
                texts = processor(text=instructions, return_tensors="pt", padding=True,
                                  truncation=True, max_length=77).to(device)
                txt = clip.get_text_features(**texts).float()
                logits_a = model(feats, txt[0:1])[0]
                logits_b = model(feats, txt[1:2])[0]
                logits_r = model(feats, txt[2:3])[0]
        pred_a = logits_a[0].argmax(-1).cpu().numpy()
        pred_b = logits_b[0].argmax(-1).cpu().numpy()
        pred_r = logits_r[0].argmax(-1).cpu().numpy()
        actions = np.asarray(episode["actions"])[: len(frames)]
        changed = int((pred_a != pred_b).sum())
        changed_random = int((pred_a != pred_r).sum())
        rows.append({
            "episode_id": eid,
            "partner_episode_id": best[1]["episode_id"],
            "random_episode_id": rand_ep["episode_id"],
            "goal_gap_m": round(best[0], 4),
            "frames": len(frames),
            "changed_steps": changed,
            "changed_rate": round(changed / len(frames), 6),
            "changed_random_steps": changed_random,
            "changed_random_rate": round(changed_random / len(frames), 6),
            "first_divergence_step": (int(np.argmax(pred_a != pred_b))
                                      if changed else None),
            "accuracy_true": round(float((pred_a == actions).mean()), 6),
            "accuracy_partner": round(float((pred_b == actions).mean()), 6),
            "accuracy_random": round(float((pred_r == actions).mean()), 6),
        })

    frames_total = sum(r["frames"] for r in rows)
    changed_total = sum(r["changed_steps"] for r in rows)
    changed_random_total = sum(r["changed_random_steps"] for r in rows)
    summary = {
        "schema": "alvln.frame_counterfactual.v1",
        "ckpt": args.ckpt,
        "frames_dir": args.frames,
        "note": "fixed AirSim frames from expert replay; same features, three instructions",
        "episodes": len(rows),
        "frames": frames_total,
        "changed_steps": changed_total,
        "changed_rate": round(changed_total / max(frames_total, 1), 6),
        "changed_random_steps": changed_random_total,
        "changed_random_rate": round(changed_random_total / max(frames_total, 1), 6),
        "accuracy_true": round(sum(r["accuracy_true"] * r["frames"] for r in rows) / max(frames_total, 1), 6),
        "accuracy_partner": round(sum(r["accuracy_partner"] * r["frames"] for r in rows) / max(frames_total, 1), 6),
        "accuracy_random": round(sum(r["accuracy_random"] * r["frames"] for r in rows) / max(frames_total, 1), 6),
        "per_episode": rows,
    }
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(summary, handle, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_episode"}, indent=2))


if __name__ == "__main__":
    main()
