#!/usr/bin/env python3
"""Turn a closed-loop capture into DAgger training rows.

Input is the adapter's --step-log JSONL plus the --save-frames directory. Every
visited state gets the geometric expert action for the episode's true goal. The
output run directory contains:
  index/samples.jsonl   original rows + one row per captured trajectory
  feats/img/*.npy       original feature files linked, plus CLIP features for
                        the captured frames
  npz/*.npz             actions (expert) and poses for each captured trajectory
  dagger_rows.jsonl     only the appended rows
  dagger_meta.json      counts, agreement, action distribution

The policy's own action is logged separately; it is not the training label.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import offline_baseline as ob  # noqa: E402


def link_or_copy(src, dst):
    if os.path.lexists(dst):
        return
    os.symlink(os.path.abspath(src), dst)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", required=True)
    parser.add_argument("--frames", required=True)
    parser.add_argument("--gt", required=True)
    parser.add_argument("--scene", type=int, default=3)
    parser.add_argument("--base-run", default="/root/rivermind-data/uav_rgb/alvln-offline-baseline")
    parser.add_argument("--out-run", required=True)
    parser.add_argument("--tag", default="dagger1")
    parser.add_argument("--clip-dir", default=ob.CLIP_DIR)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()

    import torch
    from PIL import Image
    from transformers import CLIPModel

    with open(args.gt) as handle:
        episodes = {e["episode_id"]: e for e in json.load(handle)["episodes"]
                    if e["scene_id"] == args.scene}

    steps = {}
    with open(args.steps) as handle:
        for line in handle:
            row = json.loads(line)
            steps.setdefault(row["episode_id"], []).append(row)
    for rows in steps.values():
        rows.sort(key=lambda r: r["step"])

    out = args.out_run
    for sub in ("index", "feats/img", "npz", "ckpt"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    base_feats = os.path.join(args.base_run, "feats")
    for name in ("text.npy", "text_ids.json", "text_tokens.npy", "text_token_mask.npy",
                 "text_ft.npy"):
        src = os.path.join(base_feats, name)
        if os.path.exists(src):
            link_or_copy(src, os.path.join(out, "feats", name))
    for name in os.listdir(os.path.join(base_feats, "img")):
        if name.endswith(".npy"):
            link_or_copy(os.path.join(base_feats, "img", name),
                         os.path.join(out, "feats", "img", name))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip = CLIPModel.from_pretrained(args.clip_dir).to(device).eval()
    if device.type == "cuda":
        clip = clip.half()

    extra_rows = []
    meta = {"tag": args.tag, "episodes": 0, "frames": 0, "agreement": 0,
            "steps_total": 0, "action_counts": {}, "expert_action_counts": {}}
    for eid in sorted(steps):
        episode = episodes.get(eid)
        if episode is None:
            continue
        entries = steps[eid]
        frame_dir = os.path.join(args.frames, eid)
        files = sorted(f for f in os.listdir(frame_dir) if f.endswith(".png"))
        n = min(len(entries), len(files))
        if n == 0:
            continue
        entries = entries[:n]
        files = files[:n]
        imgs = [np.asarray(Image.open(os.path.join(frame_dir, f)).convert("RGB")) for f in files]
        feats = []
        with torch.no_grad():
            for start in range(0, len(imgs), args.batch):
                pixel = ob.to_pixel_values(imgs[start:start + args.batch]).to(device)
                if device.type == "cuda":
                    pixel = pixel.half()
                feats.append(clip.get_image_features(pixel_values=pixel).float().cpu().numpy())
        feats = np.concatenate(feats).astype(np.float16)
        traj = f"{args.tag}_{eid}"
        np.save(os.path.join(out, "feats", "img", traj + ".npy"), feats)

        positions = [e["position"] for e in entries]
        yaws = [e["yaw"] for e in entries]
        poses = np.array([[p[0], p[1], p[2], 0.0, 0.0,
                           math.sin(y / 2.0), math.cos(y / 2.0)]
                          for p, y in zip(positions, yaws)], dtype=np.float32)
        actions = np.array([e["expert_action"] for e in entries], dtype=np.int64)
        np.savez(os.path.join(out, "npz", traj + ".npz"), poses=poses, actions=actions)

        for e in entries:
            meta["steps_total"] += 1
            meta["agreement"] += int(e["action"] == e["expert_action"])
            meta["action_counts"][str(e["action"])] = meta["action_counts"].get(
                str(e["action"]), 0) + 1
            meta["expert_action_counts"][str(e["expert_action"])] = (
                meta["expert_action_counts"].get(str(e["expert_action"]), 0) + 1)
        extra_rows.append({
            "episode_id": eid,
            "trajectory_id": traj,
            "scene_id": int(episode["scene_id"]),
            "split": "train",
            "instruction": episode["instruction"]["instruction_text"],
            "npz": os.path.join(out, "npz", traj + ".npz"),
            "n_actions": int(len(actions)),
            "goal": episode["goals"][0]["position"],
            "start_position": entries[0]["position"],
        })
        meta["episodes"] += 1
        meta["frames"] += len(entries)

    with open(os.path.join(out, "dagger_rows.jsonl"), "w") as handle:
        for row in extra_rows:
            handle.write(json.dumps(row) + "\n")
    with open(os.path.join(args.base_run, "index", "samples.jsonl")) as handle:
        base_rows = [json.loads(line) for line in handle]
    with open(os.path.join(out, "index", "samples.jsonl"), "w") as handle:
        for row in base_rows + extra_rows:
            handle.write(json.dumps(row) + "\n")
    meta["agreement_rate"] = round(meta["agreement"] / max(meta["steps_total"], 1), 6)
    with open(os.path.join(out, "dagger_meta.json"), "w") as handle:
        json.dump(meta, handle, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
