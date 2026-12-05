#!/usr/bin/env python3
"""Frame-matched instruction control on saved AirSim frames.

The simulator does not render the same pose to identical pixels across runs, so
closed-loop runs cannot be compared step by step. This tool removes that noise:
it takes one saved frame sequence (expert replay), computes CLIP features once,
and runs the same policy with several instructions on exactly the same frames.

Conditions:
  true      the episode's own instruction
  partner   same start (<=1 m), farthest different goal (>=10 m)
  opposite  same scene, goal direction at the start >=120 degrees away
  random    random other episode in the same scene
  empty     empty string

Turn metrics compare predicted LEFT/RIGHT with the sign of the bearing to the
condition's goal on the same frame. "Empty" is scored against the true goal for
reference only; it carries no destination information by construction.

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

CONDITIONS = ("true", "partner", "opposite", "random", "empty")
MIN_TURN_DEG = 15.0
MAX_TURN_DEG = 60.0
TURN_RAD = math.radians(15.0)


def yaw_from_wxyz(w, x, y, z):
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def poses_from_replay(episode, replay, n):
    """Pose columns [x,y,z,qx,qy,qz,qw] from the saved replay trajectory.

    The expert replay sets an absolute pose for every action, so the saved
    positions are the states that produced the saved frames. Yaw is rebuilt
    from the start rotation and the 15-degree turns in the action list.
    """
    positions = replay["positions"]
    actions = replay["actions"]
    n = min(n, len(positions), len(actions))
    yaw = yaw_from_wxyz(*episode["start_rotation"])
    poses = []
    for i in range(n):
        if i:
            a = actions[i - 1]
            if a == 3:
                yaw += TURN_RAD
            elif a == 2:
                yaw -= TURN_RAD
        p = positions[i]
        poses.append([p[0], p[1], p[2], 0.0, 0.0,
                      math.sin(yaw / 2.0), math.cos(yaw / 2.0)])
    return np.asarray(poses, dtype=np.float32)


def load_frames(directory):
    paths = sorted(glob.glob(os.path.join(directory, "step_*.png")))
    from PIL import Image
    return [np.asarray(Image.open(p).convert("RGB")) for p in paths]


def bearing(pose, goal):
    """Signed bearing from a pose [x,y,z,qx,qy,qz,qw] to a goal, radians."""
    yaw = math.atan2(2.0 * (pose[6] * pose[5] + pose[3] * pose[4]),
                     1.0 - 2.0 * (pose[4] * pose[4] + pose[5] * pose[5]))
    return (math.atan2(goal[1] - pose[1], goal[0] - pose[0]) - yaw + math.pi) % (
        2 * math.pi) - math.pi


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


def opposite_for(episode, episodes, start_pose, max_start_m=5.0, min_goal_m=10.0):
    """Episode whose goal lies >=120 degrees from the true goal at this start."""
    true_goal = episode["goals"][0]["position"]
    true_dir = math.atan2(true_goal[1] - start_pose[1], true_goal[0] - start_pose[0])
    candidates = []
    for other in episodes:
        if other["episode_id"] == episode["episode_id"]:
            continue
        gap = math.dist(true_goal, other["goals"][0]["position"])
        if gap < min_goal_m:
            continue
        start_gap = math.dist(episode["start_position"], other["start_position"])
        goal = other["goals"][0]["position"]
        direction = math.atan2(goal[1] - start_pose[1], goal[0] - start_pose[0])
        diff = abs((direction - true_dir + math.pi) % (2 * math.pi) - math.pi)
        if diff < math.radians(120):
            continue
        candidates.append((diff, -start_gap, other))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return candidates[0][2], abs(math.degrees(candidates[0][0]))


def select_condition(episode, episodes, start_pose, partner, opposite, rng,
                     exclude_ids):
    used = set(exclude_ids)
    others = [e for e in episodes if e["episode_id"] not in used]
    rand_ep = rng.choice(others) if others else episode
    return {
        "true": (episode["instruction"]["instruction_text"],
                 episode["goals"][0]["position"]),
        "partner": ((partner[1]["instruction"]["instruction_text"],
                     partner[1]["goals"][0]["position"]) if partner else (None, None)),
        "opposite": ((opposite[0]["instruction"]["instruction_text"],
                      opposite[0]["goals"][0]["position"]) if opposite else (None, None)),
        "random": (rand_ep["instruction"]["instruction_text"],
                   rand_ep["goals"][0]["position"]),
        "empty": ("", episode["goals"][0]["position"]),
    }, rand_ep


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True)
    parser.add_argument("--gt", required=True)
    parser.add_argument("--scene", type=int, default=None)
    parser.add_argument("--ckpt", default=os.path.join(ob.OUT, "ckpt", "best.pt"))
    parser.add_argument("--clip-dir", default=ob.CLIP_DIR)
    parser.add_argument("--index", default="/root/rivermind-data/uav_rgb/alvln-offline-baseline/"
                                           "index/samples.jsonl")
    parser.add_argument("--replay", default="/root/rivermind-data/uav_rgb/airvln-smoke/"
                                            "pred_frames_replay.jsonl",
                        help="saved replay positions for episodes without a GeoECPT npz")
    parser.add_argument("--max-start-m", type=float, default=1.0)
    parser.add_argument("--min-goal-m", type=float, default=10.0)
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--seed", type=int, default=0, help="random-instruction control seed")
    parser.add_argument("--text-ft", default=None,
                        help="fine-tuned CLIP text checkpoint from text_goal_finetune.py")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    wanted = [c.strip() for c in args.conditions.split(",") if c.strip()]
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
        ft = torch.load(args.text_ft, map_location="cpu")
        clip.text_model.load_state_dict(ft["text_model"])
        clip.text_projection.load_state_dict(ft["text_projection"])
    if device.type == "cuda":
        clip = clip.half()
    processor = CLIPProcessor.from_pretrained(args.clip_dir)

    with open(args.gt) as handle:
        episodes = [e for e in json.load(handle)["episodes"]
                    if args.scene is None or e["scene_id"] == args.scene]
    by_id = {e["episode_id"]: e for e in episodes}

    npz = {}
    if os.path.exists(args.index):
        for line in open(args.index):
            row = json.loads(line)
            npz[row["episode_id"]] = row["npz"]
    replay = {}
    if os.path.exists(args.replay):
        for line in open(args.replay):
            row = json.loads(line)
            replay[row["episode_id"]] = row

    rng = random.Random(args.seed)
    raw_rows = []
    for eid in sorted(os.listdir(args.frames)):
        directory = os.path.join(args.frames, eid)
        if not os.path.isdir(directory):
            continue
        episode = by_id.get(eid)
        if episode is None:
            continue
        partner = partner_for(episode, episodes, args.max_start_m, args.min_goal_m)
        frames = load_frames(directory)[: len(episode["actions"])]
        if not frames:
            continue
        if eid in npz:
            poses = np.load(npz[eid], allow_pickle=True)["poses"].astype(np.float32)
        elif eid in replay:
            poses = poses_from_replay(episode, replay[eid], len(frames))
        else:
            continue
        if len(poses) < len(frames):
            frames = frames[: len(poses)]
        if not frames:
            continue
        start_pose = poses[0]
        opposite = opposite_for(episode, episodes, start_pose)
        conditions, rand_ep = select_condition(
            episode, episodes, start_pose, partner, opposite, rng,
            exclude_ids={eid, partner[1]["episode_id"] if partner else eid,
                         opposite[0]["episode_id"] if opposite else eid})
        names = [c for c in wanted if conditions.get(c, (None, None))[0] is not None]
        texts = [conditions[c][0] for c in names]
        goals = [conditions[c][1] for c in names]

        with torch.no_grad():
            pixel = ob.to_pixel_values(frames).to(device)
            if device.type == "cuda":
                pixel = pixel.half()
            feats = []
            for start in range(0, len(frames), ob.IMG_BATCH):
                feats.append(clip.get_image_features(
                    pixel_values=pixel[start:start + ob.IMG_BATCH]))
            feats = torch.cat(feats).float().unsqueeze(0).expand(len(names), -1, -1)
            if token_text:
                text_in = processor(text=texts, return_tensors="pt", padding="max_length",
                                    truncation=True, max_length=77).to(device)
                txt = clip.text_model(input_ids=text_in["input_ids"],
                                      attention_mask=text_in["attention_mask"]).last_hidden_state.float()
                txt_mask = text_in["attention_mask"].bool()
                logits = model(feats, txt, txt_mask=txt_mask)[0]
            else:
                text_in = processor(text=texts, return_tensors="pt", padding=True,
                                    truncation=True, max_length=77).to(device)
                txt = clip.get_text_features(**text_in).float()
                logits = model(feats, txt)[0]
        preds = logits.argmax(-1).cpu().numpy()
        actions = np.asarray(episode["actions"])[: len(frames)]
        per_frame = {}
        for i, name in enumerate(names):
            b = np.array([bearing(poses[j], goals[i]) for j in range(len(frames))])
            per_frame[name] = {"pred": preds[i], "bearing": b}

        true_pred = per_frame["true"]["pred"] if "true" in per_frame else None
        for name in names:
            pred = per_frame[name]["pred"]
            b = per_frame[name]["bearing"]
            turn_mask = np.abs(b) >= math.radians(MIN_TURN_DEG)
            turn_mask &= np.abs(b) <= math.radians(MAX_TURN_DEG)
            left = pred == 2
            right = pred == 3
            toward = (left & (b < 0)) | (right & (b > 0))
            away = (left & (b > 0)) | (right & (b < 0))
            raw_rows.append({
                "episode_id": eid,
                "condition": name,
                "partner_episode_id": partner[1]["episode_id"] if name == "partner" else None,
                "opposite_episode_id": opposite[0]["episode_id"] if (name == "opposite" and opposite) else None,
                "random_episode_id": rand_ep["episode_id"] if name == "random" else None,
                "frames": len(frames),
                "changed_steps": int((pred != true_pred).sum()) if true_pred is not None else None,
                "left_steps": int(left.sum()),
                "right_steps": int(right.sum()),
                "forward_steps": int((pred == 1).sum()),
                "stop_steps": int((pred == 0).sum()),
                "turn_frames": int(turn_mask.sum()),
                "toward_steps": int((toward & turn_mask).sum()),
                "away_steps": int((away & turn_mask).sum()),
                "accuracy_vs_expert": round(float((pred == actions).mean()), 6),
            })
        print(json.dumps({"episode_id": eid, "conditions": names, "frames": len(frames)}),
              flush=True)

    def aggregate(cond):
        rows = [r for r in raw_rows if r["condition"] == cond]
        frames = sum(r["frames"] for r in rows)
        turn = sum(r["turn_frames"] for r in rows)
        return {
            "episodes": len(rows),
            "frames": frames,
            "changed_steps": sum(r["changed_steps"] for r in rows
                                 if r["changed_steps"] is not None),
            "changed_rate": round(sum(r["changed_steps"] for r in rows
                                      if r["changed_steps"] is not None) / max(frames, 1), 6),
            "left_rate": round(sum(r["left_steps"] for r in rows) / max(frames, 1), 6),
            "right_rate": round(sum(r["right_steps"] for r in rows) / max(frames, 1), 6),
            "forward_rate": round(sum(r["forward_steps"] for r in rows) / max(frames, 1), 6),
            "stop_rate": round(sum(r["stop_steps"] for r in rows) / max(frames, 1), 6),
            "turn_frames": turn,
            "toward_rate": round(sum(r["toward_steps"] for r in rows) / max(turn, 1), 6),
            "away_rate": round(sum(r["away_steps"] for r in rows) / max(turn, 1), 6),
            "turn_bias_right_minus_left": round(
                (sum(r["right_steps"] for r in rows) - sum(r["left_steps"] for r in rows))
                / max(frames, 1), 6),
            "accuracy_vs_expert": round(
                sum(r["accuracy_vs_expert"] * r["frames"] for r in rows) / max(frames, 1), 6),
            "per_episode": rows,
        }

    conditions_out = {c: aggregate(c) for c in wanted if any(r["condition"] == c for r in raw_rows)}
    summary = {
        "schema": "alvln.frame_counterfactual.v2",
        "ckpt": args.ckpt,
        "frames_dir": args.frames,
        "scene": args.scene,
        "note": ("fixed AirSim frames from expert replay; identical pixels and history, "
                 "only the instruction changes; toward rate uses bearing to the condition goal "
                 "on frames with 15-60 degree bearing"),
        "conditions": conditions_out,
    }
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(summary, handle, indent=2)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_episode"}
                      for k, v in conditions_out.items()}, indent=2))


if __name__ == "__main__":
    main()
