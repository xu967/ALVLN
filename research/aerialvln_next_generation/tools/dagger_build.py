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
import collections
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import offline_baseline as ob  # noqa: E402


def path_label(pos, yaw, poses, actions, goal, stop_radius, lookahead):
    """最近专家位姿 -> 沿路径向前 lookahead 步的目标，用于回到专家路径。"""
    import airvln_adapter as aa
    best, best_d = 0, float("inf")
    for j, p in enumerate(poses):
        d = math.dist(pos, p[:3])
        if d < best_d:
            best, best_d = j, d
    tgt = poses[min(best + lookahead, len(poses) - 1)]
    near_goal = math.hypot(float(goal[0]) - pos[0], float(goal[1]) - pos[1]) <= stop_radius
    if near_goal and best >= len(poses) - 1 - lookahead:
        return 0, best, best_d, "path_stop"
    dx, dy, dz = tgt[0] - pos[0], tgt[1] - pos[1], tgt[2] - pos[2]
    bearing = (math.atan2(dy, dx) - yaw + math.pi) % (2 * math.pi) - math.pi
    turn = math.radians(15.0)
    if bearing > turn:
        return 3, best, best_d, "path_right"
    if bearing < -turn:
        return 2, best, best_d, "path_left"
    if dz < -1.0:
        return 4, best, best_d, "path_up"
    if dz > 1.0:
        return 5, best, best_d, "path_down"
    return 1, best, best_d, "path_forward"


def link_or_copy(src, dst):
    if os.path.lexists(dst):
        return
    os.symlink(os.path.abspath(src), dst)


def expert_poses(episode):
    """Official action replay: poses[t] is the pre-action pose (same as NPZ)."""
    import airvln_adapter as aa
    sp = episode["start_position"]
    yaw = aa.yaw_from_quaternion(*episode["start_rotation"])
    pose = [float(sp[0]), float(sp[1]), float(sp[2]), yaw]
    poses = [pose[:]]
    for action in episode["actions"][:-1]:
        pose = aa.apply_action(pose, int(action))
        poses.append(pose[:])
    return poses


def official_label(pos, yaw, poses, actions, goal, stop_radius, fallback_m):
    """Nearest expert pose -> official action; STOP only inside the success radius."""
    import airvln_adapter as aa
    best, best_d = 0, float("inf")
    for j, p in enumerate(poses):
        d = math.dist(pos, p[:3])
        if d < best_d:
            best, best_d = j, d
    action = int(actions[best])
    near_goal = math.hypot(float(goal[0]) - pos[0], float(goal[1]) - pos[1]) <= stop_radius
    if action == 0 and not near_goal:
        return aa.expert_action(pos, yaw, goal, stop_radius=2.0), best, best_d, "stop_outside_radius"
    if best_d > fallback_m:
        return aa.expert_action(pos, yaw, goal, stop_radius=2.0), best, best_d, "far_from_expert"
    return action, best, best_d, "official"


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
    parser.add_argument("--teacher", choices=["geometric", "official", "path"], default="geometric")
    parser.add_argument("--lookahead", type=int, default=10)
    parser.add_argument("--exclude-val", action="store_true",
                        help="drop captured episodes whose trajectory appears in val_seen/val_unseen")
    parser.add_argument("--stop-radius", type=float, default=20.0)
    parser.add_argument("--fallback-m", type=float, default=25.0)
    args = parser.parse_args()

    import torch
    from PIL import Image
    from transformers import CLIPModel

    with open(args.gt) as handle:
        episodes = {e["episode_id"]: e for e in json.load(handle)["episodes"]
                    if args.scene < 0 or e["scene_id"] == args.scene}
    val_trajs = set()
    if args.exclude_val:
        for split in ("val_seen", "val_unseen"):
            path = os.path.join(os.path.dirname(args.gt), f"AerialVLN-S_{split}.json")
            if os.path.exists(path):
                with open(path) as handle:
                    val_trajs |= {e["trajectory_id"] for e in json.load(handle)["episodes"]}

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
        if args.exclude_val and episode["trajectory_id"] in val_trajs:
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
        if args.teacher in ("official", "path"):
            eposes = expert_poses(episode)
            labels, sources = [], []
            for e in entries:
                if args.teacher == "official":
                    lab, idx, dist, src = official_label(
                        e["position"], e["yaw"], eposes, episode["actions"],
                        episode["goals"][0]["position"], args.stop_radius, args.fallback_m)
                else:
                    lab, idx, dist, src = path_label(
                        e["position"], e["yaw"], eposes, episode["actions"],
                        episode["goals"][0]["position"], args.stop_radius, args.lookahead)
                labels.append(lab)
                sources.append(src)
                meta.setdefault("nearest_expert_m", []).append(round(dist, 3))
            actions = np.array(labels, dtype=np.int64)
            meta["teacher"] = args.teacher
            meta.setdefault("label_sources_counter", collections.Counter()).update(sources)
        else:
            actions = np.array([e["expert_action"] for e in entries], dtype=np.int64)
            meta["teacher"] = "geometric"
        np.savez(os.path.join(out, "npz", traj + ".npz"), poses=poses, actions=actions)

        for e, lab in zip(entries, actions):
            meta["steps_total"] += 1
            meta["agreement"] += int(e["action"] == int(lab))
            meta["action_counts"][str(e["action"])] = meta["action_counts"].get(
                str(e["action"]), 0) + 1
            meta["expert_action_counts"][str(int(lab))] = (
                meta["expert_action_counts"].get(str(int(lab)), 0) + 1)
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
    if "label_sources_counter" in meta:
        meta["label_sources"] = dict(meta.pop("label_sources_counter"))
    if "nearest_expert_m" in meta:
        arr = meta.pop("nearest_expert_m")
        meta["nearest_expert_m"] = {"mean": round(float(np.mean(arr)), 3),
                                    "p95": round(float(np.percentile(arr, 95)), 3),
                                    "max": round(float(np.max(arr)), 3)}
    meta["agreement_rate"] = round(meta["agreement"] / max(meta["steps_total"], 1), 6)
    with open(os.path.join(out, "dagger_meta.json"), "w") as handle:
        json.dump(meta, handle, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
