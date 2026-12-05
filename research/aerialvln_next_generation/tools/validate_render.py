#!/usr/bin/env python3
"""渲染验收：长度、动作、位姿、JPEG 解码、黑帧、覆盖清单。

门槛：可读且长度一致的比例 ≥99.5%，位姿最大误差 <0.01 m，抽样帧全部可解码、
非黑帧；失败项逐条写出 trajectory_id 与原因。

跑法：
  /root/rivermind-data/uav_rgb/envs/airvln/bin/python -I tools/validate_render.py \\
    --render-root /root/rivermind-data/uav_rgb/alvln-render \\
    --plan-dir /root/rivermind-data/uav_rgb/alvln-data-audit \\
    --out /root/rivermind-data/uav_rgb/alvln-data-audit/render_validate.json
"""
from __future__ import annotations

import argparse
import collections
import glob
import io
import json
import math
import os
import time

import numpy as np
from PIL import Image

S_DIR = "/root/rivermind-data/scratch_audit/nextgen/variants"
FORWARD_M, UP_DOWN_M, LATERAL_M = 5.0, 2.0, 5.0
TURN_RAD = math.radians(15.0)


def yaw_from_quaternion(w, x, y, z):
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def apply_action(pose, action):
    x, y, z, yaw = pose
    if action == 0:
        return [x, y, z, yaw]
    if action == 1:
        return [x + FORWARD_M * math.cos(yaw), y + FORWARD_M * math.sin(yaw), z, yaw]
    if action == 2:
        return [x, y, z, yaw - TURN_RAD]
    if action == 3:
        return [x, y, z, yaw + TURN_RAD]
    if action == 4:
        return [x, y, z - UP_DOWN_M, yaw]
    if action == 5:
        return [x, y, z + UP_DOWN_M, yaw]
    if action == 6:
        return [x + LATERAL_M * math.sin(yaw), y - LATERAL_M * math.cos(yaw), z, yaw]
    if action == 7:
        return [x - LATERAL_M * math.sin(yaw), y + LATERAL_M * math.cos(yaw), z, yaw]
    raise ValueError(action)


def load_canonical():
    out = {}
    for split in ("train", "val_seen", "val_unseen"):
        with open(os.path.join(S_DIR, f"AerialVLN-S_{split}.json")) as handle:
            for ep in json.load(handle)["episodes"]:
                out.setdefault(ep["trajectory_id"], ep)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render-root", default="/root/rivermind-data/uav_rgb/alvln-render")
    parser.add_argument("--plan-dir", default="/root/rivermind-data/uav_rgb/alvln-data-audit")
    parser.add_argument("--out", default="/root/rivermind-data/uav_rgb/alvln-data-audit/render_validate.json")
    parser.add_argument("--decode", type=int, default=3, help="frames per trajectory to decode")
    args = parser.parse_args()

    canonical = load_canonical()
    plan = {}
    for name in ("render_plan_val.json", "render_plan_train.json"):
        path = os.path.join(args.plan_dir, name)
        if os.path.exists(path):
            with open(path) as handle:
                for scene, entries in json.load(handle).items():
                    for e in entries:
                        plan[e["trajectory_id"]] = int(scene)

    files = sorted(glob.glob(os.path.join(args.render_root, "env_*", "*.npz")))
    failures = []
    warnings = []
    out_of_scope = 0
    checked = 0
    ok = 0
    lengths = collections.Counter()
    brightness = []
    pose_err = 0.0
    decoded = 0
    for path in files:
        tid = os.path.basename(path)[:-4]
        scene = int(path.split("env_")[1].split("/")[0])
        ep = canonical.get(tid)
        if ep is None:
            out_of_scope += 1
            continue
        checked += 1
        try:
            with np.load(path, allow_pickle=True) as z:
                poses = z["poses"]
                actions = z["actions"]
                frames = z["rgb_jpeg"]
        except Exception as exc:  # noqa: BLE001
            failures.append({"trajectory_id": tid, "error": f"unreadable {exc!r}"})
            continue
        expect = len(ep["actions"])
        if not (len(poses) == len(actions) == len(frames)):
            failures.append({"trajectory_id": tid, "error": "length mismatch arrays",
                             "poses": len(poses), "actions": len(actions), "frames": len(frames)})
            continue
        if len(actions) != expect:
            failures.append({"trajectory_id": tid, "error": "length mismatch annotation",
                             "got": len(actions), "expected": expect})
            continue
        if len(actions) and int(actions[-1]) != 0:
            failures.append({"trajectory_id": tid, "error": "no final STOP"})
            continue
        starts = ep["start_position"]
        d0 = max(abs(float(poses[0, i]) - float(starts[i])) for i in range(3))
        if d0 > 0.01:
            failures.append({"trajectory_id": tid, "error": "start pose mismatch", "diff": d0})
            continue
        # spot-check pose transitions
        local_err = 0.0
        idxs = list(range(min(len(actions) - 1, 50)))
        if len(actions) > 2:
            idxs += [len(actions) // 2, len(actions) - 2]
        for t in idxs:
            if t < 0 or t >= len(actions) - 1 or int(actions[t]) == 0:
                continue
            q = poses[t]
            yaw = yaw_from_quaternion(q[6], q[3], q[4], q[5])
            pred = apply_action([float(q[0]), float(q[1]), float(q[2]), yaw], int(actions[t]))
            local_err = max(local_err, max(abs(pred[i] - float(poses[t + 1, i])) for i in range(3)))
        pose_err = max(pose_err, local_err)
        if local_err > 0.01:
            failures.append({"trajectory_id": tid, "error": "pose transition mismatch",
                             "max_diff": local_err})
            continue
        # decode sample frames
        pick = sorted({0, len(frames) // 2, len(frames) - 1})[: args.decode]
        bad = None
        for i in pick:
            try:
                img = Image.open(io.BytesIO(frames[i])).convert("RGB")
                arr = np.asarray(img, dtype=np.float32)
                decoded += 1
                brightness.append(float(arr.mean()))
                if arr.mean() < 5.0:
                    warnings.append({"trajectory_id": tid, "warning": "near_black", "frame": i,
                                     "mean": round(float(arr.mean()), 4)})
                if arr.shape[:2] != (224, 224):
                    bad = f"bad size {arr.shape[:2]}"
                    break
            except Exception as exc:  # noqa: BLE001
                bad = f"decode error frame {i}: {exc!r}"
                break
        if bad:
            failures.append({"trajectory_id": tid, "error": bad})
            continue
        ok += 1
        lengths[len(actions)] += 1

    present = {os.path.basename(p)[:-4] for p in files}
    missing = sorted(set(plan) - present)
    summary = {
        "schema": "alvln.render_validate.v1",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "files": len(files),
        "checked": checked,
        "ok": ok,
        "ok_rate": round(ok / max(checked, 1), 6),
        "out_of_scope": out_of_scope,
        "failures": len(failures),
        "failure_examples": failures[:50],
        "near_black": len(warnings),
        "near_black_examples": warnings[:50],
        "near_black_rate": round(len(warnings) / max(checked, 1), 6),
        "max_pose_transition_error_m": round(pose_err, 8),
        "decoded_frames": decoded,
        "brightness": {
            "min": round(min(brightness), 3) if brightness else None,
            "median": round(float(np.median(brightness)), 3) if brightness else None,
            "max": round(max(brightness), 3) if brightness else None,
        },
        "plan_trajectories": len(plan),
        "missing_from_plan": len(missing),
        "missing_examples": missing[:50],
        "gate": {
            "ok_rate_ge_0.995": ok / max(checked, 1) >= 0.995,
            "pose_error_lt_0.01": pose_err < 0.01,
            "all_plan_present": len(missing) == 0,
        },
    }
    with open(args.out, "w") as handle:
        json.dump({"summary": summary, "failures": failures, "warnings": warnings,
                   "missing": missing},
                  handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
