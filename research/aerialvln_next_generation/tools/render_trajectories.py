#!/usr/bin/env python3
"""按 AerialVLN-S 官方动作渲染 RGB 轨迹，产物与 GeoECPT compact NPZ 同构。

轨迹从官方 start_position/start_rotation 开始，按官方 actions 逐步解析位姿；
每步在 AirSim 中 simSetVehiclePose 后抓 224x224 RGB，保存：

  poses    (T,7) float32  [x,y,z,qx,qy,qz,qw]（NED，t 为执行 action[t] 之前）
  actions  (T,)  uint8     官方动作，包含末尾 STOP
  rgb_jpeg (T,)  object    JPEG 字节
  meta_json

同一 trajectory 的多条指令只渲染一次。输出按 scene 分目录，NPZ 原子写入，
已存在且可读的 NPZ 直接跳过，因此可以断点续跑。

跑法（每个 scene 单独启动 Unreal，端口 41451）：
  PY=/root/rivermind-data/uav_rgb/envs/airvln/bin/python
  $PY -I tools/render_trajectories.py --scene 10 \\
      --plan /root/rivermind-data/uav_rgb/alvln-data-audit/render_plan.json \\
      --out /root/rivermind-data/uav_rgb/alvln-render

  # 校验：重渲染若干已覆盖轨迹，与 GeoECPT 比较位姿和图像
  $PY -I tools/render_trajectories.py --validate --scene 3 --out /tmp/render_check
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import math
import os
import sys
import time

import numpy as np
from PIL import Image

S_DIR_DEFAULT = "/root/rivermind-data/scratch_audit/nextgen/variants"
GEO_ROOT_DEFAULT = "/root/rivermind-data/geoecpt_vln/compact_rgbd"
FORWARD_M = 5.0
UP_DOWN_M = 2.0
LATERAL_M = 5.0
TURN_RAD = math.radians(15.0)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def yaw_from_quaternion(w, x, y, z):
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_from_yaw(yaw):
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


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
    raise ValueError(f"illegal action {action}")


def load_canonical(s_dir):
    """trajectory_id -> {scene, start_position, start_rotation, actions, instructions}."""
    out = {}
    for split in ("train", "val_seen", "val_unseen"):
        path = os.path.join(s_dir, f"AerialVLN-S_{split}.json")
        with open(path) as handle:
            episodes = json.load(handle)["episodes"]
        for ep in episodes:
            tid = ep["trajectory_id"]
            if tid not in out:
                out[tid] = {
                    "scene": int(ep["scene_id"]),
                    "start_position": [float(v) for v in ep["start_position"]],
                    "start_rotation": [float(v) for v in ep["start_rotation"]],
                    "actions": [int(a) for a in ep["actions"]],
                    "instructions": 0,
                }
            out[tid]["instructions"] += 1
    return out


class Renderer:
    def __init__(self, host="127.0.0.1", port=41451, vehicle="Drone_1", quality=85, timeout=120.0):
        import airsim

        self.airsim = airsim
        self.vehicle = vehicle
        self.quality = quality
        self.client = airsim.VehicleClient(ip=host, port=port, timeout_value=timeout)
        self.client.confirmConnection()

    def set_pose(self, x, y, z, yaw):
        q = quat_from_yaw(yaw)
        self.client.simSetVehiclePose(
            self.airsim.Pose(
                self.airsim.Vector3r(float(x), float(y), float(z)),
                self.airsim.Quaternionr(x_val=q[0], y_val=q[1], z_val=q[2], w_val=q[3]),
            ),
            ignore_collision=True,
            vehicle_name=self.vehicle,
        )

    def grab(self):
        response = self.client.simGetImages(
            [self.airsim.ImageRequest("front_0", self.airsim.ImageType.Scene, False, False)],
            vehicle_name=self.vehicle,
        )[0]
        raw = np.frombuffer(response.image_data_uint8, dtype=np.uint8)
        if raw.size != response.height * response.width * 3:
            raise RuntimeError(f"unexpected RGB {raw.size} for {response.height}x{response.width}")
        return raw.reshape(response.height, response.width, 3)

    def render(self, rec):
        x, y, z = rec["start_position"]
        yaw = yaw_from_quaternion(*rec["start_rotation"])
        poses, frames = [], []
        self.set_pose(x, y, z, yaw)
        pose = [x, y, z, yaw]
        for action in rec["actions"]:
            rgb = self.grab()
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="JPEG", quality=self.quality)
            frames.append(buf.getvalue())
            q = quat_from_yaw(pose[3])
            poses.append([pose[0], pose[1], pose[2], q[0], q[1], q[2], q[3]])
            if action == 0:
                break
            pose = apply_action(pose, action)
            self.set_pose(*pose)
        return np.asarray(poses, dtype=np.float32), np.asarray(
            [int(a) for a in rec["actions"][:len(poses)]], dtype=np.uint8), np.asarray(frames, dtype=object)


def render_one(renderer, out_dir, tid, rec, force=False):
    path = os.path.join(out_dir, f"{tid}.npz")
    if not force and os.path.exists(path):
        try:
            with np.load(path, allow_pickle=True) as data:
                if len(data["rgb_jpeg"]) == len(data["actions"]) == len(data["poses"]) > 0:
                    return "skip", 0
        except Exception:  # noqa: BLE001
            pass
    t0 = time.time()
    poses, actions, frames = renderer.render(rec)
    meta = {
        "schema": "alvln.render_traj.v1",
        "trajectory_id": tid,
        "scene_id": rec["scene"],
        "num_frames": int(len(poses)),
        "jpeg_quality": renderer.quality,
        "camera": {"width": 224, "height": 224, "fov_degrees": 90, "name": "front_0",
                   "x": 0.5, "y": 0, "z": 0, "pitch": 0, "roll": 0, "yaw": 0},
        "coordinate": "NED; poses[t] is the pre-action pose; quaternion is pure yaw",
        "source": "AerialVLN-S official actions replayed in AirSim",
    }
    tmp = path + ".tmp.npz"
    np.savez(tmp, poses=poses, actions=actions, rgb_jpeg=frames,
             meta_json=np.asarray(json.dumps(meta, ensure_ascii=False)))
    os.replace(tmp, path)
    return "ok", time.time() - t0


def validate(renderer, out_dir, canonical, geo_root, scene, n=3):
    os.makedirs(out_dir, exist_ok=True)
    covered = []
    for tid, rec in canonical.items():
        if rec["scene"] != scene:
            continue
        path = os.path.join(geo_root, f"env_{scene}", f"{tid}.npz")
        if os.path.exists(path):
            covered.append((tid, path))
    if not covered:
        raise SystemExit(f"no covered trajectories in scene {scene}")
    picked = covered[:n]
    report = []
    for tid, geo_path in picked:
        kind, _ = render_one(renderer, out_dir, tid, canonical[tid], force=True)
        ours = np.load(os.path.join(out_dir, f"{tid}.npz"), allow_pickle=True)
        geo = np.load(geo_path, allow_pickle=True)
        t = min(len(ours["poses"]), len(geo["poses"]))
        pose_diff = np.abs(ours["poses"][:t, :3] - geo["poses"][:t, :3]).max(axis=0)
        act_match = bool(np.array_equal(ours["actions"][:t], geo["actions"][:t]))
        # compare first, middle, last decoded frames
        img = []
        for i in sorted({0, t // 2, t - 1}):
            a = np.asarray(Image.open(io.BytesIO(ours["rgb_jpeg"][i])).convert("RGB"), dtype=np.float32)
            b = np.asarray(Image.open(io.BytesIO(geo["rgb_jpeg"][i])).convert("RGB"), dtype=np.float32)
            img.append({
                "frame": int(i),
                "mean_abs_diff": round(float(np.abs(a - b).mean()), 3),
                "pearson": round(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), 5),
            })
        report.append({
            "trajectory_id": tid, "frames_ours": int(len(ours["poses"])),
            "frames_geo": int(len(geo["poses"])), "pose_max_abs_diff_xyz": pose_diff.tolist(),
            "actions_match": act_match, "images": img,
        })
        log(f"validate {tid}: pose diff {pose_diff.tolist()} actions {act_match} img {img}")
    with open(os.path.join(out_dir, "validate_report.json"), "w") as handle:
        json.dump(report, handle, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--s-dir", default=S_DIR_DEFAULT)
    parser.add_argument("--geo-root", default=GEO_ROOT_DEFAULT)
    parser.add_argument("--plan", default="/root/rivermind-data/uav_rgb/alvln-data-audit/render_plan.json")
    parser.add_argument("--out", default="/root/rivermind-data/uav_rgb/alvln-render")
    parser.add_argument("--scene", type=int, required=True)
    parser.add_argument("--limit", type=int, default=0, help="0 = all in plan")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--quality", type=int, default=85)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=41451)
    parser.add_argument("--vehicle", default="Drone_1")
    parser.add_argument("--timeout", type=float, default=120.0,
                        help="AirSim RPC timeout; new areas can stream for >30 s")
    args = parser.parse_args()

    canonical = load_canonical(args.s_dir)
    renderer = Renderer(args.host, args.port, args.vehicle, quality=args.quality,
                        timeout=args.timeout)

    if args.validate:
        validate(renderer, os.path.join(args.out, "validate"), canonical, args.geo_root, args.scene)
        return

    with open(args.plan) as handle:
        plan = json.load(handle)
    entries = plan.get(str(args.scene), [])
    if not entries:
        out_dir = os.path.join(args.out, f"env_{args.scene}")
        os.makedirs(out_dir, exist_ok=True)
        tag = os.path.splitext(os.path.basename(args.plan))[0]
        with open(os.path.join(out_dir, f"render_summary_{tag}.json"), "w") as handle:
            json.dump({"scene": args.scene, "entries": 0, "counts": {},
                       "steps_rendered": 0, "seconds": 0,
                       "plan": os.path.basename(args.plan)}, handle, indent=2)
        log(f"scene {args.scene} not in plan; nothing to do")
        return
    if args.limit:
        entries = entries[:args.limit]
    out_dir = os.path.join(args.out, f"env_{args.scene}")
    os.makedirs(out_dir, exist_ok=True)

    counts = collections.Counter()
    steps = 0
    consecutive_failures = 0
    t_start = time.time()
    for i, entry in enumerate(entries, 1):
        tid = entry["trajectory_id"]
        rec = canonical.get(tid)
        if rec is None:
            counts["missing_annotation"] += 1
            continue
        try:
            status, elapsed = render_one(renderer, out_dir, tid, rec, force=args.force)
        except Exception as exc:  # noqa: BLE001
            log(f"FAIL {tid}: {exc!r}")
            counts["failed"] += 1
            consecutive_failures += 1
            if i >= 20 and counts["failed"] / i > 0.9:
                log(f"failure rate {counts['failed']}/{i} > 0.9; abort scene for restart")
                raise SystemExit(3)
            continue
        consecutive_failures = 0
        counts[status] += 1
        if status == "ok":
            steps += len(rec["actions"])
        if i % 20 == 0 or i == len(entries):
            done = counts["ok"] + counts["skip"]
            rate = steps / max(time.time() - t_start, 1e-6)
            log(f"scene {args.scene}: {i}/{len(entries)} trajs, ok={counts['ok']} skip={counts['skip']} "
                f"failed={counts['failed']}, {steps} steps, {rate:.1f} steps/s")
    summary = {"scene": args.scene, "entries": len(entries), "counts": dict(counts),
               "steps_rendered": steps, "seconds": round(time.time() - t_start, 1),
               "plan": os.path.basename(args.plan)}
    tag = os.path.splitext(os.path.basename(args.plan))[0]
    with open(os.path.join(out_dir, f"render_summary_{tag}.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
    log(json.dumps(summary))


if __name__ == "__main__":
    main()
