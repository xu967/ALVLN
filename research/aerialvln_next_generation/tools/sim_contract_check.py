#!/usr/bin/env python3
"""Verify the stored RGB frame at pose[t] really is the image at pose[t].

Takes rendered trajectories, sets the simulator to the stored pre-action pose of
selected frames, grabs one image, and compares it with the stored JPEG. A high
Pearson correlation supports the frame-pose binding; a low one means the stored
frame is not the observation at that pose (ordering, lag, or scene mismatch).

Usage:
  python3 -I tools/sim_contract_check.py --scene 3 --port 41451 \
    --render-root /root/rivermind-data/uav_rgb/alvln-render --out contract.json
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import time

import numpy as np
from PIL import Image


def yaw_from_quat(qx, qy, qz, qw):
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=int, required=True)
    parser.add_argument("--port", type=int, default=41451)
    parser.add_argument("--render-root", default="/root/rivermind-data/uav_rgb/alvln-render")
    parser.add_argument("--out", required=True)
    parser.add_argument("--trajectories", type=int, default=3)
    args = parser.parse_args()

    import airsim

    client = airsim.VehicleClient(ip="127.0.0.1", port=args.port, timeout_value=60)
    client.confirmConnection()
    paths = sorted(__import__("glob").glob(
        os.path.join(args.render_root, f"env_{args.scene}", "*.npz")))[: args.trajectories]
    report = []
    for path in paths:
        with np.load(path, allow_pickle=True) as z:
            poses = z["poses"]
            frames = z["rgb_jpeg"]
        picks = sorted({0, len(frames) // 2, len(frames) - 1})
        rows = []
        for t in picks:
            q = poses[t]
            yaw = yaw_from_quat(float(q[3]), float(q[4]), float(q[5]), float(q[6]))
            client.simSetVehiclePose(
                airsim.Pose(airsim.Vector3r(float(q[0]), float(q[1]), float(q[2])),
                            airsim.to_quaternion(0.0, 0.0, yaw)),
                ignore_collision=True, vehicle_name="Drone_1")
            resp = client.simGetImages(
                [airsim.ImageRequest("front_0", airsim.ImageType.Scene, False, False)],
                vehicle_name="Drone_1")[0]
            raw = np.frombuffer(resp.image_data_uint8, dtype=np.uint8).reshape(
                resp.height, resp.width, 3).astype(np.float32)
            stored = np.asarray(Image.open(io.BytesIO(frames[t])).convert("RGB"),
                                dtype=np.float32)
            pear = float(np.corrcoef(raw.ravel(), stored.ravel())[0, 1])
            mad = float(np.abs(raw - stored).mean())
            rows.append({"t": int(t), "pose": [round(float(v), 4) for v in q[:3]],
                         "pearson": round(pear, 5), "mean_abs_diff": round(mad, 2)})
        report.append({"trajectory": os.path.basename(path)[:-4], "frames": rows})
    with open(args.out, "w") as handle:
        json.dump({"scene": args.scene, "port": args.port, "trajectories": report},
                  handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
