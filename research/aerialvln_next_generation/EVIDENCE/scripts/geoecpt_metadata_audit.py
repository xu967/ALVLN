#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GeoECPT compact_rgbd 全量元数据审计。

只读取每个 NPZ 的 meta_json / poses / actions，不触碰 rgb_jpeg / depth_zlib，
因此不会把 384k 帧解码进内存。输出所有分母与逐轨迹记录，便于机器复核。

用法:
  python3 -I geoecpt_metadata_audit.py [--limit N] [--out PATH]
"""
import argparse
import collections
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

ROOT = "/root/rivermind-data/geoecpt_vln/compact_rgbd"
DEFAULT_OUT = "/root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation/EVIDENCE/json/geoecpt_metadata_audit.json"
ACTION_NAMES = {
    0: "STOP", 1: "MOVE_FORWARD", 2: "TURN_LEFT", 3: "TURN_RIGHT",
    4: "GO_UP", 5: "GO_DOWN", 6: "MOVE_LEFT", 7: "MOVE_RIGHT",
}


def sha1_bytes(b):
    return hashlib.sha1(b).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--root", default=ROOT)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.root, "env_*", "*.npz")))
    if args.limit:
        files = files[: args.limit]

    t0 = time.time()
    per_traj = []
    errors = []
    traj_ids = collections.Counter()
    action_vocab = collections.Counter()
    last_action = collections.Counter()
    stop_count_hist = collections.Counter()
    per_env = collections.defaultdict(lambda: {"files": 0, "frames": 0, "trajs": 0})
    frame_parts = collections.Counter()  # 用于 manifest vs 实际
    tlen_hist = collections.Counter()

    total_frames = 0
    illegal_total = 0
    mismatch_meta_len = 0
    empty = []
    short = []
    static = []
    dup_traj = []
    actions_hashes = collections.defaultdict(list)

    for i, f in enumerate(files):
        rel = os.path.relpath(f, args.root)
        env = rel.split(os.sep)[0]
        try:
            d = np.load(f, allow_pickle=False)
            meta = json.loads(str(d["meta_json"]))
            poses = d["poses"]
            actions = d["actions"]
            d.close()
        except Exception as e:  # noqa: BLE001
            errors.append({"file": rel, "error": repr(e)})
            continue

        tid = meta.get("trajectory_id")
        scene = meta.get("scene_id")
        T_meta = meta.get("num_frames")
        T_act = int(actions.shape[0]) if actions.ndim >= 1 else 0
        T_pose = int(poses.shape[0]) if poses.ndim >= 2 else 0
        T = T_act
        total_frames += T

        traj_ids[tid] += 1
        per_env[env]["files"] += 1
        per_env[env]["frames"] += T
        per_env[env]["trajs"] += 1
        tlen_hist[T] += 1
        frame_parts[env] += T

        acts = actions.astype(np.int64).ravel().tolist()
        act_vocab = collections.Counter(acts)
        action_vocab.update(act_vocab)
        la = acts[-1] if acts else None
        last_action[la] += 1
        n_stop = act_vocab.get(0, 0)
        stop_count_hist[n_stop] += 1
        illegal = [a for a in acts if a < 0 or a > 7]
        illegal_total += len(illegal)

        meta_len_ok = (T_meta == T_act == T_pose)
        if not meta_len_ok:
            mismatch_meta_len += 1

        # 路径长度（只用于静止轨迹判定，位置单位为米，NED/ENU 未定但长度不变）
        if T_pose >= 2:
            dp = np.diff(poses[:, :3].astype(np.float64), axis=0)
            path_len = float(np.linalg.norm(dp, axis=1).sum())
        else:
            path_len = 0.0
        finite = bool(np.isfinite(poses).all())

        if T == 0:
            empty.append(tid)
        if T < 5:
            short.append({"trajectory_id": tid, "T": T})
        if path_len < 1.0:
            static.append({"trajectory_id": tid, "T": T, "path_m": round(path_len, 4)})

        ah = sha1_bytes(np.ascontiguousarray(actions).tobytes())
        actions_hashes[ah].append(tid)

        per_traj.append({
            "trajectory_id": tid,
            "scene_id": scene,
            "env": env,
            "file": rel,
            "T_actions": T_act,
            "T_poses": T_pose,
            "T_meta": T_meta,
            "last_action": la,
            "n_stop": n_stop,
            "n_illegal": len(illegal),
            "illegal_values": sorted(set(illegal)),
            "action_vocab": {str(k): v for k, v in sorted(act_vocab.items())},
            "actions_sha1": ah,
            "path_len_m": round(path_len, 4),
            "poses_finite": finite,
            "meta_len_ok": meta_len_ok,
            "depth_mode": meta.get("depth_mode"),
            "depth_grid_hw": meta.get("depth_grid_hw"),
            "jpeg_quality": meta.get("jpeg_quality"),
            "meta_keys": sorted(meta.keys()),
        })

        if (i + 1) % 200 == 0:
            print(f"[{i+1}/{len(files)}] {rel} T={T}", file=sys.stderr, flush=True)

    # 重复 trajectory_id
    for tid, c in traj_ids.items():
        if c > 1:
            dup_traj.append({"trajectory_id": tid, "count": c,
                             "files": [r["file"] for r in per_traj if r["trajectory_id"] == tid]})
    # 相同 actions 序列但不同 trajectory_id（采样重复/同源轨迹的线索）
    dup_action_seqs = [
        {"actions_sha1": h, "n_traj": len(v), "trajectory_ids": v}
        for h, v in actions_hashes.items() if len(v) > 1
    ]

    scenes = sorted({r["scene_id"] for r in per_traj if r["scene_id"] is not None})
    out = {
        "schema": "geoecpt.metadata_audit.v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "root": args.root,
        "n_files_scanned": len(files),
        "n_npz_total_on_disk": len(glob.glob(os.path.join(args.root, "env_*", "*.npz"))),
        "n_errors": len(errors),
        "errors": errors,
        "n_env_dirs": len(per_env),
        "n_trajectories": len(per_traj),
        "n_unique_trajectory_id": len(traj_ids),
        "scenes_present": scenes,
        "n_scenes": len(scenes),
        "total_frames_from_actions": total_frames,
        "actions_vocab_global": {str(k): v for k, v in sorted(action_vocab.items())},
        "last_action_counts": {str(k): v for k, v in sorted(last_action.items(), key=lambda x: (x[0] is None, x[0]))},
        "stop_count_hist": {str(k): v for k, v in sorted(stop_count_hist.items())},
        "n_illegal_action_tokens": illegal_total,
        "n_traj_with_illegal": sum(1 for r in per_traj if r["n_illegal"] > 0),
        "n_empty_traj": len(empty),
        "empty_traj_ids": empty,
        "n_short_traj_lt5": len(short),
        "short_traj": short,
        "n_static_traj_path_lt1m": len(static),
        "static_traj_ids": [s["trajectory_id"] for s in static],
        "static_traj": static,
        "n_meta_len_mismatch": mismatch_meta_len,
        "n_duplicate_trajectory_id": len(dup_traj),
        "duplicate_trajectory_id": dup_traj,
        "n_duplicate_action_sequences": len(dup_action_seqs),
        "duplicate_action_sequences": dup_action_seqs,
        "frame_count_by_env": dict(sorted(frame_parts.items(), key=lambda kv: int(kv[0].split("_")[1]))),
        "per_env": dict(sorted(per_env.items(), key=lambda kv: int(kv[0].split("_")[1]))),
        "length_hist_T": {str(k): v for k, v in sorted(tlen_hist.items())},
        "wall_s": round(time.time() - t0, 2),
        "per_trajectory": per_traj,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)

    print(json.dumps({k: v for k, v in out.items()
                      if k not in ("per_trajectory", "duplicate_action_sequences",
                                   "duplicate_trajectory_id", "errors")},
                     ensure_ascii=False, indent=2))
    print("n_duplicate_action_sequences", len(dup_action_seqs))
    print("n_duplicate_trajectory_id", len(dup_traj))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
