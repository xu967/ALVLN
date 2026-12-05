#!/usr/bin/env python3
"""AerialVLN-S 全量数据底账：标注、GeoECPT 覆盖、轨迹跨 split 重叠与帧有效性。

只读，不改数据。产物：
  OUT/audit.json        机器可读底账（split/scene/trajectory 粒度）
  OUT/coverage.csv      每条 trajectory 一行：split、scene、步数、是否有帧、缺多少
  OUT/render_plan.json  需要渲染的 trajectory 清单（按 scene 分组）
  OUT/frame_checks.json 随机抽样帧的黑帧/尺寸/解码检查

跑法：
  PY=/root/rivermind-data/uav_rgb/envs/airvln/bin/python
  $PY -I tools/full_data_audit.py --out /root/rivermind-data/uav_rgb/alvln-data-audit
"""
from __future__ import annotations

import argparse
import collections
import glob
import io
import json
import os
import random
import time

import numpy as np
from PIL import Image

S_DIR_DEFAULT = "/root/rivermind-data/scratch_audit/nextgen/variants"
GEO_ROOT_DEFAULT = "/root/rivermind-data/geoecpt_vln/compact_rgbd"
SPLITS = ["train", "val_seen", "val_unseen", "test"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_episodes(s_dir):
    out = {}
    for split in SPLITS:
        path = os.path.join(s_dir, f"AerialVLN-S_{split}.json")
        with open(path) as handle:
            out[split] = json.load(handle)["episodes"]
    return out


def scan_geo(geo_root):
    """Per-trajectory NPZ metadata without decoding every frame."""
    meta = {}
    for path in glob.glob(os.path.join(geo_root, "env_*", "*.npz")):
        tid = os.path.basename(path)[:-4]
        env = int(path.split("env_")[1].split("/")[0])
        rec = {"path": path, "env": env}
        try:
            with np.load(path, allow_pickle=True) as data:
                rec["frames"] = int(len(data["rgb_jpeg"])) if "rgb_jpeg" in data.files else 0
                rec["actions"] = int(len(data["actions"])) if "actions" in data.files else 0
                rec["poses"] = int(len(data["poses"])) if "poses" in data.files else 0
                rec["has_depth"] = "depth_zlib" in data.files
                rec["readable"] = True
        except Exception as exc:  # noqa: BLE001
            rec.update({"readable": False, "error": repr(exc), "frames": 0,
                        "actions": 0, "poses": 0, "has_depth": False})
        meta[tid] = rec
    return meta


def check_frames(geo, n=120, seed=0):
    """Decode random frames; flag decode failures and near-black images."""
    rng = random.Random(seed)
    tids = sorted(geo)
    picked = rng.sample(tids, min(n, len(tids)))
    issues = []
    checked = 0
    sizes = collections.Counter()
    means = []
    for tid in picked:
        rec = geo[tid]
        if not rec.get("readable") or rec["frames"] == 0:
            continue
        with np.load(rec["path"], allow_pickle=True) as data:
            frames = data["rgb_jpeg"]
            idx = rng.sample(range(len(frames)), min(2, len(frames)))
            for i in idx:
                try:
                    img = Image.open(io.BytesIO(frames[i])).convert("RGB")
                    arr = np.asarray(img, dtype=np.float32)
                except Exception as exc:  # noqa: BLE001
                    issues.append({"trajectory_id": tid, "frame": i, "error": repr(exc)})
                    continue
                checked += 1
                sizes[f"{img.width}x{img.height}"] += 1
                mean = float(arr.mean())
                means.append(mean)
                if mean < 5.0:
                    issues.append({"trajectory_id": tid, "frame": i, "issue": "near_black", "mean": round(mean, 3)})
    return {
        "trajectories_sampled": len(picked),
        "frames_checked": checked,
        "sizes": dict(sizes),
        "mean_brightness": {
            "min": round(min(means), 3) if means else None,
            "median": round(float(np.median(means)), 3) if means else None,
            "max": round(max(means), 3) if means else None,
        },
        "issues": issues[:50],
        "issue_count": len(issues),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--s-dir", default=S_DIR_DEFAULT)
    parser.add_argument("--geo-root", default=GEO_ROOT_DEFAULT)
    parser.add_argument("--out", default="/root/rivermind-data/uav_rgb/alvln-data-audit")
    parser.add_argument("--frames", type=int, default=120)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    episodes = load_episodes(args.s_dir)
    log("scan geo npz")
    geo = scan_geo(args.geo_root)
    log(f"geo trajectories {len(geo)}")

    # trajectory -> split membership and canonical annotation
    traj_split = collections.defaultdict(set)
    traj_scene = {}
    traj_steps = {}
    traj_eps = collections.Counter()
    split_stats = {}
    for split, eps in episodes.items():
        steps = 0
        for ep in eps:
            tid = ep["trajectory_id"]
            traj_split[tid].add(split)
            traj_scene[tid] = ep["scene_id"]
            if "actions" in ep:
                n = len(ep["actions"])
                if tid in traj_steps and traj_steps[tid] != n:
                    raise SystemExit(f"trajectory {tid} has inconsistent action length")
                traj_steps[tid] = n
                steps += n
            traj_eps[tid] += 1
        split_stats[split] = {
            "instructions": len(eps),
            "trajectories": len({e["trajectory_id"] for e in eps}),
            "instruction_weighted_steps": steps,
            "scenes": dict(sorted(collections.Counter(e["scene_id"] for e in eps).items())),
        }

    union_tids = set(traj_scene)
    union_steps = sum(traj_steps.get(t, 0) for t in union_tids)
    covered = [t for t in union_tids if t in geo and geo[t].get("readable") and geo[t]["frames"] > 0]
    missing = sorted(union_tids - set(covered))

    # consistency between annotation length and rendered frames for covered trajectories
    length_mismatch = []
    for tid in covered:
        expect = traj_steps.get(tid)
        rec = geo[tid]
        if expect is None:
            continue
        if rec["frames"] != expect or rec["actions"] != expect:
            length_mismatch.append({
                "trajectory_id": tid, "scene": traj_scene[tid], "expected_steps": expect,
                "frames": rec["frames"], "actions": rec["actions"]})

    # covered steps counted once per physical trajectory
    covered_steps = sum(traj_steps.get(t, 0) for t in covered)
    missing_by_scene = collections.Counter(traj_scene[t] for t in missing)
    missing_steps_by_scene = collections.Counter()
    for t in missing:
        missing_steps_by_scene[traj_scene[t]] += traj_steps.get(t, 0)

    # split crosswalk: per split, how much of its instruction-weighted steps is covered
    split_cross = {}
    for split, eps in episodes.items():
        trajs = {e["trajectory_id"] for e in eps}
        cov = trajs & set(covered)
        weighted_total = sum(len(e["actions"]) for e in eps if "actions" in e)
        weighted_cov = sum(len(e["actions"]) for e in eps if "actions" in e and e["trajectory_id"] in cov)
        split_cross[split] = {
            "trajectories": len(trajs),
            "trajectories_covered": len(cov),
            "instructions": len(eps),
            "instructions_covered": sum(1 for e in eps if e["trajectory_id"] in cov),
            "instruction_weighted_steps": weighted_total,
            "instruction_weighted_steps_covered": weighted_cov,
            "coverage_trajectory": round(len(cov) / max(len(trajs), 1), 4),
            "coverage_steps": round(weighted_cov / max(weighted_total, 1), 4),
        }

    overlaps = {
        "train_val_seen": len(traj_split["train"] & traj_split["val_seen"]) if "val_seen" in traj_split else 0,
        "train_val_unseen": 0,
        "val_seen_val_unseen": 0,
        "trajectories_in_multiple_splits": sum(1 for v in traj_split.values() if len(v) > 1),
    }
    # recompute overlap counts on ids, not on the per-traj set chain
    ids = {s: {e["trajectory_id"] for e in episodes[s]} for s in episodes}
    overlaps["train_val_seen"] = len(ids["train"] & ids["val_seen"])
    overlaps["train_val_unseen"] = len(ids["train"] & ids["val_unseen"])
    overlaps["val_seen_val_unseen"] = len(ids["val_seen"] & ids["val_unseen"])

    # render plan grouped by scene, excluding already covered
    plan = collections.defaultdict(list)
    for tid in missing:
        plan[traj_scene[tid]].append({"trajectory_id": tid, "steps": traj_steps.get(tid, 0),
                                      "instructions": traj_eps[tid]})
    render_plan = {str(s): sorted(v, key=lambda x: x["trajectory_id"]) for s, v in sorted(plan.items())}

    log("decode frame sample")
    frame_checks = check_frames(geo, n=args.frames)

    audit = {
        "schema": "alvln.full_data_audit.v1",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "sources": {
            "annotations": args.s_dir,
            "geo_root": args.geo_root,
            "dataset": "AerialVLN-S (official variant file)",
        },
        "split_stats": split_stats,
        "split_crosswalk": split_cross,
        "union": {
            "trajectories": len(union_tids),
            "steps": union_steps,
            "covered_trajectories": len(covered),
            "covered_steps": covered_steps,
            "missing_trajectories": len(missing),
            "missing_steps": union_steps - covered_steps,
            "missing_by_scene": {str(k): v for k, v in sorted(missing_by_scene.items())},
            "missing_steps_by_scene": {str(k): v for k, v in sorted(missing_steps_by_scene.items())},
        },
        "overlaps": overlaps,
        "length_mismatch": {
            "count": len(length_mismatch),
            "examples": length_mismatch[:20],
        },
        "geo": {
            "trajectories": len(geo),
            "unreadable": sum(1 for r in geo.values() if not r.get("readable")),
            "with_depth": sum(1 for r in geo.values() if r.get("has_depth")),
        },
        "frame_checks": frame_checks,
    }

    with open(os.path.join(args.out, "audit.json"), "w") as handle:
        json.dump(audit, handle, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out, "render_plan.json"), "w") as handle:
        json.dump(render_plan, handle, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out, "coverage.csv"), "w") as handle:
        handle.write("trajectory_id,split,scene_id,instructions,steps,rendered,frames,actions,env\n")
        for tid in sorted(union_tids):
            splits = "|".join(sorted(traj_split[tid]))
            rec = geo.get(tid, {})
            handle.write(
                f"{tid},{splits},{traj_scene[tid]},{traj_eps[tid]},{traj_steps.get(tid, 0)},"
                f"{int(tid in covered)},{rec.get('frames', '')},{rec.get('actions', '')},{rec.get('env', '')}\n")

    log(json.dumps({k: audit[k] for k in ("union", "overlaps")}, ensure_ascii=False, indent=2))
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
