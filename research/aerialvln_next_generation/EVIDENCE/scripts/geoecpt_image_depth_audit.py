#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GeoECPT RGB / 深度抽样审计。

抽样策略：每个 env_* 目录取 2 个 NPZ（首个 + 中间），保证 >=50 个 NPZ。
  - 每个 NPZ 解码首/1/4/中/3/4/末 5 帧，记录 JPEG 尺寸、PIL 可解码性、字节数
  - 对抽样 NPZ 的全部相邻帧做字节 SHA1 与 dHash 比对（检测重复帧）
  - depth_zlib 解压若干帧，记录长度/类型推断/数值范围/哨兵值比例
  - 检查 meta 是否记录 FOV / 相机内参（没有就写“未记录”）
  - 额外检查 49 组重复物理轨迹的首/中/末帧是否逐字节相同

输出:
  EVIDENCE/json/geoecpt_image_depth_audit.json
"""
import argparse
import collections
import glob
import hashlib
import io
import json
import os
import time
import zlib

import numpy as np
from PIL import Image

COMPACT = "/root/rivermind-data/geoecpt_vln/compact_rgbd"
META_JSON = "/root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation/EVIDENCE/json/geoecpt_metadata_audit.json"
DEFAULT_OUT = "/root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation/EVIDENCE/json/geoecpt_image_depth_audit.json"


def dhash64(img, hash_size=8):
    # 经典 dHash: 灰度 -> (hash_size+1, hash_size) -> 相邻比较
    g = img.convert("L").resize((hash_size + 1, hash_size), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def hamming(a, b):
    return int(bin(a ^ b).count("1"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    t0 = time.time()

    by_env = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(COMPACT, "env_*", "*.npz"))):
        by_env[os.path.basename(os.path.dirname(f))].append(f)

    sampled = []
    for env in sorted(by_env, key=lambda x: int(x.split("_")[1])):
        lst = by_env[env]
        idx = sorted({0, len(lst) // 2})
        sampled.extend(lst[i] for i in idx)

    image_records = []
    depth_records = []
    pair_records = []
    jpeg_errors = []
    rgb_sizes = collections.Counter()
    rgb_modes = collections.Counter()
    depth_shapes = collections.Counter()
    depth_raw_len = collections.Counter()
    depth_dtype_guess = collections.Counter()
    depth_sentinel = []
    near_fracs = []
    depth_range = []
    n_pairs = 0
    n_pair_byte_equal = 0
    n_pair_hash0 = 0
    n_pair_hamming_le2 = 0
    n_pair_hamming_le4 = 0
    frames_decoded = 0
    meta_keys_union = set()
    fov_keys = []

    for f in sampled:
        env = os.path.basename(os.path.dirname(f))
        d = np.load(f, allow_pickle=True)
        meta = json.loads(str(d["meta_json"]))
        rgb = d["rgb_jpeg"]
        dep = d["depth_zlib"]
        A = d["actions"]
        T = len(rgb)
        meta_keys_union.update(meta.keys())
        for k in meta:
            if any(s in k.lower() for s in ("fov", "camera", "intrinsic", "width", "height", "hfov", "vfov")):
                fov_keys.append({"file": os.path.relpath(f, COMPACT), "key": k, "value": meta[k]})

        # 帧数一致性
        lens_ok = (len(rgb) == len(dep) == len(A) == meta.get("num_frames"))

        # 抽样 5 帧解码
        idxs = sorted({0, T // 4, T // 2, (3 * T) // 4, T - 1})
        for i in idxs:
            b = bytes(rgb[i])
            rec = {"file": os.path.relpath(f, COMPACT), "env": env, "frame": int(i),
                   "jpeg_bytes": len(b), "sha1": hashlib.sha1(b).hexdigest()[:16]}
            try:
                im = Image.open(io.BytesIO(b))
                im.load()
                rec["width"], rec["height"] = im.size
                rec["mode"] = im.mode
                rgb_sizes[f"{im.size[0]}x{im.size[1]}"] += 1
                rgb_modes[im.mode] += 1
                # depth 对应帧
                raw = zlib.decompress(bytes(dep[i]))
                depth_raw_len[len(raw)] += 1
                h, w = meta.get("depth_grid_hw", [64, 64])
                if len(raw) == h * w * 2:
                    arr = np.frombuffer(raw, dtype="<u2")
                    depth_dtype_guess["uint16"] += 1
                    depth_shapes[f"{h}x{w}"] += 1
                    sent = float((arr == 65535).mean())
                    fin = arr[arr != 65535]
                    depth_sentinel.append(sent)
                    depth_m = arr.astype(np.float32) / 655.35
                    near_frac = float((depth_m < 0.4).mean())
                    near_fracs.append(near_frac)
                    if fin.size:
                        depth_range.append((int(fin.min()), int(fin.max()), float(fin.mean())))
                    depth_records.append({
                        "file": os.path.relpath(f, COMPACT), "frame": int(i),
                        "raw_len": len(raw), "grid_hw": [h, w], "dtype_guess": "uint16",
                        "min_non_sentinel": int(fin.min()) if fin.size else None,
                        "max_non_sentinel": int(fin.max()) if fin.size else None,
                        "mean_non_sentinel": round(float(fin.mean()), 2) if fin.size else None,
                        "sentinel_65535_frac": round(sent, 4),
                        "unique_values": int(np.unique(arr).size),
                    })
                elif len(raw) == h * w * 4:
                    depth_dtype_guess["float32_or_uint32"] += 1
                    depth_records.append({"file": os.path.relpath(f, COMPACT), "frame": int(i),
                                          "raw_len": len(raw), "grid_hw": [h, w],
                                          "dtype_guess": "float32_or_uint32"})
                else:
                    depth_dtype_guess[f"unknown_len_{len(raw)}"] += 1
                rec["depth_decoded"] = True
            except Exception as e:  # noqa: BLE001
                jpeg_errors.append({"file": os.path.relpath(f, COMPACT), "frame": int(i), "error": repr(e)})
                rec["decode_ok"] = False
            image_records.append(rec)

        # 全部相邻帧哈希
        prev_sha = None
        prev_hash = None
        n_byte_eq = 0
        n_h0 = 0
        n_h2 = 0
        n_h4 = 0
        for i in range(T):
            b = bytes(rgb[i])
            sha = hashlib.sha1(b).hexdigest()
            try:
                im = Image.open(io.BytesIO(b))
                im.load()
                hh = dhash64(im)
                frames_decoded += 1
            except Exception:  # noqa: BLE001
                hh = None
            if prev_sha is not None:
                n_pairs += 1
                if sha == prev_sha:
                    n_byte_eq += 1
                    n_pair_byte_equal += 1
                if hh is not None and prev_hash is not None:
                    hd = hamming(hh, prev_hash)
                    if hd == 0:
                        n_h0 += 1
                        n_pair_hash0 += 1
                    if hd <= 2:
                        n_h2 += 1
                        n_pair_hamming_le2 += 1
                    if hd <= 4:
                        n_h4 += 1
                        n_pair_hamming_le4 += 1
            prev_sha, prev_hash = sha, hh
        pair_records.append({
            "file": os.path.relpath(f, COMPACT), "T": T,
            "n_adjacent_pairs": T - 1,
            "n_byte_identical": n_byte_eq,
            "n_dhash0": n_h0, "n_dhash_le2": n_h2, "n_dhash_le4": n_h4,
            "len_rgb_depth_actions_meta_consistent": lens_ok,
        })
        d.close()

    # 重复物理轨迹的帧级复核
    dup_check = []
    if os.path.exists(META_JSON):
        md = json.load(open(META_JSON))
        groups = md.get("duplicate_action_sequences", [])
        for g in groups:
            tids = g["trajectory_ids"]
            recs = [r for r in md["per_trajectory"] if r["trajectory_id"] in tids]
            if len(recs) != 2:
                continue
            frames = []
            for r in recs:
                z = np.load(os.path.join(COMPACT, r["file"]), allow_pickle=True)
                rgb = z["rgb_jpeg"]
                T = len(rgb)
                if T:
                    for i in sorted({0, T // 2, T - 1}):
                        b = bytes(rgb[i])
                        im = Image.open(io.BytesIO(b))
                        im.load()
                        frames.append((r["trajectory_id"], int(i), hashlib.sha1(b).hexdigest(),
                                       dhash64(im), np.asarray(im, dtype=np.int16)))
                z.close()
            # 按 frame index 比对
            by_idx = collections.defaultdict(dict)
            for tid, i, sha, hh, arr in frames:
                by_idx[i][tid] = (sha, hh, arr)
            same = {}
            pix = {}
            for i, m in by_idx.items():
                if len(m) == 2:
                    (s0, h0, a0), (s1, h1, a1) = list(m.values())
                    same[str(i)] = s0 == s1
                    if a0.shape == a1.shape:
                        diff = np.abs(a0 - a1)
                        pix[str(i)] = {"dhash_hamming": hamming(h0, h1),
                                       "pixel_mad": round(float(diff.mean()), 4),
                                       "pixel_maxdiff": int(diff.max())}
            dup_check.append({"trajectory_ids": tids, "same_frame_bytes": same,
                              "pixel_diff": pix,
                              "all_sampled_frames_identical": all(same.values()) if same else None})
    n_dup_identical = sum(1 for x in dup_check if x["all_sampled_frames_identical"])
    dup_mad, dup_hamm = [], []
    for x in dup_check:
        for k, v in x["pixel_diff"].items():
            dup_mad.append(v["pixel_mad"])
            dup_hamm.append(v["dhash_hamming"])

    def pct(vals):
        if not vals:
            return None
        a = np.asarray(vals, dtype=np.float64)
        return {"n": int(a.size), "mean": round(float(a.mean()), 4),
                "median": round(float(np.median(a)), 4),
                "p05": round(float(np.percentile(a, 5)), 4),
                "p95": round(float(np.percentile(a, 95)), 4),
                "min": round(float(a.min()), 4), "max": round(float(a.max()), 4)}

    out = {
        "schema": "geoecpt.image_depth_audit.v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "sampling": {
            "n_env_dirs": len(by_env),
            "n_npz_sampled": len(sampled),
            "strategy": "每个 env 取首个与中间 NPZ",
            "n_frame_records": len(image_records),
            "n_frames_decoded_for_adjacent_check": frames_decoded,
        },
        "image": {
            "n_decode_ok": sum(1 for r in image_records if r.get("decode_ok", True) and "error" not in r),
            "n_decode_errors": len(jpeg_errors),
            "decode_errors": jpeg_errors,
            "sizes": dict(rgb_sizes),
            "modes": dict(rgb_modes),
            "jpeg_bytes": pct([r["jpeg_bytes"] for r in image_records]),
            "meta_keys_union": sorted(meta_keys_union),
            "fov_or_camera_keys_found": fov_keys,
            "fov_recorded": bool(fov_keys),
            "fov_note": None if fov_keys else "未记录：meta 中没有 FOV / 相机内参 / 分辨率字段",
        },
        "adjacent_frames": {
            "n_adjacent_pairs": n_pairs,
            "n_byte_identical_pairs": n_pair_byte_equal,
            "frac_byte_identical": round(n_pair_byte_equal / n_pairs, 6) if n_pairs else None,
            "n_dhash_hamming_0": n_pair_hash0,
            "n_dhash_hamming_le2": n_pair_hamming_le2,
            "n_dhash_hamming_le4": n_pair_hamming_le4,
            "frac_dhash_le4": round(n_pair_hamming_le4 / n_pairs, 6) if n_pairs else None,
            "per_traj": pair_records,
        },
        "depth": {
            "n_depth_records": len(depth_records),
            "shapes": dict(depth_shapes),
            "raw_len_counts": dict(depth_raw_len),
            "dtype_guess_counts": dict(depth_dtype_guess),
            "sentinel_65535_frac": pct(depth_sentinel),
            "near_collision_proxy_frac_lt0p4m": pct(near_fracs),
            "n_frames_near_proxy_gt10pct": int(sum(1 for x in near_fracs if x > 0.10)),
            "near_proxy_note": "depth<0.4m 像素比例 >10% 是官方 AirVLN 碰撞代理阈值；该值在采集时计算过但未写入 NPZ meta",
            "non_sentinel_value_range": {
                "min": int(min(x[0] for x in depth_range)) if depth_range else None,
                "max": int(max(x[1] for x in depth_range)) if depth_range else None,
                "frame_mean_range": [round(min(x[2] for x in depth_range), 2),
                                     round(max(x[2] for x in depth_range), 2)] if depth_range else None,
            },
            "rgb_depth_spatial_alignment": "meta 只给 depth_grid_hw=64x64；RGB 224x224；无内参/外参，无法逐像素验证对齐",
            "units_in_meta": False,
            "records": depth_records,
        },
        "duplicate_physical_trajectories": {
            "n_groups": len(dup_check),
            "n_groups_all_sampled_frames_byte_identical": n_dup_identical,
            "pixel_mad": pct(dup_mad),
            "dhash_hamming": pct(dup_hamm),
            "groups": dup_check,
        },
        "wall_s": round(time.time() - t0, 2),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items()
                      if k not in ("adjacent_frames", "depth")}, ensure_ascii=False, indent=2))
    print("adjacent", json.dumps({k: v for k, v in out["adjacent_frames"].items() if k != "per_traj"},
                                 ensure_ascii=False, indent=2))
    print("depth summary", json.dumps({k: v for k, v in out["depth"].items() if k != "records"},
                                      ensure_ascii=False, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
