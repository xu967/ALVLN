#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GeoECPT compact_rgbd 与原始 AerialVLN 注解的关联审计 + 泄漏审计。

观测对象:
  - 1,886 个 NPZ 的 trajectory_id / actions / poses[0]
  - AerialVLN train.json / val_seen.json / val_unseen.json 的 episode 元数据
  - test.json 仅用于 trajectory_id 归属检查（无 actions/goals）

输出:
  EVIDENCE/json/geoecpt_alignment_audit.json
"""
import argparse
import collections
import glob
import hashlib
import json
import os
import time

import numpy as np

RAW_DIR = "/root/rivermind-data/uav_rgb/downloads/AerialVLN"
COMPACT = "/root/rivermind-data/geoecpt_vln/compact_rgbd"
MANIFEST = "/root/rivermind-data/geoecpt_vln/collect_m1_strat20/manifest.json"
DEFAULT_OUT = "/root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation/EVIDENCE/json/geoecpt_alignment_audit.json"
SPLITS = ["train", "val_seen", "val_unseen"]


def l2(a, b):
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64)[:3] - np.asarray(b, dtype=np.float64)[:3]))


def instr_text(ep):
    ins = ep.get("instruction")
    if isinstance(ins, dict):
        return ins.get("instruction_text", "")
    return str(ins)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    t0 = time.time()

    # ---- 1. compact 侧元数据 ----
    files = sorted(glob.glob(os.path.join(COMPACT, "env_*", "*.npz")))
    compact = {}
    for f in files:
        env = os.path.basename(os.path.dirname(f))
        d = np.load(f, allow_pickle=False)
        meta = json.loads(str(d["meta_json"]))
        poses = d["poses"]
        actions = d["actions"].astype(np.int64).tolist()
        d.close()
        tid = meta["trajectory_id"]
        compact[tid] = {
            "file": os.path.relpath(f, COMPACT),
            "env": env,
            "scene_id": meta.get("scene_id"),
            "T": len(actions),
            "actions": actions,
            "start_pose_xyz": poses[0, :3].astype(float).tolist() if len(poses) else None,
            "end_pose_xyz": poses[-1, :3].astype(float).tolist() if len(poses) else None,
            "poses_sha1": hashlib.sha1(np.ascontiguousarray(poses).tobytes()).hexdigest(),
        }

    manifest = json.load(open(MANIFEST))
    comp_split = {}
    manifest_rec = {}
    for sp in SPLITS:
        for e in manifest["splits"][sp]:
            comp_split[e["trajectory_id"]] = sp
            manifest_rec[e["trajectory_id"]] = e

    # ---- 2. 原始 AerialVLN 索引 ----
    raw_index = {}          # tid -> list[episode dict(minimal)]
    raw_split_of_tid = collections.defaultdict(set)
    raw_scenes = collections.defaultdict(set)
    raw_tids = collections.defaultdict(set)
    raw_episode_ids = collections.defaultdict(set)
    raw_counts = {}
    for sp in SPLITS:
        path = os.path.join(RAW_DIR, sp + ".json")
        d = json.load(open(path))
        eps = d["episodes"]
        raw_counts[sp] = {"episodes": len(eps)}
        for ep in eps:
            tid = ep["trajectory_id"]
            raw_scenes[sp].add(ep["scene_id"])
            raw_tids[sp].add(tid)
            raw_episode_ids[sp].add(ep["episode_id"])
            raw_split_of_tid[tid].add(sp)
            goal_pos = [g.get("position") for g in ep.get("goals", [])]
            raw_index.setdefault(tid, []).append({
                "episode_id": ep["episode_id"],
                "split": sp,
                "scene_id": ep["scene_id"],
                "start_position": ep["start_position"],
                "start_rotation": ep.get("start_rotation"),
                "actions": ep.get("actions", []),
                "goals": goal_pos,
                "ref_last": ep["reference_path"][-1][:3] if ep.get("reference_path") else None,
                "ref_sha1": hashlib.sha1(json.dumps(ep.get("reference_path")).encode()).hexdigest(),
                "actions_sha1": hashlib.sha1(json.dumps(ep.get("actions")).encode()).hexdigest(),
                "instruction_len": len(instr_text(ep)),
                "instruction": instr_text(ep)[:200],
            })
        del d
        print("loaded", sp, raw_counts[sp], file=os.sys.stderr)

    # test.json 只有元数据
    test = json.load(open(os.path.join(RAW_DIR, "test.json")))
    test_tids = {ep["trajectory_id"] for ep in test["episodes"]}
    test_epids = {ep["episode_id"] for ep in test["episodes"]}
    test_scenes = {ep["scene_id"] for ep in test["episodes"]}
    del test

    # ---- 2b. 原始数据内部的 path 级重复（reference_path+actions 相同但 trajectory_id 不同） ----
    raw_sig = {}
    sig_tids = collections.defaultdict(list)
    for tid, eps in raw_index.items():
        sig = eps[0]["ref_sha1"] + ":" + eps[0]["actions_sha1"]
        raw_sig[tid] = sig
        sig_tids[sig].append(tid)
    raw_sig_stats = {}
    for sp in SPLITS:
        vals = [raw_sig[t] for t in raw_tids[sp]]
        c = collections.Counter(vals)
        raw_sig_stats[sp] = {
            "n_unique_tid": len(vals),
            "n_unique_path_action_sigs": len(c),
            "n_duplicate_sig_groups": sum(1 for v in c.values() if v > 1),
            "n_extra_duplicate_tids": sum(v - 1 for v in c.values() if v > 1),
        }
    raw_sig_cross = {}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            sa = {raw_sig[t] for t in raw_tids[a]}
            sb = {raw_sig[t] for t in raw_tids[b]}
            shared = sa & sb
            examples = [{"sig": s, "trajectory_ids": sig_tids[s]} for s in sorted(shared)[:5]]
            raw_sig_cross[f"{a}__{b}"] = {
                "n_shared_path_action_sigs": len(shared),
                "examples": examples,
            }

    # ---- 3. 逐轨迹关联 + 动作/起点比对 ----
    per_traj = []
    assoc = collections.Counter()      # 1:1 / 1:many / not_found
    split_of_traj_from_raw = collections.Counter()
    start_diff_all = []
    action_equal_frac_all = []
    action_len_equal = 0
    action_exact = 0
    raw_episode_count_matched = 0
    manifest_episode_count = 0
    manifest_episode_missing = []
    not_found = []
    multi_split_traj = []
    action_variant_trajs = []

    for tid, c in compact.items():
        eps = raw_index.get(tid, [])
        n = len(eps)
        if n == 0:
            assoc["not_found"] += 1
            not_found.append({"trajectory_id": tid, "scene_id": c["scene_id"],
                              "in_test_traj": tid in test_tids,
                              "manifest_split": comp_split.get(tid)})
            per_traj.append({"trajectory_id": tid, "n_raw_episodes": 0,
                             "match": "not_found", "manifest_split": comp_split.get(tid)})
            continue
        raw_episode_count_matched += n
        assoc["1:1" if n == 1 else "1:many"] += 1
        rsp = sorted(raw_split_of_tid.get(tid, []))
        split_of_traj_from_raw["+".join(rsp)] += 1
        if len(rsp) > 1:
            multi_split_traj.append({"trajectory_id": tid, "raw_splits": rsp})

        # manifest 声明的 episode 子集是否都在原始索引中
        mrec = manifest_rec.get(tid, {})
        meps = mrec.get("episode_ids", [])
        manifest_episode_count += len(meps)
        raw_eids = {e["episode_id"] for e in eps}
        missing = [x for x in meps if x not in raw_eids]
        if missing:
            manifest_episode_missing.append({"trajectory_id": tid, "missing": missing})

        # 起点差
        start_diffs = [l2(c["start_pose_xyz"], e["start_position"]) for e in eps]
        best = int(np.argmin(start_diffs))
        start_diff_all.extend(start_diffs)

        # 动作一致性（同 trajectory 的不同 episode 动作可能不同）
        per_ep = []
        for e in eps:
            ra = e["actions"]
            eq = (ra == c["actions"]) if len(ra) == len(c["actions"]) else False
            frac = (sum(1 for a, b in zip(ra, c["actions"]) if a == b) / max(len(c["actions"]), 1))
            per_ep.append({"episode_id": e["episode_id"], "split": e["split"],
                           "len_raw": len(ra), "len_npz": len(c["actions"]),
                           "len_equal": len(ra) == len(c["actions"]),
                           "exact_equal": bool(eq), "elementwise_frac": round(frac, 6)})
            action_equal_frac_all.append(frac)
        if all(x["exact_equal"] for x in per_ep):
            action_exact += 1
        if all(x["len_equal"] for x in per_ep):
            action_len_equal += 1
        if len({tuple(e["actions"]) for e in eps}) > 1:
            action_variant_trajs.append({"trajectory_id": tid,
                                         "n_episodes": n,
                                         "n_distinct_actions": len({tuple(e["actions"]) for e in eps})})

        # manifest vs NPZ 一致性
        m_steps = mrec.get("num_steps")
        m_actions = mrec.get("actions")
        manifest_ok = (m_steps == c["T"]) and (list(m_actions) == c["actions"])
        mstart = mrec.get("start_position")
        mstart_diff = l2(mstart, c["start_pose_xyz"]) if mstart is not None else None

        instr_lens = [e["instruction_len"] for e in eps]
        per_traj.append({
            "trajectory_id": tid,
            "scene_id": c["scene_id"],
            "env": c["env"],
            "manifest_split": comp_split.get(tid),
            "raw_splits": rsp,
            "n_raw_episodes": n,
            "raw_episode_ids": [e["episode_id"] for e in eps],
            "match": "1:1" if n == 1 else "1:many",
            "start_pose_xyz": c["start_pose_xyz"],
            "start_diff_best_m": round(min(start_diffs), 6),
            "start_diff_all_m": [round(x, 6) for x in start_diffs],
            "end_pose_xyz": c["end_pose_xyz"],
            "raw_ref_last_best": eps[best]["ref_last"],
            "end_ref_diff_best_m": round(l2(c["end_pose_xyz"], eps[best]["ref_last"]) if eps[best]["ref_last"] else float("nan"), 6),
            "T": c["T"],
            "manifest_num_steps": m_steps,
            "manifest_actions_equal_npz": bool(manifest_ok),
            "manifest_start_diff_m": None if mstart_diff is None else round(mstart_diff, 6),
            "n_instructions": n,
            "instruction_len_min": min(instr_lens) if instr_lens else None,
            "instruction_len_mean": round(float(np.mean(instr_lens)), 2) if instr_lens else None,
            "instruction_len_max": max(instr_lens) if instr_lens else None,
            "action_check": per_ep,
            "poses_sha1": c["poses_sha1"],
        })

    # ---- 4. compact 内部与原始 split 的泄漏 ----
    compact_split_sets = {}
    for sp in SPLITS:
        tids = [e["trajectory_id"] for e in manifest["splits"][sp]]
        eps = set()
        for e in manifest["splits"][sp]:
            eps.update(e["episode_ids"])
        compact_split_sets[sp] = {
            "n_traj": len(tids),
            "trajectory_ids": tids,
            "scenes": sorted({e["scene_id"] for e in manifest["splits"][sp]}),
            "episode_ids": eps,
            "n_episodes": len(eps),
        }

    def inter(a, b):
        return sorted(set(a) & set(b))

    compact_leak = {}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            sa, sb = compact_split_sets[a], compact_split_sets[b]
            compact_leak[f"{a}__{b}"] = {
                "shared_scenes": inter(sa["scenes"], sb["scenes"]),
                "n_shared_scenes": len(inter(sa["scenes"], sb["scenes"])),
                "shared_trajectory_ids": inter(sa["trajectory_ids"], sb["trajectory_ids"]),
                "n_shared_trajectory_ids": len(inter(sa["trajectory_ids"], sb["trajectory_ids"])),
                "shared_episode_ids": inter(sa["episode_ids"], sb["episode_ids"]),
                "n_shared_episode_ids": len(inter(sa["episode_ids"], sb["episode_ids"])),
            }

    # 与原始 split 的 scene/trajectory 重叠
    raw_leak = {}
    for cs in SPLITS:
        raw_leak[cs] = {}
        cscenes = set(compact_split_sets[cs]["scenes"])
        ctids = set(compact_split_sets[cs]["trajectory_ids"])
        for rs in SPLITS:
            raw_leak[cs][rs] = {
                "shared_scenes": inter(cscenes, raw_scenes[rs]),
                "n_shared_scenes": len(inter(cscenes, raw_scenes[rs])),
                "shared_trajectory_ids": inter(ctids, raw_tids[rs]),
                "n_shared_trajectory_ids": len(inter(ctids, raw_tids[rs])),
                "n_compact_traj_in_raw_split": sum(1 for t in ctids if rs in raw_split_of_tid.get(t, set())),
                "shared_episode_ids": inter(compact_split_sets[cs]["episode_ids"], raw_episode_ids[rs]),
                "n_shared_episode_ids": len(inter(compact_split_sets[cs]["episode_ids"], raw_episode_ids[rs])),
            }

    # compact val_unseen 是否使用原始 train/val_seen 的 scene
    vu_scenes = set(compact_split_sets["val_unseen"]["scenes"])
    vu_traj_raw_splits = collections.Counter()
    for tid in compact_split_sets["val_unseen"]["trajectory_ids"]:
        vu_traj_raw_splits["+".join(sorted(raw_split_of_tid.get(tid, ["<none>"])))] += 1

    # 重复物理轨迹（pose+action 哈希）
    pose_groups = collections.defaultdict(list)
    for tid, c in compact.items():
        key = (c["poses_sha1"], hash(tuple(c["actions"])))
        pose_groups[key].append(tid)
    dup_pose_groups = [v for v in pose_groups.values() if len(v) > 1]

    # 原始数据中同一 trajectory 是否跨 raw split
    raw_traj_multi = [{"trajectory_id": t, "raw_splits": sorted(s)}
                      for t, s in raw_split_of_tid.items() if len(s) > 1]

    summary = {
        "schema": "geoecpt.alignment_audit.v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "compact": {
            "n_trajectories": len(compact),
            "n_frames": sum(c["T"] for c in compact.values()),
            "association": dict(assoc),
            "not_found_ids": not_found,
            "n_not_found_in_test_json": sum(1 for x in not_found if x["in_test_traj"]),
            "manifest_episode_count": manifest_episode_count,
            "raw_episodes_matched": raw_episode_count_matched,
            "manifest_episodes_missing_in_raw": manifest_episode_missing,
            "n_traj_with_missing_manifest_episode": len(manifest_episode_missing),
            "n_traj_raw_episodes_span_multiple_raw_splits": len(multi_split_traj),
            "raw_split_span_trajs": multi_split_traj,
            "raw_split_combo_counts": dict(split_of_traj_from_raw),
            "start_diff_m": {
                "n": len(start_diff_all),
                "mean": round(float(np.mean(start_diff_all)), 6) if start_diff_all else None,
                "median": round(float(np.median(start_diff_all)), 6) if start_diff_all else None,
                "max": round(float(np.max(start_diff_all)), 6) if start_diff_all else None,
                "n_gt_0p01m": sum(1 for x in start_diff_all if x > 0.01),
                "n_gt_0p1m": sum(1 for x in start_diff_all if x > 0.1),
                "n_gt_1m": sum(1 for x in start_diff_all if x > 1.0),
            },
            "action_consistency": {
                "n_traj_all_episodes_len_equal": action_len_equal,
                "n_traj_all_episodes_exact_equal": action_exact,
                "n_traj_with_multiple_action_variants": len(action_variant_trajs),
                "action_variant_trajs": action_variant_trajs,
                "elementwise_frac_mean_over_episodes": round(float(np.mean(action_equal_frac_all)), 6) if action_equal_frac_all else None,
                "elementwise_frac_min_over_episodes": round(float(np.min(action_equal_frac_all)), 6) if action_equal_frac_all else None,
            },
            "n_duplicate_physical_trajectories": len(dup_pose_groups),
            "duplicate_physical_trajectory_groups": dup_pose_groups,
        },
        "raw": {
            "raw_counts": raw_counts,
            "path_action_signature_stats": raw_sig_stats,
            "cross_split_path_action_signatures": raw_sig_cross,
            "raw_scenes": {sp: sorted(v) for sp, v in raw_scenes.items()},
            "n_raw_scenes_union": len(set().union(*raw_scenes.values())),
            "raw_scene_intersections": {
                "train__val_seen": inter(raw_scenes["train"], raw_scenes["val_seen"]),
                "train__val_unseen": inter(raw_scenes["train"], raw_scenes["val_unseen"]),
                "val_seen__val_unseen": inter(raw_scenes["val_seen"], raw_scenes["val_unseen"]),
            },
            "n_raw_traj_multi_split": len(raw_traj_multi),
            "raw_traj_multi_split": raw_traj_multi[:50],
            "n_test_traj": len(test_tids),
            "n_test_scenes": len(test_scenes),
            "compact_traj_in_test_json": sorted(t for t in compact if t in test_tids),
        },
        "compact_leak": compact_leak,
        "compact_vs_raw_leak": raw_leak,
        "compact_val_unseen_vs_raw": {
            "scenes": sorted(vu_scenes),
            "n_scenes": len(vu_scenes),
            "scene_overlap_raw_train": inter(vu_scenes, raw_scenes["train"]),
            "scene_overlap_raw_val_seen": inter(vu_scenes, raw_scenes["val_seen"]),
            "scene_overlap_raw_val_unseen": inter(vu_scenes, raw_scenes["val_unseen"]),
            "traj_source_raw_split_combo": dict(vu_traj_raw_splits),
        },
        "wall_s": round(time.time() - t0, 2),
        "per_trajectory": per_traj,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_trajectory"},
                     ensure_ascii=False, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
