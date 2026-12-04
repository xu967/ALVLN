#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GeoECPT（原始 AerialVLN 的 20% 轨迹采样）与 AerialVLN-S 的覆盖/泄漏审计。

AerialVLN-S 文件来自本地审计副本（与 HF LeonMiao/AerialVLN-S 对齐，见 AGENT_CONTEXT）：
  /root/rivermind-data/scratch_audit/nextgen/variants/AerialVLN-S_{train,val_seen,val_unseen,test}.json

只读。回答：
  1. S 的 17 个场景中，compact 覆盖哪些
  2. compact 的 4,104 episodes 有多少落在 S 各 split
  3. 能否只取 S 的 episode 子集（覆盖率、轨迹是否跨 S split）
  4. 若用 compact 训练/验证、评 S，是否存在跨 split 泄漏

输出:
  EVIDENCE/json/geoecpt_s_variant_overlap.json
"""
import argparse
import collections
import hashlib
import json
import os
import time

SDIR = "/root/rivermind-data/scratch_audit/nextgen/variants"
MANIFEST = "/root/rivermind-data/geoecpt_vln/collect_m1_strat20/manifest.json"
DEFAULT_OUT = "/root/rivermind-data/scratch_audit/nextgen/repo_next/research/aerialvln_next_generation/EVIDENCE/json/geoecpt_s_variant_overlap.json"
SPLITS = ["train", "val_seen", "val_unseen", "test"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    t0 = time.time()

    # S 侧
    s_eps = {}                    # episode_id -> {split, trajectory_id, scene_id}
    s_tid_splits = collections.defaultdict(set)
    s_epids = collections.defaultdict(set)
    s_tids = collections.defaultdict(set)
    s_scenes = collections.defaultdict(set)
    s_stats = {}
    for sp in SPLITS:
        d = json.load(open(os.path.join(SDIR, f"AerialVLN-S_{sp}.json")))
        eps = d["episodes"]
        s_stats[sp] = {"n_episodes": len(eps), "n_traj": len({e["trajectory_id"] for e in eps}),
                       "scenes": sorted({e["scene_id"] for e in eps})}
        for e in eps:
            ins = e.get("instruction")
            itext = ins.get("instruction_text", "") if isinstance(ins, dict) else str(ins)
            s_eps[e["episode_id"]] = {
                "split": sp, "trajectory_id": e["trajectory_id"], "scene_id": e["scene_id"],
                "instr_sha1": hashlib.sha1(itext.encode("utf-8")).hexdigest(),
                "instr_len": len(itext),
                "actions_sha1": hashlib.sha1(json.dumps(e.get("actions")).encode()).hexdigest(),
                "goals_sha1": hashlib.sha1(json.dumps(e.get("goals"), sort_keys=True).encode()).hexdigest(),
                "start_sha1": hashlib.sha1(json.dumps(e.get("start_position")).encode()).hexdigest(),
                "ref_sha1": hashlib.sha1(json.dumps(e.get("reference_path")).encode()).hexdigest(),
                "n_actions": len(e.get("actions", [])),
                "has_labels": "actions" in e,
            }
            s_tid_splits[e["trajectory_id"]].add(sp)
            s_epids[sp].add(e["episode_id"])
            s_tids[sp].add(e["trajectory_id"])
            s_scenes[sp].add(e["scene_id"])
        del d

    s_scene_union = set().union(*s_scenes.values())
    s_multi_split_traj = {t: sorted(v) for t, v in s_tid_splits.items() if len(v) > 1}
    s_multi_split_ep = collections.Counter()
    # S 内部 episode 是否跨 split 不可能（episode_id 唯一），但 trajectory 可能
    s_internal = {}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            s_internal[f"{a}__{b}"] = {
                "shared_scenes": sorted(s_scenes[a] & s_scenes[b]),
                "n_shared_scenes": len(s_scenes[a] & s_scenes[b]),
                "shared_trajectory_ids": sorted(s_tids[a] & s_tids[b]),
                "n_shared_trajectory_ids": len(s_tids[a] & s_tids[b]),
                "shared_episode_ids": sorted(s_epids[a] & s_epids[b]),
                "n_shared_episode_ids": len(s_epids[a] & s_epids[b]),
            }

    # compact 侧
    m = json.load(open(MANIFEST))
    compact = {}                  # tid -> {split, episodes}
    for sp in ["train", "val_seen", "val_unseen"]:
        for e in m["splits"][sp]:
            compact[e["trajectory_id"]] = {"split": sp, "episode_ids": e["episode_ids"],
                                           "scene_id": e["scene_id"]}
    all_compact_epids = set()
    for v in compact.values():
        all_compact_epids.update(v["episode_ids"])

    # compact episodes 在 S 中的归属
    ep_s_split = {}
    ep_not_in_s = []
    for eid in all_compact_epids:
        if eid in s_eps:
            ep_s_split[eid] = s_eps[eid]["split"]
        else:
            ep_not_in_s.append(eid)
    ct = collections.Counter(ep_s_split.values())

    # 对 compact ∩ S 的 episode 逐项复核 S 与原始 AerialVLN 是否同一条目
    raw_ep = {}
    needed = set(ep_s_split)
    raw_dir = "/root/rivermind-data/uav_rgb/downloads/AerialVLN"
    for sp in ["train", "val_seen", "val_unseen"]:
        d = json.load(open(os.path.join(raw_dir, sp + ".json")))
        for e in d["episodes"]:
            eid = e["episode_id"]
            if eid in needed and eid not in raw_ep:
                ins = e.get("instruction")
                itext = ins.get("instruction_text", "") if isinstance(ins, dict) else str(ins)
                raw_ep[eid] = {
                    "instr_sha1": hashlib.sha1(itext.encode("utf-8")).hexdigest(),
                    "actions_sha1": hashlib.sha1(json.dumps(e.get("actions")).encode()).hexdigest(),
                    "goals_sha1": hashlib.sha1(json.dumps(e.get("goals"), sort_keys=True).encode()).hexdigest(),
                    "start_sha1": hashlib.sha1(json.dumps(e.get("start_position")).encode()).hexdigest(),
                    "ref_sha1": hashlib.sha1(json.dumps(e.get("reference_path")).encode()).hexdigest(),
                    "scene_id": e["scene_id"],
                    "trajectory_id": e["trajectory_id"],
                }
        del d
    ident = collections.Counter()
    ident_mismatch = []
    for eid, sv in s_eps.items():
        if eid not in raw_ep:
            continue
        rv = raw_ep[eid]
        ident["n_compared"] += 1
        for k in ["instr_sha1", "start_sha1", "scene_id", "trajectory_id"]:
            if sv.get(k) == rv.get(k):
                ident[k + "_equal"] += 1
            else:
                ident_mismatch.append({"episode_id": eid, "field": k})
        if sv["has_labels"]:
            ident["n_with_labels"] += 1
            for k in ["actions_sha1", "goals_sha1", "ref_sha1"]:
                if sv.get(k) == rv.get(k):
                    ident[k + "_equal"] += 1
                else:
                    ident_mismatch.append({"episode_id": eid, "field": k})
        else:
            ident["n_without_labels"] += 1
    identity_check = {
        "n_compared": ident["n_compared"],
        "n_with_labels": ident["n_with_labels"],
        "n_without_labels_S_test": ident["n_without_labels"],
        "instruction_equal": ident["instr_sha1_equal"],
        "start_equal": ident["start_sha1_equal"],
        "scene_id_equal": ident["scene_id_equal"],
        "trajectory_id_equal": ident["trajectory_id_equal"],
        "reference_path_equal_labeled": ident["ref_sha1_equal"],
        "actions_equal_labeled": ident["actions_sha1_equal"],
        "goals_equal_labeled": ident["goals_sha1_equal"],
        "n_mismatches": len(ident_mismatch),
        "mismatches_sample": ident_mismatch[:20],
    }

    # compact split x S split 的 episode / trajectory 矩阵
    matrix = {cs: {ss: {"episodes": 0, "trajectories": 0} for ss in SPLITS + ["not_in_s"]}
              for cs in ["train", "val_seen", "val_unseen"]}
    for tid, v in compact.items():
        cs = v["split"]
        ss_set = set()
        for eid in v["episode_ids"]:
            ss = ep_s_split.get(eid, "not_in_s")
            matrix[cs][ss]["episodes"] += 1
            ss_set.add(ss)
        for ss in ss_set:
            matrix[cs][ss]["trajectories"] += 1

    # 每条 compact 轨迹的 episode 是否跨多个 S split
    traj_s_splits = {}
    traj_partial = []
    for tid, v in compact.items():
        ss = collections.Counter(ep_s_split.get(eid, "not_in_s") for eid in v["episode_ids"])
        traj_s_splits[tid] = dict(ss)
        real = {k for k in ss if k != "not_in_s"}
        if len(real) > 1:
            traj_partial.append({"trajectory_id": tid, "compact_split": v["split"],
                                 "s_split_counts": dict(ss)})

    # 轨迹级：完全落在某个 S split / 部分 / 不在 S
    traj_all_in_s = sum(1 for tid, v in compact.items()
                        if all(eid in s_eps for eid in v["episode_ids"]))
    traj_any_in_s = sum(1 for tid, v in compact.items()
                        if any(eid in s_eps for eid in v["episode_ids"]))
    traj_none_in_s = [tid for tid, v in compact.items()
                      if not any(eid in s_eps for eid in v["episode_ids"])]

    # 严格可归属：所有 episode 都在 S，且都在同一个 S split
    clean_episodes = collections.Counter()
    clean_trajs = collections.Counter()
    clean_by_compact_split = collections.defaultdict(lambda: collections.Counter())
    traj_partly_in_s = []      # 部分 episode 在 S
    for tid, v in compact.items():
        splits = [ep_s_split.get(eid, "not_in_s") for eid in v["episode_ids"]]
        real = {x for x in splits if x != "not_in_s"}
        if len(real) == 1 and all(x != "not_in_s" for x in splits):
            ss = next(iter(real))
            clean_episodes[ss] += len(splits)
            clean_trajs[ss] += 1
            clean_by_compact_split[v["split"]][ss] += 1
        elif real and len(real) >= 1 and any(x == "not_in_s" for x in splits):
            traj_partly_in_s.append({"trajectory_id": tid, "compact_split": v["split"],
                                     "s_split_counts": dict(collections.Counter(splits))})

    # S 场景覆盖
    compact_scenes = set(v["scene_id"] for v in compact.values())
    compact_scene_by_split = {sp: sorted({e["scene_id"] for e in m["splits"][sp]})
                              for sp in ["train", "val_seen", "val_unseen"]}
    s_usage = {}
    for sp in SPLITS:
        c_ep = sum(1 for eid in s_epids[sp] if eid in all_compact_epids)
        c_tid = sum(1 for tid in s_tids[sp] if tid in compact)
        s_usage[sp] = {
            "s_episodes_total": len(s_epids[sp]),
            "s_episodes_covered_by_compact": c_ep,
            "episode_coverage_frac": round(c_ep / len(s_epids[sp]), 6) if s_epids[sp] else None,
            "s_trajectories_total": len(s_tids[sp]),
            "s_trajectories_covered_by_compact": c_tid,
            "trajectory_coverage_frac": round(c_tid / len(s_tids[sp]), 6) if s_tids[sp] else None,
            "scenes": sorted(s_scenes[sp]),
        }

    # 明确泄漏风险：compact 的某 split 是否包含 S 其他 split 的 episode
    leakage = {}
    for cs in ["train", "val_seen", "val_unseen"]:
        leakage[cs] = {}
        for ss in SPLITS + ["not_in_s"]:
            leakage[cs][ss] = matrix[cs][ss]["episodes"]

    out = {
        "schema": "geoecpt.s_variant_overlap.v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "s_source": SDIR,
        "s_stats": s_stats,
        "s_scene_union": sorted(s_scene_union),
        "s_n_scenes": len(s_scene_union),
        "s_scenes_by_split": {sp: sorted(v) for sp, v in s_scenes.items()},
        "s_internal_overlap": s_internal,
        "s_n_traj_spanning_multiple_splits": len(s_multi_split_traj),
        "s_traj_spanning_multiple_splits": s_multi_split_traj,
        "compact": {
            "n_traj": len(compact),
            "n_episodes": len(all_compact_epids),
            "episodes_by_s_split": dict(ct),
            "n_episodes_not_in_s": len(ep_not_in_s),
            "episodes_not_in_s_sample": ep_not_in_s[:20],
            "n_traj_all_episodes_in_s": traj_all_in_s,
            "n_traj_any_episode_in_s": traj_any_in_s,
            "n_traj_no_episode_in_s": len(traj_none_in_s),
            "traj_no_episode_in_s_sample": traj_none_in_s[:20],
            "n_traj_spanning_multiple_s_splits": len(traj_partial),
            "traj_spanning_multiple_s_splits": traj_partial,
            "n_traj_partly_in_s": len(traj_partly_in_s),
            "traj_partly_in_s_sample": traj_partly_in_s[:20],
            "clean_s_assignment": {
                "definition": "所有 episode 都在 S 且同属一个 S split；可无泄漏地归入该 split",
                "episodes_by_s_split": dict(clean_episodes),
                "trajectories_by_s_split": dict(clean_trajs),
                "clean_traj_counts_by_compact_split": {k: dict(v) for k, v in clean_by_compact_split.items()},
            },
            "scenes_all": sorted(compact_scenes),
            "scenes_by_compact_split": compact_scene_by_split,
            "scenes_outside_s": sorted(compact_scenes - s_scene_union),
            "n_scenes_outside_s": len(compact_scenes - s_scene_union),
            "scenes_s_but_missing_in_compact": sorted(s_scene_union - compact_scenes),
        },
        "s_vs_raw_identity_for_compact_episodes": identity_check,
        "compact_x_s_matrix_episodes": {cs: {ss: matrix[cs][ss]["episodes"] for ss in SPLITS + ["not_in_s"]}
                                        for cs in ["train", "val_seen", "val_unseen"]},
        "compact_x_s_matrix_trajectories": {cs: {ss: matrix[cs][ss]["trajectories"] for ss in SPLITS + ["not_in_s"]}
                                            for cs in ["train", "val_seen", "val_unseen"]},
        "s_coverage_by_compact": s_usage,
        "leakage_compact_split_contains_s_episodes": leakage,
        "wall_s": round(time.time() - t0, 2),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
