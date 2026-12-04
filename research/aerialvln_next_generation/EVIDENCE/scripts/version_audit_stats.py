#!/usr/bin/env python3
"""Compute the quantitative evidence for AERIALVLN_VERSION_AUDIT.md.

Input: /tmp/aerialvln_audit/episode_cache.pkl produced by
       EVIDENCE/scripts/build_episode_cache.py
Output: EVIDENCE/json/version_audit.json

No test instruction text is emitted. Test statistics are aggregate only.
"""
import collections
import hashlib
import json
import pickle
import statistics
import sys
from pathlib import Path

CACHE = "/tmp/aerialvln_audit/episode_cache.pkl"
OUT = ("/root/rivermind-data/scratch_audit/nextgen/repo_next/research/"
       "aerialvln_next_generation/EVIDENCE/json/version_audit.json")

VERSIONS = ["AerialVLN", "AerialVLN-S", "AerialVLN-Verified",
            "AerialVLN-S-Verified"]
SPLITS = ["train", "val_seen", "val_unseen", "test"]


def load():
    with open(CACHE, "rb") as fh:
        return pickle.load(fh)


def short_hash(obj):
    return hashlib.sha1(repr(obj).encode("utf-8")).hexdigest()[:16]


def is_test(version, split):
    return split == "test"


def instr_stats(rows):
    if not rows:
        return {}
    lens = sorted(len(r["instr"].split()) for r in rows)
    chars = sorted(len(r["instr"]) for r in rows)
    counts = collections.Counter(r["instr"] for r in rows)
    dups = [(k, v) for k, v in counts.items() if v > 1]
    uniq = len(counts)
    return {
        "instructions": len(rows),
        "unique_instruction_texts": uniq,
        "duplicate_instruction_groups": len(dups),
        "duplicate_instruction_extra_episodes": len(rows) - uniq,
        "duplicate_instruction_lengths": sorted(
            {len(k) for k, _ in dups})[:10],
        "mean_words": round(sum(lens) / len(lens), 2),
        "median_words": lens[len(lens) // 2],
        "min_words": lens[0],
        "max_words": lens[-1],
        "mean_chars": round(sum(chars) / len(chars), 2),
        "min_chars": chars[0],
        "max_chars": chars[-1],
        "empty_instruction_count": sum(1 for c in chars if c == 0),
        "instructions_over_2000_chars": sum(1 for c in chars if c > 2000),
        "instructions_over_500_words": sum(1 for c in lens if c > 500),
    }


def action_stats(rows):
    vocab = collections.Counter()
    invalid_occ = 0
    invalid_eps = []
    empty = []
    stop_only = []
    last_nonstop = []
    nonstop_any = []
    for r in rows:
        acts = list(r["actions"])
        vocab.update(acts)
        bad = [a for a in acts if a not in range(8)]
        if bad:
            invalid_occ += len(bad)
            invalid_eps.append(r["episode_id"])
        if not acts:
            empty.append(r["episode_id"])
        else:
            if all(a == 0 for a in acts):
                stop_only.append(r["episode_id"])
            if acts[-1] != 0:
                last_nonstop.append(r["episode_id"])
            if any(a != 0 for a in acts):
                nonstop_any.append(r["episode_id"])
    return {
        "action_steps": sum(r["n_actions"] for r in rows),
        "action_vocab": {str(k): v for k, v in sorted(vocab.items())},
        "invalid_action_occurrences": invalid_occ,
        "invalid_action_episodes": len(invalid_eps),
        "invalid_action_examples": invalid_eps[:8],
        "empty_action_episodes": len(empty),
        "empty_action_examples": empty[:8],
        "stop_only_episodes": len(stop_only),
        "stop_only_examples": stop_only[:8],
        "last_action_not_stop_episodes": len(last_nonstop),
        "last_action_not_stop_examples": last_nonstop[:8],
        "episodes_with_nonstop_action": len(nonstop_any),
    }


def duplicate_stats(rows, is_test_row):
    ep_ids = [r["episode_id"] for r in rows]
    ep_dup = len(ep_ids) - len(set(ep_ids))
    dup_examples = [k for k, v in collections.Counter(ep_ids).items() if v > 1][:5]
    if is_test_row:
        sig = [(r["trajectory_id"], r["scene_id"], r["start"],
                r.get("instr_hash"), r.get("instr_len")) for r in rows]
    else:
        sig = [(r["trajectory_id"], r["scene_id"], r["start"], r["goal"],
                r["actions"], r["instr"]) for r in rows]
    sig_dup = len(sig) - len(set(sig))
    return {
        "duplicate_episode_ids_within_split": ep_dup,
        "duplicate_episode_id_examples": dup_examples,
        "duplicate_full_records_within_split": sig_dup,
    }


def path_stats(rows):
    def n(key):
        return len({key(r) for r in rows})

    rec = {
        "episodes": len(rows),
        "unique_episode_id": n(lambda r: r["episode_id"]),
        "unique_trajectory_id": n(lambda r: r["trajectory_id"]),
        "unique_scene_id": n(lambda r: r["scene_id"]),
        "unique_start": n(lambda r: r["start"]),
    }
    if rows and "path_key" in rows[0]:
        pkey = lambda r: tuple(round(float(x), 3) for x in r["path_key"])
        rec.update({
            "unique_start_goal_path": n(pkey),
            "unique_reference_path_hash": n(lambda r: r["ref_hash"]),
            "unique_scene_start_goal": n(lambda r: (r["scene_id"],) + pkey(r)),
            "episodes_per_path_mean": round(len(rows) / n(pkey), 3),
        })
    else:
        rec.update({
            "unique_start_goal_path": None,
            "unique_reference_path_hash": None,
            "unique_scene_start_goal": None,
            "episodes_per_path_mean": None,
        })
    return rec


def build_basic(cache):
    out = {}
    for ver in VERSIONS:
        out[ver] = {}
        for split in SPLITS:
            rows = cache[(ver, split)]
            test = is_test(ver, split)
            rec = {"episodes": len(rows)}
            rec.update(path_stats(rows))
            rec["scenes"] = sorted({r["scene_id"] for r in rows})
            if test:
                rec.update({
                    "action_fields_present": False,
                    "actions": "not released",
                    "goals": "not released",
                    "reference_path": "not released",
                    "instruction_chars_mean": round(
                        sum(r["instr_len"] for r in rows) / len(rows), 1)
                    if rows else None,
                    "instruction_chars_min": min(r["instr_len"] for r in rows)
                    if rows else None,
                    "instruction_chars_max": max(r["instr_len"] for r in rows)
                    if rows else None,
                    "empty_instruction_count": sum(
                        1 for r in rows if r["instr_len"] == 0),
                    "unique_instruction_hashes": len(
                        {r["instr_hash"] for r in rows}),
                })
            else:
                rec.update(action_stats(rows))
                rec.update(instr_stats(rows))
            rec.update(duplicate_stats(rows, test))
            out[ver][split] = rec
    return out


def scene_leakage(cache, basic):
    out = {}
    for ver in VERSIONS:
        scenes = {s: set(basic[ver][s]["scenes"]) for s in SPLITS}
        out[ver] = {
            "train_unique_scenes": len(scenes["train"]),
            "val_seen_unique_scenes": len(scenes["val_seen"]),
            "val_unseen_unique_scenes": len(scenes["val_unseen"]),
            "test_unique_scenes": len(scenes["test"]),
            "train_val_seen_shared": sorted(scenes["train"] & scenes["val_seen"]),
            "train_val_unseen_shared": sorted(scenes["train"] & scenes["val_unseen"]),
            "train_test_shared": sorted(scenes["train"] & scenes["test"]),
            "val_unseen_test_shared": sorted(scenes["val_unseen"] & scenes["test"]),
            "val_seen_subset_of_train": scenes["val_seen"] <= scenes["train"],
            "val_unseen_disjoint_from_train": not (scenes["train"] & scenes["val_unseen"]),
            "test_disjoint_from_train": not (scenes["train"] & scenes["test"]),
        }
    return out


def split_overlap(cache):
    out = {}
    for ver in VERSIONS:
        rec = {}
        for field in ["episode_id", "trajectory_id"]:
            sets = {s: {r[field] for r in cache[(ver, s)]} for s in SPLITS}
            for a, b in [("train", "val_seen"), ("train", "val_unseen"),
                         ("train", "test"), ("val_seen", "val_unseen"),
                         ("val_seen", "test"), ("val_unseen", "test")]:
                rec[f"{field}:{a}&{b}"] = len(sets[a] & sets[b])
        out[ver] = rec
    return out


def s_remap(cache):
    orig_split = {}
    for s in SPLITS:
        for r in cache[("AerialVLN", s)]:
            orig_split.setdefault(r["episode_id"], []).append(s)
    out = {"source_of_S_episode_by_original_split": {},
           "S_only_episode_ids": [],
           "S_ids_found_in_multiple_original_splits": [],
           "field_equality_on_shared_ids": {}}
    for s in SPLITS:
        mat = collections.Counter()
        only = []
        multi = []
        eq = collections.Counter()
        mism = collections.defaultdict(list)
        for r in cache[("AerialVLN-S", s)]:
            src = orig_split.get(r["episode_id"])
            if not src:
                only.append(r["episode_id"])
                mat["S-only"] += 1
                continue
            if len(src) > 1:
                multi.append(r["episode_id"])
            src_split = src[0]
            mat[src_split] += 1
            o = next(x for x in cache[("AerialVLN", src_split)]
                     if x["episode_id"] == r["episode_id"])
            checks = {
                "scene_id": o["scene_id"] == r["scene_id"],
                "trajectory_id": o["trajectory_id"] == r["trajectory_id"],
                "start": o["start"] == r["start"],
            }
            if "instr" in o and "instr" in r:
                checks["instruction"] = o["instr"] == r["instr"]
            else:
                oh = o.get("instr_hash") or short_hash(o.get("instr", ""))
                rh = r.get("instr_hash") or short_hash(r.get("instr", ""))
                checks["instruction_hash"] = oh == rh
            for field in ["actions", "goal", "ref_hash"]:
                if field in o and field in r:
                    checks[field] = o[field] == r[field]
            for k, ok in checks.items():
                if ok:
                    eq[k] += 1
                elif len(mism[k]) < 5:
                    mism[k].append(r["episode_id"])
        out["source_of_S_episode_by_original_split"][s] = dict(mat)
        out["S_only_episode_ids"].extend(only)
        out["S_ids_found_in_multiple_original_splits"].extend(multi)
        n_shared = sum(v for k, v in mat.items() if k != "S-only")
        out["field_equality_on_shared_ids"][s] = {
            "shared": n_shared,
            "equal": dict(eq),
            "mismatch_examples": dict(mism),
        }
    return out


def verified_diff(cache, base_version):
    """Compare a Verified version to its base version on shared episode ids."""
    out = {}
    for s in SPLITS:
        base = {r["episode_id"]: r for r in cache[(base_version, s)]}
        ver = {r["episode_id"]: r for r in cache[(base_version + "-Verified", s)]}
        kept = set(base) & set(ver)
        removed = set(base) - set(ver)
        added = set(ver) - set(base)
        rec = {"base_episodes": len(base), "verified_episodes": len(ver),
               "kept": len(kept), "removed": len(removed), "added": len(added),
               "removed_examples": sorted(removed)[:8],
               "added_examples": sorted(added)[:8]}
        if s == "test":
            out[s] = rec
            continue
        diffs = collections.Counter()
        ex = collections.defaultdict(list)
        for eid in kept:
            a, b = base[eid], ver[eid]
            checks = {
                "instruction_changed": a["instr"] != b["instr"],
                "actions_changed": a["actions"] != b["actions"],
                "action_length_changed": a["n_actions"] != b["n_actions"],
                "goal_changed": a["goal"] != b["goal"],
                "start_changed": a["start"] != b["start"],
                "scene_changed": a["scene_id"] != b["scene_id"],
                "trajectory_changed": a["trajectory_id"] != b["trajectory_id"],
                "reference_path_changed": a["ref_hash"] != b["ref_hash"],
            }
            for k, v in checks.items():
                if v:
                    diffs[k] += 1
                    if len(ex[k]) < 5:
                        ex[k].append(eid)
        rec["diff_counts"] = dict(diffs)
        rec["diff_examples"] = dict(ex)
        out[s] = rec
    return out


def anomaly_fix_summary(cache, basic):
    out = {}
    for ver in VERSIONS:
        rec = {}
        for s in SPLITS:
            if s == "test":
                continue
            b = basic[ver][s]
            rec[s] = {
                "invalid_action_episodes_before_after": b["invalid_action_episodes"],
                "empty_action_episodes": b["empty_action_episodes"],
                "stop_only_episodes": b["stop_only_episodes"],
                "last_action_not_stop_episodes": b["last_action_not_stop_episodes"],
            }
        out[ver] = rec
    return out


def path_overlap(cache):
    def pkey(r):
        return tuple(round(float(x), 3) for x in r["path_key"])
    out = {}
    for ver in VERSIONS:
        P = {s: {pkey(r) for r in cache[(ver, s)] if "path_key" in r}
             for s in ["train", "val_seen", "val_unseen"]}
        out[ver] = {
            "unique_paths": {s: len(P[s]) for s in P},
            "train_and_val_seen_shared_paths": len(P["train"] & P["val_seen"]),
            "train_and_val_unseen_shared_paths": len(P["train"] & P["val_unseen"]),
            "val_seen_and_val_unseen_shared_paths": len(
                P["val_seen"] & P["val_unseen"]),
        }
    return out


def episode_id_coverage(cache):
    ids = {}
    for ver in VERSIONS:
        ids[ver] = {r["episode_id"] for s in SPLITS for r in cache[(ver, s)]}
    pairs = [
        ("AerialVLN", "AerialVLN-S"),
        ("AerialVLN", "AerialVLN-Verified"),
        ("AerialVLN-S", "AerialVLN-S-Verified"),
        ("AerialVLN", "AerialVLN-S-Verified"),
        ("AerialVLN-Verified", "AerialVLN-S-Verified"),
    ]
    return {
        "union_sizes": {k: len(v) for k, v in ids.items()},
        "pairs": {
            f"{a}&{b}": {
                "shared": len(ids[a] & ids[b]),
                "only_a": len(ids[a] - ids[b]),
                "only_b": len(ids[b] - ids[a]),
            }
            for a, b in pairs
        },
    }


def paper_path_identity(cache, basic):
    paper = {
        "AerialVLN": {"train": 5460, "val_seen": 606, "val_unseen": 770,
                      "test": 1610},
        "AerialVLN-S": {"train": 3371, "val_seen": 111, "val_unseen": 177,
                        "test": 257},
    }
    out = {}
    for ver, splits in paper.items():
        out[ver] = {}
        for s, paths in splits.items():
            n = basic[ver][s]["episodes"]
            out[ver][s] = {
                "paper_paths": paths,
                "paper_paths_times_3": paths * 3,
                "local_instructions": n,
                "delta": n - paths * 3,
                "local_unique_start_goal": basic[ver][s].get(
                    "unique_start_goal_path"),
                "local_unique_trajectory_id": basic[ver][s][
                    "unique_trajectory_id"],
            }
    return out


def anomaly_details(cache):
    out = {}
    for ver in VERSIONS:
        out[ver] = {}
        for s in SPLITS:
            if s == "test":
                continue
            rows = cache[(ver, s)]
            inv = [r for r in rows if any(a not in range(8) for a in r["actions"])]
            stop = [r for r in rows if r["actions"] and all(a == 0 for a in r["actions"])]
            last = [r for r in rows if r["actions"] and r["actions"][-1] != 0]
            empty = [r for r in rows if not r["actions"]]
            spam = [r for r in rows if "heres been a lot of discussion"
                    in r["instr"].lower()]
            out[ver][s] = {
                "invalid_action_episode_ids": [r["episode_id"] for r in inv],
                "invalid_action_occurrences": sum(
                    sum(1 for a in r["actions"] if a not in range(8))
                    for r in inv),
                "stop_only_episode_ids": [r["episode_id"] for r in stop],
                "last_action_not_stop_ids": [r["episode_id"] for r in last],
                "empty_action_ids": [r["episode_id"] for r in empty],
                "offtopic_spam_instruction_ids": [r["episode_id"] for r in spam],
                "offtopic_spam_instruction_count": len(spam),
            }
    return out


def path_hypotheses(cache):
    """Try to reproduce the ICCV Table 3 path counts from released episodes."""
    paper = {
        "AerialVLN": {"train": 5460, "val_seen": 606, "val_unseen": 770,
                      "test": 1610},
        "AerialVLN-S": {"train": 3371, "val_seen": 111, "val_unseen": 177,
                        "test": 257},
    }
    out = {}
    for ver in ["AerialVLN", "AerialVLN-S"]:
        out[ver] = {}
        for s in ["train", "val_seen", "val_unseen"]:
            rows = cache[(ver, s)]
            pkey = lambda r: tuple(round(float(x), 3) for x in r["path_key"])
            groups = collections.defaultdict(list)
            for r in rows:
                groups[pkey(r)].append(r)
            def count(pred_rows):
                return len({pkey(r) for r in pred_rows})
            tries = {
                "paper_table3": paper[ver][s],
                "unique_start_goal": count(rows),
                "unique_reference_path": len({r["ref_hash"] for r in rows}),
                "unique_trajectory_id": len({r["trajectory_id"] for r in rows}),
                "unique_scene_start_goal": len(
                    {(r["scene_id"],) + pkey(r) for r in rows}),
                "unique_start": len({r["start"] for r in rows}),
                "paths_with_no_invalid_action": count(
                    [r for r in rows
                     if all(a in range(8) for a in r["actions"])]),
                "paths_with_len_ge_50": count(
                    [r for r in rows if r["n_actions"] >= 50]),
                "paths_with_len_ge_100": count(
                    [r for r in rows if r["n_actions"] >= 100]),
                "paths_with_three_instructions": sum(
                    1 for v in groups.values() if len(v) == 3),
                "paths_with_single_trajectory": sum(
                    1 for v in groups.values()
                    if len({r["trajectory_id"] for r in v}) == 1),
            }
            for g in [10, 20]:
                tries[f"start_goal_grid_{g}m"] = len(
                    {(tuple(round(x / g) * g for x in pkey(r)[:3]),
                      tuple(round(x / g) * g for x in pkey(r)[3:6]))
                     for r in rows})
            out[ver][s] = tries
    return out


def main():
    cache = load()
    basic = build_basic(cache)
    result = {
        "schema": "aerialvln.version_audit.v1",
        "generated_by": "EVIDENCE/scripts/version_audit_stats.py",
        "cache_source": CACHE,
        "basic": basic,
        "scene_leakage": scene_leakage(cache, basic),
        "split_overlap": split_overlap(cache),
        "s_remap": s_remap(cache),
        "verified_vs_base": {
            "AerialVLN-Verified": verified_diff(cache, "AerialVLN"),
            "AerialVLN-S-Verified": verified_diff(cache, "AerialVLN-S"),
        },
        "anomaly_fix_summary": anomaly_fix_summary(cache, basic),
        "anomaly_details": anomaly_details(cache),
        "path_hypotheses": path_hypotheses(cache),
        "paper_path_identity": paper_path_identity(cache, basic),
        "path_overlap": path_overlap(cache),
        "episode_id_coverage": episode_id_coverage(cache),
    }
    deep = Path(OUT).parent / "verified_deep_checks.json"
    if deep.exists():
        result["verified_deep_checks"] = json.load(open(deep, encoding="utf-8"))
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print(f"wrote {OUT}")
    # console digest
    for ver in VERSIONS:
        for s in SPLITS:
            b = basic[ver][s]
            print(ver, s, b["episodes"], b["unique_trajectory_id"],
                  b["unique_scene_id"],
                  b.get("unique_start_goal_path"),
                  b.get("action_steps", "-"))


if __name__ == "__main__":
    main()
