#!/usr/bin/env python3
"""Read-only instruction audit: extract real instruction text + counts from raw indexes.

Datasets
  A. SAGE-3D VLN raw train JSONs (5 scene dirs under pubdata/sage3d/vln).
     SAGE test_* files are sealed: only os.stat() is used, never opened.
  B. t5-640 collect_train/collect_val (90 episodes, one instruction each).
  C. AerialVLN train/val_seen/val_unseen; test.json is sealed (stat only).
  D. Wanderland 2 downloaded scene episodes.json (text stats only).
  E. t5-full-1155 train/val: check for instruction fields; test untouched.

Tokenizer definitions (replicated, not imported, so the script has no project deps):
  project_token_re: proto/direct_vln.py:46 `re.compile(r"[a-z0-9]+")`, applied to text.lower()
  whitespace:       text.split()
  chars:            len(text)

Outputs JSON with denominators, missing/empty values, duplicate rates and anomaly indexes.
No file is modified; only --out is written.

Usage:
  python3 -I extract_instruction_stats.py --out ./instruction_stats.json
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import statistics
from datetime import datetime, timezone

DATA = "/root/rivermind-data/uav_rgb"
SAGE_ROOT = os.path.join(DATA, "pubdata/sage3d/vln")
T5_640 = os.path.join(DATA, "t5-640-batch-20261204-0205")
T5_FULL = os.path.join(DATA, "t5-full-1155")
AERIAL = os.path.join(DATA, "downloads/AerialVLN")
WANDER = os.path.join(DATA, "downloads/wanderland")

TOKEN_RE = re.compile(r"[a-z0-9]+")
SENT_SPLIT = re.compile(r"[.!?]+")
MANIP_RE = re.compile(
    r"\b(pick|place|put|bring|transfer|hold|adjust|arrange|relocate|drop|carry|grab|collect)\b"
    r"|\btake(?!\s+off)\b|\bmove\s+(?:the|this|that|it|one|an?)\b",
    re.I,
)
NAV_RE = re.compile(r"\b(go|goes|going|head|navigate|fly|walk|travel|approach|reach|enter|proceed|turn|veer|ascend|descend|rise|land|stop)\b", re.I)
STOP_RE = re.compile(r"\b(stop|land|halt)\b", re.I)
LANDMARK_RE = re.compile(
    r"\b(building|house|roof|street|road|lake|pool|tree|car|sign|store|storefront|window|door|bridge|field|court|sidewalk|wall|painting|shelf|shelves|stand|cabinet|light|downlight|pillow|ornament|book|box|rack)\b",
    re.I,
)
VERTICAL_RE = re.compile(r"\b(take off|lift off|rise|ascend|descend|dive|climb|height|altitude)\b", re.I)


def utc_now():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def toks(text):
    return TOKEN_RE.findall(str(text).lower())


def wwords(text):
    return str(text).split()


def norm_text(text):
    return " ".join(toks(text))


def lens(values):
    v = sorted(values)
    if not v:
        return {"n": 0}
    n = len(v)

    def pct(p):
        idx = min(n - 1, max(0, int(round((n - 1) * p / 100.0))))
        return v[idx]

    return {
        "n": n,
        "min": int(v[0]),
        "p10": int(pct(10)),
        "p50": int(pct(50)),
        "mean": round(sum(v) / n, 3),
        "p90": int(pct(90)),
        "p99": int(pct(99)),
        "max": int(v[-1]),
    }


def dup_stats(texts):
    n = len(texts)
    exact = collections.Counter(texts)
    norm = collections.Counter(norm_text(t) for t in texts)
    exact_dup_rows = n - len(exact)
    norm_dup_rows = n - len(norm)
    return {
        "instructions": n,
        "unique_exact": len(exact),
        "exact_dup_rows": exact_dup_rows,
        "exact_dup_rate": round(exact_dup_rows / n, 6) if n else None,
        "unique_normalized": len(norm),
        "normalized_dup_rows": norm_dup_rows,
        "normalized_dup_rate": round(norm_dup_rows / n, 6) if n else None,
        "texts_repeated_gt1": sum(1 for c in exact.values() if c > 1),
        "top_exact": [{"text": t, "count": c} for t, c in exact.most_common(8)],
        "top_normalized": [{"text": t, "count": c} for t, c in norm.most_common(8)],
    }


def instr_language(texts):
    tok = [len(toks(t)) for t in texts]
    ww = [len(wwords(t)) for t in texts]
    ch = [len(str(t)) for t in texts]
    over32 = [i for i, n in enumerate(tok) if n > 32]
    lost = sum(max(0, n - 32) for n in tok)
    return {
        "token_methods": {
            "project_token_re": "proto/direct_vln.py:46 [a-z0-9]+ on text.lower()",
            "whitespace_words": "str.split()",
            "chars": "len(str)",
        },
        "project_tokens": lens(tok),
        "whitespace_words": lens(ww),
        "chars": lens(ch),
        "over_max_len_32": {
            "count": len(over32),
            "rate": round(len(over32) / len(texts), 6) if texts else None,
            "tokens_lost_total": lost,
            "max_tokens": max(tok) if tok else None,
        },
        "empty_or_whitespace": sum(1 for t in texts if not str(t).strip()),
    }


def keywords(texts):
    def c(pattern):
        return sum(1 for t in texts if pattern.search(str(t)))

    n = len(texts)
    out = {
        "manipulation_verb": c(MANIP_RE),
        "navigation_verb": c(NAV_RE),
        "explicit_stop_or_land": c(STOP_RE),
        "landmark_noun": c(LANDMARK_RE),
        "vertical_takeoff_or_height": c(VERTICAL_RE),
    }
    out["manipulation_only_no_nav"] = sum(
        1 for t in texts if MANIP_RE.search(str(t)) and not NAV_RE.search(str(t))
    )
    out["rates"] = {k: (round(v / n, 6) if n else None) for k, v in out.items() if k != "rates"}
    return out


def sentence_units(texts):
    units = []
    for t in texts:
        parts = [p.strip() for p in SENT_SPLIT.split(str(t)) if p.strip()]
        units.extend(parts)
    c = collections.Counter(units)
    n = len(units)
    dup = n - len(c)
    return {
        "sentence_units": n,
        "unique_exact": len(c),
        "dup_rows": dup,
        "dup_rate": round(dup / n, 6) if n else None,
        "top": [{"text": t, "count": v} for t, v in c.most_common(5)],
    }


# ---------------------------------------------------------------- SAGE raw
def load_sage_train():
    files = sorted(glob.glob(os.path.join(SAGE_ROOT, "*", "train", "*.json")))
    records = []
    per_scene = {}
    schema_notes = []
    for path in files:
        sid = path.split(os.sep)[-3]
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        scenes = doc.get("scenes") or []
        schema_notes.append({
            "file": path,
            "top_keys": list(doc)[:8],
            "scenes": len(scenes),
            "scene_keys": list(scenes[0]) if scenes else [],
        })
        for si, sc in enumerate(scenes):
            samples = sc.get("samples") or []
            scene_name = sc.get("scene_name") or sc.get("scene_id") or sid
            rows = per_scene.setdefault(str(scene_name), {
                "directory": sid,
                "trajectories": 0,
                "instructions": 0,
                "points": 0,
                "types": collections.Counter(),
                "instruction_counts": [],
                "split_labels": collections.Counter(),
            })
            for smp in samples:
                tid = str(smp.get("trajectory_id"))
                pts = smp.get("points") or []
                ins = smp.get("instructions") or []
                rows["trajectories"] += 1
                rows["points"] += len(pts)
                rows["instruction_counts"].append(len(ins))
                for k, item in enumerate(ins):
                    text = item.get("generated_instruction")
                    records.append({
                        "scene": str(scene_name),
                        "directory": sid,
                        "split": "train",
                        "trajectory_id": tid,
                        "instruction_index": k,
                        "instruction_type": item.get("instruction_type"),
                        "start": item.get("start"),
                        "end": item.get("end"),
                        "text": text,
                        "n_points": len(pts),
                        "source_file": path,
                        "source_line": None,
                    })
                    rows["instructions"] += 1
                    rows["types"][item.get("instruction_type")] += 1
    return records, per_scene, files, schema_notes


def sage_stats(records, per_scene, files, schema_notes):
    texts = [r["text"] for r in records]
    types = collections.Counter(r["instruction_type"] for r in records)
    starts = collections.Counter(r["start"] for r in records)
    ends = collections.Counter(r["end"] for r in records)
    ins_per_traj = collections.Counter((r["scene"], r["trajectory_id"]) for r in records)
    per_scene_out = {}
    for scene, row in sorted(per_scene.items()):
        per_scene_out[scene] = {
            "directory": row["directory"],
            "trajectories": row["trajectories"],
            "instructions": row["instructions"],
            "points": row["points"],
            "types": dict(row["types"].most_common()),
            "instructions_per_trajectory": lens(row["instruction_counts"]),
        }
    same_start_end = collections.Counter((r["scene"], r["start"], r["end"]) for r in records)
    empty = [r for r in records if not str(r["text"] or "").strip()]
    over32 = [r for r in records if len(toks(r["text"] or "")) > 32]
    return {
        "kind": "SAGE-3D VLN raw instruction index (train split only)",
        "files": files,
        "schema_notes": schema_notes,
        "scenes": len(per_scene),
        "trajectories": sum(v["trajectories"] for v in per_scene.values()),
        "instructions": len(records),
        "task_count_definition": "trajectory x instruction = one task",
        "points_or_frames": sum(v["points"] for v in per_scene.values()),
        "points_note": "SAGE points at 0.05 m spacing; no RGB frames in these JSONs",
        "per_scene": per_scene_out,
        "instruction_types": dict(types.most_common()),
        "trajectories_with_gt1_instruction": sum(1 for n in ins_per_traj.values() if n > 1),
        "instructions_per_trajectory_denominator": len(ins_per_traj),
        "instructions_per_trajectory": lens(list(ins_per_traj.values())),
        "unique_start_objects": len([k for k in starts if k is not None]),
        "unique_goal_objects": len([k for k in ends if k is not None]),
        "missing_start": sum(1 for r in records if r["start"] is None),
        "missing_goal": sum(1 for r in records if r["end"] is None),
        "same_start_end_instruction_rows": sum(1 for r in records if r["start"] == r["end"]),
        "same_start_end_pairs": sum(1 for (s, a, b) in same_start_end if a == b),
        "top_start": starts.most_common(10),
        "top_goal": ends.most_common(10),
        "language": instr_language(texts),
        "duplicates": dup_stats(texts),
        "sentences": sentence_units(texts),
        "keywords": keywords(texts),
        "empty_examples": [{"scene": r["scene"], "trajectory_id": r["trajectory_id"],
                            "instruction_index": r["instruction_index"]} for r in empty[:10]],
        "over32_count": len(over32),
        "over32_examples": [{"scene": r["scene"], "trajectory_id": r["trajectory_id"],
                             "instruction_index": r["instruction_index"],
                             "type": r["instruction_type"], "tokens": len(toks(r["text"])),
                             "text": r["text"]} for r in over32[:8]],
    }


def sage_test_sealed():
    files = sorted(glob.glob(os.path.join(SAGE_ROOT, "*", "test_*", "*.json")))
    out = []
    for p in files:
        st = os.stat(p)  # stat only; never open
        out.append({
            "path": p,
            "split_dir": p.split(os.sep)[-2],
            "bytes": st.st_size,
            "sealed": True,
            "content_read": False,
        })
    return {"files": out, "count": len(out), "bytes": sum(x["bytes"] for x in out)}


# ---------------------------------------------------------------- collect 90
def scan_collect():
    rows = []
    for split in ("collect_train", "collect_val"):
        root = os.path.join(T5_640, split)
        for ep in sorted(glob.glob(os.path.join(root, "*", "*"))):
            mp = os.path.join(ep, "episode_manifest.json")
            if not os.path.isfile(mp):
                continue
            with open(mp, encoding="utf-8") as f:
                man = json.load(f)
            vln = man.get("vln") or {}
            actions = []
            with open(os.path.join(ep, "actions.jsonl"), encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        actions.append(json.loads(line))
            stops = [r for r in actions if r.get("stop_requested")]
            rows.append({
                "dataset_split": split,
                "scene": man.get("scene", {}).get("name") if isinstance(man.get("scene"), dict) else man.get("scene"),
                "episode_id": man.get("episode_id"),
                "key": vln.get("key"),
                "route_name": vln.get("route_name"),
                "instruction_index": vln.get("instruction_index"),
                "route_index": vln.get("route_index"),
                "type": vln.get("type"),
                "text": vln.get("text"),
                "start_object": vln.get("start_object"),
                "goal_object": vln.get("goal_object"),
                "split_in_source": vln.get("split"),
                "num_steps": man.get("num_steps"),
                "num_actions": len(actions),
                "stop_positive": len(stops),
                "terminal_reason": man.get("terminal_reason"),
                "path": ep,
                "stop_radius": man.get("stop_radius"),
                "waypoint": man.get("waypoint"),
                "manifest": man,
                "actions": actions,
            })
    return rows


def collect_stats(rows, raw_records):
    texts = [r["text"] for r in rows]
    train = [r for r in rows if r["dataset_split"] == "collect_train"]
    val = [r for r in rows if r["dataset_split"] == "collect_val"]
    by_scene = collections.Counter(r["scene"] for r in rows)
    by_type = collections.Counter(r["type"] for r in rows)
    uniq_traj = {(r["scene"], r["route_name"]) for r in rows}
    # exact match to SAGE raw key
    raw_lookup = {}
    for rec in raw_records:
        raw_lookup[(rec["scene"], rec["trajectory_id"], rec["instruction_index"])] = rec
    match, mismatch, missing = [], [], []
    parent_ins = collections.Counter()
    for r in rows:
        scene = str(r["scene"]).split("sage3d_", 1)[-1]
        tid = str(r["route_name"]).split("_", 1)[1] if r["route_name"] and "_" in r["route_name"] else None
        key = (scene, tid, r["instruction_index"])
        rec = raw_lookup.get(key)
        if rec is None:
            missing.append({"key": r["key"], "lookup": list(key)})
        elif rec["text"] == r["text"]:
            match.append(r["key"])
        else:
            mismatch.append({"key": r["key"], "collect": r["text"], "raw": rec["text"]})
        # parent instruction pool for this trajectory
        parent_ins[(scene, tid)] += 1
    parent_total = 0
    for (scene, tid), _ in parent_ins.items():
        n = sum(1 for rec in raw_records if rec["scene"] == scene and rec["trajectory_id"] == str(tid))
        parent_total += n
    # used trajectories that have multiple raw instructions
    used_traj_parent_counts = {}
    for (scene, tid) in sorted(parent_ins):
        n = sum(1 for rec in raw_records if rec["scene"] == scene and rec["trajectory_id"] == str(tid))
        used_traj_parent_counts[f"{scene}/{tid}"] = n
    over32 = [r for r in rows if len(toks(r["text"])) > 32]
    return {
        "kind": "t5-640 SAGE-3D rerender, collect_train + collect_val",
        "root": T5_640,
        "episodes": len(rows),
        "episodes_by_split": {"collect_train": len(train), "collect_val": len(val)},
        "frames": sum(int(r["num_actions"]) for r in rows),
        "frames_by_split": {
            "collect_train": sum(int(r["num_actions"]) for r in train),
            "collect_val": sum(int(r["num_actions"]) for r in val),
        },
        "tasks": len(rows),
        "task_count_definition": "one episode = one route x one instruction",
        "trajectories": len(uniq_traj),
        "unique_instruction_keys": len({r["key"] for r in rows}),
        "per_scene_episodes": dict(by_scene.most_common()),
        "instruction_types": dict(by_type.most_common()),
        "stop_positive": sum(r["stop_positive"] for r in rows),
        "stop_positive_by_split": {
            "collect_train": sum(r["stop_positive"] for r in train),
            "collect_val": sum(r["stop_positive"] for r in val),
        },
        "terminal_reason_counts": dict(collections.Counter(r["terminal_reason"] for r in rows)),
        "unique_start_objects": len({r["start_object"] for r in rows if r["start_object"]}),
        "unique_goal_objects": len({r["goal_object"] for r in rows if r["goal_object"]}),
        "missing_start": sum(1 for r in rows if not r["start_object"]),
        "missing_goal": sum(1 for r in rows if not r["goal_object"]),
        "language": instr_language(texts),
        "duplicates": dup_stats(texts),
        "sentences": sentence_units(texts),
        "keywords": keywords(texts),
        "raw_sage_text_match": {
            "denominator": len(rows),
            "match": len(match),
            "mismatch": len(mismatch),
            "missing_raw_key": len(missing),
            "mismatch_examples": mismatch[:5],
            "missing_examples": missing[:5],
        },
        "parent_instruction_pool_for_used_trajectories": parent_total,
        "unused_parent_instructions_for_used_trajectories": parent_total - len(rows),
        "used_trajectories_with_multiple_raw_instructions": sum(1 for n in used_traj_parent_counts.values() if n > 1),
        "used_trajectory_parent_instruction_counts": lens(list(used_traj_parent_counts.values())),
        "over32_count": len(over32),
        "over32_examples": [{"key": r["key"], "type": r["type"], "tokens": len(toks(r["text"])), "text": r["text"]} for r in over32[:8]],
        "episode_rows": [{
            "dataset_split": r["dataset_split"], "scene": r["scene"], "key": r["key"],
            "route_name": r["route_name"], "instruction_index": r["instruction_index"],
            "type": r["type"], "goal_object": r["goal_object"], "text": r["text"],
            "num_actions": r["num_actions"], "stop_positive": r["stop_positive"],
            "terminal_reason": r["terminal_reason"], "path": r["path"],
        } for r in rows],
    }


# ---------------------------------------------------------------- AerialVLN
def load_aerial():
    out = {}
    sealed = {}
    for split in ("train", "val_seen", "val_unseen"):
        path = os.path.join(AERIAL, split + ".json")
        with open(path, encoding="utf-8") as f:
            eps = json.load(f)["episodes"]
        out[split] = eps
    test = os.path.join(AERIAL, "test.json")
    st = os.stat(test)
    sealed["test.json"] = {"path": test, "bytes": st.st_size, "sealed": True, "content_read": False}
    return out, sealed


def aerial_stats(eps_by_split, sealed):
    all_rows = []
    per_split = {}
    for split, eps in eps_by_split.items():
        texts = [e["instruction"]["instruction_text"] for e in eps]
        all_rows.extend((split, e, t) for e, t in zip(eps, texts))
        ref_pts = [len(e.get("reference_path") or []) for e in eps]
        act = [len(e.get("actions") or []) for e in eps]
        goals = [len(e.get("goals") or []) for e in eps]
        per_split[split] = {
            "episodes": len(eps),
            "unique_episode_id": len({e["episode_id"] for e in eps}),
            "unique_trajectory_id": len({e["trajectory_id"] for e in eps}),
            "unique_scenes": len({e["scene_id"] for e in eps}),
            "instructions": len(texts),
            "language": instr_language(texts),
            "duplicates": dup_stats(texts),
            "sentences": sentence_units(texts),
            "keywords": keywords(texts),
            "goals_per_episode": dict(collections.Counter(goals).most_common()),
            "missing_goal": sum(1 for g in goals if g == 0),
            "reference_path_points": lens(ref_pts),
            "action_steps": lens(act),
            "goal_object_field": 0,
            "start_object_field": 0,
            "object_labels_note": "AerialVLN episodes have goal positions only; no start/goal object names",
            "scene_distribution_top10": collections.Counter(e["scene_id"] for e in eps).most_common(10),
        }
    texts = [t for _, _, t in all_rows]
    return {
        "kind": "AerialVLN ICCV 2023 annotations (HF mirror LeonMiao/AerialVLN rev 07e42576)",
        "source_paths": {
            "train": os.path.join(AERIAL, "train.json"),
            "val_seen": os.path.join(AERIAL, "val_seen.json"),
            "val_unseen": os.path.join(AERIAL, "val_unseen.json"),
        },
        "sealed_test": sealed,
        "episodes": len(all_rows),
        "trajectories": len({(s, e["trajectory_id"]) for s, e, _ in all_rows}),
        "tasks": len(all_rows),
        "task_count_definition": "one episode = one instruction + one goal",
        "instructions": len(texts),
        "frames_local": 0,
        "frames_note": "No RGB frames in annotation JSON; 25 Unreal simulator envs downloaded separately, not rendered in this audit",
        "reference_path_points_total": sum(len(e.get("reference_path") or []) for _, e, _ in all_rows),
        "per_split": per_split,
        "instruction_types_keyword_coverage": keywords(texts),
        "language": instr_language(texts),
        "duplicates": dup_stats(texts),
        "sentences": sentence_units(texts),
        "missing_instruction": sum(1 for t in texts if not str(t).strip()),
        "over32_count": sum(1 for t in texts if len(toks(t)) > 32),
        "over32_rate": round(sum(1 for t in texts if len(toks(t)) > 32) / len(texts), 6),
        "over32_examples": [{"split": s, "episode_id": e["episode_id"], "tokens": len(toks(t)), "text": t}
                            for s, e, t in all_rows if len(toks(t)) > 32][:5],
        "long_text_anomalies": {
            "over_256_tokens": sum(1 for t in texts if len(toks(t)) > 256),
            "over_512_tokens": sum(1 for t in texts if len(toks(t)) > 512),
            "over_1000_chars": sum(1 for t in texts if len(t) > 1000),
            "short_under_5_tokens": sum(1 for t in texts if len(toks(t)) < 5),
            "denominator": len(texts),
        },
        "instruction_keys": [tuple(e["instruction"].keys()) for _, e, _ in all_rows[:1]],
    }


# ---------------------------------------------------------------- Wanderland
def wander_stats():
    scene_dirs = sorted([d for d in glob.glob(os.path.join(WANDER, "*")) if os.path.isdir(d) and
                         os.path.isfile(os.path.join(d, "episodes.json"))])
    rows = []
    per_scene = {}
    for d in scene_dirs:
        path = os.path.join(d, "episodes.json")
        with open(path, encoding="utf-8") as f:
            eps = json.load(f)["episodes"]
        texts = [e["instruction"] for e in eps]
        per_scene[os.path.basename(d)] = {
            "episodes": len(eps),
            "instructions": len(texts),
            "unique_texts": len(set(texts)),
            "geodesic_distance_m": lens([e.get("geodesic_distance", 0) for e in eps]),
            "reference_path_points": lens([len(e.get("reference_path") or []) for e in eps]),
            "gt_locations": lens([len(e.get("gt_locations") or []) for e in eps]),
            "gt_steps": lens([e.get("gt_steps") or 0 for e in eps]),
            "language": instr_language(texts),
            "duplicates": dup_stats(texts),
            "keywords": keywords(texts),
        }
        rows.extend((os.path.basename(d), e, t) for e, t in zip(eps, texts))
    texts = [t for _, _, t in rows]
    return {
        "kind": "Wanderland raw episodes.json (2 of 335 scenes downloaded)",
        "scene_dirs": scene_dirs,
        "episodes": len(rows),
        "instructions": len(texts),
        "tasks": len(rows),
        "frames_local": 0,
        "frames_note": "raw episodes.json has reference_path/gt_locations only; no RGB frames",
        "per_scene": per_scene,
        "language": instr_language(texts),
        "duplicates": dup_stats(texts),
        "sentences": sentence_units(texts),
        "keywords": keywords(texts),
        "missing_instruction": sum(1 for t in texts if not str(t).strip()),
        "over32_count": sum(1 for t in texts if len(toks(t)) > 32),
        "over32_rate": round(sum(1 for t in texts if len(toks(t)) > 32) / len(texts), 6),
        "goal_object_field": 0,
        "start_object_field": 0,
        "object_labels_note": "goals are xyz positions; instruction is free text; no object label field",
    }


# ---------------------------------------------------------------- t5-full
def t5_full_stats():
    out = {}
    for split in ("train", "val"):
        eps = sorted([d for d in glob.glob(os.path.join(T5_FULL, split, "*")) if os.path.isdir(d)])
        n_steps = 0
        n_vln = 0
        n_text = 0
        files = collections.Counter()
        for d in eps:
            mp = os.path.join(d, "episode_manifest.json")
            if not os.path.isfile(mp):
                continue
            with open(mp, encoding="utf-8") as f:
                man = json.load(f)
            n_steps += int(man.get("num_steps") or 0)
            if man.get("vln") is not None:
                n_vln += 1
            if isinstance(man.get("vln"), dict) and str(man["vln"].get("text") or "").strip():
                n_text += 1
            for name in ("actions.jsonl", "oracle.jsonl", "scene.json", "episode_manifest.json"):
                if os.path.isfile(os.path.join(d, name)):
                    files[name] += 1
        out[split] = {
            "episodes": len(eps),
            "steps_frames_referenced": n_steps,
            "png_on_disk": 0,
            "episodes_with_vln_field": n_vln,
            "episodes_with_nonempty_text": n_text,
            "files": dict(files),
        }
    test_dirs = [d for d in glob.glob(os.path.join(T5_FULL, "test", "*")) if os.path.isdir(d)]
    return {
        "kind": "t5-full-1155 procedural Gazebo label corpus (instruction-free)",
        "root": T5_FULL,
        "splits": out,
        "train_val_episodes": out["train"]["episodes"] + out["val"]["episodes"],
        "train_val_steps": out["train"]["steps_frames_referenced"] + out["val"]["steps_frames_referenced"],
        "instructions": 0,
        "missing_instruction_rate": 1.0,
        "sealed_test": {"path": os.path.join(T5_FULL, "test"), "episodes_on_disk": len(test_dirs),
                        "content_read": False},
        "note": "episode_manifest has no vln/instruction field; actions reference rgb_XXXXX.png but PNG count is 0",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "instruction_stats.json"))
    args = ap.parse_args()

    sage_records, sage_scenes, sage_files, sage_schema = load_sage_train()
    sage = sage_stats(sage_records, sage_scenes, sage_files, sage_schema)
    sage["sealed_test"] = sage_test_sealed()

    collect_rows = scan_collect()
    collect = collect_stats(collect_rows, sage_records)

    aerial_eps, aerial_sealed = load_aerial()
    aerial = aerial_stats(aerial_eps, aerial_sealed)

    wander = wander_stats()
    t5full = t5_full_stats()

    train_used = collect["episodes_by_split"]["collect_train"]
    val_select = collect["episodes_by_split"]["collect_val"]
    cross = {
        "sage_raw_instructions": sage["instructions"],
        "sage_raw_trajectories": sage["trajectories"],
        "collect_instructions": collect["episodes"],
        "collect_train_instructions_used_by_v1_v2": train_used,
        "collect_val_instructions_used_for_model_selection_only": val_select,
        "v1_v2_training_use_fraction_of_collect": round(train_used / collect["episodes"], 6),
        "v1_v2_training_use_fraction_of_sage_raw": round(train_used / sage["instructions"], 8),
        "unused_sage_raw_instructions": sage["instructions"] - train_used,
        "collect_train_fraction_of_90": round(train_used / 90, 6),
        "val_fraction_of_90": round(val_select / 90, 6),
        "note": "v1/v2 trainer (proto/train_direct_vln.py:53-54) defaults to t5-640 collect_train 75 / collect_val 15; val is used for early stopping/model selection, not gradient updates",
    }

    anomalies = {
        "empty_or_missing_instructions": {
            "t5_full_train_val_missing": t5full["train_val_episodes"],
            "t5_full_denominator": t5full["train_val_episodes"],
            "collect_90_empty": collect["language"]["empty_or_whitespace"],
            "collect_denominator": collect["episodes"],
            "sage_raw_empty": len(sage["empty_examples"]),
            "sage_denominator": sage["instructions"],
            "aerial_empty": aerial["missing_instruction"],
            "aerial_denominator": aerial["instructions"],
            "wanderland_empty": wander["missing_instruction"],
            "wanderland_denominator": wander["instructions"],
        },
        "over32_tokens": {
            "project_limit": 32,
            "collect_count": collect["over32_count"],
            "collect_denominator": collect["episodes"],
            "sage_count": sage["over32_count"],
            "sage_denominator": sage["instructions"],
            "aerial_count": aerial["over32_count"],
            "aerial_denominator": aerial["instructions"],
            "wanderland_count": wander["over32_count"],
            "wanderland_denominator": wander["instructions"],
        },
        "duplicate_rates": {
            "collect_exact": collect["duplicates"]["exact_dup_rate"],
            "collect_normalized": collect["duplicates"]["normalized_dup_rate"],
            "sage_exact": sage["duplicates"]["exact_dup_rate"],
            "sage_normalized": sage["duplicates"]["normalized_dup_rate"],
            "aerial_exact": aerial["duplicates"]["exact_dup_rate"],
            "aerial_normalized": aerial["duplicates"]["normalized_dup_rate"],
            "wanderland_exact": wander["duplicates"]["exact_dup_rate"],
            "wanderland_normalized": wander["duplicates"]["normalized_dup_rate"],
        },
        "text_target_mismatch_flags": {
            "collect_manipulation_only_no_nav": collect["keywords"]["manipulation_only_no_nav"],
            "collect_denominator": collect["episodes"],
            "sage_manipulation_verb": sage["keywords"]["manipulation_verb"],
            "sage_manipulation_only_no_nav": sage["keywords"]["manipulation_only_no_nav"],
            "sage_denominator": sage["instructions"],
            "collect_explicit_stop_or_land": collect["keywords"]["explicit_stop_or_land"],
            "collect_stop_positives": collect["stop_positive"],
            "note": "A manipulation-only sentence still has a spatial endpoint (goal_object); the mismatch is task feasibility, not necessarily a wrong endpoint",
        },
    }

    payload = {
        "schema": "alvln.instruction_audit.v1",
        "generated_at": utc_now(),
        "scope": {
            "sage_raw_train": "pubdata/sage3d/vln/*/train/*.json (5 files, 5 scenes)",
            "sage_sealed_test": "pubdata/sage3d/vln/*/test_*/*.json (5 files; stat only)",
            "collect": "t5-640-batch-20261204-0205/collect_{train,val} (90 episodes)",
            "aerialvln": "downloads/AerialVLN/{train,val_seen,val_unseen}.json; test.json stat only",
            "wanderland": "downloads/wanderland/*/episodes.json (2 scenes)",
            "t5_full": "t5-full-1155/{train,val}; test not read",
        },
        "sage3d_raw_train": sage,
        "t5_640_collect": collect,
        "aerialvln": aerial,
        "wanderland": wander,
        "t5_full_1155": t5full,
        "cross_dataset_training_use": cross,
        "anomalies": anomalies,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(args.out)
    print(json.dumps({
        "sage_instructions": sage["instructions"],
        "sage_trajectories": sage["trajectories"],
        "collect_episodes": collect["episodes"],
        "collect_frames": collect["frames"],
        "aerial_episodes": aerial["episodes"],
        "wanderland_episodes": wander["episodes"],
        "t5full_train_val": t5full["train_val_episodes"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
