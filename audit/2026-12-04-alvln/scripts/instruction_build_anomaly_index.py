#!/usr/bin/env python3
"""Build anomaly_index.json + prefix_stats.json from raw indexes and the stats JSON.

Read-only. No test file is opened. All counts carry denominators.
"""
import collections
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = "/root/rivermind-data/uav_rgb"
STATS = os.path.join(HERE, "instruction_stats.json")
VIS = os.path.join(HERE, "INSTRUCTION_SAMPLES/stop13_visibility.json")
TOK = re.compile(r"[a-z0-9]+")
MANIP = re.compile(r"\b(pick|place|put|bring|transfer|hold|adjust|arrange|relocate|drop|carry|grab|collect)\b"
                   r"|\btake(?!\s+off)\b|\bmove\s+(?:the|this|that|it|one|an?)\b", re.I)
NAV = re.compile(r"\b(go|goes|going|head|navigate|fly|walk|travel|approach|reach|enter|proceed|turn|veer|ascend|descend|rise|land|stop)\b", re.I)


def toks(t):
    return TOK.findall(str(t).lower())


def main():
    with open(STATS, encoding="utf-8") as f:
        st = json.load(f)
    with open(VIS, encoding="utf-8") as f:
        vis = json.load(f)
    out = {"schema": "alvln.instruction_anomalies.v1", "datasets": {}, "sealed": {}}

    # SAGE duplicates: re-read raw train only to attach keys
    sage_rows = []
    for p in sorted(glob.glob(os.path.join(DATA, "pubdata/sage3d/vln/*/train/*.json"))):
        with open(p, encoding="utf-8") as f:
            doc = json.load(f)
        for sc in doc.get("scenes", []):
            scene = str(sc.get("scene_name") or sc.get("scene_id"))
            for smp in sc.get("samples", []):
                for k, ins in enumerate(smp.get("instructions") or []):
                    sage_rows.append((scene, str(smp.get("trajectory_id")), k, ins.get("generated_instruction")))
    c = collections.Counter(r[3] for r in sage_rows)
    dup = []
    for text, n in c.items():
        if n > 1:
            keys = [{"scene": r[0], "trajectory_id": r[1], "instruction_index": r[2]}
                    for r in sage_rows if r[3] == text]
            dup.append({"text": text, "count": n, "keys": keys})
    out["datasets"]["sage3d_raw_train"] = {
        "denominator_instructions": len(sage_rows),
        "exact_duplicate_rows": sum(x["count"] - 1 for x in dup),
        "exact_duplicate_texts": len(dup),
        "duplicates": dup,
        "manipulation_only_no_nav": sum(1 for r in sage_rows if MANIP.search(r[3]) and not NAV.search(r[3])),
        "explicit_stop_or_land": sum(1 for r in sage_rows if re.search(r"\b(stop|land|halt)\b", r[3], re.I)),
    }

    # AerialVLN train anomalies (val splits have no essay contamination)
    with open(os.path.join(DATA, "downloads/AerialVLN/train.json"), encoding="utf-8") as f:
        aerial = json.load(f)["episodes"]
    essays, shorts = [], []
    for e in aerial:
        t = e["instruction"]["instruction_text"]
        n = len(toks(t))
        if "birthday" in t.lower() and "drone" in t.lower():
            essays.append({"episode_id": e["episode_id"], "trajectory_id": e["trajectory_id"],
                           "tokens": n, "chars": len(t)})
        if n <= 8:
            shorts.append({"episode_id": e["episode_id"], "tokens": n, "text": t})
    out["datasets"]["aerialvln_train"] = {
        "denominator_episodes": len(aerial),
        "essay_like": {"count": len(essays), "episodes": essays},
        "short_under_9_tokens": {"count": len(shorts), "episodes": shorts},
        "over_32_tokens": st["aerialvln"]["per_split"]["train"]["language"]["over_max_len_32"]["count"],
        "over_1000_chars": sum(1 for e in aerial if len(e["instruction"]["instruction_text"]) > 1000),
    }

    # collect 90 text/target mismatch + stop
    rows = st["t5_640_collect"]["episode_rows"]
    manip_only = [r["key"] for r in rows if MANIP.search(r["text"]) and not NAV.search(r["text"])]
    explicit_stop = [r["key"] for r in rows if re.search(r"\b(stop|land|halt)\b", r["text"], re.I)]
    out["datasets"]["t5_640_collect"] = {
        "denominator_episodes": len(rows),
        "manipulation_only_no_nav": {"count": len(manip_only), "keys": manip_only},
        "explicit_stop_or_land": {"count": len(explicit_stop), "keys": explicit_stop},
        "stop_positive": st["t5_640_collect"]["stop_positive"],
        "over_32_tokens": st["t5_640_collect"]["over32_count"],
        "empty": st["t5_640_collect"]["language"]["empty_or_whitespace"],
    }

    # STOP visibility anomaly split
    outside, edge, center = [], [], []
    for r in vis["positives"]:
        n = r["nearest_same_type"]
        item = {"episode_key": r["episode_key"], "goal_object": r["goal_object"],
                "goal_type": r["goal_type_normalized"], "fraction_inside": n["fraction_inside"],
                "center_in_fov": n["center_in_fov"], "n_same_type_candidates": r["n_same_type_candidates"]}
        if not n["any_inside"]:
            outside.append(item)
        elif not n["center_in_fov"]:
            edge.append(item)
        else:
            center.append(item)
    out["datasets"]["stop13_val"] = {
        "denominator": len(vis["positives"]),
        "outside_fov": {"count": len(outside), "items": outside},
        "edge_only_center_out": {"count": len(edge), "items": edge},
        "center_in_fov": {"count": len(center), "items": center},
    }

    out["datasets"]["t5_full_1155_train_val"] = {
        "denominator_episodes": st["t5_full_1155"]["train_val_episodes"],
        "missing_instruction": st["t5_full_1155"]["train_val_episodes"],
        "png_on_disk": 0,
        "steps_referenced": st["t5_full_1155"]["train_val_steps"],
    }
    out["datasets"]["wanderland"] = {
        "denominator_episodes": st["wanderland"]["episodes"],
        "over_32_tokens": st["wanderland"]["over32_count"],
        "empty": st["wanderland"]["missing_instruction"],
    }
    out["sealed"] = {
        "sage_test": st["sage3d_raw_train"]["sealed_test"],
        "aerialvln_test": st["aerialvln"]["sealed_test"]["test.json"],
        "t5_full_test": st["t5_full_1155"]["sealed_test"],
        "policy": "not opened; only path/size/directory count recorded",
    }
    with open(os.path.join(HERE, "anomaly_index.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # prefix repetition
    prefix = {}
    for name, texts in (
        ("sage3d_raw_train", [r[3] for r in sage_rows]),
        ("collect_90", [r["text"] for r in rows]),
        ("aerialvln_all", [e["instruction"]["instruction_text"] for split in ("train", "val_seen", "val_unseen")
                           for e in json.load(open(os.path.join(DATA, "downloads/AerialVLN", split + ".json"),
                                                   encoding="utf-8"))["episodes"]]),
        ("wanderland_36", [e["instruction"] for d in glob.glob(os.path.join(DATA, "downloads/wanderland/*/episodes.json"))
                           for e in json.load(open(d, encoding="utf-8"))["episodes"]]),
    ):
        entry = {}
        for n in (4, 6, 8):
            c = collections.Counter(" ".join(toks(t)[:n]) for t in texts)
            rep = sum(v for v in c.values() if v > 1)
            entry[f"first_{n}_tokens"] = {
                "distinct": len(c),
                "rows_in_repeated_prefix": rep,
                "rate": round(rep / len(texts), 6),
                "top": [{"prefix": k, "count": v} for k, v in c.most_common(5)],
            }
        prefix[name] = {"denominator": len(texts), **entry}
    with open(os.path.join(HERE, "prefix_stats.json"), "w", encoding="utf-8") as f:
        json.dump({"method": "prefix of tokenized text (project _TOKEN_RE); rows sharing a prefix with >=1 other row",
                   "datasets": prefix}, f, ensure_ascii=False, indent=2)
    print("wrote anomaly_index.json, prefix_stats.json")
    print(json.dumps(out["datasets"]["stop13_val"], ensure_ascii=False, indent=1)[:800])


if __name__ == "__main__":
    main()
