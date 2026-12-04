#!/usr/bin/env python3
"""Deep checks on AerialVLN-Verified / AerialVLN-S-Verified.

Writes EVIDENCE/json/verified_deep_checks.json. Test splits are not read.
"""
import collections
import json
import re
import statistics
from pathlib import Path

ORIG = "/root/rivermind-data/uav_rgb/downloads/AerialVLN"
VAR = "/root/rivermind-data/scratch_audit/nextgen/variants"
OUT = ("/root/rivermind-data/scratch_audit/nextgen/repo_next/research/"
       "aerialvln_next_generation/EVIDENCE/json/verified_deep_checks.json")

SPLITS = ["train", "val_seen", "val_unseen"]
CASES = {
    "AerialVLN-Verified": {
        "base": lambda s: f"{ORIG}/{s}.json",
        "verified": lambda s: f"{VAR}/AerialVLN-Verified_{s}.json",
    },
    "AerialVLN-S-Verified": {
        "base": lambda s: f"{VAR}/AerialVLN-S_{s}.json",
        "verified": lambda s: f"{VAR}/AerialVLN-S-Verified_{s}.json",
    },
}


def load_episodes(path):
    with open(path, "r", encoding="utf-8") as fh:
        return {e["episode_id"]: e for e in json.load(fh)["episodes"]}


def norm_text(s):
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def max_abs_diff(a, b):
    """Flatten two nested numeric lists and return max abs diff / lengths."""
    fa, fb = [], []

    def flat(x):
        if isinstance(x, list):
            for y in x:
                flat(y)
        else:
            fa.append(float(x))

    def flatb(x):
        if isinstance(x, list):
            for y in x:
                flatb(y)
        else:
            fb.append(float(x))

    flat(a)
    flatb(b)
    if len(fa) != len(fb):
        return None, len(fa), len(fb)
    return max((abs(x - y) for x, y in zip(fa, fb)), default=0.0), len(fa), len(fb)


def compare(version, split):
    base = load_episodes(CASES[version]["base"](split))
    ver = load_episodes(CASES[version]["verified"](split))
    kept = sorted(set(base) & set(ver))
    removed = sorted(set(base) - set(ver))
    rec = {
        "base": len(base), "verified": len(ver), "kept": len(kept),
        "removed": len(removed), "added": len(set(ver) - set(base)),
        "removed_episode_ids": removed[:20],
    }
    # Removed-episode anomaly profile (base labels only).
    prof = collections.Counter()
    for eid in removed:
        acts = base[eid]["actions"]
        prof["empty_actions"] += int(len(acts) == 0)
        prof["stop_only"] += int(bool(acts) and all(a == 0 for a in acts))
        prof["invalid_action_8_or_9"] += int(any(a not in range(8) for a in acts))
        prof["last_action_not_stop"] += int(bool(acts) and acts[-1] != 0)
    rec["removed_profile"] = dict(prof)

    goal_deltas = []
    goal_semantic = {"gt_1mm": 0, "gt_10cm": 0, "gt_1m": 0}
    ref_ep = {"same": 0, "gt_1e-6": 0, "gt_1e-3": 0, "gt_1e-2": 0,
              "gt_0.1": 0, "length_changed": 0}
    ref_delta_examples = []
    instr = collections.Counter()
    instr_examples = collections.defaultdict(list)
    act = collections.Counter()
    act_examples = collections.defaultdict(list)
    for eid in kept:
        a, b = base[eid], ver[eid]
        ga, gb = a["goals"][0]["position"], b["goals"][0]["position"]
        if len(ga) == 3 and len(gb) == 3:
            d = sum((float(x) - float(y)) ** 2 for x, y in zip(ga, gb)) ** 0.5
            goal_deltas.append(d)
            for k, t in [("gt_1mm", 1e-3), ("gt_10cm", 0.1), ("gt_1m", 1.0)]:
                if d > t:
                    goal_semantic[k] += 1
        d, na, nb = max_abs_diff(a.get("reference_path", []),
                                 b.get("reference_path", []))
        if d is None:
            ref_ep["length_changed"] += 1
        elif d == 0:
            ref_ep["same"] += 1
        else:
            ref_ep["gt_1e-6"] += 1
            if d > 1e-3:
                ref_ep["gt_1e-3"] += 1
            if d > 1e-2:
                ref_ep["gt_1e-2"] += 1
            if d > 0.1:
                ref_ep["gt_0.1"] += 1
                if len(ref_delta_examples) < 5:
                    ref_delta_examples.append({"episode_id": eid, "max_abs_diff": d})
        ta = a["instruction"]["instruction_text"]
        tb = b["instruction"]["instruction_text"]
        if ta == tb:
            instr["unchanged"] += 1
        else:
            instr["changed"] += 1
            if norm_text(ta) == norm_text(tb):
                instr["cosmetic_punct_case_space"] += 1
                if len(instr_examples["cosmetic"]) < 3:
                    instr_examples["cosmetic"].append([eid, ta, tb])
            else:
                instr["word_or_grammar_change"] += 1
                if len(instr_examples["substantive"]) < 3:
                    instr_examples["substantive"].append([eid, ta, tb])
            for pat, label in [
                ("youre", "youre_to_youre"), ("dont", "dont_apostrophe"),
                ("cant", "cant_apostrophe"), ("doesnt", "doesnt_apostrophe"),
                ("isnt", "isnt_apostrophe"), ("walk way", "walk_way_to_walkway"),
                (" alot ", "alot_to_a_lot"),
            ]:
                if pat in (" " + ta.lower() + " ") and pat not in (" " + tb.lower() + " "):
                    instr_examples.setdefault("patterns", [])
                    if len(instr_examples["patterns"]) < 10:
                        instr_examples["patterns"].append([eid, pat])
        aa, ab = a["actions"], b["actions"]
        if aa == ab:
            act["unchanged"] += 1
        else:
            act["changed"] += 1
            if aa[:1] == ab[:1]:
                act["first_action_same"] += 1
            if aa[-1:] == ab[-1:]:
                act["last_action_same"] += 1
            if aa[:1] == ab[:1] and aa[-1:] == ab[-1:]:
                act["first_and_last_same"] += 1
            if len(aa) != len(ab):
                act["length_changed"] += 1
            else:
                act["same_length"] += 1
            if any(x not in range(8) for x in aa):
                act["base_had_invalid_8_or_9"] += 1
            if any(x not in range(8) for x in ab):
                act["verified_has_invalid_8_or_9"] += 1
            if len(act_examples["changed"]) < 5:
                act_examples["changed"].append([eid, aa[:20], ab[:20]])
    rec["goal_delta"] = {
        "n": len(goal_deltas),
        "median": statistics.median(goal_deltas) if goal_deltas else None,
        "max": max(goal_deltas) if goal_deltas else None,
        **goal_semantic,
    }
    rec["reference_path_episode_classification"] = ref_ep
    rec["reference_path_substantive_examples"] = ref_delta_examples
    rec["instruction_changes"] = dict(instr)
    rec["instruction_examples"] = {k: v for k, v in instr_examples.items()}
    rec["action_changes"] = dict(act)
    rec["action_examples"] = {k: v for k, v in act_examples.items()}
    return rec


def main():
    out = {"schema": "aerialvln.verified_deep_checks.v1"}
    for version in CASES:
        out[version] = {s: compare(version, s) for s in SPLITS}
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print(f"wrote {OUT}")
    for version in out:
        if version == "schema":
            continue
        for s, r in out[version].items():
            print(version, s, r["removed_profile"], r["goal_delta"],
                  r["reference_path_episode_classification"],
                  r["instruction_changes"], r["action_changes"])


if __name__ == "__main__":
    main()
