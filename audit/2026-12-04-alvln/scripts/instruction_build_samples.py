#!/usr/bin/env python3
"""Build real-text instruction sample index + small contact sheets for time-ordered visual checks.

Only reads raw data; writes small derived PNGs and JSON/Markdown under work/instruction/INSTRUCTION_SAMPLES.
Does not copy source frames/datasets.
"""
from __future__ import annotations

import glob
import json
import os
from datetime import datetime, timezone

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "INSTRUCTION_SAMPLES")
FRAMES = os.path.join(OUT, "frames")
DATA = "/root/rivermind-data/uav_rgb"
T5_640 = os.path.join(DATA, "t5-640-batch-20261204-0205")
STATS = os.path.join(HERE, "instruction_stats.json")
VIS = os.path.join(OUT, "stop13_visibility.json")
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

ACTION = {0: "SAFE", 1: "FWD", 2: "LEFT", 3: "RIGHT"}

# 10 SAGE trajectories: 2 per SAGE instruction_type.
SAGE_PICKS = [
    ("sage3d_839992/tr_10/12", "Attribute-based", "STOP positive; uniquely designed wall surface"),
    ("sage3d_839992/tr_13/0", "Add_Causality", "STOP positive; adjust lighting / wall painting"),
    ("sage3d_839992/tr_3/3", "Add_Causality", "ceiling downlights; manipulation wording"),
    ("sage3d_841012/tr_7/2", "Add_Causality", "wardrobe; fold/put clothes"),
    ("sage3d_839992/tr_18/6", "Attribute-based", "wall art with vivid elements"),
    ("sage3d_839992/tr_14/15", "Attribute-based", "book to wall-mounted artwork zone"),
    ("sage3d_839992/tr_4/16", "Area-based", "showroom display area with stands"),
    ("sage3d_841012/tr_26/9", "Area-based", "Bedroom 2 to washroom area"),
    ("sage3d_839992/tr_15/8", "Relative_Relationship", "painting furthest along perimeter wall"),
    ("sage3d_839992/tr_19/11", "Relative_Relationship", "nearest ceiling light above"),
    ("sage3d_840139/tr_21/6", "Scenario_Driven", "body pillow to e-reader location"),
    ("sage3d_841012/tr_18/5", "Scenario_Driven", "living room lights for family gathering"),
]


def font(size):
    return ImageFont.truetype(FONT_PATH, size)


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_episode(path):
    with open(os.path.join(path, "episode_manifest.json"), encoding="utf-8") as f:
        man = json.load(f)
    with open(os.path.join(path, "actions.jsonl"), encoding="utf-8") as f:
        actions = [json.loads(line) for line in f if line.strip()]
    return man, actions


def frame_pose(row, man):
    p = row.get("pose_before") or {}
    wp = man.get("waypoint") or {}
    try:
        dist = ((float(p["x"]) - float(wp["x"])) ** 2 + (float(p["y"]) - float(wp["y"])) ** 2) ** 0.5
    except Exception:
        dist = None
    return dist


def pick_indices(n, k=5):
    if n <= k:
        return list(range(n))
    return sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)})


def make_row(ep_path, sample):
    man, actions = load_episode(ep_path)
    idxs = pick_indices(len(actions))
    tile_w, tile_h, cap_h = 240, 240, 58
    canvas = Image.new("RGB", (tile_w * len(idxs), tile_h + cap_h + 28), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 4), f"{sample['key']}  type={sample['type']}  n={len(actions)}", fill="black", font=font(14))
    for j, i in enumerate(idxs):
        row = actions[i]
        img = Image.open(os.path.join(ep_path, row["frame"])).convert("RGB")
        img = img.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        x = j * tile_w
        canvas.paste(img, (x, 26))
        d = frame_pose(row, man)
        stop = " STOP" if row.get("stop_requested") else ""
        cap1 = f"step {i} act={ACTION.get(int(row.get('action_expert', -1)), '?')}{stop}"
        cap2 = f"goal_xy={d:.2f}m" if d is not None else ""
        draw.text((x + 4, 26 + tile_h + 2), cap1, fill="black", font=font(13))
        draw.text((x + 4, 26 + tile_h + 18), cap2, fill="black", font=font(13))
        draw.text((x + 4, 26 + tile_h + 34), f"goal={sample['goal_object']}", fill="black", font=font(11))
    out = os.path.join(FRAMES, sample["sample_id"] + ".png")
    canvas.save(out)
    return out, idxs


def make_stop_grid():
    with open(VIS, encoding="utf-8") as f:
        vis = json.load(f)
    rows = vis["positives"]
    cols, tile_w, tile_h, cap_h = 4, 250, 250, 74
    nrow = (len(rows) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tile_w, nrow * (tile_h + cap_h) + 24), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 3), "13 val STOP positives: last frame (rgb at final stop step)", fill="black", font=font(15))
    for k, r in enumerate(rows):
        ep = r["episode_path"]
        frame = os.path.join(ep, r["stop_frame"])
        img = Image.open(frame).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        cx = (k % cols) * tile_w
        cy = 24 + (k // cols) * (tile_h + cap_h)
        canvas.paste(img, (cx, cy))
        n = r.get("nearest_same_type") or {}
        fov = "FOV" if n.get("any_inside") else "OUT"
        ctr = "C" if n.get("center_in_fov") else "-"
        line1 = f"{r['episode_key']} {fov}/{ctr}"
        line2 = f"{r['goal_object']} ({r['instruction_type']})"
        line3 = f"step {r['stop_step']} pix={n.get('center_pixel_if_in_fov')}"
        draw.text((cx + 3, cy + tile_h + 2), line1, fill="black", font=font(11))
        draw.text((cx + 3, cy + tile_h + 16), line2, fill="black", font=font(10))
        draw.text((cx + 3, cy + tile_h + 30), line3, fill="black", font=font(10))
        draw.text((cx + 3, cy + tile_h + 44), r["instruction_text"][:42], fill="black", font=font(9))
        draw.text((cx + 3, cy + tile_h + 56), r["instruction_text"][42:84], fill="black", font=font(9))
    out = os.path.join(FRAMES, "stop13_final_frames.png")
    canvas.save(out)
    return out


def text_only_samples():
    out = []
    # 2 AerialVLN per coarse type: short explicit, typical long landmark-rich.
    aerial = []
    for split in ("train", "val_unseen"):
        path = os.path.join(DATA, "downloads/AerialVLN", split + ".json")
        with open(path, encoding="utf-8") as f:
            eps = json.load(f)["episodes"]
        # pick one <= 40 tokens and one 100-140 tokens
        short = next(e for e in eps if 8 <= len(e["instruction"]["instruction_text"].split()) <= 40)
        long = next(e for e in eps if 100 <= len(e["instruction"]["instruction_text"].split()) <= 140)
        for tag, e in (("short", short), ("long", long)):
            aerial.append({
                "sample_id": f"aerialvln_{split}_{tag}",
                "dataset": "AerialVLN",
                "split": split,
                "key": e["episode_id"],
                "trajectory_id": e["trajectory_id"],
                "scene_id": e["scene_id"],
                "type": "aerial_navigation_" + tag,
                "text": e["instruction"]["instruction_text"],
                "start_object": None,
                "goal_object": None,
                "goal_position": e["goals"][0]["position"],
                "reference_path_points": len(e.get("reference_path") or []),
                "action_steps": len(e.get("actions") or []),
                "episode_path": path,
                "visual_check": "not rendered; annotation-only JSON",
            })
    # 2 Wanderland episodes
    wpath = os.path.join(DATA, "downloads/wanderland/1MlUucugRAnrx86cpUuQt8fUtxFMddxju/episodes.json")
    with open(wpath, encoding="utf-8") as f:
        weps = json.load(f)["episodes"]
    for e in (weps[0], weps[3]):
        out.append({
            "sample_id": f"wanderland_{e['episode_id']}",
            "dataset": "Wanderland",
            "split": "raw_episode",
            "key": str(e["episode_id"]),
            "trajectory_id": None,
            "scene_id": e["scene_id"],
            "type": "street_landmark_long",
            "text": e["instruction"],
            "start_object": "START",
            "goal_object": None,
            "goal_position": e["goals"][0]["position"],
            "reference_path_points": len(e.get("reference_path") or []),
            "action_steps": e.get("gt_steps"),
            "episode_path": wpath,
            "visual_check": "not rendered from raw source in this audit; eval rollouts exist but are policy-dependent",
        })
    return aerial + out


def main():
    os.makedirs(FRAMES, exist_ok=True)
    with open(STATS, encoding="utf-8") as f:
        stats = json.load(f)
    rows = {(r["key"]): r for r in stats["t5_640_collect"]["episode_rows"]}
    samples = []
    for key, typ, note in SAGE_PICKS:
        r = rows[key]
        ep_path = r["path"]
        sample = {
            "sample_id": "sage_" + key.replace("sage3d_", "").replace("/", "_"),
            "dataset": "SAGE-3D / t5-640 collect",
            "split": r["dataset_split"],
            "key": key,
            "trajectory_id": key.split("/")[1],
            "instruction_index": r["instruction_index"],
            "type": typ,
            "text": r["text"],
            "goal_object": r["goal_object"],
            "episode_path": ep_path,
            "visual_check": "5-frame contact sheet, time ordered",
            "note": note,
        }
        sheet, idxs = make_row(ep_path, sample)
        sample["contact_sheet"] = sheet
        sample["frame_indices"] = idxs
        sample["n_steps"] = r["num_actions"]
        sample["stop_positive"] = r["stop_positive"]
        sample["terminal_reason"] = r["terminal_reason"]
        samples.append(sample)
    stop_sheet = make_stop_grid()
    samples.extend(text_only_samples())
    payload = {
        "schema": "alvln.instruction_samples.v1",
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "note": "Real instruction text and source paths only; contact sheets are small derived visual evidence, no source frames copied.",
        "sage_samples": len(SAGE_PICKS),
        "stop13_grid": stop_sheet,
        "samples": samples,
    }
    write_json(os.path.join(OUT, "samples_index.json"), payload)
    # Markdown with verbatim text
    lines = ["# INSTRUCTION_SAMPLES — real text + trajectory index", "",
             "All text below is copied verbatim from the raw index. Contact sheets are derived from source PNGs.",
             "", f"## 10 SAGE trajectories (2 per instruction type)", ""]
    for s in samples:
        if s["dataset"].startswith("SAGE"):
            lines += [f"### {s['sample_id']}", "",
                      f"- key: `{s['key']}`",
                      f"- split: `{s['split']}`; type: `{s['type']}`; steps: {s['n_steps']}; STOP positive: {s['stop_positive']}",
                      f"- goal_object: `{s['goal_object']}`",
                      f"- episode: `{s['episode_path']}`",
                      f"- contact sheet: `{s['contact_sheet']}`",
                      f"- frames checked: {s['frame_indices']}",
                      "", f"> {s['text']}", ""]
    lines += ["## Text-only samples", ""]
    for s in samples:
        if not s["dataset"].startswith("SAGE"):
            lines += [f"### {s['sample_id']}", "",
                      f"- dataset/split: `{s['dataset']}` / `{s['split']}`",
                      f"- key: `{s['key']}`; scene: `{s['scene_id']}`",
                      f"- source: `{s['episode_path']}`",
                      f"- reference_path points: {s['reference_path_points']}; action steps: {s['action_steps']}",
                      f"- visual check: {s['visual_check']}",
                      "", f"> {s['text']}", ""]
    with open(os.path.join(OUT, "samples.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(json.dumps({"samples": len(samples), "sheets": len(glob.glob(os.path.join(FRAMES, '*.png')))},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
