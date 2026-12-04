#!/usr/bin/env python3
"""Build labelled contact sheets of val episode end frames (read-only inputs)."""
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = "/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/collect_val"
OUT = "/root/claude-code-backup-20261028/audit-2026-12-04-alvln/work/stop/evidence"
THUMB = 256
PAD = 6
LABEL_H = 26


def font():
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    except OSError:
        return ImageFont.load_default()


def episode_frames(ep_dir):
    files = sorted(name for name in os.listdir(ep_dir)
                   if name.startswith("rgb_") and name.endswith(".png"))
    return [os.path.join(ep_dir, name) for name in files]


def make_sheet(items, path, cols=5):
    rows = len(items)
    row_h = THUMB + 2 * LABEL_H + PAD
    width = cols * (THUMB + PAD) + PAD
    height = rows * row_h + PAD
    sheet = Image.new("RGB", (width, height), (30, 30, 30))
    draw = ImageDraw.Draw(sheet)
    fnt = font()
    for row, item in enumerate(items):
        y = PAD + row * row_h
        title = item.get("title") or f'{item["key"]}  n={item["n"]}  terminal={item["terminal"]}'
        draw.text((PAD, y), title, fill=(255, 220, 120), font=fnt)
        y += LABEL_H
        for col, (frame_path, label) in enumerate(item["frames"]):
            x = PAD + col * (THUMB + PAD)
            with Image.open(frame_path) as image:
                image = image.convert("RGB").resize((THUMB, THUMB), Image.Resampling.BILINEAR)
            sheet.paste(image, (x, y))
            draw.text((x + 2, y + THUMB + 4), label, fill=(235, 235, 235), font=fnt)
    sheet.save(path)
    print(path, sheet.size)


def main():
    os.makedirs(OUT, exist_ok=True)
    episodes = []
    for scene in sorted(os.listdir(ROOT)):
        scene_dir = os.path.join(ROOT, scene)
        if not os.path.isdir(scene_dir):
            continue
        for route in sorted(os.listdir(scene_dir)):
            ep_dir = os.path.join(scene_dir, route)
            mf = os.path.join(ep_dir, "episode_manifest.json")
            if not os.path.isfile(mf):
                continue
            manifest = json.load(open(mf))
            frames = episode_frames(ep_dir)
            if not frames:
                continue
            n = len(frames)
            picks = [max(0, n - 5), max(0, n - 4), max(0, n - 3), max(0, n - 2), n - 1]
            episodes.append({
                "key": f"{scene}/{route}", "dir": ep_dir, "n": n,
                "terminal": manifest.get("terminal_reason"),
                "frames": [(frames[i], f"{os.path.basename(frames[i])}") for i in picks],
            })
    stops = [e for e in episodes if e["terminal"] == "agent_stop"]
    budget = [e for e in episodes if e["terminal"] != "agent_stop"]
    make_sheet(stops[:7], os.path.join(OUT, "val_stop_sheet_A.png"))
    make_sheet(stops[7:], os.path.join(OUT, "val_stop_sheet_B.png"))
    make_sheet(budget, os.path.join(OUT, "val_budget_sheet.png"))
    for e in episodes:
        print(e["key"], e["n"], e["terminal"], e["frames"][-1][0])


if __name__ == "__main__":
    main()
