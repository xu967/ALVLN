#!/usr/bin/env python3
"""Independent geometric check: is the SAGE goal object inside the 60x60 deg camera FOV
at the final STOP step of each collect_val STOP positive?

Inputs are raw artifacts only:
  - t5-640 collect_val episode_manifest.json (vln.goal_object, waypoint, camera)
  - actions.jsonl final stop row (pose_before, yaw_before)
  - InteriorGS labels.json (world-frame bbox corners)
  - episode scene.json nav_to_world (nav -> world; here 180 deg z rotation)

Method (independent of ../STATISTICS/stop_goal_visibility.json):
  world -> nav = R^-1 * world (R = nav_to_world)
  sample a 5x5x5 grid over the axis-aligned bbox in world/nav z
  horizontal angle = atan2(dy, dx) - yaw; vertical = atan2(dz, hypot(dx,dy))
  camera FOV = +/-30 deg horizontal and +/-30 deg vertical, pitch 0, near 0.2 m
  report all same-type candidates, not only the nearest, so identity ambiguity is visible.

Read-only. Writes one JSON under --out.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

DATA = "/root/rivermind-data/uav_rgb"
VAL = os.path.join(DATA, "t5-640-batch-20261204-0205/collect_val")
LABELS = os.path.join(DATA, "pubdata/sage3d/interiorgs_labels/0107_839992/labels.json")
HALF_FOV_DEG = 30.0


def norm_type(name):
    s = str(name or "").strip().lower()
    s = s.rsplit("_", 1)[0] if "_" in s and s.rsplit("_", 1)[1].isdigit() else s
    s = s.replace("_", " ")
    s = " ".join(s.split())
    if s.endswith("s") and s[:-1] in {"downlight", "display stand", "track light", "decorative painting"}:
        s = s[:-1]
    return s


def nav_point(world, nav_to_world):
    # R is 4x4 nav->world; for this dataset R = diag(-1,-1,1,1)
    r = nav_to_world
    # inverse of a z-180 rotation equals itself
    x = r[0][0] * world[0] + r[1][0] * world[1] + r[2][0] * world[2]
    y = r[0][1] * world[0] + r[1][1] * world[1] + r[2][1] * world[2]
    z = r[0][2] * world[0] + r[1][2] * world[1] + r[2][2] * world[2]
    return (x, y, z)


def frustum(bbox_world, pose, yaw_deg, nav_to_world, width, height):
    pts = [nav_point(p, nav_to_world) for p in bbox_world]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    inside = 0
    total = 0
    for i in range(5):
        for j in range(5):
            for k in range(5):
                p = (min(xs) + (max(xs) - min(xs)) * i / 4.0,
                     min(ys) + (max(ys) - min(ys)) * j / 4.0,
                     min(zs) + (max(zs) - min(zs)) * k / 4.0)
                dx = p[0] - pose[0]
                dy = p[1] - pose[1]
                dz = p[2] - pose[2]
                horiz = math.hypot(dx, dy)
                if horiz < 1e-9:
                    continue
                rel = math.degrees(math.atan2(dy, dx) - math.radians(yaw_deg))
                rel = (rel + 180.0) % 360.0 - 180.0
                elev = math.degrees(math.atan2(dz, horiz))
                total += 1
                if abs(rel) <= HALF_FOV_DEG and abs(elev) <= HALF_FOV_DEG and horiz >= 0.2:
                    inside += 1
    center = ((min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0, (min(zs) + max(zs)) / 2.0)
    dx = center[0] - pose[0]
    dy = center[1] - pose[1]
    dz = center[2] - pose[2]
    horiz = math.hypot(dx, dy)
    rel = (math.degrees(math.atan2(dy, dx) - math.radians(yaw_deg)) + 180.0) % 360.0 - 180.0
    elev = math.degrees(math.atan2(dz, horiz)) if horiz > 1e-9 else 0.0
    in_center = abs(rel) <= HALF_FOV_DEG and abs(elev) <= HALF_FOV_DEG and horiz >= 0.2
    px = (math.tan(math.radians(rel)) / math.tan(math.radians(HALF_FOV_DEG)) + 1.0) * 0.5 * width
    py = (1.0 - math.tan(math.radians(elev)) / math.tan(math.radians(HALF_FOV_DEG))) * 0.5 * height
    return {
        "fraction_inside": round(inside / total, 4) if total else None,
        "any_inside": inside > 0,
        "sample_points": total,
        "center_nav": [round(v, 4) for v in center],
        "center_rel_bearing_deg": round(rel, 2),
        "center_elevation_deg": round(elev, 2),
        "center_in_fov": in_center,
        "center_pixel_if_in_fov": [round(px, 1), round(py, 1)] if in_center else None,
        "bbox_nav_xyz_min": [round(min(xs), 3), round(min(ys), 3), round(min(zs), 3)],
        "bbox_nav_xyz_max": [round(max(xs), 3), round(max(ys), 3), round(max(zs), 3)],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                   "INSTRUCTION_SAMPLES/stop13_visibility.json"))
    args = ap.parse_args()
    with open(LABELS, encoding="utf-8") as f:
        labels = json.load(f)
    rows = []
    for ep in sorted(glob.glob(os.path.join(VAL, "*", "*"))):
        mp = os.path.join(ep, "episode_manifest.json")
        if not os.path.isfile(mp):
            continue
        with open(mp, encoding="utf-8") as f:
            man = json.load(f)
        vln = man.get("vln") or {}
        route_name, instr_idx = os.path.basename(ep).rsplit("_", 1)
        instr_idx = int(instr_idx)
        with open(os.path.join(ep, "actions.jsonl"), encoding="utf-8") as f:
            actions = [json.loads(line) for line in f if line.strip()]
        stops = [r for r in actions if r.get("stop_requested")]
        if not stops:
            continue
        row = stops[-1]
        with open(os.path.join(ep, "scene.json"), encoding="utf-8") as f:
            scene = json.load(f)
        cam = man.get("camera") or {}
        pose = row.get("pose_before") or {}
        pose_xyz = (float(pose.get("x")), float(pose.get("y")), float(pose.get("z")))
        yaw = float(row.get("yaw_before"))
        goal_type = norm_type(vln.get("goal_object"))
        candidates = [x for x in labels if norm_type(x.get("label")) == goal_type]
        if not candidates:
            # try simple singular/plural normalization
            alt = goal_type[:-1] if goal_type.endswith("s") else goal_type + "s"
            candidates = [x for x in labels if norm_type(x.get("label")) in (goal_type, alt)]
        waypoint = man.get("waypoint") or {}
        cand_out = []
        for c in candidates:
            bbox = [(float(p["x"]), float(p["y"]), float(p["z"])) for p in c["bounding_box"]]
            fv = frustum(bbox, pose_xyz, yaw, scene["nav_to_world"], cam.get("width", 640), cam.get("height", 640))
            ctr = fv["center_nav"]
            dist_xy = math.hypot(float(waypoint["x"]) - ctr[0], float(waypoint["y"]) - ctr[1])
            dist_3d = math.dist((float(waypoint["x"]), float(waypoint["y"]), float(waypoint["z"])), ctr)
            cand_out.append({
                "ins_id": str(c.get("ins_id")),
                "label": c.get("label"),
                "waypoint_to_center_xy_m": round(dist_xy, 4),
                "waypoint_to_center_3d_m": round(dist_3d, 4),
                **fv,
            })
        cand_out.sort(key=lambda x: x["waypoint_to_center_xy_m"])
        nearest = cand_out[0] if cand_out else None
        rows.append({
            "episode_key": f"{man.get('scene', {}).get('name')}/{route_name}/{instr_idx}",
            "episode_path": ep,
            "goal_object": vln.get("goal_object"),
            "goal_type_normalized": goal_type,
            "instruction_type": vln.get("type"),
            "instruction_text": vln.get("text"),
            "stop_step": row.get("step"),
            "stop_frame": row.get("frame"),
            "pose_before_nav": {"x": pose_xyz[0], "y": pose_xyz[1], "z": pose_xyz[2]},
            "yaw_before_deg": yaw,
            "goal_waypoint_nav": waypoint,
            "n_same_type_candidates": len(cand_out),
            "nearest_same_type": nearest,
            "all_same_type_candidates": cand_out,
            "caveat": "same-type label matching only; identity of the named object is not verified; camera mount offset ignored",
        })
    payload = {
        "method": "independent geometric FOV test at final STOP action row; 5x5x5 bbox samples; 60x60 deg FOV; labels world->nav via scene.json nav_to_world",
        "labels_source": LABELS,
        "n_positives": len(rows),
        "positives": rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(args.out)
    for r in rows:
        n = r["nearest_same_type"] or {}
        print(r["episode_key"], r["goal_object"], "cands", r["n_same_type_candidates"],
              "waypoint_dist_xy", n.get("waypoint_to_center_xy_m"),
              "any", n.get("any_inside"), "frac", n.get("fraction_inside"),
              "center", n.get("center_in_fov"), "pix", n.get("center_pixel_if_in_fov"))


if __name__ == "__main__":
    main()
