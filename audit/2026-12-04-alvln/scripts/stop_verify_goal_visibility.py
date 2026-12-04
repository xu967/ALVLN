#!/usr/bin/env python3
"""Independent re-check of goal-object visibility for the 13 val STOP positives.

Inputs are raw artifacts only:
  - actions.jsonl (final action-time pose + yaw)
  - episode_manifest.json (waypoint, goal_object)
  - InteriorGS labels.json (bounding boxes, world frame)
  - scene.json nav_to_world (180 deg z rotation in this scene)

Method: convert every bbox corner to nav frame, sample a 5x5x5 grid over the
axis-aligned bbox, and test horizontal/vertical angle against the 60x60 deg
camera frustum. All same-type labels are reported (not only the nearest one),
so identity ambiguity stays visible. Camera mount offset (4.5 cm forward,
1.5 cm up) is computed as a sensitivity check, not as the primary result.

Read-only; writes one JSON to --out.
"""
import argparse
import json
import math
import os

VAL_ROOT = "/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/collect_val"
LABELS = "/root/rivermind-data/uav_rgb/pubdata/sage3d/interiorgs_labels/0107_839992/labels.json"
SCENE = "/root/rivermind-data/uav_rgb/3dgs-scenes/sage3d_839992/scene.json"
POS_KEYS = [
    "sage3d_839992/tr_10_12", "sage3d_839992/tr_13_0", "sage3d_839992/tr_14_15",
    "sage3d_839992/tr_15_8", "sage3d_839992/tr_17_9", "sage3d_839992/tr_18_6",
    "sage3d_839992/tr_19_11", "sage3d_839992/tr_1_1", "sage3d_839992/tr_2_2",
    "sage3d_839992/tr_3_3", "sage3d_839992/tr_4_16", "sage3d_839992/tr_8_18",
    "sage3d_839992/tr_9_19",
]
TYPE = {
    "track_light": "track light", "downlights": "downlights",
    "decorative_painting": "decorative painting", "wall_design": "wall design",
    "bulkhead": "bulkhead", "box": "box", "decorative_pendant": "decorative pendant",
}


def wrap(angle):
    return (angle + 180.0) % 360.0 - 180.0


def grid_points(pts, n=5):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    out = []
    for i in range(n):
        x = min(xs) + (max(xs) - min(xs)) * i / (n - 1)
        for j in range(n):
            y = min(ys) + (max(ys) - min(ys)) * j / (n - 1)
            for k in range(n):
                z = min(zs) + (max(zs) - min(zs)) * k / (n - 1)
                out.append((x, y, z))
    return out


def frustum_stats(pts, pose, yaw, half_fov=30.0):
    rels, elevs, inside = [], [], 0
    for x, y, z in pts:
        dx, dy = x - pose[0], y - pose[1]
        bearing = math.degrees(math.atan2(dy, dx))
        rel = wrap(bearing - yaw)
        horizontal = math.hypot(dx, dy)
        elev = math.degrees(math.atan2(z - pose[2], max(horizontal, 1e-9)))
        rels.append(rel)
        elevs.append(elev)
        inside += int(abs(rel) <= half_fov and abs(elev) <= half_fov)
    return {
        "rel_bearing_min": round(min(rels), 2), "rel_bearing_max": round(max(rels), 2),
        "elev_min": round(min(elevs), 2), "elev_max": round(max(elevs), 2),
        "fraction_inside": round(inside / len(pts), 4),
        "any_inside": inside > 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "goal_visibility_independent.json"))
    args = parser.parse_args()
    scene = json.load(open(SCENE))
    mat = scene["nav_to_world"]
    labels = json.load(open(LABELS))

    def world_to_nav(point):
        x, y, z = point["x"], point["y"], point["z"]
        return (mat[0][0] * x + mat[0][1] * y + mat[0][2] * z + mat[0][3],
                mat[1][0] * x + mat[1][1] * y + mat[1][2] * z + mat[1][3],
                mat[2][0] * x + mat[2][1] * y + mat[2][2] * z + mat[2][3])

    groups = {}
    for obj in labels:
        if "bounding_box" not in obj:
            continue
        pts = [world_to_nav(q) for q in obj["bounding_box"]]
        groups.setdefault(str(obj["label"]).casefold(), []).append({
            "ins_id": obj.get("ins_id"), "points": pts,
            "center": tuple(sum(p[i] for p in pts) / len(pts) for i in range(3)),
        })

    report = {"method": __doc__, "n_positives": len(POS_KEYS), "positives": []}
    for key in POS_KEYS:
        scene_name, route = key.split("/")
        ep_dir = os.path.join(VAL_ROOT, scene_name, route)
        manifest = json.load(open(os.path.join(ep_dir, "episode_manifest.json")))
        rows = [json.loads(line) for line in open(os.path.join(ep_dir, "actions.jsonl")) if line.strip()]
        last = rows[-1]
        pose_before = last["pose_before"]
        yaw = float(last["yaw_before"])
        pose = (float(pose_before["x"]), float(pose_before["y"]), float(pose_before["z"]))
        # camera mount in body frame, scene-specific: 4.5 cm forward, 1.5 cm up
        yaw_rad = math.radians(yaw)
        pose_cam = (pose[0] + 0.045 * math.cos(yaw_rad),
                    pose[1] + 0.045 * math.sin(yaw_rad),
                    pose[2] + 0.015)
        waypoint = manifest["waypoint"]
        goal = (manifest.get("vln") or {}).get("goal_object") or ""
        want = TYPE.get(goal.rsplit("_", 1)[0])
        candidates = []
        for obj in groups.get(want, []):
            c = obj["center"]
            candidates.append({
                "ins_id": obj["ins_id"],
                "center_nav": [round(v, 3) for v in c],
                "waypoint_to_center_m": round(math.hypot(c[0] - waypoint["x"], c[1] - waypoint["y"]), 4),
                "points": obj["points"],
            })
        candidates.sort(key=lambda item: item["waypoint_to_center_m"])
        for candidate in candidates:
            points = grid_points(candidate.pop("points"))
            candidate["frustum_body"] = frustum_stats(points, pose, yaw)
            candidate["frustum_with_mount"] = frustum_stats(points, pose_cam, yaw)
        nearest = candidates[0] if candidates else None
        report["positives"].append({
            "key": key, "goal_object": goal, "label_type": want,
            "final_pose_nav": {axis: round(value, 4) for axis, value in zip("xyz", pose)},
            "final_yaw_deg": round(yaw, 2),
            "goal_waypoint_nav": waypoint,
            "nearest_same_type": nearest,
            "all_same_type_candidates": candidates,
            "observation": {
                "nearest_center_outside_both_fov": bool(
                    nearest and not nearest["frustum_body"]["any_inside"]),
                "any_same_type_bbox_point_inside": any(
                    c["frustum_body"]["any_inside"] for c in candidates),
            },
            "caveat": "nearest-to-waypoint identity not verified; labels world frame -> nav via scene.nav_to_world",
        })
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=1)
    print(args.out)


if __name__ == "__main__":
    main()
