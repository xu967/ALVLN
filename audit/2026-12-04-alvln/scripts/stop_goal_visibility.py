#!/usr/bin/env python3
"""Diagnostic: for each val STOP positive, locate the goal-object label box and
estimate whether any part of it is inside the final-frame 60° camera frustum.

Read-only. Uses the 13 positives in the frozen-v1 per-step CSV, val episode
manifests, and SAGE InteriorGS label boxes. This is an observability screen,
not a re-labelling, not a model input, and not proof of object identity: the
matched box is the nearest same-type label to the goal waypoint.
"""
import csv, json, math
from pathlib import Path

PER_STEP = Path('/root/rivermind-data/uav_rgb/exp-memory-ablation-v1-best-20261204-182700/per_step.csv')
VAL_ROOT = Path('/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/collect_val')
LABELS = Path('/root/rivermind-data/uav_rgb/pubdata/sage3d/interiorgs_labels/0107_839992/labels.json')

# SAGE goal token -> InteriorGS label text (case-insensitive match below).
TYPE = {
    'track_light': 'Track Light', 'downlights': 'downlights',
    'decorative_painting': 'decorative painting', 'wall_design': 'Wall design',
    'bulkhead': 'bulkhead', 'box': 'box', 'decorative_pendant': 'Decorative pendant',
    'shelf': 'shelf', 'display_stand': 'Display stand',
    'display_cabinet': 'Display cabinet', 'cabinet': 'cabinet', 'book': 'book',
    'storage_rack': 'Storage rack', 'container': 'container',
}
HALF_FOV = 30.0  # square 60° camera, pitch 0


def world_to_nav(p, m):
    # nav_to_world is a 180° z rotation in this scene; invert it explicitly.
    x, y, z = p
    return (m[0][0]*x + m[0][1]*y + m[0][2]*z + m[0][3],
            m[1][0]*x + m[1][1]*y + m[1][2]*z + m[1][3],
            m[2][0]*x + m[2][1]*y + m[2][2]*z + m[2][3])


def points_in_box(box, n=7):
    """Sample the bbox volume on an n×n×n grid; boxes are thin, so this is cheap."""
    xs = [q['x'] for q in box]; ys = [q['y'] for q in box]; zs = [q['z'] for q in box]
    out = []
    for i in range(n):
        x = min(xs) + (max(xs)-min(xs))*i/(n-1)
        for j in range(n):
            y = min(ys) + (max(ys)-min(ys))*j/(n-1)
            for k in range(n):
                z = min(zs) + (max(zs)-min(zs))*k/(n-1)
                out.append((x, y, z))
    return out


def main():
    scene = json.loads(Path('/root/rivermind-data/uav_rgb/3dgs-scenes/sage3d_839992/scene.json').read_text())
    mat = scene['nav_to_world']
    labels = json.loads(LABELS.read_text())
    rows = [r for r in csv.DictReader(PER_STEP.open()) if float(r['gold_stop']) > 0]
    out = []
    for r in rows:
        key = r['episode_key']; scene_name, route = key.split('/')
        ep = VAL_ROOT / scene_name / route
        man = json.loads((ep/'episode_manifest.json').read_text())
        actions = [json.loads(line) for line in (ep/'actions.jsonl').open() if line.strip()]
        last = actions[-1]; pose = last['pose_before']; yaw = float(last['yaw_before'])
        goal = man['vln'].get('goal_object') or ''
        want = TYPE.get(goal.rsplit('_', 1)[0])
        wp = man['waypoint']
        cands = []
        if want:
            for obj in labels:
                if str(obj.get('label', '')).casefold() == want.casefold():
                    pts = [world_to_nav((q['x'], q['y'], q['z']), mat) for q in obj['bounding_box']]
                    cx = sum(p[0] for p in pts)/len(pts); cy = sum(p[1] for p in pts)/len(pts); cz = sum(p[2] for p in pts)/len(pts)
                    cands.append((math.hypot(cx-wp['x'], cy-wp['y']), obj.get('ins_id'), pts))
        cands.sort(key=lambda x: x[0])
        if cands:
            dist_wp, ins_id, pts = cands[0]
            samples = points_in_box([{'x': p[0], 'y': p[1], 'z': p[2]} for p in pts])
            inside = 0; rels = []; elevs = []
            for x, y, z in samples:
                br = math.degrees(math.atan2(y-pose['y'], x-pose['x']))
                rel = (br - yaw + 180.0) % 360.0 - 180.0
                horiz = math.hypot(x-pose['x'], y-pose['y'])
                elev = math.degrees(math.atan2(z-pose['z'], max(horiz, 1e-9)))
                rels.append(rel); elevs.append(elev)
                inside += int(abs(rel) <= HALF_FOV and abs(elev) <= HALF_FOV)
            cx = sum(p[0] for p in pts)/len(pts); cy = sum(p[1] for p in pts)/len(pts); cz = sum(p[2] for p in pts)/len(pts)
            cbr = math.degrees(math.atan2(cy-pose['y'], cx-pose['x']))
            center_rel = (cbr - yaw + 180.0) % 360.0 - 180.0
            center_elev = math.degrees(math.atan2(cz-pose['z'], max(math.hypot(cx-pose['x'], cy-pose['y']), 1e-9)))
            zrange = (min(p[2] for p in pts), max(p[2] for p in pts))
        else:
            dist_wp = ins_id = None; center_rel = center_elev = None
            inside = 0; rels = elevs = []; zrange = (None, None)
        out.append({
            'episode_key': key, 'goal_object': goal, 'label_type': want,
            'stop_score_reset16': float(r['reset16_stop_score']),
            'last_step': int(r['step']), 'last_action': int(r['gold_action']),
            'final_pose_nav': pose, 'final_yaw_deg': yaw,
            'goal_waypoint_nav': wp,
            'matched_label_ins_id': ins_id,
            'waypoint_to_label_centre_m': None if dist_wp is None else round(dist_wp, 4),
            'label_z_range_nav': zrange,
            'label_center_rel_bearing_deg': None if center_rel is None else round(center_rel, 2),
            'label_center_elevation_deg': None if center_elev is None else round(center_elev, 2),
            'label_bbox_rel_bearing_range_deg': None if not rels else [round(min(rels), 2), round(max(rels), 2)],
            'label_bbox_elevation_range_deg': None if not elevs else [round(min(elevs), 2), round(max(elevs), 2)],
            'fov_sample_points_inside': inside,
            'fov_sample_points_total': len(samples) if cands else 0,
            'any_bbox_point_in_fov': bool(inside),
            'caveat': 'nearest same-type label to waypoint; not verified identity; level 60° camera, mount offset ignored',
        })
    print(json.dumps({'source_per_step': str(PER_STEP), 'source_labels': str(LABELS),
                      'n_positives': len(out), 'positives': out}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
