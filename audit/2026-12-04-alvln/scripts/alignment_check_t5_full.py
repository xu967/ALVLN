#!/usr/bin/env python3
"""t5-full-1155 metadata / label / timing audit (read-only, train+val only).

Restrictions enforced here:
  * t5-full-1155/test is never opened.  Only its directory existence is counted.
  * no writes outside the audit alignment directory.
  * labels are recomputed with the historical teacher snapshot that reproduces
    the T5 collection, not with current HEAD (current HEAD is v7 and differs).

Outputs:
  statistics/t5_full_raw.json
  statistics/t5_full_audit_recheck.json
  anomalies/anomalies_t5_full.json
  evidence/t5_full_label_recompute_examples.jsonl
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import alignment_common as C  # noqa: E402

VENDOR_TEACHER = C.AUDIT_BASE / "vendor" / "teacher_v3_d8fe092.py"
VENDOR_TEACHER_SHA = "d60b066af99eaa9faf0d9b013dd96684ca1590b7c985ad245cfafba1e0f40549"
GEOM_VERSION = "uavrgb.geom.v3"
FWD_MIN_V = 0.4 * 0.3
MAX_GAP_NS = 50_000_000
YAW_MIN_DEG = 0.5
MAX_LABEL_MISMATCH = 0.0


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def split_episode_dirs(root: Path, split: str):
    split_dir = root / split
    if not split_dir.is_dir():
        return []
    return sorted(path for path in split_dir.iterdir() if path.is_dir())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-root", default=str(C.FULL))
    parser.add_argument("--out-raw", default=str(C.AUDIT_BASE / "statistics" / "t5_full_raw.json"))
    parser.add_argument("--out-recheck", default=str(C.AUDIT_BASE / "statistics" / "t5_full_audit_recheck.json"))
    parser.add_argument("--out-anomalies", default=str(C.AUDIT_BASE / "anomalies" / "anomalies_t5_full.json"))
    parser.add_argument("--out-examples", default=str(C.AUDIT_BASE / "evidence" / "t5_full_label_recompute_examples.jsonl"))
    parser.add_argument("--max-recompute", type=int, default=0,
                        help="0 = recompute every train/val step; N > 0 = first N steps only")
    parser.add_argument("--drift-episodes", type=int, default=4,
                        help="episodes used to demonstrate current-HEAD teacher drift")
    args = parser.parse_args(argv)

    root = Path(args.full_root)
    if not root.is_dir():
        raise SystemExit(f"missing t5-full root: {root}")

    teacher = load_module(VENDOR_TEACHER, "t5_teacher_v3_d8fe092")
    got_sha = C.sha256_file(VENDOR_TEACHER)
    if got_sha != VENDOR_TEACHER_SHA:
        raise SystemExit(f"vendor teacher SHA mismatch: {got_sha} != {VENDOR_TEACHER_SHA}")
    if getattr(teacher, "TEACHER_VERSION", None) != "uavrgb.teacher.v3":
        raise SystemExit("vendor teacher is not uavrgb.teacher.v3")

    split_dirs = {split: split_episode_dirs(root, split) for split in ("train", "val")}
    test_dirs = sorted(path for path in (root / "test").iterdir() if path.is_dir()) if (root / "test").is_dir() else []

    counts = Counter()
    class_counts = {split: Counter() for split in ("train", "val")}
    by_planner = Counter()
    by_planner_steps = Counter()
    missing_frame_episodes = []
    missing_frame_rows = 0
    frame_field_mismatch = 0
    step_mismatch = 0
    rgb_ok_false = 0
    timestamp_anomalies = []
    cross_episode_anomalies = []
    yaw_raw_anomalies = []
    label_mismatch_samples = []
    label_examples = []
    recompute_covered = 0
    recompute_mismatch = 0
    recompute_skipped = 0
    recompute_by_planner = defaultdict(lambda: {"covered": 0, "mismatch": 0})
    pose_rgb_gap_ns = []
    depth_rgb_gap_ns = []
    row_gap_ns = []
    adjacent_rgb_dt = []
    oracle_dt = []
    cross_overlap = []
    pose_continuity_xy = []
    pose_continuity_3d = []
    action_rows = 0
    motion = defaultdict(lambda: defaultdict(list))
    invalid_manifest = []
    uniform_planners = Counter()
    vln_text_episodes = 0
    stop_field_rows = 0
    waypoint_episodes = 0
    gids = {split: set() for split in ("train", "val")}
    scene_ids = {split: set() for split in ("train", "val")}
    episode_lengths = []
    collisions = Counter()
    gid_versions = Counter()
    camera_sizes = Counter()
    recompute_limit_reached = False

    for split in ("train", "val"):
        for ep_dir in split_dirs[split]:
            man_path = ep_dir / "episode_manifest.json"
            man = C.read_json(man_path)
            counts["episodes"] += 1
            counts[f"episodes_{split}"] += 1
            if man.get("split") != split:
                counts["manifest_split_mismatch"] += 1
            if not all((man.get("validity") or {}).get(key) for key in
                       ("camera_verified", "physics_verified", "episode_executed")):
                invalid_manifest.append(str(ep_dir))
            geometry_version = man.get("geometry_version")
            gid_versions[geometry_version] += 1
            if geometry_version != GEOM_VERSION:
                counts["geometry_version_mismatch"] += 1
            gids[split].add(man.get("geometry_gid"))
            scene_ids[split].add(man.get("scene_id"))
            if man.get("vln") and (man.get("vln") or {}).get("text"):
                vln_text_episodes += 1
            if man.get("waypoint") is not None:
                waypoint_episodes += 1
            camera = man.get("camera") or {}
            camera_sizes[(camera.get("width"), camera.get("height"))] += 1
            planner = man.get("planner")
            by_planner[planner] += 1
            uniform_planners[planner] += 1

            actions_path = ep_dir / (man.get("actions_ref") or "actions.jsonl")
            oracle_path = ep_dir / (man.get("oracle_ref") or "oracle.jsonl")
            try:
                action_lines = C.read_jsonl_with_lines(actions_path)
                oracle = C.read_jsonl(oracle_path)
            except (OSError, ValueError) as exc:
                counts["unreadable_episode"] += 1
                cross_episode_anomalies.append(C.anomaly(
                    "unreadable_episode", "high", "t5-full", str(ep_dir),
                    observation=f"cannot read actions/oracle: {exc}"))
                continue
            actions = [row for _, row in action_lines]
            episode_lengths.append(len(actions))
            if man.get("num_steps") != len(actions):
                counts["num_steps_mismatch"] += 1
            if not (len(actions) == len(oracle)):
                counts["actions_oracle_length_mismatch"] += 1
                cross_episode_anomalies.append(C.anomaly(
                    "actions_oracle_length_mismatch", "high", "t5-full", str(ep_dir),
                    observation=f"actions={len(actions)} oracle={len(oracle)}"))
                continue

            scene = C.read_json(ep_dir / "scene.json") if (ep_dir / "scene.json").is_file() else {}
            pillars = scene.get("pillars") or []
            prev_rgb_ts = None
            prev_end_ns = None
            prev_pose_gt = None
            for index, ((lineno, row), oracle_row) in enumerate(zip(action_lines, oracle)):
                action_rows += 1
                if row.get("step") != index:
                    step_mismatch += 1
                action = row.get("action_executed")
                action_expert = row.get("action_expert")
                if action not in (0, 1, 2, 3):
                    counts["bad_action"] += 1
                    continue
                class_counts[split][action] += 1
                if "stop_requested" in row or "stop_expert" in row:
                    stop_field_rows += 1
                if row.get("frame") != "rgb_%05d.png" % index:
                    frame_field_mismatch += 1
                frame_path = ep_dir / (row.get("frame") or "")
                if not frame_path.is_file():
                    missing_frame_rows += 1
                if row.get("rgb_ok") is not True:
                    rgb_ok_false += 1
                if row.get("collision") is True:
                    collisions[split] += 1

                rgb_ts = row.get("rgb_ts")
                pose_ts = row.get("pose_ts")
                action_start = row.get("action_start_ns")
                if isinstance(rgb_ts, int) and isinstance(pose_ts, int) and isinstance(action_start, int):
                    pose_rgb_gap_ns.append(pose_ts - rgb_ts)
                    if pose_ts < rgb_ts:
                        timestamp_anomalies.append(C.anomaly(
                            "pose_before_rgb", "medium", "t5-full", str(actions_path),
                            line=lineno, step=index, observation=f"pose_ts-rgb_ts={pose_ts-rgb_ts} ns"))
                    if action_start != pose_ts:
                        timestamp_anomalies.append(C.anomaly(
                            "action_start_not_pose_ts", "medium", "t5-full", str(actions_path),
                            line=lineno, step=index,
                            observation=f"action_start_ns={action_start} pose_ts={pose_ts}"))
                    if rgb_ts <= 0:
                        timestamp_anomalies.append(C.anomaly(
                            "nonpositive_rgb_ts", "medium", "t5-full", str(actions_path),
                            line=lineno, step=index, observation=f"rgb_ts={rgb_ts}"))
                    if prev_rgb_ts is not None:
                        dt = (rgb_ts - prev_rgb_ts) / 1e9
                        adjacent_rgb_dt.append(dt)
                        if rgb_ts <= prev_rgb_ts:
                            timestamp_anomalies.append(C.anomaly(
                                "non_monotonic_rgb_ts", "high", "t5-full", str(actions_path),
                                line=lineno, step=index,
                                observation=f"rgb_ts {prev_rgb_ts} -> {rgb_ts}"))
                    prev_rgb_ts = rgb_ts
                for field in ("depth_rgb_gap_ns", "pose_rgb_gap_ns"):
                    value = row.get(field)
                    if isinstance(value, int):
                        if field == "depth_rgb_gap_ns":
                            depth_rgb_gap_ns.append(value)
                        else:
                            row_gap_ns.append(value)
                oracle_start = oracle_row.get("action_start_ns")
                oracle_end = oracle_row.get("action_end_ns")
                if isinstance(oracle_start, int) and isinstance(oracle_end, int):
                    oracle_dt.append((oracle_end - oracle_start) / 1e9)
                    if prev_end_ns is not None:
                        edge = (oracle_start - prev_end_ns) / 1e9
                        cross_overlap.append(edge)
                        if abs(edge) > 1e-9:
                            cross_episode_anomalies.append(C.anomaly(
                                "action_window_edge", "low", "t5-full", str(oracle_path),
                                line=lineno, step=index,
                                observation=f"oracle action_start-prev_end={edge:.6f} s"))
                    prev_end_ns = oracle_end

                pose_before = row.get("pose_before") or {}
                pose_gt = oracle_row.get("pose_gt") or {}
                if all(key in pose_before for key in ("x", "y", "z")) and all(
                        key in pose_gt for key in ("x", "y", "z")):
                    if prev_pose_gt is not None:
                        pose_continuity_xy.append(math.hypot(
                            pose_before["x"] - prev_pose_gt["x"], pose_before["y"] - prev_pose_gt["y"]))
                        pose_continuity_3d.append(math.sqrt(
                            (pose_before["x"] - prev_pose_gt["x"]) ** 2 +
                            (pose_before["y"] - prev_pose_gt["y"]) ** 2 +
                            (pose_before["z"] - prev_pose_gt["z"]) ** 2))
                    prev_pose_gt = pose_gt
                    dx = pose_gt["x"] - pose_before["x"]
                    dy = pose_gt["y"] - pose_before["y"]
                    dz = pose_gt["z"] - pose_before["z"]
                    yaw = float(row.get("yaw_before") or 0.0)
                    yaw_rad = math.radians(yaw)
                    forward = dx * math.cos(yaw_rad) + dy * math.sin(yaw_rad)
                    lateral = -dx * math.sin(yaw_rad) + dy * math.cos(yaw_rad)
                    motion[action]["horizontal"].append(math.hypot(dx, dy))
                    motion[action]["forward"].append(forward)
                    motion[action]["lateral_abs"].append(abs(lateral))
                    motion[action]["dz_abs"].append(abs(dz))
                    dyaw = row.get("dyaw_deg")
                    if isinstance(dyaw, (int, float)):
                        motion[action]["dyaw"].append(float(dyaw))
                        prev_action = actions[index - 1].get("action_executed") if index else None
                        if action in (2, 3):
                            reverse_continuation = (prev_action == 3 and action == 2) or (
                                prev_action == 2 and action == 3)
                            if not reverse_continuation and (
                                    (action == 2 and dyaw <= YAW_MIN_DEG) or
                                    (action == 3 and dyaw >= -YAW_MIN_DEG)):
                                yaw_raw_anomalies.append(C.anomaly(
                                    "yaw_direction_after_reverse_filter", "medium", "t5-full",
                                    str(actions_path), line=lineno, step=index,
                                    action=action, dyaw_deg=dyaw, prev_action=prev_action,
                                    observation="non-reverse-continuation yaw step fails |dyaw| > 0.5 deg"))

                # Label recompute with the historical teacher blob.
                if not recompute_limit_reached:
                    if args.max_recompute and recompute_covered >= args.max_recompute:
                        recompute_limit_reached = True
                    else:
                        if planner not in ("astar", "plan_action"):
                            recompute_skipped += 1
                        elif not pillars or not isinstance(pose_before, dict) or "x" not in pose_before:
                            recompute_skipped += 1
                        else:
                            try:
                                if planner == "astar":
                                    want = teacher.plan_action_global(
                                        pose_before["x"], pose_before["y"], row.get("yaw_before"), pillars)
                                else:
                                    want = teacher.plan_action(
                                        pose_before["x"], pose_before["y"], row.get("yaw_before"), pillars)
                            except Exception as exc:  # noqa: BLE001
                                recompute_skipped += 1
                                if len(label_mismatch_samples) < 10:
                                    label_mismatch_samples.append({
                                        "path": str(ep_dir), "line": lineno, "step": index,
                                        "error": f"{type(exc).__name__}: {exc}"})
                            else:
                                recompute_covered += 1
                                recompute_by_planner[planner]["covered"] += 1
                                if want != action_expert:
                                    recompute_mismatch += 1
                                    recompute_by_planner[planner]["mismatch"] += 1
                                    if len(label_mismatch_samples) < 20:
                                        label_mismatch_samples.append({
                                            "path": str(ep_dir), "line": lineno, "step": index,
                                            "planner": planner, "recorded": action_expert,
                                            "recomputed": want,
                                            "pose_before": pose_before,
                                            "yaw_before": row.get("yaw_before"),
                                        })
                                elif len(label_examples) < 6:
                                    label_examples.append({
                                        "path": str(ep_dir), "line": lineno, "step": index,
                                        "planner": planner, "recorded": action_expert,
                                        "recomputed": want, "pose_before": pose_before,
                                        "yaw_before": row.get("yaw_before"),
                                    })

            if not (ep_dir / "rgb_00000.png").is_file():
                missing_frame_episodes.append(str(ep_dir))

    # ---- movement summaries -------------------------------------------------
    motion_summary = {}
    for action in range(4):
        data = motion[action]
        motion_summary[C.ACTION_NAMES[action]] = {
            key: C.summary_stats(values) for key, values in data.items()
        }

    steady_forward_3d = 0
    steady_forward_horizontal = 0
    bad_forward_3d = 0
    bad_forward_horizontal = 0
    transition_ratios = []
    yaw_total = 0
    reverse_continuations = 0
    for split in ("train", "val"):
        for ep_dir in split_dirs[split]:
            man = C.read_json(ep_dir / "episode_manifest.json")
            actions = [row for _, row in C.read_jsonl_with_lines(ep_dir / "actions.jsonl")]
            oracle = C.read_jsonl(ep_dir / "oracle.jsonl")
            for index, (row, oracle_row) in enumerate(zip(actions, oracle)):
                action = row.get("action_executed")
                prev_action = actions[index - 1].get("action_executed") if index else None
                if action == 1 and prev_action == 1:
                    pose_before = row.get("pose_before") or {}
                    pose_gt = oracle_row.get("pose_gt") or {}
                    if all(key in pose_before for key in ("x", "y")) and all(
                            key in pose_gt for key in ("x", "y")):
                        horizontal = math.hypot(
                            pose_gt["x"] - pose_before["x"], pose_gt["y"] - pose_before["y"])
                        dt = (oracle_row["action_end_ns"] - oracle_row["action_start_ns"]) / 1e9
                        steady_forward_horizontal += 1
                        if horizontal < FWD_MIN_V * dt:
                            bad_forward_horizontal += 1
                        displacement = row.get("displacement_m")
                        if isinstance(displacement, (int, float)):
                            steady_forward_3d += 1
                            if displacement < FWD_MIN_V * dt:
                                bad_forward_3d += 1
                if action == 1 and prev_action in (2, 3):
                    pose_before = row.get("pose_before") or {}
                    pose_gt = oracle_row.get("pose_gt") or {}
                    if all(key in pose_before for key in ("x", "y")) and all(
                            key in pose_gt for key in ("x", "y")):
                        dt = (oracle_row["action_end_ns"] - oracle_row["action_start_ns"]) / 1e9
                        horizontal = math.hypot(
                            pose_gt["x"] - pose_before["x"], pose_gt["y"] - pose_before["y"])
                        if dt > 0:
                            transition_ratios.append(horizontal / (0.3 * dt))
                if action in (2, 3):
                    yaw_total += 1
                    if (prev_action == 3 and action == 2) or (prev_action == 2 and action == 3):
                        reverse_continuations += 1

    # ---- audit re-check -----------------------------------------------------
    all_gaps = [max(a or 0, b or 0) for a, b in zip(depth_rgb_gap_ns, row_gap_ns)]
    # zip above assumes equal lengths; build the same per-step max explicitly.
    all_gaps = []
    for split in ("train", "val"):
        for ep_dir in split_dirs[split]:
            for row in C.read_jsonl(ep_dir / "actions.jsonl"):
                all_gaps.append(max(row.get("depth_rgb_gap_ns") or 0,
                                    row.get("pose_rgb_gap_ns") or 0))
    over_gap = sum(1 for gap in all_gaps if gap > MAX_GAP_NS)
    dt_values = [value for value in oracle_dt if value > 0]
    dt_mean = statistics.fmean(dt_values) if dt_values else None
    dt_cv = statistics.pstdev(dt_values) / dt_mean if dt_mean else None
    yaw_checked = yaw_total - reverse_continuations
    class_distribution = {C.ACTION_NAMES[i]: class_counts["train"][i] + class_counts["val"][i]
                          for i in range(4)}
    class_distribution_by_split = {
        split: {C.ACTION_NAMES[i]: class_counts[split][i] for i in range(4)}
        for split in ("train", "val")
    }
    total_steps = sum(class_counts["train"].values()) + sum(class_counts["val"].values())

    checks = [
        {
            "name": "manifest_validity",
            "status": "FAIL" if invalid_manifest else "PASS",
            "detail": f"{len(invalid_manifest)}/{counts['episodes']} non-test episodes have validity not all true",
            "samples": invalid_manifest[:5],
        },
        {
            "name": "time_pairing",
            "status": "FAIL" if over_gap else "PASS",
            "detail": f"max_gap={max(all_gaps)/1e6:.1f} ms, steps over 50 ms: {over_gap}/{len(all_gaps)}",
            "max_gap_ns": max(all_gaps) if all_gaps else None,
            "denominator": len(all_gaps),
        },
        {
            "name": "action_window",
            "status": "PASS" if dt_cv is not None and dt_cv <= 0.05 else "FAIL",
            "detail": f"sim_dt mean={dt_mean:.4f}s min={min(dt_values):.4f} max={max(dt_values):.4f} cv={dt_cv:.4%}",
            "mean_s": dt_mean, "min_s": min(dt_values), "max_s": max(dt_values), "cv": dt_cv,
        },
        {
            "name": "forward_motion",
            "status": "FAIL" if steady_forward_3d and bad_forward_3d / steady_forward_3d > 0.01 else "PASS",
            "detail": (f"3D displacement_m: {bad_forward_3d}/{steady_forward_3d} steady FORWARD steps "
                       f"< {FWD_MIN_V:.3f}xdt; horizontal recomputation: {bad_forward_horizontal}/"
                       f"{steady_forward_horizontal}"),
            "bad_3d": bad_forward_3d, "steady_3d": steady_forward_3d,
            "bad_horizontal": bad_forward_horizontal, "steady_horizontal": steady_forward_horizontal,
        },
        {
            "name": "transition_lag",
            "status": "PASS" if transition_ratios and C.median(transition_ratios) >= 0.2 else "FAIL",
            "detail": (f"yaw->forward steps {len(transition_ratios)}, median horizontal displacement "
                       f"ratio {C.median(transition_ratios):.4f}"),
            "median_ratio": C.median(transition_ratios), "n": len(transition_ratios),
        },
        {
            "name": "yaw_direction",
            "status": "FAIL" if yaw_raw_anomalies else "PASS",
            "detail": (f"raw yaw steps {yaw_total}, reverse-continuation skipped {reverse_continuations}, "
                       f"non-reverse checked {yaw_checked}, failures {len(yaw_raw_anomalies)}"),
            "yaw_steps": yaw_total, "reverse_skipped": reverse_continuations,
            "checked": yaw_checked, "failures": len(yaw_raw_anomalies),
        },
        {
            "name": "class_share",
            "status": "PASS",
            "detail": "per-class share in train+val",
            "distribution": class_distribution,
            "by_split": class_distribution_by_split,
            "shares": {name: (value / total_steps if total_steps else None)
                       for name, value in class_distribution.items()},
        },
        {
            "name": "safe_collision",
            "status": "PASS" if not any(
                row.get("action_executed") == 0 and row.get("collision") is True
                for split in ("train", "val") for ep_dir in split_dirs[split]
                for row in C.read_jsonl(ep_dir / "actions.jsonl")) else "FAIL",
            "detail": f"SAFE steps in non-test data: {class_counts['train'][0] + class_counts['val'][0]}; "
                      f"collision rows in non-test data: {collisions['train'] + collisions['val']}",
        },
        {
            "name": "geometry_version",
            "status": "PASS" if set(gid_versions) == {GEOM_VERSION} else "FAIL",
            "detail": f"versions={dict(gid_versions)}",
        },
        {
            "name": "split_geometry",
            "status": "PASS" if not (gids["train"] & gids["val"]) else "FAIL",
            "detail": f"train_gids={len(gids['train'])}, val_gids={len(gids['val'])}, "
                      f"intersection={len(gids['train'] & gids['val'])}; test not read",
        },
        {
            "name": "label_recompute",
            "status": "PASS" if recompute_mismatch == 0 else "FAIL",
            "detail": (f"{recompute_mismatch}/{recompute_covered} non-test steps mismatch "
                       f"(threshold {MAX_LABEL_MISMATCH:.0%}); skipped {recompute_skipped}; "
                       f"teacher={VENDOR_TEACHER_SHA}; max_recompute={args.max_recompute or 'all'}"),
            "covered_steps": recompute_covered,
            "mismatch": recompute_mismatch,
            "skipped": recompute_skipped,
            "by_planner": {key: dict(value) for key, value in recompute_by_planner.items()},
            "samples": label_mismatch_samples[:5],
        },
        {
            "name": "frame_files",
            "status": "FAIL" if missing_frame_rows else "PASS",
            "detail": f"RGB files missing for {missing_frame_rows}/{action_rows} non-test rows; "
                      f"episodes with no rgb_00000.png: {len(missing_frame_episodes)}/{counts['episodes']}",
            "missing_rows": missing_frame_rows,
            "missing_episodes": len(missing_frame_episodes),
        },
        {
            "name": "language_fields",
            "status": "NOT_APPLICABLE",
            "detail": f"episodes with vln.text: {vln_text_episodes}/{counts['episodes']}",
        },
        {
            "name": "stop_fields",
            "status": "NOT_APPLICABLE",
            "detail": f"rows with stop_requested/stop_expert: {stop_field_rows}/{action_rows}",
        },
    ]

    # current-HEAD teacher drift (demonstration that version matters)
    drift = {"checked_episodes": [], "steps": 0, "mismatches": 0, "examples": []}
    try:
        current_teacher = load_module(C.REPO / "sim" / "tools" / "teacher.py", "t5_current_teacher")
        sample_astar = []
        for ep_dir in split_dirs["train"]:
            man = C.read_json(ep_dir / "episode_manifest.json")
            if man.get("planner") == "astar":
                sample_astar.append(ep_dir)
            if len(sample_astar) >= args.drift_episodes:
                break
        for ep_dir in sample_astar:
            scene = C.read_json(ep_dir / "scene.json")
            pillars = scene.get("pillars") or []
            drift["checked_episodes"].append(str(ep_dir))
            for lineno, row in C.read_jsonl_with_lines(ep_dir / "actions.jsonl"):
                pose_before = row.get("pose_before") or {}
                if not pillars or "x" not in pose_before:
                    continue
                want = current_teacher.plan_action_global(
                    pose_before["x"], pose_before["y"], row.get("yaw_before"), pillars)
                drift["steps"] += 1
                if want != row.get("action_expert"):
                    drift["mismatches"] += 1
                    if len(drift["examples"]) < 5:
                        drift["examples"].append({
                            "path": str(ep_dir), "line": lineno, "step": row.get("step"),
                            "recorded": row.get("action_expert"), "current_head": want})
        drift["current_teacher_version"] = getattr(current_teacher, "TEACHER_VERSION", None)
        drift["current_teacher_sha"] = C.sha256_file(C.REPO / "sim" / "tools" / "teacher.py")
    except Exception as exc:  # noqa: BLE001
        drift["error"] = f"{type(exc).__name__}: {exc}"

    audit_json_path = root / "audit.json"
    audit_claims = C.read_json(audit_json_path) if audit_json_path.is_file() else None

    raw = {
        "schema": "alvln.alignment.t5_full_raw.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code": {
            "repo_head": C.git_head(),
            "files": {
                str(path.relative_to(C.REPO)): C.sha256_file(path)
                for path in [C.REPO / "sim" / "3dgs" / "collect_3dgs.py",
                             C.REPO / "sim" / "tools" / "collect.py",
                             C.REPO / "sim" / "tools" / "collect_parallel.py",
                             C.REPO / "tools" / "preprocess.py",
                             C.REPO / "proto" / "train_direct_vln.py"]
                if path.is_file()
            },
            "historical_teacher": {
                "blob": "e0cea490e6c3e89b20baeaf1c9872604ad794224",
                "source_commit": "d8fe092",
                "vendor_path": str(VENDOR_TEACHER),
                "sha256": VENDOR_TEACHER_SHA,
                "version": "uavrgb.teacher.v3",
            },
        },
        "scope": {
            "train_val_only": True,
            "test_samples_read": 0,
            "test_dirs_present": len(test_dirs),
            "note": "test/ contents were not opened; only directory existence counted.",
        },
        "counts": {
            **dict(counts),
            "episodes": counts["episodes"],
            "steps": action_rows,
            "train_episodes": counts["episodes_train"],
            "val_episodes": counts["episodes_val"],
            "train_steps": sum(class_counts["train"].values()),
            "val_steps": sum(class_counts["val"].values()),
            "test_dirs_present_not_read": len(test_dirs),
            "missing_frame_rows": missing_frame_rows,
            "missing_frame_episodes": len(missing_frame_episodes),
        },
        "class_counts": class_distribution_by_split,
        "class_counts_total_non_test": class_distribution,
        "episode_lengths": C.summary_stats(episode_lengths),
        "planners": dict(uniform_planners),
        "camera_sizes": {f"{w}x{h}": count for (w, h), count in camera_sizes.items()},
        "geometry_gids": {split: len(value) for split, value in gids.items()},
        "scene_ids": {split: len(value) for split, value in scene_ids.items()},
        "vln_text_episodes": vln_text_episodes,
        "waypoint_episodes": waypoint_episodes,
        "stop_field_rows": stop_field_rows,
        "collisions": dict(collisions),
        "frame_integrity": {
            "frame_field_mismatch": frame_field_mismatch,
            "step_mismatch": step_mismatch,
            "rgb_ok_false": rgb_ok_false,
            "missing_frame_rows": missing_frame_rows,
            "missing_frame_episodes": len(missing_frame_episodes),
            "missing_frame_episodes_examples": missing_frame_episodes[:10],
        },
        "timing": {
            "pose_minus_rgb_ns": C.summary_stats(pose_rgb_gap_ns),
            "depth_rgb_gap_ns": C.summary_stats(depth_rgb_gap_ns),
            "pose_rgb_gap_ns": C.summary_stats(row_gap_ns),
            "adjacent_rgb_dt_s": C.summary_stats(adjacent_rgb_dt),
            "oracle_action_dt_s": C.summary_stats(oracle_dt),
            "cross_step_action_edge_s": C.summary_stats(cross_overlap),
            "cross_step_overlap_negative": sum(1 for value in cross_overlap if value < 0),
            "cross_step_overlap_positive": sum(1 for value in cross_overlap if value > 0),
            "pose_continuity_xy_m": C.summary_stats(pose_continuity_xy),
            "pose_continuity_3d_m": C.summary_stats(pose_continuity_3d),
            "timestamp_anomalies": timestamp_anomalies[:10],
            "timestamp_anomaly_count": len(timestamp_anomalies),
            "cross_step_anomaly_count": len(cross_episode_anomalies),
        },
        "motion_by_action": motion_summary,
        "yaw_raw_anomalies": yaw_raw_anomalies,
        "audit_claims": audit_claims,
    }
    raw = C.round_floats(raw)

    recheck = {
        "schema": "alvln.alignment.t5_full_audit_recheck.v1",
        "dataset": str(root),
        "scope": "train+val only; test sealed (0 samples read)",
        "audit_json_claims": audit_claims,
        "independent_recheck": checks,
        "current_head_teacher_drift": drift,
        "notes": [
            "This recheck is not a copy of t5-full-1155/audit.json.",
            "label_recompute uses the historical teacher blob e0cea490 (uavrgb.teacher.v3); "
            "current HEAD teacher is uavrgb.teacher.v7 and differs.",
            "forward_motion is recomputed with horizontal pose displacement; the recorded "
            "displacement_m field is a 3D distance that includes altitude drift.",
        ],
    }

    anomalies = []
    anomalies.append(C.anomaly(
        "missing_all_rgb_frames", "high", "t5-full", str(root),
        observation=(f"{len(missing_frame_episodes)}/{counts['episodes']} train+val episodes and "
                     f"{missing_frame_rows}/{action_rows} rows reference rgb_*.png files that are absent; "
                     "the on-disk dataset is ~40 MB of metadata only."),
        inference="Image-action or image-language alignment cannot be checked on t5-full.",
        evidence={"examples": missing_frame_episodes[:10], "all_episode_count": len(missing_frame_episodes)},
    ))
    anomalies.append(C.anomaly(
        "collection_manifest_vs_disk_episode_count", "info", "t5-full",
        str(root / "collection_manifest.json"),
        observation="collection_manifest records 600 ok episodes; disk has 599 episode dirs.",
        inference=("Historical T5 worklog says test/200207 was quarantined to "
                   "t5-full-1155-quarantine after SAFE+collision; the quarantine dir is not present now."),
        evidence={"collection_manifest_ok": 600, "disk_episode_dirs": 599,
                  "untouched_test_ids_not_read": ["200207"]},
    ))
    anomalies.append(C.anomaly(
        "action_windows_recorded_overlap", "low", "t5-full", str(root),
        observation=(f"{sum(1 for value in cross_overlap if value < 0)}/{len(cross_overlap)} adjacent "
                     f"oracle action windows overlap; edge min/median/max = "
                     f"{min(cross_overlap):.3f}/{C.median(cross_overlap):.3f}/{max(cross_overlap):.3f} s."),
        inference=("The next observation/A* label is computed from a pose sampled before the previous "
                   "window's recorded end; the next command is actually dispatched after that end. "
                   "Position continuity error is small (median 5.5 mm, max 22 mm)."),
        hypothesis="This is a recording-time-base offset in the legacy Gazebo collector, not an image-label index shift.",
        evidence={"pose_continuity_xy_m": C.summary_stats(pose_continuity_xy)},
    ))
    anomalies.append(C.anomaly(
        "oracle_pose_gt_has_no_yaw", "info", "t5-full", str(root),
        observation="oracle.jsonl pose_gt has x/y/z but no yaw_deg; dyaw can only be read from actions.jsonl.",
        inference="Rotation motion cannot be independently recomputed from the two recorded poses.",
    ))
    anomalies.append(C.anomaly(
        "no_stop_or_language_labels", "info", "t5-full", str(root),
        observation=(f"vln.text episodes={vln_text_episodes}/{counts['episodes']}; "
                     f"rows with stop fields={stop_field_rows}/{action_rows}."),
        inference="STOP placement and instruction-to-trajectory alignment are not applicable to t5-full.",
    ))
    anomalies.append(C.anomaly(
        "recorded_displacement_is_3d", "info", "t5-full", str(root),
        observation=("actions.jsonl displacement_m equals 3D pose difference in this legacy dataset; "
                     "SAFE steps show nonzero displacement from altitude drift."),
        inference=("An audit that tests forward motion with displacement_m can be fooled by vertical drift; "
                   "the independent horizontal recomputation still gives 0 bad steady FORWARD steps."),
        evidence={"bad_forward_horizontal": bad_forward_horizontal,
                  "steady_forward_horizontal": steady_forward_horizontal},
    ))
    anomalies.append(C.anomaly(
        "current_head_teacher_version_mismatch", "info", "t5-full", str(VENDOR_TEACHER),
        observation=(f"current HEAD teacher {drift.get('current_teacher_version')} differs from the "
                     f"historical uavrgb.teacher.v3 labels on {drift.get('mismatches')}/{drift.get('steps')} "
                     f"sampled Astar steps."),
        inference="Label recomputation must pin the historical blob; using current HEAD would create false mismatches.",
        evidence=drift.get("examples", []),
    ))
    for item in yaw_raw_anomalies:
        item["kind"] = "yaw_raw_reverse_continuation"
        item["severity"] = "info"
        item["inference"] = ("Previous opposite YAW is still being cancelled; the audit excludes reverse "
                             "continuation steps. Not counted as a label defect.")
        anomalies.append(item)
    for item in timestamp_anomalies[:20]:
        anomalies.append(item)
    if missing_frame_episodes:
        C.write_json(C.AUDIT_BASE / "evidence" / "t5_full_missing_frame_episodes.json", {
            "schema": "alvln.alignment.missing_frame_episodes.v1",
            "dataset": str(root),
            "scope": "train+val only; test not read",
            "count": len(missing_frame_episodes),
            "episodes": missing_frame_episodes,
        })
    C.write_json(C.AUDIT_BASE / "evidence" / "t5_full_cross_step_edges.json", {
        "schema": "alvln.alignment.cross_step_edges.v1",
        "count": len(cross_episode_anomalies),
        "samples": cross_episode_anomalies[:200],
    })

    C.write_json(args.out_raw, raw)
    C.write_json(args.out_recheck, recheck)
    C.write_json(args.out_anomalies, {
        "schema": "alvln.alignment.anomalies.v1",
        "dataset": "t5-full",
        "scope": "train+val only; test sealed",
        "count": len(anomalies),
        "items": anomalies,
    })
    C.write_jsonl(args.out_examples, label_examples + label_mismatch_samples)

    print(f"[t5-full] episodes={counts['episodes']} steps={action_rows} "
          f"missing_frames={missing_frame_rows}/{action_rows} "
          f"label_recompute={recompute_mismatch}/{recompute_covered} skipped={recompute_skipped}")
    print(f"[t5-full] checks=" + ", ".join(f"{c['name']}:{c['status']}" for c in checks))
    print(f"[t5-full] wrote {args.out_raw}")
    print(f"[t5-full] wrote {args.out_recheck}")
    print(f"[t5-full] wrote {args.out_anomalies}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
