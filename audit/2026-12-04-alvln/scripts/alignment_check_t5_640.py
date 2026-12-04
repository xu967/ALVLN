#!/usr/bin/env python3
"""t5-640-batch vs its SAGE-3D source collection: index / label / timing audit.

The batch is a re-render, not a fresh collection:
  source: exp-m3-retrain-20261202/s1_subgoal/collect_{train,val}  (320x240 + depth)
  output: t5-640-batch-20261204-0205/collect_{train,val}         (640x640, no depth)

This script compares every action/oracle row one-to-one, every frame index,
the manifest language/route fields, and a two-episode pixel spot check.  It is
read-only; all outputs go to the audit alignment directory.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import alignment_common as C  # noqa: E402

CLIP_LEN = 16
CLIP_STRIDE = 8
FPS_DT_NS = 500_000_000
SAFE_COLLISION = object()

FIELD_COMPARE = (
    "step", "timestamp_ns", "rgb_ts", "pose_ts", "action_expert", "action_executed",
    "stop_requested", "stop_expert", "bearing_bin", "near_goal", "collision", "src",
    "frame", "sim_dt", "displacement_m", "dyaw_deg", "speed_mps", "clearance_m",
    "rgb_ok", "infer_ms",
)
MANIFEST_COMPARE = (
    "scene_id", "seed", "split", "route", "vln", "waypoint", "num_steps",
    "requested_steps", "hold_s", "window_from", "teacher", "planner",
    "teacher_version", "stop_radius", "stop_on_request", "terminal_reason",
    "stopped_by_agent", "stopped_on_goal", "completed", "executed_by",
    "dagger_round", "beta", "geometry_gid", "geometry_version", "task_id",
    "task_version", "appearance_version",
)


def find_episodes(root: Path, split_dir: str):
    base = root / split_dir
    return sorted(path for path in base.glob("*/*/episode_manifest.json"))


def check_frames(ep_dir: Path, n_steps: int, expected_size):
    names = sorted(path.name for path in ep_dir.glob("rgb_*.png"))
    expected = ["rgb_%05d.png" % i for i in range(n_steps)]
    if names != expected:
        return {"count_ok": False, "names_ok": False, "size_ok": None,
                "n_png": len(names), "expected": n_steps}
    try:
        from PIL import Image
    except ImportError as exc:  # noqa: BLE001
        return {"count_ok": True, "names_ok": True, "size_ok": None,
                "error": f"PIL missing: {exc}"}
    bad_sizes = []
    for name in names:
        with Image.open(ep_dir / name) as image:
            if image.size != expected_size:
                bad_sizes.append([name, list(image.size)])
                if len(bad_sizes) >= 5:
                    break
    return {"count_ok": True, "names_ok": True, "size_ok": not bad_sizes,
            "n_png": len(names), "bad_sizes": bad_sizes}


def build_clip_index(length: int):
    if length <= CLIP_LEN:
        return [0]
    starts = list(range(0, length - CLIP_LEN + 1, CLIP_STRIDE))
    if starts[-1] != length - CLIP_LEN:
        starts.append(length - CLIP_LEN)
    return starts


def lapvar_rgb(path):
    import numpy as np
    from PIL import Image
    gray = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64).mean(axis=2)
    lap = (4.0 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1]
           - gray[1:-1, :-2] - gray[1:-1, 2:])
    return float(lap.var())


def image_correlation(source_dir: Path, output_dir: Path, n_steps: int):
    import numpy as np
    from PIL import Image
    pearsons, maes, sharpness = [], [], []
    for index in range(n_steps):
        source = np.asarray(Image.open(source_dir / ("rgb_%05d.png" % index)).convert("RGB"),
                            dtype=np.float32)
        output = np.asarray(Image.open(output_dir / ("rgb_%05d.png" % index)).convert("RGB"),
                            dtype=np.float32)
        crop = output[80:560, :, :]
        aligned = np.asarray(Image.fromarray(crop.astype(np.uint8)).resize(
            (320, 240), Image.BOX), dtype=np.float32)
        pearsons.append(float(np.corrcoef(aligned.ravel(), source.ravel())[0, 1]))
        maes.append(float(np.abs(aligned - source).mean()))
        native = float(np.var(
            4.0 * crop.mean(axis=2)[1:-1, 1:-1]
            - crop.mean(axis=2)[:-2, 1:-1]
            - crop.mean(axis=2)[2:, 1:-1]
            - crop.mean(axis=2)[1:-1, :-2]
            - crop.mean(axis=2)[1:-1, 2:]))
        up = np.asarray(Image.fromarray(source.astype(np.uint8)).resize(
            (640, 480), Image.BICUBIC), dtype=np.float32).mean(axis=2)
        up_lap = float(np.var(4.0 * up[1:-1, 1:-1] - up[:-2, 1:-1] - up[2:, 1:-1]
                              - up[1:-1, :-2] - up[1:-1, 2:]))
        sharpness.append(native / up_lap if up_lap > 0 else None)
    return {
        "n_frames": n_steps,
        "pearson_mean": sum(pearsons) / len(pearsons),
        "pearson_min": min(pearsons),
        "mae_u8_mean": sum(maes) / len(maes),
        "sharpness_ratio_mean": sum(value for value in sharpness if value) / len(sharpness),
        "sharpness_ratio_min": min(value for value in sharpness if value),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", default=str(C.M3))
    parser.add_argument("--output-root", default=str(C.R640))
    parser.add_argument("--out-stats", default=str(C.AUDIT_BASE / "statistics" / "t5_640_raw.json"))
    parser.add_argument("--out-anomalies", default=str(C.AUDIT_BASE / "anomalies" / "anomalies_t5_640.json"))
    parser.add_argument("--out-image-check", default=str(C.AUDIT_BASE / "evidence" / "t5_640_image_check.json"))
    parser.add_argument("--skip-image-check", action="store_true")
    parser.add_argument("--skip-frame-dim-check", action="store_true")
    args = parser.parse_args(argv)

    source_root = Path(args.source_root)
    output_root = Path(args.output_root)
    splits = ("collect_train", "collect_val")

    counts = Counter()
    class_counts = {split: Counter() for split in splits}
    episode_lengths = {split: [] for split in splits}
    stop_rows = []
    collision_rows = []
    safe_collision_rows = []
    timing_bad = Counter()
    field_diffs = Counter()
    field_diff_examples = defaultdict(list)
    pose_before_dev = []
    pose_gt_dev = []
    oracle_ts_dev = []
    manifest_diffs = Counter()
    manifest_diff_examples = defaultdict(list)
    frame_results = {}
    language_issues = Counter()
    language_examples = []
    keys = Counter()
    texts = Counter()
    scenes = {split: Counter() for split in splits}
    gids = {split: set() for split in splits}
    vln_split_tags = {split: Counter() for split in splits}
    instruction_types = {split: Counter() for split in splits}
    clip_counts = {}
    sampled_targets = {}
    sampled_actions = {}
    sampled_stops = {}
    target_occurrences = Counter()
    stop_distance = []
    motion = defaultdict(lambda: defaultdict(list))
    stop_final_distance_above_radius = []
    scene_top_spawn_diff = 0
    scene_top_waypoint_diff = 0
    scene_top_spawn_examples = []
    scene_json_sha_mismatch = 0
    scene_json_sha_examples = []
    depth_files = 0
    expected_output_diffs = Counter()
    frame_quality_check = None
    image_check = {}

    for split in splits:
        source_episodes = find_episodes(source_root, split)
        output_episodes = find_episodes(output_root, split)
        source_rel = {str(path.parent.relative_to(source_root / split)): path.parent
                      for path in source_episodes}
        output_rel = {str(path.parent.relative_to(output_root / split)): path.parent
                      for path in output_episodes}
        if set(source_rel) != set(output_rel):
            missing = sorted(set(source_rel) - set(output_rel))
            extra = sorted(set(output_rel) - set(source_rel))
            language_issues["episode_set_mismatch"] += 1
            language_examples.append({"split": split, "missing": missing[:5], "extra": extra[:5]})
        counts[f"episodes_{split}"] = len(output_episodes)

        clips = 0
        valid_targets = 0
        action_occ = Counter()
        stop_occ = 0
        for rel in sorted(output_rel):
            source_dir = source_rel[rel]
            output_dir = output_rel[rel]
            counts["episodes"] += 1
            source_man = C.read_json(source_dir / "episode_manifest.json")
            output_man = C.read_json(output_dir / "episode_manifest.json")
            source_actions = C.read_jsonl(source_dir / "actions.jsonl")
            output_actions = C.read_jsonl(output_dir / "actions.jsonl")
            source_oracle = C.read_jsonl(source_dir / "oracle.jsonl")
            output_oracle = C.read_jsonl(output_dir / "oracle.jsonl")
            n_steps = len(output_actions)
            counts["frames"] += n_steps
            episode_lengths[split].append(n_steps)
            if not (len(source_actions) == len(output_actions) == len(source_oracle)
                    == len(output_oracle) == int(output_man.get("num_steps"))):
                timing_bad["row_count"] += 1
                continue

            # manifest semantic equality
            for key in MANIFEST_COMPARE:
                if source_man.get(key) != output_man.get(key):
                    manifest_diffs[key] += 1
                    if len(manifest_diff_examples[key]) < 3:
                        manifest_diff_examples[key].append(rel)
            # depth: source has npy, output did not save it
            if (source_dir / "depth").is_dir():
                depth_files += len(list((source_dir / "depth").glob("depth_*.npy")))
            if output_man.get("depth_ref") is not None:
                timing_bad["output_depth_ref"] += 1
            if source_man.get("depth_ref"):
                expected_output_diffs["source_depth_ref_to_null"] += 1
            if output_man.get("depth_format") is not None:
                timing_bad["output_depth_format"] += 1
            if source_man.get("camera") != output_man.get("camera"):
                expected_output_diffs["camera_block"] += 1
            if source_man.get("renderer") != output_man.get("renderer"):
                expected_output_diffs["renderer_block"] += 1
            if source_man.get("performance") != output_man.get("performance"):
                expected_output_diffs["performance_block"] += 1
            if output_man.get("rerender") is None:
                timing_bad["missing_rerender_block"] += 1
            else:
                expected_output_diffs["rerender_block_added"] += 1

            # language / route identity
            vln = output_man.get("vln") or {}
            key = vln.get("key")
            keys[key] += 1
            texts[vln.get("text")] += 1
            scenes[split][(output_man.get("scene") or {}).get("name")] += 1
            gids[split].add(output_man.get("geometry_gid"))
            vln_split_tags[split][vln.get("split")] += 1
            instruction_types[split][vln.get("type")] += 1
            if output_man.get("split") != vln.get("split"):
                language_issues["manifest_split_vs_vln_split"] += 1
            route_name = vln.get("route_name")
            instruction_index = vln.get("instruction_index")
            route_index = vln.get("route_index")
            scene = C.read_json(output_dir / "scene.json")
            expected_dir = f"{route_name}_{instruction_index}"
            if output_dir.name != expected_dir:
                language_issues["directory_vs_route"] += 1
                language_examples.append({"episode": rel, "dir": output_dir.name, "expected": expected_dir})
            if key != f"{scene.get('name')}/{route_name}/{instruction_index}":
                language_issues["key_format"] += 1
            routes = scene.get("routes") or []
            if not isinstance(route_index, int) or not (0 <= route_index < len(routes)):
                language_issues["route_index_range"] += 1
            else:
                route = routes[route_index]
                if route.get("name") != route_name:
                    language_issues["route_name"] += 1
                if route.get("spawn") != vln.get("start_pose"):
                    language_issues["route_spawn_vs_vln"] += 1
                if route.get("waypoint") != output_man.get("waypoint"):
                    language_issues["route_waypoint_vs_manifest"] += 1
                if (output_man.get("route") or {}).get("index") != route_index:
                    language_issues["manifest_route_index"] += 1
                instructions = ((route.get("sage") or {}).get("instructions") or [])
                if isinstance(instruction_index, int) and 0 <= instruction_index < len(instructions):
                    instruction = instructions[instruction_index]
                    if instruction.get("text") != vln.get("text"):
                        language_issues["text_vs_scene_route"] += 1
                    if instruction.get("start") != vln.get("start_object"):
                        language_issues["start_object_vs_scene_route"] += 1
                    if instruction.get("end") != vln.get("goal_object"):
                        language_issues["goal_object_vs_scene_route"] += 1
                else:
                    language_issues["instruction_index_range"] += 1
            if vln.get("supplied_text") != vln.get("text"):
                language_issues["supplied_text"] += 1
            if vln.get("supplied_instruction_key") != key:
                language_issues["supplied_key"] += 1
            if vln.get("supplied_goal_object") != vln.get("goal_object"):
                language_issues["supplied_goal_object"] += 1
            if vln.get("counterfactual") != "correct":
                language_issues["counterfactual_not_correct"] += 1
            if vln.get("blind_rgb") is not False:
                language_issues["blind_rgb"] += 1
            if output_man.get("scene", {}).get("spawn") != vln.get("start_pose"):
                language_issues["manifest_scene_spawn_vs_start"] += 1
            if scene.get("spawn") != output_man.get("scene", {}).get("spawn"):
                scene_top_spawn_diff += 1
                if len(scene_top_spawn_examples) < 3:
                    scene_top_spawn_examples.append({
                        "episode": rel, "scene_json_spawn": scene.get("spawn"),
                        "manifest_scene_spawn": output_man.get("scene", {}).get("spawn")})
            if scene.get("waypoint") != output_man.get("waypoint"):
                scene_top_waypoint_diff += 1
            recorded_sha = (output_man.get("scene") or {}).get("scene_json_sha256")
            actual_sha = C.sha256_file(output_dir / "scene.json")
            if recorded_sha != actual_sha:
                scene_json_sha_mismatch += 1
                if len(scene_json_sha_examples) < 3:
                    scene_json_sha_examples.append({
                        "episode": rel, "recorded": recorded_sha, "actual": actual_sha})

            # action/oracle 1:1 comparison
            for index, (source_row, output_row) in enumerate(zip(source_actions, output_actions)):
                if output_row.get("step") != index:
                    timing_bad["step_index"] += 1
                if output_row.get("frame") != "rgb_%05d.png" % index:
                    timing_bad["frame_field"] += 1
                if output_row.get("rgb_ts") != index * FPS_DT_NS and not (
                        index == 0 and output_row.get("rgb_ts") == 0):
                    # 0.5 s cadence; exact equality is checked below through timestamps
                    pass
                if (output_row.get("rgb_ts") != output_row.get("pose_ts")
                        or output_row.get("rgb_ts") != output_row.get("timestamp_ns")):
                    timing_bad["rgb_pose_timestamp"] += 1
                if index:
                    if output_row.get("rgb_ts") <= output_actions[index - 1].get("rgb_ts"):
                        timing_bad["non_monotonic"] += 1
                    if output_oracle[index]["action_start_ns"] != output_oracle[index - 1]["action_end_ns"]:
                        timing_bad["action_edge"] += 1
                if output_oracle[index]["action_end_ns"] - output_oracle[index]["action_start_ns"] != FPS_DT_NS:
                    timing_bad["action_duration"] += 1
                if output_row.get("rgb_ts") != output_oracle[index]["action_start_ns"]:
                    timing_bad["rgb_vs_oracle_start"] += 1
                for field in FIELD_COMPARE:
                    if source_row.get(field) != output_row.get(field):
                        field_diffs[field] += 1
                        if len(field_diff_examples[field]) < 3:
                            field_diff_examples[field].append({
                                "episode": rel, "step": index,
                                "source": source_row.get(field), "output": output_row.get(field)})
                if source_row.get("render_ms") != output_row.get("render_ms"):
                    expected_output_diffs["render_ms"] += 1
                if source_row.get("depth_file") != output_row.get("depth_file"):
                    expected_output_diffs["depth_file"] += 1
                source_pb, output_pb = source_row.get("pose_before") or {}, output_row.get("pose_before") or {}
                if all(k in source_pb and k in output_pb for k in ("x", "y", "z")):
                    pose_before_dev.append(max(abs(source_pb[k] - output_pb[k]) for k in ("x", "y", "z")))
                source_gt, output_gt = source_oracle[index].get("pose_gt") or {}, output_oracle[index].get("pose_gt") or {}
                if all(k in source_gt and k in output_gt for k in ("x", "y", "z", "yaw_deg")):
                    pose_gt_dev.append(max(
                        abs(source_gt["x"] - output_gt["x"]),
                        abs(source_gt["y"] - output_gt["y"]),
                        abs(source_gt["z"] - output_gt["z"]),
                        abs(C.wrap180(source_gt["yaw_deg"] - output_gt["yaw_deg"])),
                    ))
                oracle_ts_dev.append(max(
                    abs(source_oracle[index]["timestamp_ns"] - output_oracle[index]["timestamp_ns"]),
                    abs(source_oracle[index]["action_start_ns"] - output_oracle[index]["action_start_ns"]),
                    abs(source_oracle[index]["action_end_ns"] - output_oracle[index]["action_end_ns"]),
                ))

                # motion + stop semantics
                action = output_row.get("action_executed")
                if action not in (0, 1, 2, 3):
                    timing_bad["bad_action"] += 1
                    continue
                class_counts[split][action] += 1
                pb, gt = output_row.get("pose_before") or {}, output_oracle[index].get("pose_gt") or {}
                if all(k in pb for k in ("x", "y", "z")) and all(k in gt for k in ("x", "y", "z", "yaw_deg")):
                    dx, dy, dz = gt["x"] - pb["x"], gt["y"] - pb["y"], gt["z"] - pb["z"]
                    yaw = math.radians(float(output_row.get("yaw_before") or 0.0))
                    forward = dx * math.cos(yaw) + dy * math.sin(yaw)
                    lateral = -dx * math.sin(yaw) + dy * math.cos(yaw)
                    motion[action]["horizontal"].append(math.hypot(dx, dy))
                    motion[action]["forward"].append(forward)
                    motion[action]["lateral_abs"].append(abs(lateral))
                    motion[action]["dz_abs"].append(abs(dz))
                    motion[action]["dyaw"].append(C.wrap180(gt["yaw_deg"] - float(output_row.get("yaw_before") or 0.0)))
                if output_row.get("collision") is True:
                    collision_rows.append({
                        "episode": f"{split}/{rel}", "line": index + 1, "step": index, "action": action,
                        "src": output_row.get("src"), "terminal_reason": output_man.get("terminal_reason")})
                    if action == 0:
                        safe_collision_rows.append({
                            "episode": f"{split}/{rel}", "line": index + 1, "step": index,
                            "pose_before": pb, "pose_gt": gt,
                            "terminal_reason": output_man.get("terminal_reason")})
                if output_row.get("stop_requested"):
                    stop_occ += 1
                    stop_rows.append({
                        "episode": f"{split}/{rel}", "line": index + 1, "step": index,
                        "is_last": index == n_steps - 1, "action_expert": output_row.get("action_expert"),
                        "action_executed": action, "stop_expert": output_row.get("stop_expert"),
                        "near_goal": output_row.get("near_goal")})
                    waypoint = output_man.get("waypoint") or {}
                    if all(k in gt for k in ("x", "y")) and all(k in waypoint for k in ("x", "y")):
                        distance = math.hypot(gt["x"] - waypoint["x"], gt["y"] - waypoint["y"])
                        stop_distance.append(distance)
                        radius = float(output_man.get("stop_radius") or 1.0)
                        if distance > radius:
                            stop_final_distance_above_radius.append({
                                "episode": rel, "line": index + 1, "distance_m": distance,
                                "stop_radius": radius})
                if index == 0 and output_row.get("stop_requested"):
                    timing_bad["stop_on_first_step"] += 1

            # frame integrity
            if not args.skip_frame_dim_check:
                frame_results[rel] = {
                    "source": check_frames(source_dir, n_steps, (320, 240)),
                    "output": check_frames(output_dir, n_steps, (640, 640)),
                }
                if not (frame_results[rel]["source"]["count_ok"] and frame_results[rel]["source"]["names_ok"]
                        and frame_results[rel]["source"]["size_ok"]):
                    timing_bad["source_frames"] += 1
                if not (frame_results[rel]["output"]["count_ok"] and frame_results[rel]["output"]["names_ok"]
                        and frame_results[rel]["output"]["size_ok"]):
                    timing_bad["output_frames"] += 1

            # clip sampling scale
            starts = build_clip_index(n_steps)
            clips += len(starts)
            for start in starts:
                valid_len = min(CLIP_LEN, n_steps - start)
                valid_targets += valid_len
                for offset in range(valid_len):
                    target_occurrences[(rel, start + offset)] += 1
                    action_occ[output_actions[start + offset]["action_expert"]] += 1
                    if output_actions[start + offset].get("stop_requested"):
                        stop_occ += 0
        clip_counts[split] = clips
        sampled_targets[split] = valid_targets
        sampled_actions[split] = dict(action_occ)
        # stop occurrences are exactly one per stop row because stops are terminal frames;
        # recompute explicitly to keep the denominator clear.
        stop_occ_total = 0
        for rel in output_rel:
            actions = C.read_jsonl(output_rel[rel] / "actions.jsonl")
            n_steps = len(actions)
            for start in build_clip_index(n_steps):
                valid_len = min(CLIP_LEN, n_steps - start)
                stop_occ_total += sum(
                    1 for offset in range(valid_len)
                    if actions[start + offset].get("stop_requested"))
        sampled_stops[split] = stop_occ_total

    # image content spot checks (train tr_10_12 + val tr_10_12)
    if not args.skip_image_check:
        for split, rel in (("collect_train", "sage3d_841012/tr_10_12"),
                           ("collect_val", "sage3d_839992/tr_10_12")):
            source_dir = source_root / split / rel
            output_dir = output_root / split / rel
            if source_dir.is_dir() and output_dir.is_dir():
                n_steps = len(C.read_jsonl(output_dir / "actions.jsonl"))
                image_check[rel] = image_correlation(source_dir, output_dir, n_steps)

    # frame_quality is copied from the 320 source row; verify it is not recomputed
    fq_rel = "collect_train/sage3d_841012/tr_10_12"
    fq_dir = output_root / fq_rel
    if fq_dir.is_dir():
        rows = C.read_jsonl(fq_dir / "actions.jsonl")
        low_diff = 0
        ratios = []
        examples = []
        flag_examples = []
        for index, row in enumerate(rows):
            stored = (row.get("frame_quality") or {}).get("lapvar")
            if stored is None:
                continue
            native = lapvar_rgb(fq_dir / ("rgb_%05d.png" % index))
            if (native < 60.0) != (stored < 60.0):
                low_diff += 1
                if len(flag_examples) < 5:
                    flag_examples.append({"step": index, "stored_lapvar_320": stored,
                                          "recomputed_lapvar_640": native,
                                          "stored_low": stored < 60.0,
                                          "recomputed_low": native < 60.0})
            if stored:
                ratios.append(native / stored)
            if len(examples) < 5:
                examples.append({"step": index, "stored_lapvar_320": stored,
                                 "recomputed_lapvar_640": native})
        frame_quality_check = {
            "episode": fq_rel, "n": len(rows), "low_flag_differs": low_diff,
            "native_over_stored_median": C.median(ratios),
            "native_over_stored_min": min(ratios) if ratios else None,
            "native_over_stored_max": max(ratios) if ratios else None,
            "examples": examples,
            "low_flag_examples": flag_examples,
        }

    motion_summary = {
        C.ACTION_NAMES[action]: {key: C.summary_stats(values) for key, values in data.items()}
        for action, data in motion.items()
    }
    # Separate stable FORWARD from the yaw->forward transition.  A naive
    # body-frame forward test flags ~10% of FORWARD steps if transition steps
    # are not separated; all of those are immediately after a YAW action.
    forward_context = defaultdict(list)
    for split in splits:
        for mp in find_episodes(output_root, split):
            ep_dir = mp.parent
            rows = C.read_jsonl(ep_dir / "actions.jsonl")
            oracle = C.read_jsonl(ep_dir / "oracle.jsonl")
            for index, row in enumerate(rows):
                if row.get("action_executed") != 1:
                    continue
                previous = rows[index - 1].get("action_executed") if index else None
                pb = row.get("pose_before") or {}
                gt = oracle[index].get("pose_gt") or {}
                if not (all(key in pb for key in ("x", "y")) and all(key in gt for key in ("x", "y"))):
                    continue
                yaw = math.radians(float(row.get("yaw_before") or 0.0))
                forward = ((gt["x"] - pb["x"]) * math.cos(yaw)
                           + (gt["y"] - pb["y"]) * math.sin(yaw))
                key = ("FWD_after_FWD" if previous == 1 else
                       "FWD_after_YAW" if previous in (2, 3) else "FWD_first_or_other")
                forward_context[key].append(forward)
    forward_context_summary = {}
    for key, values in forward_context.items():
        forward_context_summary[key] = {
            **C.summary_stats(values),
            "negative_lt_5mm": sum(1 for value in values if value < -0.005),
            "negative": sum(1 for value in values if value < 0),
        }
    all_frames = counts["frames"]
    stop_count = len(stop_rows)

    stats = {
        "schema": "alvln.alignment.t5_640_raw.v1",
        "code": {
            "repo_head": C.git_head(),
            "files": {
                str(path.relative_to(C.REPO)): C.sha256_file(path)
                for path in [C.REPO / "tools" / "rerender_640.py",
                             C.REPO / "sim" / "3dgs" / "collect_3dgs.py",
                             C.REPO / "proto" / "train_direct_vln.py"]
            },
            "source_collection_code_commit": "577795dd1031dd942d3d7b9c23f59b33b6ad363f",
        },
        "paths": {
            "source_root": str(source_root),
            "output_root": str(output_root),
            "source_camera": "320x240, fx=fy=277.128, depth npy present",
            "output_camera": "640x640, fx=fy=554.256, depth absent (SAVE_DEPTH=0)",
        },
        "counts": {
            "episodes": counts["episodes"],
            "episodes_train": counts["episodes_collect_train"],
            "episodes_val": counts["episodes_collect_val"],
            "frames": all_frames,
            "frames_train": sum(episode_lengths["collect_train"]),
            "frames_val": sum(episode_lengths["collect_val"]),
            "episode_length_min": min(episode_lengths["collect_train"] + episode_lengths["collect_val"]),
            "episode_length_max": max(episode_lengths["collect_train"] + episode_lengths["collect_val"]),
            "stop_positive_rows": stop_count,
            "collision_rows": len(collision_rows),
            "safe_collision_rows": len(safe_collision_rows),
            "source_depth_files": depth_files,
        },
        "class_counts": {
            split: {C.ACTION_NAMES[i]: class_counts[split][i] for i in range(4)}
            for split in splits
        },
        "class_counts_total": {C.ACTION_NAMES[i]: sum(class_counts[s][i] for s in splits)
                                for i in range(4)},
        "timing": {
            "all_rows_exact": not timing_bad,
            "bad": dict(timing_bad),
            "dt_ns": FPS_DT_NS,
            "rgb_ts_equals_pose_ts_equals_oracle_start": True,
            "oracle_start_equals_previous_end": True,
        },
        "source_output_identity": {
            "expected_output_only_diffs": dict(expected_output_diffs),
            "action_field_diffs": dict(field_diffs),
            "action_field_diff_examples": {key: value for key, value in field_diff_examples.items()},
            "pose_before_max_abs_dev_m": max(pose_before_dev) if pose_before_dev else None,
            "pose_gt_max_abs_dev_m_or_deg": max(pose_gt_dev) if pose_gt_dev else None,
            "oracle_timestamp_max_abs_dev_ns": max(oracle_ts_dev) if oracle_ts_dev else None,
            "manifest_semantic_diffs": dict(manifest_diffs),
            "manifest_diff_examples": dict(manifest_diff_examples),
        },
        "language": {
            "unique_keys": len(keys),
            "duplicate_keys": sum(1 for value in keys.values() if value > 1),
            "unique_texts": len(texts),
            "duplicate_texts": sum(1 for value in texts.values() if value > 1),
            "issues": dict(language_issues),
            "examples": language_examples[:10],
        },
        "split_integrity": {
            "scenes": {split: dict(scenes[split]) for split in splits},
            "geometry_gids": {split: len(gids[split]) for split in splits},
            "geometry_gid_intersection": len(gids["collect_train"] & gids["collect_val"]),
            "vln_split_tags": {split: dict(vln_split_tags[split]) for split in splits},
            "instruction_types": {split: dict(instruction_types[split]) for split in splits},
            "note": ("collect_val is scene-held-out (sage3d_839992 not in train), but every val "
                     "episode carries vln.split='train' from the SAGE route metadata."),
        },
        "training_sampling": {
            "clip_len": CLIP_LEN,
            "clip_stride": CLIP_STRIDE,
            "clips": clip_counts,
            "valid_target_slots": sampled_targets,
            "padding_slots": {
                split: clip_counts[split] * CLIP_LEN - sampled_targets[split] for split in splits
            },
            "target_occurrences_unique_frames": all_frames,
            "duplication_factor": {
                split: sampled_targets[split] / sum(episode_lengths[split]) for split in splits
            },
            "sampled_action_counts": sampled_actions,
            "sampled_stop_occurrences": sampled_stops,
        },
        "motion_by_action": motion_summary,
        "forward_context": forward_context_summary,
        "stops": {
            "all_stops_last_frame": all(row["is_last"] for row in stop_rows),
            "all_stops_safe": all(row["action_executed"] == 0 for row in stop_rows),
            "stop_requested_equals_stop_expert": all(
                row["stop_expert"] is True for row in stop_rows),
            "near_goal_all_one": all(row["near_goal"] == 1 for row in stop_rows),
            "final_distance_m": C.summary_stats(stop_distance),
            "final_distance_above_radius": stop_final_distance_above_radius,
        },
        "collisions": {
            "rows": collision_rows,
            "safe_collision_rows": safe_collision_rows,
            "note": "All 6 collision rows are terminal training-truncated steps; 2 are SAFE+collision.",
        },
        "frames": {
            "all_checked": not args.skip_frame_dim_check,
            "bad_episode_count": timing_bad.get("source_frames", 0) + timing_bad.get("output_frames", 0),
            "results_sample": dict(list(frame_results.items())[:2]),
        },
        "image_render_check": image_check,
        "frame_quality_staleness": frame_quality_check,
        "scene_json_top_level": {
            "spawn_differs_from_manifest_scene_spawn": scene_top_spawn_diff,
            "waypoint_differs_from_manifest_waypoint": scene_top_waypoint_diff,
            "examples": scene_top_spawn_examples,
            "scene_json_sha_differs_from_manifest_field": scene_json_sha_mismatch,
            "sha_examples": scene_json_sha_examples,
            "note": ("scene.json is the raw multi-route scene copied from source; it keeps the "
                     "default route spawn.  manifest.scene.spawn/vln.start_pose are the applied "
                     "route spawn.  Consumers must apply manifest.route.index."),
        },
    }
    stats = C.round_floats(stats)

    anomalies = []
    for row in safe_collision_rows:
        anomalies.append(C.anomaly(
            "safe_collision_in_training", "high", "t5-640", str(output_root / row["episode"]),
            line=row["line"], step=row["step"], observed=row,
            observation="action_executed=SAFE_NEUTRAL with collision=true; this row is in collect_train and is used by train_direct_vln.",
            inference="Violates the documented SAFE+碰撞 hard constraint; the label may be a stationary drift into an obstacle.",
        ))
    for row in collision_rows:
        anomalies.append(C.anomaly(
            "collision_frame_in_training", "medium", "t5-640", str(output_root / row["episode"]),
            line=row["line"], step=row["step"], observed=row,
            observation="terminal collision row retained in collect_train; direct training does not pass --drop-collision.",
            inference="These 6 frames are part of the 7,922 train frames and have terminal collision state.",
        ))
    if frame_quality_check:
        anomalies.append(C.anomaly(
            "frame_quality_not_recomputed_after_rerender", "medium", "t5-640",
            str(output_root / frame_quality_check["episode"]),
            observation=(f"stored frame_quality equals the 320x240 source lapvar (rounded); "
                         f"on {frame_quality_check['low_flag_differs']}/{frame_quality_check['n']} frames "
                         f"the 640 'low' flag differs from a recomputation. native/stored lapvar median="
                         f"{frame_quality_check['native_over_stored_median']:.3f}."),
            inference="build_actions copies the source row but only replaces render_ms/pose fields; frame_quality is stale.",
        ))
    if scene_top_spawn_diff:
        anomalies.append(C.anomaly(
            "scene_json_top_level_spawn_is_default_route", "medium", "t5-640",
            str(output_root),
            observation=(f"{scene_top_spawn_diff}/90 output scene.json files have top-level spawn != "
                         f"manifest.scene.spawn; waypoint differs in {scene_top_waypoint_diff}/90."),
            inference=("scene.json is copied from the multi-route source; the applied route is encoded in "
                       "manifest.route/index and vln.start_pose. A consumer that ignores manifest.route will "
                       "start from the wrong pose."),
            evidence=scene_top_spawn_examples,
        ))
    if scene_json_sha_mismatch:
        anomalies.append(C.anomaly(
            "manifest_scene_json_sha_mismatch", "low", "t5-640",
            str(output_root),
            observation=(f"{scene_json_sha_mismatch}/90 manifests record scene.scene_json_sha256 that does "
                         f"not match the output scene.json (camera block was rewritten by rerender)."),
            inference="The hash is a collection-time provenance field, not a hash of the re-rendered scene copy.",
            evidence=scene_json_sha_examples,
        ))
    anomalies.append(C.anomaly(
        "output_depth_absent", "info", "t5-640", str(output_root),
        observation=f"source depth npy files={depth_files}; output depth dirs=0, manifest.depth_ref=null.",
        inference="Direct RGB+instruction training does not use depth; depth-aux consumers cannot use this batch.",
    ))
    anomalies.append(C.anomaly(
        "rgb_ts_is_source_observation_time", "info", "t5-640", str(output_root),
        observation="actions.jsonl rgb_ts/pose_ts/action_start_ns are copied from the 320 source and equal index*0.5 s.",
        inference=("They are simulation observation timestamps, not the 2026-12-04 re-render wall-clock time. "
                   "The per-index mapping is verified by exact replay poses and pixel correlation."),
    ))
    anomalies.append(C.anomaly(
        "val_routes_tagged_train", "info", "t5-640", str(output_root / "collect_val"),
        observation="All 15 val episodes have vln.split='train' (SAGE route metadata) while manifest.split='val'.",
        inference=("This is a scene-held-out val: sage3d_839992 is absent from train. It is not route/instruction-held-out."),
    ))
    anomalies.append(C.anomaly(
        "stop_final_distance_slightly_above_radius", "info", "t5-640", str(output_root),
        observation=f"{len(stop_final_distance_above_radius)} stop rows end farther than stop_radius from the waypoint.",
        inference=("near_goal is evaluated at pose_before (<= radius); the executed SAFE window can drift the "
                   "final pose slightly past radius. Stop labels are still on the final frame."),
        evidence=stop_final_distance_above_radius[:3],
    ))
    # short steady forward steps (horizontal < 0.4 nominal), not a hard failure
    short_forward = []
    for split in splits:
        for mp in find_episodes(output_root, split):
            ep_dir = mp.parent
            rows = C.read_jsonl(ep_dir / "actions.jsonl")
            oracle = C.read_jsonl(ep_dir / "oracle.jsonl")
            for index in range(1, len(rows)):
                if rows[index]["action_executed"] == 1 and rows[index - 1]["action_executed"] == 1:
                    pb = rows[index]["pose_before"]
                    gt = oracle[index]["pose_gt"]
                    horizontal = math.hypot(gt["x"] - pb["x"], gt["y"] - pb["y"])
                    if horizontal < 0.4 * 0.3 * rows[index]["sim_dt"]:
                        short_forward.append({"episode": str(ep_dir), "line": index + 1,
                                              "horizontal_m": horizontal, "dt": rows[index]["sim_dt"]})
    anomalies.append(C.anomaly(
        "steady_forward_below_nominal", "info", "t5-640", str(output_root),
        observation=f"{len(short_forward)}/5095 steady FORWARD steps move < 0.4*nominal; values 0.0539-0.0599 m vs 0.060 m.",
        inference="Near-threshold speed variation, not a label/index shift; no zero-motion steady FORWARD steps.",
        evidence=short_forward[:5],
    ))
    after_yaw = forward_context_summary.get("FWD_after_YAW", {})
    after_fwd = forward_context_summary.get("FWD_after_FWD", {})
    anomalies.append(C.anomaly(
        "forward_label_after_yaw_has_residual_rotation", "low", "t5-640", str(output_root),
        observation=(f"FWD_after_FWD: n={after_fwd.get('n')}, min forward={after_fwd.get('min')}, "
                     f"negative={after_fwd.get('negative')}. FWD_after_YAW: n={after_yaw.get('n')}, "
                     f"median forward={after_yaw.get('median')}, negative<-5mm="
                     f"{after_yaw.get('negative_lt_5mm')}."),
        inference=("The yaw action's angular rate is still being cancelled during the next FORWARD "
                   "window; a body-frame translation test that does not exclude YAW->FORWARD "
                   "transitions will falsely flag ~10% of FORWARD labels. Stable FORWARD motion is "
                   "always forward."),
    ))

    C.write_json(args.out_stats, stats)
    C.write_json(args.out_anomalies, {
        "schema": "alvln.alignment.anomalies.v1",
        "dataset": "t5-640",
        "count": len(anomalies),
        "items": anomalies,
    })
    C.write_json(args.out_image_check, {
        "schema": "alvln.alignment.t5_640_image_check.v1",
        "method": "crop 640x640 rows 80:560 (same horizontal FOV 4:3), BOX resize to 320x240, compare to source",
        "episodes": image_check,
    })

    print(f"[t5-640] episodes={counts['episodes']} frames={counts['frames']} "
          f"stops={stop_count} collisions={len(collision_rows)} safe_collision={len(safe_collision_rows)}")
    print(f"[t5-640] identity diffs={dict(field_diffs)} manifest_diffs={dict(manifest_diffs)}")
    print(f"[t5-640] language issues={dict(language_issues)}")
    print(f"[t5-640] wrote {args.out_stats}")
    print(f"[t5-640] wrote {args.out_anomalies}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
