#!/usr/bin/env python3
"""Assemble the machine-readable STOP audit bundle (stop_stats.json).

Reads only audit outputs produced by the other scripts plus frozen experiment
JSON/CSV. No model inference, no GPU.
"""
import csv
import json
import math
import os
import statistics

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def radius_sensitivity(dataset, radii):
    steps = read_jsonl("stop_steps.jsonl")
    by = {}
    for row in steps:
        if row["dataset"] == dataset and row["dist_before_m"] is not None:
            by.setdefault(row["episode_key"], []).append(row)
    out = []
    for radius in radii:
        positive_rows = 0
        positive_episodes = 0
        last_frame_positive = 0
        negatives_inside = 0
        for rows in by.values():
            inside = [row for row in rows if row["dist_before_m"] <= radius]
            positive_rows += len(inside)
            positive_episodes += int(bool(inside))
            last_frame_positive += int(bool(rows) and rows[-1]["dist_before_m"] <= radius)
            negatives_inside += sum(1 for row in inside if not row["label_stop_requested"])
        out.append({"radius_m": radius, "positive_rows": positive_rows,
                    "positive_episodes": positive_episodes,
                    "last_frame_positive_episodes": last_frame_positive,
                    "unlabeled_rows_inside": negatives_inside})
    return out


def task73_summary():
    ep = "/root/rivermind-data/uav_rgb/task73-v1-cfsitl-Yqw7XH/episode/sage3d_839992/tr_1_0"
    rows = [json.loads(line) for line in open(os.path.join(ep, "actions.jsonl")) if line.strip()]
    trace = [json.loads(line) for line in open(os.path.join(ep, "direct_dino_trace.jsonl")) if line.strip()]
    manifest = json.load(open(os.path.join(ep, "episode_manifest.json")))
    waypoint = manifest["waypoint"]
    start = rows[0]["pose_before"]
    final = rows[-1]["pose_gt"]
    counts = {str(action): sum(1 for row in rows if row["action_executed"] == action)
              for action in range(4)}
    return {
        "path": ep,
        "steps": len(rows),
        "trace_rows": len(trace),
        "requested_steps": manifest.get("requested_steps"),
        "action_executed_counts": counts,
        "action_expert_counts": {str(action): sum(1 for row in rows if row["action_expert"] == action)
                                 for action in range(4)},
        "stop_requested_rows": sum(1 for row in rows if row.get("stop_requested") is True),
        "collision_rows": sum(1 for row in rows if row.get("collision") is True),
        "action_switches": sum(1 for left, right in zip(rows, rows[1:])
                               if left["action_executed"] != right["action_executed"]),
        "path_length_m": round(sum(row["displacement_m"] for row in rows), 4),
        "start_distance_to_waypoint_m": round(math.hypot(
            start["x"] - waypoint["x"], start["y"] - waypoint["y"]), 4),
        "min_distance_to_waypoint_m": round(min(math.hypot(
            row["pose_gt"]["x"] - waypoint["x"], row["pose_gt"]["y"] - waypoint["y"])
            for row in rows), 4),
        "final_distance_to_waypoint_m": round(math.hypot(
            final["x"] - waypoint["x"], final["y"] - waypoint["y"]), 4),
        "terminal_reason": manifest.get("terminal_reason"),
        "stopped_by_agent": manifest.get("stopped_by_agent"),
        "completed": manifest.get("completed"),
        "success": False,
        "note": "completed=true means the requested budget ran to completion, not task success; episodes.jsonl success=false, sr=0, ne=4.5769 m",
        "trace_limitation": "direct_dino_trace.jsonl has decision fields only (kind/action/stop_requested); raw stop logits are absent",
        "action_interface": "explicit stop_on_request=True; a bool STOP would force SAFE_NEUTRAL and end the episode; SAFE alone does not terminate",
        "counts_match_worklog": counts == {"0": 0, "1": 0, "2": 38, "3": 37},
    }


def main():
    scan = load("stop_label_scan.json")
    v1 = load("v1_stop_scores.json")
    visibility = load("goal_visibility_independent.json")
    integrity = load("data_integrity.json")
    v1_metrics = json.load(open("/root/rivermind-data/uav_rgb/exp-direct-dino-v1-20261204-025625/val_metrics.json"))
    v1_summary = json.load(open("/root/rivermind-data/uav_rgb/exp-direct-dino-v1-20261204-025625/run_summary.json"))
    v2_metrics = json.load(open("/root/rivermind-data/uav_rgb/exp-direct-dino-sqrtinv-v2-20261204-155000/val_metrics.json"))
    v2_summary = json.load(open("/root/rivermind-data/uav_rgb/exp-direct-dino-sqrtinv-v2-20261204-155000/run_summary.json"))
    memory = json.load(open("/root/rivermind-data/uav_rgb/exp-memory-ablation-v1-best-20261204-182700/results.json"))
    task73 = task73_summary()
    goal_categories = json.load(open(os.path.join(HERE, "goal_category_coverage.json")))

    positive_rows = v1["positive_rows"]
    positive_distances = [row["distance_m"] for row in positive_rows]
    all_steps = read_jsonl("stop_steps.jsonl")
    val_steps = [row for row in all_steps if row["dataset"] == "t5_640_val"]
    train_steps = [row for row in all_steps if row["dataset"] == "t5_640_train"]
    penultimate = []
    for row in positive_rows:
        previous = [item for item in val_steps
                    if item["episode_key"] == row["episode_key"]
                    and item["step"] == row["step"] - 1]
        if previous:
            penultimate.append({"episode_key": row["episode_key"],
                                "distance_m": previous[0]["dist_before_m"],
                                "margin_to_radius_m": 1.0 - previous[0]["dist_before_m"]})
    out = {
        "schema": "uavrgb.stop_audit.v1",
        "generated_by": "assemble_stats.py",
        "inputs": {
            "label_scan": "stop_label_scan.json",
            "per_step": "stop_steps.jsonl",
            "v1_scores": "v1_stop_scores.json",
            "goal_visibility": "goal_visibility_independent.json",
            "integrity": "data_integrity.json",
            "goal_categories": "goal_category_coverage.json",
        },
        "stop_label_definition": {
            "status": "verified_from_code_and_data",
            "expert_condition": "hypot(pose_before.x - waypoint.x, pose_before.y - waypoint.y) <= stop_radius; z ignored",
            "stop_radius_640": 1.0,
            "source": "sim/3dgs/planner.py:425-431, sim/3dgs/collect_3dgs.py:489-491, manifest.stop_radius",
            "agreement_t5_640_val": "13/13 positive rows, 1006/1006 negative rows, 0 mismatches / 1019 rows",
            "agreement_t5_640_train": "59/59 positive rows, 7863/7863 negative rows, 0 mismatches / 7922 rows",
            "all_positive_rows": {
                "count": 72,
                "stop_expert_true": 72,
                "near_goal_1": 72,
                "action_expert_SAFE_NEUTRAL": 72,
                "action_executed_SAFE_NEUTRAL": 72,
                "stop_is_final_row": 72,
            },
        },
        "datasets": scan["datasets"],
        "t5_full_1155": {
            "counts": integrity["t5_full_1155"]["counts"],
            "stop_requested_fields": 0,
            "waypoint_fields": 0,
            "label_rows_available": 0,
            "note": "not usable for STOP supervision/recompute; the 13 val positives are t5-640 collect_val only. test counted only, not read.",
        },
        "radius_sensitivity": {
            "t5_640_val": radius_sensitivity("t5_640_val",
                                             [0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.5]),
            "t5_640_train": radius_sensitivity("t5_640_train",
                                               [0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.5]),
            "interpretation": "At the recorded 1.0 m radius the data has 13 val / 59 train positives; at 0.8 m there are 0/0; at 1.1 m there are 23/115 rows. The STOP class exists only in a thin 0.86-1.0 m shell.",
        },
        "stop_boundary": {
            "val_positive_distance_m": {
                "min": min(positive_distances), "median": statistics.median(positive_distances),
                "max": max(positive_distances),
                "margin_to_radius_min": min(1.0 - value for value in positive_distances),
                "margin_to_radius_median": statistics.median(1.0 - value for value in positive_distances),
                "margin_to_radius_max": max(1.0 - value for value in positive_distances),
            },
            "penultimate_row_distance_m": {
                "n": len(penultimate), "min": min(item["distance_m"] for item in penultimate),
                "median": statistics.median(item["distance_m"] for item in penultimate),
                "max": max(item["distance_m"] for item in penultimate),
                "all_just_outside_radius": all(item["distance_m"] > 1.0 for item in penultimate),
            },
            "train_budget_episodes_ending_inside_radius_without_stop": [
                {"episode": "sage3d_841012/tr_19_8", "last_pose_distance_m": 0.8363,
                 "last_pose_before_distance_m": 1.0198, "rows": 79},
                {"episode": "sage3d_841012/tr_27_2", "last_pose_distance_m": 0.9365,
                 "last_pose_before_distance_m": 1.0920, "rows": 68},
                {"episode": "sage3d_841150/tr_4_5", "last_pose_distance_m": 0.9446,
                 "last_pose_before_distance_m": 1.1046, "rows": 112},
            ],
            "note": "STOP is checked before the action, so a step that ends inside 1 m is labeled negative; only the next action-time pose is positive. Three train episodes ended the budget inside 1 m and have no STOP label.",
        },
        "v1_v2_stop_metrics": {
            "v1": {
                "val_metrics": v1_metrics["metrics"]["stop"],
                "denominators": v1_metrics["denominators"],
                "train": v1_summary["best_val"],
                "best_epoch": v1_summary["best_checkpoint"]["epoch"],
                "selection_metric": "action macro-F1 (stop head not used for selection)",
                "stop_auc_by_epoch": [0.7044, 0.7441, 0.6438, 0.7230, 0.6681, 0.5862],
            },
            "v2": {
                "val_metrics": v2_metrics["metrics"]["stop"],
                "denominators": v2_metrics["denominators"],
                "train": v2_summary["best_val"],
                "best_epoch": v2_summary["best_checkpoint"]["epoch"],
                "selection_metric": "action macro-F1 (stop head not used for selection)",
                "stop_auc_by_epoch": [0.7019, 0.7212, 0.6669, 0.7069, 0.6069, 0.5454],
                "note": "action weighting sqrt_inverse vs v1 inverse; all else same data/seed/model",
            },
            "threshold": 0.5,
            "threshold_source": "proto/direct_vln.py:327 and proto/train_direct_vln.py:427 hardcode 0.5; no checkpoint threshold field in v1/v2",
            "per_sample_limitation": "v2 has no per-step prediction file; only aggregate TP/FP/FN/TN and AUC are available. v1 per-step scores come from the frozen-v1 memory-ablation per_step.csv.",
        },
        "v1_per_sample": {
            "rows": v1["rows"], "positives": v1["positives"], "negatives": v1["negatives"],
            "reset16": v1["arms"]["reset16"],
            "carry_episode": v1["arms"]["carry_episode"],
            "false_positive_frames": {
                "reset16": [
                    {"episode": "sage3d_839992/tr_12_13", "step": 19, "score": 0.5675,
                     "distance_m": 5.6026, "frame": "rgb_00019.png"},
                    {"episode": "sage3d_839992/tr_13_0", "step": 51, "score": 0.5209,
                     "distance_m": 4.8826, "frame": "rgb_00051.png"},
                ],
                "carry_episode": "6 frames >=0.5, all in tr_12_13 steps 18-22 and tr_13_0 step 51; distances 4.88-5.74 m",
            },
            "threshold_sensitivity_note": "At 0.4: TP=1 FP=5; at 0.1: TP=3 FP=47; at 0.02: TP=7 FP=237; at 0.5: TP=0 FP=2. No threshold yields usable precision/recall.",
        },
        "memory_ablation": {
            "source": "exp-memory-ablation-v1-best-20261204-182700/results.json",
            "checkpoint": "frozen v1 best (0cea7cf6...)",
            "reset16": memory["reset16"]["stop"],
            "carry_episode": memory["carry_episode"]["stop"],
            "conclusion": "carrying the GRU hidden state across the whole episode does not produce any STOP true positive (TP=0 in both arms); AUC 0.7229 -> 0.7300. Memory is not supported as the sole/primary cause on this checkpoint.",
        },
        "goal_visibility": {
            "source": "goal_visibility_independent.json",
            "method": "nearest same-type InteriorGS bbox to the goal waypoint; 60x60 deg frustum from final action-time pose/yaw; world->nav via scene.nav_to_world",
            "ceiling_goal_out_of_fov": [
                "sage3d_839992/tr_19_11 downlights_1 (nearest ins 174, elevation 73.3-75.5 deg)",
                "sage3d_839992/tr_1_1 track_light_8 (nearest ins 202, elevation 64.2-74.3 deg)",
                "sage3d_839992/tr_2_2 track_light_4 (nearest ins 198, elevation 54.9-78.3 deg)",
                "sage3d_839992/tr_3_3 downlights_2 (nearest ins 175, elevation 72.9-75.0 deg)",
            ],
            "painting_out_of_fov": "sage3d_839992/tr_13_0 decorative_painting_10 (nearest ins 158; all nearby painting boxes rel bearing -35.8..-48.1 deg; a different painting ins 85 at 3.418 m is in FOV)",
            "count_nearest_bbox_outside_fov": sum(
                1 for item in visibility["positives"]
                if not item["nearest_same_type"]["frustum_body"]["any_inside"]),
            "n": visibility["n_positives"],
            "caveat": "nearest same-type instance; identity not verified; 5/13 is an observability screen, not proof of root cause. For tr_2_2/tr_13_0 other same-type instances are visible, so 'goal object not visible' applies to the nearest instance only.",
            "stop_scores_by_visibility": {
                "outside_fov_nearest_5": [0.0174, 0.0379, 0.0076, 0.0174, 0.0408],
                "inside_fov_nearest_8": [0.0110, 0.0169, 0.4111, 0.0110, 0.3558, 0.1303, 0.0289, 0.0280],
                "note": "descriptive only; n=13; two high scores are fully visible paintings",
            },
            "camera_pitch": "0 deg, mounted at z+0.015 m; action set has no pitch command; ceiling goals at z=4.20-4.36 m vs camera z~1.19 m",
        },
        "action_taxonomy": {
            "actions": ["SAFE_NEUTRAL", "FORWARD_SLOW", "YAW_LEFT", "YAW_RIGHT"],
            "stop": "independent boolean stop_requested; not a member of the 4-action softmax",
            "safe_vs_stop": "SAFE_NEUTRAL is zero motion, not completion; explicit stop mode only terminates on stop_requested",
            "legacy_safe_streak": "sim/3dgs/vln.py:26 STOP_STREAK=3; only used with --stop-mode legacy-safe; not used by v1/v2/task73",
            "success": "sim/3dgs/vln.py:425 success = stopped and not collided and ne<=reach_radius and all stages reached",
            "oracle_success": "proximity only (min trajectory distance <= reach_radius); can be true without STOP",
            "budget": "terminal_reason=budget_exhausted; success false",
            "timeout": "no timeout terminal in t5-640/task73; policy timeout is invalid/error path; external wall clock only",
        },
        "task73": task73,
        "data_integrity": {
            "source_to_640_rows": integrity["checks"],
            "source_teacher_eval": integrity["source_teacher_eval"],
            "conclusion": "no data/index/label misalignment found: 90/90 episodes, 8941/8941 rows exact (action_expert, stop_requested, pose_before); 8941 PNGs present and 640x640; 72/72 STOP rows are final; all agent_stop terminal.",
        },
        "t5_640_split": {
            "train_scenes": ["sage3d_840139 (25 eps)", "sage3d_841012 (25 eps)", "sage3d_841150 (25 eps)"],
            "val_scenes": ["sage3d_839992 (15 eps)"],
            "note": "13 val STOP positives are all in the held-out scene 839992; the training positives are in three other scenes.",
            "val_positive_goal_types": {"decorative_painting": 5, "track_light": 2, "downlights": 2,
                                        "wall_design": 1, "bulkhead": 1, "box": 1, "decorative_pendant": 1},
            "val_positive_goal_types_not_used_as_train_goal": ["decorative_painting", "track_light",
                                                                "wall_design", "bulkhead", "decorative_pendant"],
            "val_positive_episodes_with_goal_type_not_used_as_train_goal": "10/13",
            "category_presence_in_train_scene_labels": goal_categories["coverage"],
            "category_note": "Most categories exist as non-goal InteriorGS labels in the training scenes; track_light is absent from all three training-scene label files. The gap is STOP supervision/language binding for new goals, not 'objects never seen' in the scene.",
        },
        "unconfirmed": [
            "Whether a model with this action/observation interface can learn the 1.0 m STOP boundary from single-frame RGB; no controlled visual probe was run.",
            "Whether new-goal supervision/language binding plus unseen 3DGS appearance (10/13 val positive goal categories not used as train goals, although most objects exist as non-goal labels) is the dominant cause of TP=0.",
            "Whether the stop head's high scores at 4.9-5.7 m on close-up lattice/mannequin frames reflect a scene-content shortcut; only 2-6 frames observed.",
            "Exact task73 stop probabilities: the trace lacks raw stop logits and no offline replay was run.",
            "C++ mainline STOP behavior: it receives a near_goal condition and selects a validation threshold, unlike v1/v2; not evaluated here.",
        ],
        "next_validation": [
            "Episode-grouped linear/MLP probe on frozen DINO features: final positive vs penultimate negative (13 val and 59 train pairs) to test visual separability.",
            "Extend goal-visibility annotation from 13 val positives to all 72 positives and all near-boundary negatives (1.0-1.2 m).",
            "Run the same v1 checkpoint on counterfactual instructions for the 13 positive frames and measure stop-logit sensitivity (language_check only reports 5 frames).",
            "Evaluate a distance-regression auxiliary head or near_goal-conditioned stop head as an ablation (new training; not this audit).",
            "If a controlled closed-loop test is authorized, start from the exact val positive poses with the stop head exposed and log raw stop_prob per step.",
        ],
    }
    with open(os.path.join(HERE, "stop_stats.json"), "w", encoding="utf-8") as handle:
        json.dump(out, handle, ensure_ascii=False, indent=1)
    print("wrote stop_stats.json")
    print("v1 stop", v1_metrics["metrics"]["stop"])
    print("v2 stop", v2_metrics["metrics"]["stop"])
    print("task73", task73["action_executed_counts"], task73["terminal_reason"])


if __name__ == "__main__":
    main()
