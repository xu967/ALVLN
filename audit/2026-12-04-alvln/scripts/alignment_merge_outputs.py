#!/usr/bin/env python3
"""Merge the three anomaly fragments and build the scale-comparison table."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import alignment_common as C  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-anomalies", default=str(C.AUDIT_BASE / "anomaly_index.json"))
    parser.add_argument("--out-scale", default=str(C.AUDIT_BASE / "statistics" / "scale_comparison.json"))
    args = parser.parse_args(argv)

    fragments = [
        C.AUDIT_BASE / "anomalies" / "anomalies_t5_full.json",
        C.AUDIT_BASE / "anomalies" / "anomalies_t5_640.json",
        C.AUDIT_BASE / "anomalies" / "anomalies_readers.json",
    ]
    items = []
    for path in fragments:
        if not path.is_file():
            raise SystemExit(f"missing anomaly fragment: {path}")
        payload = C.read_json(path)
        for item in payload.get("items", []):
            item["source_file"] = str(path)
            items.append(item)

    severity = Counter(item.get("severity") for item in items)
    kind = Counter(item.get("kind") for item in items)
    dataset = Counter(item.get("dataset") for item in items)
    index = {
        "schema": "alvln.alignment.anomaly_index.v1",
        "created_for": "ALVLN data-generation / temporal-alignment audit 2026-12-04",
        "scope": "t5-full train+val metadata; t5-640 all 90 episodes; readers CPU probes; test sealed",
        "count": len(items),
        "by_severity": dict(severity),
        "by_dataset": dict(dataset),
        "by_kind": dict(kind),
        "items": items,
        "field_notes": [
            "t5-full has no RGB files and no vln/stop labels; its anomalies are metadata-only.",
            "t5-640 rows are re-rendered from exp-m3-retrain-20261202/s1_subgoal, not from t5-full.",
            "No t5-full-1155/test episode file was read; only its directory count was recorded.",
            "All statistics were computed read-only; no data/model was written or trained.",
        ],
    }
    C.write_json(args.out_anomalies, index)

    full_raw = C.read_json(C.AUDIT_BASE / "statistics" / "t5_full_raw.json")
    full_recheck = C.read_json(C.AUDIT_BASE / "statistics" / "t5_full_audit_recheck.json")
    r640 = C.read_json(C.AUDIT_BASE / "statistics" / "t5_640_raw.json")
    readers = C.read_json(C.AUDIT_BASE / "statistics" / "reader_construction.json")

    scale = {
        "schema": "alvln.alignment.scale_comparison.v1",
        "warning": ("t5-full-1155 and t5-640-batch-20261204-0205 are different data sources. "
                    "t5-640 is a re-render of exp-m3-retrain-20261202/s1_subgoal (SAGE-3D), "
                    "not a re-render of t5-full (Gazebo pillar worlds)."),
        "t5_full_metadata": {
            "path": str(C.FULL),
            "episode_dirs_total": (full_raw["counts"]["episodes"]
                                   + full_raw["counts"]["test_dirs_present_not_read"]),
            "non_test_episode_dirs": full_raw["counts"]["episodes"],
            "train_episodes": full_raw["counts"]["train_episodes"],
            "val_episodes": full_raw["counts"]["val_episodes"],
            "test_dirs_present_sealed": full_raw["counts"]["test_dirs_present_not_read"],
            "non_test_steps": full_raw["counts"]["steps"],
            "train_steps": full_raw["counts"]["train_steps"],
            "val_steps": full_raw["counts"]["val_steps"],
            "collection_manifest_ok_episodes": 600,
            "collection_manifest_requested_steps": 24000,
            "collection_vs_disk_note": ("Historical T5 worklog says test/200207 was quarantined after "
                                        "SAFE+collision; disk now has 599 episode dirs and no quarantine dir."),
            "rgb_files_present": 0,
            "missing_frame_rows": full_raw["counts"]["missing_frame_rows"],
            "vln_text_episodes": full_raw["vln_text_episodes"],
            "stop_field_rows": full_raw["stop_field_rows"],
            "camera": full_raw["camera_sizes"],
            "label_recompute_non_test": {
                "covered": next((check.get("covered_steps") for check in full_recheck["independent_recheck"]
                                 if check["name"] == "label_recompute"), None),
                "mismatch": next((check.get("mismatch") for check in full_recheck["independent_recheck"]
                                  if check["name"] == "label_recompute"), None),
                "audit_claim": "0/23960; 599 episodes",
                "independent_scope": "train+val only (21,320 steps); test sealed",
            },
        },
        "sage3d_source_collection": {
            "path": str(C.M3),
            "episodes": r640["counts"]["episodes"],
            "train_episodes": r640["counts"]["episodes_train"],
            "val_episodes": r640["counts"]["episodes_val"],
            "frames": r640["counts"]["frames"],
            "camera": r640["paths"]["source_camera"],
            "depth_files": r640["counts"]["source_depth_files"],
            "source_collection_code_commit": "577795dd1031dd942d3d7b9c23f59b33b6ad363f",
        },
        "t5_640_rerender": {
            "path": str(C.R640),
            "episodes": r640["counts"]["episodes"],
            "frames": r640["counts"]["frames"],
            "train_frames": r640["counts"]["frames_train"],
            "val_frames": r640["counts"]["frames_val"],
            "camera": r640["paths"]["output_camera"],
            "stop_positive_rows": r640["counts"]["stop_positive_rows"],
            "collision_rows": r640["counts"]["collision_rows"],
            "safe_collision_rows": r640["counts"]["safe_collision_rows"],
            "identity": {
                "action_field_diffs": r640["source_output_identity"]["action_field_diffs"],
                "pose_before_max_abs_dev_m": r640["source_output_identity"]["pose_before_max_abs_dev_m"],
                "pose_gt_max_abs_dev_m_or_deg": r640["source_output_identity"]["pose_gt_max_abs_dev_m_or_deg"],
                "oracle_timestamp_max_abs_dev_ns": r640["source_output_identity"]["oracle_timestamp_max_abs_dev_ns"],
            },
        },
        "training_sampling": {
            "config_used_by": [
                "/root/rivermind-data/uav_rgb/exp-direct-dino-v1-20261204-025625/train_config.json",
                "/root/rivermind-data/uav_rgb/exp-direct-dino-sqrtinv-v2-20261204-155000/train_config.json",
            ],
            "train": {
                "episodes": readers["train_direct_reader"]["train"]["episodes"],
                "frames": readers["train_direct_reader"]["train"]["frames"],
                "stop_positive": readers["train_direct_reader"]["train"]["stop_positive"],
                "clips": readers["train_direct_reader"]["clip_coverage"]["train"]["clips"],
                "valid_target_slots": readers["train_direct_reader"]["clip_coverage"]["train"]["valid_target_slots"],
                "duplication_factor": readers["train_direct_reader"]["clip_coverage"]["train"]["duplication_factor"],
                "padding_slots": readers["train_direct_reader"]["clip_coverage"]["train"]["padding_slots"],
            },
            "val": {
                "episodes": readers["train_direct_reader"]["val"]["episodes"],
                "frames": readers["train_direct_reader"]["val"]["frames"],
                "stop_positive": readers["train_direct_reader"]["val"]["stop_positive"],
                "clips": readers["train_direct_reader"]["clip_coverage"]["val"]["clips"],
                "valid_target_slots": readers["train_direct_reader"]["clip_coverage"]["val"]["valid_target_slots"],
                "duplication_factor": readers["train_direct_reader"]["clip_coverage"]["val"]["duplication_factor"],
                "padding_slots": readers["train_direct_reader"]["clip_coverage"]["val"]["padding_slots"],
            },
            "preprocess_branch": {
                "episodes_loaded": readers["preprocess_reader"]["episodes_loaded"],
                "samples": readers["preprocess_reader"]["samples"],
                "stop_targets": readers["preprocess_reader"]["stop_targets"],
                "used_by_train_direct_vln": False,
            },
        },
        "t5_full_trainability": {
            "images": 0,
            "current_train_direct_reader": "rejects (layout expects <root>/<scene>/<episode>; 320x240; no vln.text)",
            "current_preprocess": "rejects uavrgb.geom.v3; with --allow-frozen-geometry then fails missing rgb_00000.png",
            "usable_alignment_evidence": "actions/oracle/scene/label metadata only",
        },
        "test_sealing": {
            "t5_full_test_samples_read": 0,
            "t5_full_test_dirs_present": full_raw["counts"]["test_dirs_present_not_read"],
            "note": "No test action/oracle/RGB content was read; only directory existence and collection metadata were used.",
        },
    }
    scale = C.round_floats(scale)
    C.write_json(args.out_scale, scale)
    print(f"[merge] anomalies={len(items)} by_severity={dict(severity)}")
    print(f"[merge] wrote {args.out_anomalies}")
    print(f"[merge] wrote {args.out_scale}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
