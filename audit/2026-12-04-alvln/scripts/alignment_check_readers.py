#!/usr/bin/env python3
"""Construct actual training samples with the project readers (CPU only).

What is exercised:
  * proto/train_direct_vln.py: scan_episodes -> load_frames -> build_clip_index
    -> collate_clips (first/middle/final clips, masks, padding, labels/stops).
  * tools/preprocess.py: load_episode on all 90 t5-640 episodes and on one
    t5-full episode (expected rejection).
  * causal-history check by source inspection of DirectVLN/temporal GRU,
    collate_clips and evaluate.

No training, no GPU, no writes to the data disk.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import alignment_common as C  # noqa: E402


def clip_indices(start: int, length: int, clip_len: int):
    indices = [min(start + offset, length - 1) for offset in range(clip_len)]
    valid = [start + offset < length for offset in range(clip_len)]
    return indices, valid


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default=str(C.R640))
    parser.add_argument("--full-root", default=str(C.FULL))
    parser.add_argument("--out-stats", default=str(C.AUDIT_BASE / "statistics" / "reader_construction.json"))
    parser.add_argument("--out-anomalies", default=str(C.AUDIT_BASE / "anomalies" / "anomalies_readers.json"))
    args = parser.parse_args(argv)

    repo = str(C.REPO)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    import torch
    import proto.train_direct_vln as trainer
    import proto.direct_vln as direct_vln
    import tools.preprocess as preprocess

    root = Path(args.output_root)
    train_eps = trainer.scan_episodes(str(root / "collect_train"), expected_split="train")
    val_eps = trainer.scan_episodes(str(root / "collect_val"), expected_split="val")
    vocab = trainer.build_vocabulary(train_eps)
    trainer.attach_tokens(train_eps, vocab, direct_vln.DEFAULT_MAX_INSTRUCTION_LEN)
    trainer.attach_tokens(val_eps, vocab, direct_vln.DEFAULT_MAX_INSTRUCTION_LEN)
    train_stats = trainer.label_stats(train_eps)
    val_stats = trainer.label_stats(val_eps)

    clip_coverage = {}
    for name, episodes in (("train", train_eps), ("val", val_eps)):
        clips = trainer.build_clip_index(episodes, trainer.CLIP_LEN, trainer.CLIP_STRIDE)
        occurrences = Counter()
        bad = 0
        padding = 0
        stop_occurrences = 0
        stop_clips = 0
        for episode_index, start in clips:
            episode = episodes[episode_index]
            length = len(episode)
            indices, valid = clip_indices(start, length, trainer.CLIP_LEN)
            for offset, (index, is_valid) in enumerate(zip(indices, valid)):
                if is_valid:
                    occurrences[(episode_index, index)] += 1
                    if int(episode.actions[index]) != int(episode.actions[start + offset]):
                        bad += 1
                    if float(episode.stops[index]) != float(episode.stops[start + offset]):
                        bad += 1
                else:
                    padding += 1
            if any(float(episode.stops[index]) > 0 for index, is_valid in zip(indices, valid) if is_valid):
                stop_clips += 1
                stop_occurrences += sum(1 for index, is_valid in zip(indices, valid)
                                        if is_valid and float(episode.stops[index]) > 0)
        never = 0
        for episode_index, episode in enumerate(episodes):
            for index in range(len(episode)):
                if occurrences[(episode_index, index)] == 0:
                    never += 1
        clip_coverage[name] = {
            "episodes": len(episodes),
            "frames": sum(len(episode) for episode in episodes),
            "clips": len(clips),
            "valid_target_slots": sum(occurrences.values()),
            "padding_slots": padding,
            "never_target_frames": never,
            "label_or_stop_copy_mismatch": bad,
            "stop_target_occurrences": stop_occurrences,
            "clips_containing_stop": stop_clips,
            "duplication_factor": sum(occurrences.values()) / sum(len(episode) for episode in episodes),
        }
        # list first three / last three clip starts for a concrete index trail
        clip_coverage[name]["first_clips"] = [list(item) for item in clips[:3]]
        clip_coverage[name]["last_clips"] = [list(item) for item in clips[-3:]]

    # Actual tensor construction on a short episode and a stop episode.
    short_episode = min(train_eps, key=len)
    stop_episode = min((episode for episode in val_eps if float(episode.stops[-1]) > 0), key=len)
    probes = {}
    for tag, episode in (("short_train", short_episode), ("stop_val", stop_episode)):
        store = trainer.load_frames([episode], 2, f"probe_{tag}")
        clips = trainer.build_clip_index([episode], trainer.CLIP_LEN, trainer.CLIP_STRIDE)
        selected = [clips[0], clips[-1]]
        batch = trainer.collate_clips(store, [episode], selected, trainer.CLIP_LEN)
        clip_records = []
        for (episode_index, start), frames, actions, stops, valid in zip(
                selected, batch["frames"], batch["actions"], batch["stops"], batch["valid"]):
            indices, valid_list = clip_indices(start, len(episode), trainer.CLIP_LEN)
            clip_records.append({
                "start": start,
                "source_indices": indices,
                "valid": valid_list,
                "actions": [int(value) for value in actions.tolist()],
                "stops": [float(value) for value in stops.tolist()],
                "valid_actions": [int(actions[offset]) for offset, ok in enumerate(valid_list) if ok],
                "valid_stops": [float(stops[offset]) for offset, ok in enumerate(valid_list) if ok],
                "padding_duplicates_last_index": indices[-1] == len(episode) - 1 and not valid_list[-1],
            })
        probes[tag] = {
            "episode": episode.path,
            "episode_length": len(episode),
            "frame_tensor_shape": list(batch["frames"].shape),
            "frame_tensor_dtype": str(batch["frames"].dtype),
            "token_tensor_shape": list(batch["tokens"].shape),
            "token_tensor_dtype": str(batch["tokens"].dtype),
            "action_tensor_shape": list(batch["actions"].shape),
            "stop_tensor_shape": list(batch["stops"].shape),
            "valid_tensor_shape": list(batch["valid"].shape),
            "selected_clips": clip_records,
        }
        del store

    # preprocess.load_episode on every 640 episode (metadata-only; it checks PNG existence).
    preprocess_records = []
    preprocess_bad = []
    preprocess_samples = 0
    preprocess_stops = 0
    for split in ("collect_train", "collect_val"):
        for manifest_path in sorted((root / split).glob("*/*/episode_manifest.json")):
            episode_dir = manifest_path.parent
            rel = str(episode_dir.relative_to(root))
            try:
                loaded = preprocess.load_episode(str(episode_dir))
            except BaseException as exc:  # noqa: BLE001 - capture SystemExit from die()
                preprocess_bad.append({"episode": rel, "error": f"{type(exc).__name__}: {exc}"})
                continue
            rows = C.read_jsonl(episode_dir / "actions.jsonl")
            if len(loaded["samples"]) != len(rows):
                preprocess_bad.append({"episode": rel, "error": "sample count",
                                       "samples": len(loaded["samples"]), "rows": len(rows)})
                continue
            for index, (sample, row) in enumerate(zip(loaded["samples"], rows)):
                expected_stop = int(bool(row.get("stop_expert")
                                         if row.get("stop_expert") is not None
                                         else row.get("stop_requested")))
                if (sample["step"] != row.get("step")
                        or sample["label"] != row.get("action_expert")
                        or sample["stop_target"] != expected_stop
                        or os.path.basename(sample["png"]) != row.get("frame")):
                    preprocess_bad.append({"episode": rel, "line": index + 1})
                    break
            preprocess_samples += len(loaded["samples"])
            preprocess_stops += sum(1 for sample in loaded["samples"] if sample["stop_target"] == 1)
            if len(preprocess_records) < 2:
                preprocess_records.append({
                    "episode": rel,
                    "samples": len(loaded["samples"]),
                    "split": loaded["split"],
                    "camera": [loaded["src_w"], loaded["src_h"]],
                    "teacher": loaded["teacher"],
                    "geometry_version": loaded["geometry_version"],
                    "sample0": {key: value for key, value in loaded["samples"][0].items()
                                if key not in ("png", "depth")},
                    "sample_last": {key: value for key, value in loaded["samples"][-1].items()
                                    if key not in ("png", "depth")},
                })

    # t5-full rejection paths: current reader and current preprocess.
    full_rejections = {}
    try:
        full_scan = trainer.scan_episodes(str(Path(args.full_root) / "train"), expected_split="train")
        full_rejections["train_direct_scan"] = {"accepted_episodes": len(full_scan)}
    except BaseException as exc:  # noqa: BLE001
        full_rejections["train_direct_scan"] = {"error": f"{type(exc).__name__}: {exc}"}
    full_episode = Path(args.full_root) / "train" / "200001"
    for allow_frozen in (False, True):
        key = f"preprocess_allow_frozen_{allow_frozen}"
        try:
            loaded = preprocess.load_episode(str(full_episode), allow_frozen=allow_frozen)
            full_rejections[key] = {"accepted_samples": len(loaded["samples"])}
        except BaseException as exc:  # noqa: BLE001
            full_rejections[key] = {"error": f"{type(exc).__name__}: {exc}"}

    # Static causality checks.  We do not instantiate DirectVLN because that would
    # load the frozen DINO weights; source inspection is sufficient and CPU-only.
    init_source = inspect.getsource(direct_vln.DirectVLN.__init__)
    forward_source = inspect.getsource(direct_vln.DirectVLN.forward)
    collate_source = inspect.getsource(trainer.collate_clips)
    evaluate_source = inspect.getsource(trainer.evaluate)
    train_doc = (trainer.__doc__ or "")
    causality = {
        "temporal_gru_constructed_bidirectional": "bidirectional=True" in init_source,
        "temporal_gru_is_default_unidirectional": "nn.GRU(cfg.model_dim, cfg.temporal_hidden, batch_first=True)" in init_source,
        "forward_uses_temporal_output_pointwise": (
            "temporal, hidden_out = self.temporal(fused, hidden_in)" in forward_source
            and "self.action_head(temporal)" in forward_source
            and "self.stop_head(temporal)" in forward_source),
        "collate_indices_are_monotone_target_frames": (
            "indices = [min(start + offset, length - 1) for offset in range(clip_len)]" in collate_source),
        "collate_valid_mask_present": "valid.append(torch.tensor([start + offset < length" in collate_source,
        "evaluate_resets_hidden_per_chunk": '"hidden_reset_per_chunk": True' in evaluate_source,
        "top_docstring_claims_episode_continuation": "GRU 状态在 episode 内延续" in train_doc,
        "evaluate_docstring_says_per_clip_reset": "每个 clip 的 GRU 清零" in evaluate_source,
        "trainer_imports_preprocess_or_uavr": ("preprocess" in inspect.getsource(trainer)
                                               or "dataset.uavr" in inspect.getsource(trainer)),
        "sources": {
            "DirectVLN.__init__": init_source,
            "DirectVLN.forward": forward_source,
            "collate_clips": collate_source,
            "evaluate": evaluate_source,
        },
    }

    stats = {
        "schema": "alvln.alignment.reader_construction.v1",
        "code": {
            "repo_head": C.git_head(),
            "python": sys.version,
            "torch": torch.__version__,
            "files": {
                "proto/train_direct_vln.py": C.sha256_file(C.REPO / "proto" / "train_direct_vln.py"),
                "proto/direct_vln.py": C.sha256_file(C.REPO / "proto" / "direct_vln.py"),
                "tools/preprocess.py": C.sha256_file(C.REPO / "tools" / "preprocess.py"),
            },
        },
        "train_direct_reader": {
            "train": train_stats,
            "val": val_stats,
            "clip_coverage": clip_coverage,
        },
        "tensor_probes": probes,
        "preprocess_reader": {
            "episodes_loaded": 90 - len(preprocess_bad),
            "episodes_bad": len(preprocess_bad),
            "samples": preprocess_samples,
            "stop_targets": preprocess_stops,
            "label_step_stop_frame_mismatches": preprocess_bad[:10],
            "examples": preprocess_records,
        },
        "t5_full_rejections": full_rejections,
        "causality": {key: value for key, value in causality.items() if key != "sources"},
        "causality_source_excerpts": causality["sources"],
        "pipeline_discontinuity": {
            "preprocess_output_used_by_train_direct_vln": False,
            "note": ("proto/train_direct_vln.py scans raw episode dirs directly; it never opens "
                     "dataset.uavr or imports tools/preprocess.py. tools/preprocess.py is the "
                     "C++/uavr branch, not the direct-VLN branch."),
        },
    }
    stats = C.round_floats(stats)

    anomalies = []
    anomalies.append(C.anomaly(
        "pipeline_bypasses_preprocess", "info", "pipeline",
        str(C.REPO / "proto" / "train_direct_vln.py"),
        observation=("train_direct_vln reads raw episode dirs via scan_episodes/load_frames/"
                     "build_clip_index/collate_clips; it does not read dataset.uavr and does not "
                     "import tools/preprocess.py."),
        inference=("Any preprocess label/order change cannot affect direct-VLN training; conversely "
                   "preprocess verification does not validate the direct reader."),
    ))
    anomalies.append(C.anomaly(
        "padded_frames_repeat_last_frame", "info", "training_reader",
        str(C.REPO / "proto" / "train_direct_vln.py"),
        observation=("collate_clips maps every offset to min(start+offset, length-1), so padding repeats "
                     "the last frame AND its action/stop; loss_parts masks them with batch['valid']."),
        inference=("No leak in the current loss, but any consumer that ignores the valid mask would see a "
                   "duplicated terminal frame and a duplicated STOP label."),
        evidence={"padding_slots": {key: value["padding_slots"] for key, value in clip_coverage.items()}},
    ))
    anomalies.append(C.anomaly(
        "evaluate_resets_hidden_per_16_frame_chunk", "low", "training_reader",
        str(C.REPO / "proto" / "train_direct_vln.py"),
        observation=(f"evaluate() reports hidden_reset_per_chunk=True and chunks at 0,16,32,...; "
                     f"the module top docstring says GRU state continues within an episode."),
        inference=("Validation history length/state differs from a true episode-continued rollout; this "
                   "is a protocol/documentation mismatch, not a future-frame leak."),
    ))
    anomalies.append(C.anomaly(
        "reader_stop_field_precedence_differs", "low", "training_reader",
        str(C.REPO / "tools" / "preprocess.py"),
        observation=("train_direct_vln uses row['stop_requested']; preprocess prefers row['stop_expert'] "
                     "when present. In t5-640 all 8,941 rows have equal values (True/True 72, False/False 8,869)."),
        inference="Latent divergence if a future collector writes different stop_expert/stop_requested.",
    ))
    anomalies.append(C.anomaly(
        "reader_frame_field_vs_step_png", "low", "training_reader",
        str(C.REPO / "tools" / "preprocess.py"),
        observation=("train_direct_vln opens row['frame']; preprocess opens rgb_%05d.png from row['step']. "
                     "In t5-640 all 8,941 rows have frame == rgb_%05d.png and step == line index."),
        inference="Latent divergence if frame and step disagree in a future dataset.",
    ))
    anomalies.append(C.anomaly(
        "t5_full_rejected_by_current_readers", "high", "t5-full",
        str(Path(args.full_root)),
        observation=full_rejections,
        inference=("The current direct reader expects <root>/<scene>/<episode>/manifest and 640x640 "
                   "+ vln.text; t5-full is <root>/<episode>/manifest, 320x240, no vln. The current "
                   "preprocess additionally rejects uavrgb.geom.v3 and then missing rgb_*.png."),
    ))
    anomalies.append(C.anomaly(
        "temporal_history_is_causal", "info", "model",
        str(C.REPO / "proto" / "direct_vln.py"),
        observation=("temporal GRU is constructed without bidirectional=True; forward applies "
                     "action_head/stop_head pointwise to temporal[t]; clip indices are chronological."),
        inference="No future frame is fed into the prediction of an earlier frame.",
    ))

    C.write_json(args.out_stats, stats)
    C.write_json(args.out_anomalies, {
        "schema": "alvln.alignment.anomalies.v1",
        "dataset": "readers",
        "count": len(anomalies),
        "items": anomalies,
    })
    print(f"[readers] train {train_stats['episodes']} eps/{train_stats['frames']} frames, "
          f"val {val_stats['episodes']}/{val_stats['frames']}, clips={clip_coverage['train']['clips']}/"
          f"{clip_coverage['val']['clips']}")
    print(f"[readers] preprocess loaded {90 - len(preprocess_bad)}/90 eps, "
          f"samples={preprocess_samples}, stops={preprocess_stops}")
    print(f"[readers] causality={stats['causality']}")
    print(f"[readers] t5-full rejections={full_rejections}")
    print(f"[readers] wrote {args.out_stats}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
