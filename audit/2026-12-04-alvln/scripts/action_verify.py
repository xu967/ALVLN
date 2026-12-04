#!/usr/bin/env python3
"""ALVLN 动作链路离线只读复核（不训练、不仿真、不发飞控）。

覆盖：
  A. 动作枚举 / 角度 / hold / 速度映射的静态核对；
  B. UART 占位协议的纯函数编码 -> 解码回环（不打开串口）；
  C. t5-640-batch collect_{train,val} 与 t5-full-1155 train/val 的动作统计
     （类别、连续段、转移矩阵、左右反转频率、每集序列、标签-执行一致性）；
  D. task73 75 步闭环 trace 的动作/时序/飞控确认复核；
  E. 同一 scene/route/instruction 的专家 t5-640 val tr_1_1 与模型动作逐步对照。

约束：只读；t5-full-1155/test 永不读取。所有动作都是整数枚举 0..3，未做任何离散化；
dyaw_deg / 位移 / 时间等连续量原值保留在 75 步表里。输出 JSON 用 UTF-8。
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import importlib
import json
import math
import os
import re
import sys
from datetime import datetime, timezone

sys.dont_write_bytecode = True  # 只读：不往原仓库 tools/ 写 __pycache__

ACTION_NAMES = ("SAFE_NEUTRAL", "FORWARD_SLOW", "YAW_LEFT", "YAW_RIGHT")
HOLD_DEFAULT = 0.5


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def load_jsonl(path: str) -> list:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def wrap180(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def percentile(values: list, q: float):
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * q / 100.0
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo))


def run_lengths(values: list) -> list:
    lengths = []
    for index, value in enumerate(values):
        if index == 0 or values[index - 1] != value:
            lengths.append(1)
        else:
            lengths[-1] += 1
    return lengths


def segment_stats(sequences: list) -> dict:
    all_lengths = []
    by_action = collections.defaultdict(list)
    for seq in sequences:
        start = 0
        for index in range(1, len(seq) + 1):
            if index == len(seq) or seq[index] != seq[start]:
                length = index - start
                all_lengths.append(length)
                by_action[seq[start]].append(length)
                start = index
    hist = collections.Counter(all_lengths)

    def bucket(length):
        if length <= 10:
            return str(length)
        if length <= 20:
            return "11-20"
        if length <= 50:
            return "21-50"
        return "51+"

    bucketed = collections.Counter(bucket(length) for length in all_lengths)
    order = [str(i) for i in range(1, 11)] + ["11-20", "21-50", "51+"]
    by_action_out = {}
    for action in range(4):
        vals = by_action.get(action, [])
        by_action_out[ACTION_NAMES[action]] = {
            "segments": len(vals),
            "mean_len": (sum(vals) / len(vals)) if vals else None,
            "median_len": percentile(vals, 50),
            "p90_len": percentile(vals, 90),
            "max_len": max(vals) if vals else None,
            "length_hist": {k: int(v) for k, v in sorted(collections.Counter(vals).items())},
        }
    return {
        "segments": len(all_lengths),
        "length_hist_exact": {str(k): int(v) for k, v in sorted(hist.items())},
        "length_hist_bucketed": {k: int(bucketed.get(k, 0)) for k in order},
        "mean_len": (sum(all_lengths) / len(all_lengths)) if all_lengths else None,
        "median_len": percentile(all_lengths, 50),
        "p90_len": percentile(all_lengths, 90),
        "max_len": max(all_lengths) if all_lengths else None,
        "by_action": by_action_out,
    }


def transition_table(sequences: list) -> dict:
    counts = collections.Counter()
    pairs = 0
    for seq in sequences:
        for left, right in zip(seq, seq[1:]):
            counts[(left, right)] += 1
            pairs += 1
    matrix = [[int(counts.get((i, j), 0)) for j in range(4)] for i in range(4)]
    row_sums = [sum(row) for row in matrix]
    row_rates = [[(cell / row_sums[i] if row_sums[i] else None) for cell in row] for i, row in enumerate(matrix)]
    return {
        "action_order": list(ACTION_NAMES),
        "pairs": pairs,
        "counts": matrix,
        "row_rates": row_rates,
        "named_counts": {
            f"{ACTION_NAMES[i]}->{ACTION_NAMES[j]}": int(matrix[i][j])
            for i in range(4) for j in range(4) if matrix[i][j]
        },
    }


def sequence_metrics(sequences: list) -> dict:
    switches = reversals = pairs = 0
    per_episode = []
    for seq in sequences:
        ep_pairs = 0
        ep_switches = 0
        ep_reversals = 0
        for left, right in zip(seq, seq[1:]):
            ep_pairs += 1
            ep_switches += int(left != right)
            ep_reversals += int({left, right} == {2, 3})
        pairs += ep_pairs
        switches += ep_switches
        reversals += ep_reversals
        per_episode.append({
            "pairs": ep_pairs,
            "switches": ep_switches,
            "reversals": ep_reversals,
            "switch_rate": (ep_switches / ep_pairs) if ep_pairs else None,
            "lr_reversal_rate": (ep_reversals / ep_pairs) if ep_pairs else None,
        })
    rates = [row["lr_reversal_rate"] for row in per_episode if row["lr_reversal_rate"] is not None]
    return {
        "pairs": pairs,
        "switches": switches,
        "switches_per_pair": (switches / pairs) if pairs else None,
        "switches_per_100_pairs": (100.0 * switches / pairs) if pairs else None,
        "lr_reversals": reversals,
        "lr_reversals_per_pair": (reversals / pairs) if pairs else None,
        "lr_reversals_per_100_pairs": (100.0 * reversals / pairs) if pairs else None,
        "episodes_with_lr_reversal": sum(1 for row in per_episode if row["reversals"] > 0),
        "episode_lr_reversal_rate_mean": (sum(rates) / len(rates)) if rates else None,
        "episode_lr_reversal_rate_median": percentile(rates, 50),
        "episode_lr_reversal_rate_p90": percentile(rates, 90),
        "episode_lr_reversal_rate_max": max(rates) if rates else None,
        "per_episode": per_episode,
    }


def label_checks(rows: list, oracle: list, dt_default: float) -> dict:
    """单集标签与动力学方向的一致性；只检查 yaw 符号与前向投影，不做因果解释。"""
    pose_after = {}
    for row in oracle:
        if "pose_gt" in row:
            pose_after[row.get("step")] = row["pose_gt"]
    yaw_checked = yaw_violations = yaw_skipped = yaw_violations_skipped = 0
    forward_proj = []
    forward_missing = 0
    prev_names = {None: "none", 0: "safe", 1: "forward", 2: "yaw_left", 3: "yaw_right"}
    forward_by_prev = {name: [] for name in prev_names.values()}
    for index, row in enumerate(rows):
        action = row.get("action_expert")
        dyaw = row.get("dyaw_deg")
        prev = rows[index - 1].get("action_expert") if index > 0 else None
        if action in (2, 3) and isinstance(dyaw, (int, float)) and math.isfinite(dyaw):
            yaw_checked += 1
            expected_positive = action == 2
            bad = (dyaw <= 0.0) if expected_positive else (dyaw >= 0.0)
            skip = prev in (2, 3) and prev != action
            if skip:
                yaw_skipped += 1
                yaw_violations_skipped += int(bad)
            else:
                yaw_violations += int(bad)
        if action == 1:
            before = row.get("pose_before") or {}
            after = row.get("pose_gt") or pose_after.get(row.get("step"))
            yaw = row.get("yaw_before")
            if after is None or "x" not in before or not isinstance(yaw, (int, float)):
                forward_missing += 1
                continue
            dx = float(after["x"]) - float(before["x"])
            dy = float(after["y"]) - float(before["y"])
            projection = dx * math.cos(math.radians(yaw)) + dy * math.sin(math.radians(yaw))
            dt = row.get("sim_dt")
            dt = float(dt) if isinstance(dt, (int, float)) and dt else dt_default
            forward_proj.append((projection, 0.12 * dt))
            forward_by_prev[prev_names.get(prev, "none")].append((projection, 0.12 * dt))
    projections = [item[0] for item in forward_proj]
    thresholds = [item[1] for item in forward_proj]
    return {
        "yaw_sign": {
            "checked": yaw_checked,
            "violations": yaw_violations,
            "skipped_reverse_continuation": yaw_skipped,
            "violations_in_skipped": yaw_violations_skipped,
        },
        "forward_projection_m": {
            "checked": len(projections),
            "missing_pose": forward_missing,
            "p10": percentile(projections, 10),
            "p50": percentile(projections, 50),
            "min": min(projections) if projections else None,
            "fraction_le_zero": (sum(1 for value in projections if value <= 0.0) / len(projections))
            if projections else None,
            "fraction_below_0_12x_dt": (sum(1 for value, limit in zip(projections, thresholds)
                                            if value < limit) / len(projections)) if projections else None,
            "note": "0.12x dt 是 t5-full audit 的门限；这里只报告比例，不据此改标签",
            "_projections": projections,
            "_limits": thresholds,
        },
        "_forward_by_prev": forward_by_prev,
    }


def merge_label_checks(aggregate: dict, item: dict) -> None:
    yaw = item["yaw_sign"]
    aggregate["yaw_checked"] += yaw["checked"]
    aggregate["yaw_violations"] += yaw["violations"]
    aggregate["yaw_skipped"] += yaw["skipped_reverse_continuation"]
    aggregate["yaw_violations_skipped"] += yaw["violations_in_skipped"]
    forward = item["forward_projection_m"]
    aggregate["forward_missing"] += forward["missing_pose"]
    aggregate["forward_projections"].extend(forward["_projections"])
    aggregate["forward_limits"].extend(forward["_limits"])
    for name, values in item["_forward_by_prev"].items():
        aggregate["forward_by_prev"].setdefault(name, []).extend(values)


def finish_label_checks(aggregate: dict) -> dict:
    projections = aggregate["forward_projections"]
    thresholds = aggregate["forward_limits"]
    effective = aggregate["yaw_checked"] - aggregate["yaw_skipped"]
    by_prev = {}
    for name, values in aggregate["forward_by_prev"].items():
        vals = [item[0] for item in values]
        lims = [item[1] for item in values]
        by_prev[name] = {
            "checked": len(vals),
            "p10": percentile(vals, 10),
            "p50": percentile(vals, 50),
            "fraction_le_zero": (sum(1 for value in vals if value <= 0.0) / len(vals)) if vals else None,
            "fraction_below_0_12x_dt": (sum(1 for value, limit in zip(vals, lims) if value < limit) / len(vals))
            if vals else None,
        }
    return {
        "yaw_sign": {
            "checked": aggregate["yaw_checked"],
            "violations": aggregate["yaw_violations"],
            "skipped_reverse_continuation": aggregate["yaw_skipped"],
            "violations_in_skipped": aggregate["yaw_violations_skipped"],
            "violation_rate": (aggregate["yaw_violations"] / effective) if effective else None,
        },
        "forward_projection_m": {
            "checked": len(projections),
            "missing_pose": aggregate["forward_missing"],
            "p10": percentile(projections, 10),
            "p50": percentile(projections, 50),
            "min": min(projections) if projections else None,
            "fraction_le_zero": (sum(1 for value in projections if value <= 0.0) / len(projections))
            if projections else None,
            "fraction_below_0_12x_dt": (sum(1 for value, limit in zip(projections, thresholds)
                                            if value < limit) / len(projections)) if projections else None,
            "note": "0.12x dt 是 t5-full audit 的门限；这里只报告比例，不据此改标签",
            "by_previous_action": by_prev,
        },
    }


def scan_dataset(name: str, root: str, pattern: str, expected_split: str | None,
                 check_labels: bool) -> dict:
    action_paths = sorted(glob.glob(os.path.join(root, pattern)))
    sequences = []
    per_episode = []
    counts = collections.Counter()
    invalid = 0
    frames = 0
    stop_positive = 0
    stop_not_last = 0
    expert_exec_mismatch = 0
    collisions = 0
    collision_episodes = []
    metadata = collections.Counter()
    label_aggregate = {"yaw_checked": 0, "yaw_violations": 0, "yaw_skipped": 0,
                       "yaw_violations_skipped": 0, "forward_missing": 0,
                       "forward_projections": [], "forward_limits": [], "forward_by_prev": {}}
    dt_values = collections.Counter()
    for path in action_paths:
        rows = load_jsonl(path)
        ep_dir = os.path.dirname(path)
        key = os.path.relpath(ep_dir, root)
        seq = []
        ep_stop = 0
        ep_collision = False
        for index, row in enumerate(rows):
            frames += 1
            action = row.get("action_expert")
            if isinstance(action, int) and not isinstance(action, bool) and action in (0, 1, 2, 3):
                seq.append(action)
                counts[action] += 1
            else:
                invalid += 1
            if row.get("stop_requested"):
                stop_positive += 1
                ep_stop += 1
                if index != len(rows) - 1:
                    stop_not_last += 1
            if row.get("action_expert") != row.get("action_executed"):
                expert_exec_mismatch += 1
            if row.get("collision"):
                ep_collision = True
                collisions += 1
            dt = row.get("sim_dt")
            dt_values[str(dt)] += 1
        if ep_collision:
            collision_episodes.append({"key": key, "rows": len(rows), "stop_positive": ep_stop})
        lengths = run_lengths(seq)
        ep_switches = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
        ep_reversals = sum(1 for a, b in zip(seq, seq[1:]) if {a, b} == {2, 3})
        per_episode.append({
            "key": key,
            "frames": len(rows),
            "counts": {ACTION_NAMES[i]: int(sum(1 for value in seq if value == i)) for i in range(4)},
            "stop_positive": ep_stop,
            "segments": len(lengths),
            "longest_run": max(lengths) if lengths else 0,
            "mean_run": (sum(lengths) / len(lengths)) if lengths else None,
            "switches": ep_switches,
            "lr_reversals": ep_reversals,
            "pairs": max(0, len(seq) - 1),
            "lr_reversal_rate": (ep_reversals / (len(seq) - 1)) if len(seq) > 1 else None,
            "sequence": seq,
            "collision_rows": int(sum(1 for row in rows if row.get("collision"))),
        })
        sequences.append(seq)
        if check_labels:
            oracle_rows = load_jsonl(os.path.join(ep_dir, "oracle.jsonl"))
            episode_dt = next((float(row["sim_dt"]) for row in rows
                               if isinstance(row.get("sim_dt"), (int, float)) and row["sim_dt"]), 1.0)
            merge_label_checks(label_aggregate, label_checks(rows, oracle_rows, episode_dt))
        manifest_path = os.path.join(ep_dir, "episode_manifest.json")
        if os.path.isfile(manifest_path):
            manifest = json.load(open(manifest_path, encoding="utf-8"))
            metadata[(manifest.get("split"), manifest.get("teacher"), manifest.get("planner"),
                      manifest.get("teacher_version"), manifest.get("teacher_clearance"),
                      manifest.get("hold_s"), manifest.get("terminal_reason"))] += 1
    dt_mode = dt_values.most_common(1)[0][0] if dt_values else "None"
    dt_default = float(dt_mode) if dt_mode not in ("None", "null") else 1.0
    metrics = sequence_metrics(sequences)
    all_safe = [row for row in per_episode if
                row["counts"]["FORWARD_SLOW"] == 0 and row["counts"]["YAW_LEFT"] == 0
                and row["counts"]["YAW_RIGHT"] == 0]
    return {
        "name": name,
        "root": root,
        "glob": pattern,
        "expected_split": expected_split,
        "episodes": len(action_paths),
        "episode_keys": [row["key"] for row in per_episode],
        "episodes_all_safe": len(all_safe),
        "frames_all_safe": sum(row["frames"] for row in all_safe),
        "all_safe_episode_keys": [row["key"] for row in all_safe],
        "episodes_with_any_forward": sum(1 for row in per_episode if row["counts"]["FORWARD_SLOW"] > 0),
        "episodes_with_any_yaw_left": sum(1 for row in per_episode if row["counts"]["YAW_LEFT"] > 0),
        "episodes_with_any_yaw_right": sum(1 for row in per_episode if row["counts"]["YAW_RIGHT"] > 0),
        "frames": frames,
        "action_counts": {ACTION_NAMES[i]: int(counts[i]) for i in range(4)},
        "action_rates": {ACTION_NAMES[i]: (counts[i] / frames if frames else None) for i in range(4)},
        "invalid_action_labels": invalid,
        "action_expert_equals_executed": expert_exec_mismatch == 0,
        "action_expert_executed_mismatch_rows": expert_exec_mismatch,
        "stop_positive": stop_positive,
        "stop_not_last_step": stop_not_last,
        "collision_rows": collisions,
        "collision_episodes": collision_episodes,
        "segment_stats": segment_stats(sequences),
        "transitions": transition_table(sequences),
        "sequence_metrics": {k: v for k, v in metrics.items() if k != "per_episode"},
        "sim_dt_values": {k: int(v) for k, v in dt_values.items()},
        "metadata": [
            {"split": key[0], "teacher": key[1], "planner": key[2], "teacher_version": key[3],
             "teacher_clearance": key[4], "hold_s": key[5], "terminal_reason": key[6], "episodes": int(value)}
            for key, value in sorted(metadata.items(), key=lambda item: str(item[0]))
        ],
        "label_checks": finish_label_checks(label_aggregate) if check_labels else None,
        "per_episode": per_episode,
    }


def static_enum_checks(repo: str) -> dict:
    def read(rel):
        with open(os.path.join(repo, rel), encoding="utf-8") as handle:
            return handle.read()

    planner = read("sim/3dgs/planner.py")
    match = re.search(r"^SAFE_NEUTRAL, FORWARD_SLOW, YAW_LEFT, YAW_RIGHT = (\d+), (\d+), (\d+), (\d+)",
                      planner, re.M)
    planner_enum = tuple(int(v) for v in match.groups()) if match else None
    teacher = read("sim/tools/teacher.py")
    match_t = re.search(r"^SAFE_NEUTRAL, FORWARD_SLOW, YAW_LEFT, YAW_RIGHT = (\d+), (\d+), (\d+), (\d+)",
                        teacher, re.M)
    teacher_enum = tuple(int(v) for v in match_t.groups()) if match_t else None
    direct = read("proto/direct_vln.py")
    match_d = re.search(r"ACTION_NAMES = \(([^)]*)\)", direct)
    direct_names = tuple(item.strip().strip('"\'') for item in match_d.group(1).split(",")) if match_d else None
    adapter = read("proto/direct_dino_adapter.py")
    match_a = re.search(r"ACTION_NAMES = \(([^)]*)\)", adapter)
    adapter_names = tuple(item.strip().strip('"\'') for item in match_a.group(1).split(",")) if match_a else None
    executor_h = read("sim/cf_sitl/exec/executor.h")
    match_e = re.search(r"enum cf_exec_action \{([^}]*)\}", executor_h)
    executor_enum = match_e.group(1).strip() if match_e else None
    executor_c = read("sim/cf_sitl/exec/executor.c")
    yaw_map_ok = ("CF_EXEC_YAW_LEFT ? p->yaw_rate_rps : act == CF_EXEC_YAW_RIGHT ? -p->yaw_rate_rps" in executor_c)
    forward_map_ok = ("act == CF_EXEC_FORWARD ? p->forward_speed_mps : 0.0f" in executor_c)
    params = json.load(open(os.path.join(repo, "sim/dynamics/e1_mini.json"), encoding="utf-8"))
    executor = params["executor"]["value"]
    planner_rate = re.search(r"^YAW_RATE_RPS = ([\d.]+)", planner, re.M)
    planner_rate = float(planner_rate.group(1)) if planner_rate else None
    hold_stats = {}
    for hold in (0.5, 1.0):
        nominal_deg = math.degrees(executor["yaw_rate_rps"] * hold)
        tol = max(12.0, 0.55 * nominal_deg)
        hold_stats[str(hold)] = {
            "nominal_yaw_step_deg": nominal_deg,
            "forward_travel_m_nominal": executor["forward_speed_mps"] * hold,
            "teacher_tol_deg_planner_formula": tol,
        }
    expected = (0, 1, 2, 3)
    checks = {
        "expected_enum": {"SAFE_NEUTRAL": 0, "FORWARD_SLOW": 1, "YAW_LEFT": 2, "YAW_RIGHT": 3},
        "planner_py_enum": planner_enum,
        "teacher_py_enum": teacher_enum,
        "direct_vln_action_names": direct_names,
        "direct_dino_adapter_action_names": adapter_names,
        "executor_h_enum": executor_enum,
        "executor_c_forward_mapping": forward_map_ok,
        "executor_c_yaw_left_positive_mapping": yaw_map_ok,
        "executor_e1_mini": {
            "forward_speed_mps": executor["forward_speed_mps"],
            "yaw_rate_rps": executor["yaw_rate_rps"],
            "forward_accel_mps2": executor["forward_accel_mps2"],
            "yaw_accel_rps2": executor["yaw_accel_rps2"],
        },
        "planner_yaw_rate_rps": planner_rate,
        "planner_yaw_rate_matches_e1_mini": planner_rate == executor["yaw_rate_rps"],
        "hold_nominal_values": hold_stats,
    }
    checks["all_int_enums_consistent"] = bool(
        planner_enum == teacher_enum == expected and direct_names == ACTION_NAMES
        and adapter_names == ACTION_NAMES and "CF_EXEC_SAFE = 0" in (executor_enum or "")
        and "CF_EXEC_FORWARD = 1" in (executor_enum or "")
        and "CF_EXEC_YAW_LEFT = 2" in (executor_enum or "")
        and "CF_EXEC_YAW_RIGHT = 3" in (executor_enum or ""))
    return checks


def uart_mapping_checks(repo: str) -> dict:
    tools = os.path.join(repo, "tools")
    sys.path.insert(0, tools)
    ua = importlib.import_module("uart_action")
    uc = importlib.import_module("uart_codec")
    config_path = os.path.join(repo, "config", "uart_protocol.example.json")
    cfg = ua.load_config(config_path)
    results = {}
    seq = 0
    for action in range(4):
        frame = ua.encode_frame(cfg, action, seq, False)
        receiver = uc.UartReceiver(cfg)
        accepted = receiver.feed_bytes(frame, 0)
        results[str(action)] = {
            "frame_hex": frame.hex(" "),
            "accepted": bool(accepted),
            "decoded_action": receiver.current_action,
            "roundtrip_ok": bool(accepted == 1 and receiver.current_action == action),
        }
        seq = ua.next_seq(seq, 2)
    # 心跳不改动作、只续链路；10 Hz 心跳让 duration=950 ms 的动作活到到期。
    receiver = uc.UartReceiver(cfg)
    receiver.feed_bytes(ua.encode_frame(cfg, 2, 0, False), 0)
    before = receiver.current_action
    heartbeat_seq = 1
    for tick_ms in range(100, 901, 100):
        receiver.feed_bytes(ua.encode_frame(cfg, 0, heartbeat_seq, True), tick_ms)
        heartbeat_seq = ua.next_seq(heartbeat_seq, 2)
    receiver.tick(900)
    after_heartbeats = receiver.current_action
    receiver.tick(cfg["duration_ms"] + 1)
    after_duration = receiver.current_action
    # 不发心跳时，ttl_ms=300 先于 duration_ms=950 到期并回 SAFE。
    receiver_ttl = uc.UartReceiver(cfg)
    receiver_ttl.feed_bytes(ua.encode_frame(cfg, 2, 0, False), 0)
    receiver_ttl.tick(cfg["ttl_ms"] + 1)
    after_ttl = receiver_ttl.current_action
    ttl_expirations = receiver_ttl.failsafe_count
    # 越界动作被拒。
    rejects = []
    for bad in (-1, 4):
        try:
            ua.encode_frame(cfg, bad, 0, False)
            rejects.append({"action": bad, "rejected": False})
        except ua.ProtocolError:
            rejects.append({"action": bad, "rejected": True})
    return {
        "config_path": config_path,
        "placeholder": cfg.get("placeholder"),
        "baud": cfg.get("baud"),
        "heartbeat_hz": cfg.get("heartbeat_hz"),
        "ttl_ms": cfg.get("ttl_ms"),
        "duration_ms": cfg.get("duration_ms"),
        "action_encoding": cfg.get("action_encoding"),
        "identity_encoding": cfg.get("action_encoding") == [0, 1, 2, 3],
        "roundtrip": results,
        "all_roundtrip_ok": all(item["roundtrip_ok"] for item in results.values()),
        "heartbeat_does_not_change_action": before == 2 and after_heartbeats == 2,
        "duration_expiry_returns_safe": after_duration == 0,
        "ttl_expiry_returns_safe": after_ttl == 0,
        "ttl_expiry_failsafe_count": ttl_expirations,
        "ttl_shorter_than_duration": cfg.get("ttl_ms", 0) < cfg.get("duration_ms", 0),
        "invalid_actions_rejected": rejects,
        "note": "占位协议，未在任何固件验证；未打开串口，只做纯函数帧编码/解码",
    }


def hash_frames(directory: str, count: int) -> dict:
    digests = []
    for index in range(count):
        path = os.path.join(directory, "rgb_%05d.png" % index)
        with open(path, "rb") as handle:
            digests.append(hashlib.md5(handle.read()).hexdigest())
    return {"frames": len(digests), "unique": len(set(digests)),
            "duplicate_groups": {digest: digests.count(digest) for digest in set(digests)
                                 if digests.count(digest) > 1}}


def historical_analysis(actions_path: str, trace_path: str, sitl_trace_path: str,
                        manifest_path: str, eval_path: str) -> dict:
    actions = load_jsonl(actions_path)
    trace = load_jsonl(trace_path)
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    waypoint = manifest["waypoint"]
    sequences = [[row["action_executed"] for row in actions]]
    counts = collections.Counter(sequences[0])
    steps = []
    bearing_errors = []
    for row in actions:
        x, y = row["pose_before"]["x"], row["pose_before"]["y"]
        bearing = math.degrees(math.atan2(waypoint["y"] - y, waypoint["x"] - x))
        error = wrap180(bearing - row["yaw_before"])
        action = row["action_executed"]
        toward = (action == 2 and error > 0) or (action == 3 and error < 0)
        bearing_errors.append(error)
        steps.append({
            "step": row["step"],
            "action_executed": action,
            "action_expert": row["action_expert"],
            "trace_action_code": trace[row["step"]].get("action_code") if row["step"] < len(trace) else None,
            "trace_action_name": trace[row["step"]].get("action_name") if row["step"] < len(trace) else None,
            "yaw_before_deg": row["yaw_before"],
            "dyaw_deg": row["dyaw_deg"],
            "pose_before": row["pose_before"],
            "pose_gt": row["pose_gt"],
            "displacement_m": row["displacement_m"],
            "speed_mps": row["speed_mps"],
            "clearance_m": row["clearance_m"],
            "infer_ms": row["infer_ms"],
            "render_ms": row["render_ms"],
            "bearing_to_goal_deg": bearing,
            "bearing_error_deg": error,
            "action_toward_goal_by_bearing": toward,
            "timestamp_ns": row["timestamp_ns"],
            "rgb_ts": row["rgb_ts"],
            "pose_ts": row["pose_ts"],
        })
    pts = [(actions[0]["pose_before"]["x"], actions[0]["pose_before"]["y"])] + \
          [(row["pose_gt"]["x"], row["pose_gt"]["y"]) for row in actions]
    path_m = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))
    start = actions[0]["pose_before"]
    end = actions[-1]["pose_gt"]
    latencies = [row["infer_ms"] for row in actions]
    # cf_sitl trace：每 0.5 s 窗口 5 个 10 Hz 采样；action 是执行器回报。
    sitl = load_jsonl(sitl_trace_path)
    windows = collections.defaultdict(list)
    for row in sitl:
        windows[row["step"]].append(row)
    window_match = 0
    window_mismatch = []
    for row in actions:
        values = [item.get("action") for item in windows.get(row["step"], [])]
        ok = len(values) == 5 and all(value == row["action_executed"] for value in values)
        window_match += int(ok)
        if not ok:
            window_mismatch.append({"step": row["step"], "executed": row["action_executed"],
                                    "trace_actions": values})
    eval_doc = json.load(open(eval_path, encoding="utf-8")) if os.path.isfile(eval_path) else {}
    overall = (eval_doc.get("overall") or {})
    seq = sequences[0]
    reversal_steps = [index + 1 for index in range(len(seq) - 1) if {seq[index], seq[index + 1]} == {2, 3}]
    inter_reversal = [b - a for a, b in zip(reversal_steps, reversal_steps[1:])]
    yaw_values = [row["yaw_before"] for row in actions]
    return {
        "reversal_steps": reversal_steps,
        "inter_reversal_intervals_steps": inter_reversal,
        "inter_reversal_interval_median_steps": percentile(inter_reversal, 50),
        "yaw_mean_deg": sum(yaw_values) / len(yaw_values),
        "yaw_std_deg": math.sqrt(sum((value - sum(yaw_values) / len(yaw_values)) ** 2
                                     for value in yaw_values) / len(yaw_values)),
        "actions_path": actions_path,
        "trace_path": trace_path,
        "manifest_path": manifest_path,
        "eval_path": eval_path,
        "n_steps": len(actions),
        "terminal_reason": manifest.get("terminal_reason"),
        "completed": manifest.get("completed"),
        "stop_on_request": manifest.get("stop_on_request"),
        "hold_s": manifest.get("hold_s"),
        "camera": manifest.get("camera"),
        "action_counts": {ACTION_NAMES[i]: int(counts[i]) for i in range(4)},
        "action_rates": {ACTION_NAMES[i]: counts[i] / len(actions) for i in range(4)},
        "action_expert_equals_executed": all(row["action_expert"] == row["action_executed"]
                                             for row in actions),
        "action_expert_note": "policy.name=direct_dino 不是 DaggerPolicy/student，"
                              "collect_3dgs.run_episode 把 action_expert 写成执行动作本身",
        "trace_kind_counts": dict(collections.Counter(row.get("kind") for row in trace)),
        "trace_has_logits": any("raw_action_logits" in row for row in trace),
        "trace_action_equals_executed": all(
            row.get("action_code") == actions[row["step"]]["action_executed"]
            for row in trace if row.get("step") is not None and row["step"] < len(actions)),
        "trace_action_name_counts": dict(collections.Counter(row.get("action_name") for row in trace)),
        "segments": segment_stats(sequences),
        "transitions": transition_table(sequences),
        "sequence_metrics": {k: v for k, v in sequence_metrics(sequences).items() if k != "per_episode"},
        "dyaw": {
            "sum_deg": sum(row["dyaw_deg"] for row in actions),
            "abs_mean_deg": sum(abs(row["dyaw_deg"]) for row in actions) / len(actions),
            "positive_steps": sum(1 for row in actions if row["dyaw_deg"] > 0),
            "per_action_mean_deg": {
                ACTION_NAMES[action]: (
                    sum(row["dyaw_deg"] for row in actions if row["action_executed"] == action) /
                    sum(1 for row in actions if row["action_executed"] == action))
                for action in (2, 3)
                if any(row["action_executed"] == action for row in actions)
            },
        },
        "pose": {
            "start": start,
            "end": end,
            "net_drift_m": {"x": end["x"] - start["x"], "y": end["y"] - start["y"]},
            "path_length_m": path_m,
            "displacement_sum_m": sum(row["displacement_m"] for row in actions),
            "start_distance_to_goal_m": math.hypot(start["x"] - waypoint["x"], start["y"] - waypoint["y"]),
            "end_distance_to_goal_m": math.hypot(end["x"] - waypoint["x"], end["y"] - waypoint["y"]),
            "yaw_min_deg": min(row["yaw_before"] for row in actions),
            "yaw_max_deg": max(row["yaw_before"] for row in actions),
            "clearance_start_m": actions[0]["clearance_m"],
            "clearance_end_m": actions[-1]["clearance_m"],
            "clearance_min_m": min(row["clearance_m"] for row in actions),
        },
        "bearing_relation": {
            "goal_used_for_evaluation_only": True,
            "error_min_deg": min(bearing_errors),
            "error_max_deg": max(bearing_errors),
            "all_errors_positive": all(error > 0 for error in bearing_errors),
            "steps_error_positive": sum(1 for error in bearing_errors if error > 0),
            "steps_action_toward_goal": sum(1 for item in steps if item["action_toward_goal_by_bearing"]),
            "steps_action_away_from_goal": sum(1 for item in steps if not item["action_toward_goal_by_bearing"]),
            "right_actions_with_positive_error": sum(
                1 for item in steps if item["action_executed"] == 3 and item["bearing_error_deg"] > 0),
        },
        "timing": {
            "sim_dt_values": dict(collections.Counter(row["sim_dt"] for row in actions)),
            "timestamps_step_times_dt": all(
                row["rgb_ts"] == row["timestamp_ns"] == int(round(row["step"] * row["sim_dt"] * 1e9))
                for row in actions),
            "infer_ms_p50": percentile(latencies, 50),
            "infer_ms_p95": percentile(latencies, 95),
            "infer_ms_max": max(latencies),
            "infer_ms_over_100ms": sum(1 for value in latencies if value > 100.0),
            "wall_time_sum_ms": sum(latencies),
            "sim_time_s": len(actions) * 0.5,
            "note": "同步循环：render -> policy -> dyn.step；推理墙钟不推进仿真时钟",
        },
        "sitl_confirmation": {
            "samples": len(sitl),
            "windows": len(windows),
            "samples_per_window": dict(collections.Counter(len(values) for values in windows.values())),
            "exec_state_counts": {str(k): int(v) for k, v in collections.Counter(
                row.get("exec_state") for row in sitl).items()},
            "window_action_match": window_match,
            "window_action_mismatch": window_mismatch,
            "action_minus_one_samples": sum(1 for row in sitl if row.get("action") == -1),
            "action_value_counts": {str(k): int(v) for k, v in collections.Counter(
                row.get("action") for row in sitl).items()},
        },
        "frame_uniqueness": hash_frames(os.path.dirname(actions_path), len(actions)),
        "vln_eval": {
            "policy": eval_doc.get("policy"),
            "ckpt": eval_doc.get("ckpt"),
            "ckpt_sha256": eval_doc.get("ckpt_sha256"),
            "hold_s": eval_doc.get("hold_s"),
            "stop_mode": eval_doc.get("stop_mode"),
            "dynamics_profile": eval_doc.get("dynamics_profile"),
            "sr": overall.get("sr"),
            "osr": overall.get("osr"),
            "spl": overall.get("spl"),
            "ne_mean_m": overall.get("ne_mean_m"),
            "ndtw": overall.get("ndtw"),
            "collision_rate": overall.get("collision_rate"),
            "stop_rate": overall.get("stop_rate"),
            "action_switches": overall.get("action_switches"),
            "turn_reversals": overall.get("turn_reversals"),
            "safe_steps": overall.get("safe_steps"),
            "denominators": overall.get("denominators"),
        },
        "steps": steps,
    }


def expert_comparison(expert_dir: str, model_actions: list) -> dict:
    expert = load_jsonl(os.path.join(expert_dir, "actions.jsonl"))
    expert_manifest = json.load(open(os.path.join(expert_dir, "episode_manifest.json"), encoding="utf-8"))
    exp_seq = [row["action_expert"] for row in expert]
    mod_seq = [row["action_executed"] for row in model_actions]
    pairs = list(zip(exp_seq, exp_seq[1:]))
    agreement = sum(1 for a, b in zip(exp_seq, mod_seq) if a == b)
    per_class = {}
    for action in range(4):
        support = sum(1 for value in exp_seq if value == action)
        matched = sum(1 for a, b in zip(exp_seq, mod_seq) if a == action and b == action)
        per_class[ACTION_NAMES[action]] = {"support": support, "model_matches": matched,
                                           "recall": (matched / support) if support else None}
    divergence = next((index for index, (a, b) in enumerate(zip(exp_seq, mod_seq)) if a != b), None)
    exp_pts = [(expert[0]["pose_before"]["x"], expert[0]["pose_before"]["y"])] + \
              [(row["pose_gt"]["x"], row["pose_gt"]["y"]) for row in expert]
    exp_path = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(exp_pts, exp_pts[1:]))
    waypoint = expert_manifest["waypoint"]
    return {
        "expert_dir": expert_dir,
        "expert_key": (expert_manifest.get("vln") or {}).get("key"),
        "expert_split": expert_manifest.get("split"),
        "same_route_instruction": True,
        "expert_counts": {ACTION_NAMES[i]: sum(1 for value in exp_seq if value == i) for i in range(4)},
        "model_counts": {ACTION_NAMES[i]: sum(1 for value in mod_seq if value == i) for i in range(4)},
        "expert_switches": sum(1 for a, b in pairs if a != b),
        "expert_lr_reversals": sum(1 for a, b in pairs if {a, b} == {2, 3}),
        "expert_pairs": len(pairs),
        "model_switches": sum(1 for a, b in zip(mod_seq, mod_seq[1:]) if a != b),
        "model_lr_reversals": sum(1 for a, b in zip(mod_seq, mod_seq[1:]) if {a, b} == {2, 3}),
        "same_step_action_agreement": agreement,
        "same_step_agreement_rate": agreement / len(exp_seq),
        "first_divergence_step": divergence,
        "per_expert_class": per_class,
        "model_forward_when_expert_forward": sum(
            1 for a, b in zip(exp_seq, mod_seq) if a == 1 and b == 1),
        "expert_forward_steps": sum(1 for value in exp_seq if value == 1),
        "expert_path_length_m": exp_path,
        "expert_end_distance_to_goal_m": math.hypot(exp_pts[-1][0] - waypoint["x"],
                                                    exp_pts[-1][1] - waypoint["y"]),
        "expert_terminal_reason": expert_manifest.get("terminal_reason"),
        "expert_stopped_by_agent": expert_manifest.get("stopped_by_agent"),
        "expert_last_actions": [
            {"step": expert[-1]["step"], "action_expert": expert[-1]["action_expert"],
             "stop_requested": expert[-1].get("stop_requested"),
             "stop_expert": expert[-1].get("stop_expert")}
        ],
        "expert_sequence_names": "".join({0: "S", 1: "F", 2: "L", 3: "R"}[value] for value in exp_seq),
        "model_sequence_names": "".join({0: "S", 1: "F", 2: "L", 3: "R"}[value] for value in mod_seq),
        "note": "同一 scene/route/instruction；该专家轨迹来自 collect_val，已参与 v1 模型选择",
    }


def replay_crosscheck(memory_path: str, language_path: str, actions_path: str) -> dict:
    """独立重算 STATISTICS/task73_memory_replay.json 的汇总；语言 JSON 只有汇总，只能查内部一致性。"""
    out = {"memory_path": memory_path, "language_path": language_path}
    actual = [row["action_executed"] for row in load_jsonl(actions_path)]
    if os.path.isfile(memory_path):
        doc = json.load(open(memory_path, encoding="utf-8"))
        modes = {}
        all_ok = True
        for mode in ("carry", "reset16", "reset_each"):
            rows = doc["results"][mode]
            seq = [row["action"] for row in rows]
            counts = {ACTION_NAMES[i]: seq.count(i) for i in range(4)}
            switches = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
            matches = sum(1 for a, b in zip(seq, actual) if a == b)
            stop_probs = [row["stop_prob"] for row in rows]
            margins = [row["action_logits"][1] - max(row["action_logits"][2], row["action_logits"][3])
                       for row in rows]
            top2 = [sorted(row["action_logits"], reverse=True)[0] - sorted(row["action_logits"], reverse=True)[1]
                    for row in rows]
            stored = doc["results"][mode + "_summary"]
            checks = {
                "action_counts_match": stored["action_counts"] == counts,
                "switch_count_match": stored["switch_count"] == switches,
                "match_actual_match": stored["match_actual"] == matches,
                "stop_max_match": abs(stored["stop_max"] - max(stop_probs)) < 1e-9,
                "stop_mean_match": abs(stored["stop_mean"] - sum(stop_probs) / len(stop_probs)) < 1e-9,
                "argmax_equals_action": all(
                    max(range(4), key=lambda index: row["action_logits"][index]) == row["action"]
                    for row in rows),
            }
            all_ok = all_ok and all(checks.values())
            modes[mode] = {
                "n": len(rows),
                "action_counts": counts,
                "switch_count": switches,
                "match_actual": matches,
                "stop_max": max(stop_probs),
                "stop_mean": sum(stop_probs) / len(stop_probs),
                "forward_logit_max": max(row["action_logits"][1] for row in rows),
                "forward_minus_best_yaw_margin_min": min(margins),
                "forward_minus_best_yaw_margin_max": max(margins),
                "top2_margin_min": min(top2),
                "top2_margin_median": percentile(top2, 50),
                "steps_top2_margin_below_0_05": sum(1 for value in top2 if value < 0.05),
                "steps_top2_margin_below_0_1": sum(1 for value in top2 if value < 0.1),
                "mismatch_steps_vs_actual": [index for index, (a, b) in enumerate(zip(seq, actual)) if a != b],
                "checks": checks,
            }
        out["memory"] = {
            "checkpoint": doc["source"]["checkpoint"],
            "instruction": doc["source"]["instruction"],
            "actual_action_counts": doc["source"]["actual_action_counts"],
            "actual_switch_count": doc["source"]["actual_switch_count"],
            "modes": modes,
            "all_stored_summaries_match_recomputed": all_ok,
            "off_policy_caveat": "replay 的输入帧是闭环模型自己产生的轨迹；reset/语言干预没有重新闭环，"
                                 "不能当作反事实闭环结果",
        }
    if os.path.isfile(language_path):
        doc = json.load(open(language_path, encoding="utf-8"))
        items = {}
        for name, item in doc.get("results", {}).items():
            counts = item.get("action_counts", {})
            total = sum(counts.values())
            items[name] = {
                "text": item.get("text"),
                "action_counts": counts,
                "counts_sum": total,
                "switch_count": item.get("switch_count"),
                "stop_max": item.get("stop_max"),
                "stop_mean": item.get("stop_mean"),
                "forward_is_zero": counts.get("FORWARD_SLOW") == 0,
                "internal_consistency": total == 75,
            }
        out["language"] = {
            "results": items,
            "all_counts_sum_75": all(item["internal_consistency"] for item in items.values()),
            "all_forward_zero": all(item["forward_is_zero"] for item in items.values()),
            "note": "语言 JSON 没有逐帧行，无法独立重算 switch/stop；只能查计数和与 75 的一致性",
        }
    return out


def metadata_provenance(root: str, manifest: dict) -> dict:
    """task73 的运行时 key 与 fixture 证明的源 key 不一致，单独记录。"""
    episodes_path = os.path.join(root, "task73-v1-cfsitl-Yqw7XH/episode/episodes.jsonl")
    episode = json.loads(open(episodes_path, encoding="utf-8").readline()) if os.path.isfile(episodes_path) else {}
    fixture_path = os.path.join(root, "exp-m3-retrain-20261202/s1_subgoal/collect_val/"
                                      "direct-dino-fixtures/task65-tr1-canonical-20261204-1643.scene.json")
    proof = {}
    if os.path.isfile(fixture_path):
        proof = (json.load(open(fixture_path, encoding="utf-8")).get("direct_dino_isolation") or {})
    return {
        "runtime_episodes_jsonl": {"key": episode.get("key"),
                                   "route_index": episode.get("route_index"),
                                   "instruction_index": episode.get("instruction_index")},
        "runtime_episode_manifest_vln": {"key": (manifest.get("vln") or {}).get("key"),
                                         "route_index": (manifest.get("vln") or {}).get("route_index"),
                                         "instruction_index": (manifest.get("vln") or {}).get("instruction_index")},
        "fixture_proof": {
            "path": fixture_path,
            "episode_key": proof.get("episode_key"),
            "source_route_name": proof.get("source_route_name"),
            "source_instruction_index": proof.get("source_instruction_index"),
            "selection_bias": proof.get("selection_bias"),
        },
        "worklog_claim": "task73 WORKLOG: canonical source key sage3d_839992/tr_1/1；"
                         "route index 5 / instruction 1 remapped to 0/0",
        "status": "runtime key tr_1/0 是重映射后的显示 key；源身份以 fixture proof 的 tr_1/1 为准",
    }


def build_failure_index(datasets: dict, historical: dict, replay: dict | None = None) -> dict:
    entries = []
    # 用目录再读一次 manifest 获取 terminal_reason（规模小）
    collection_failures = []
    for name, root, pattern in (
            ("t5_640_batch/collect_train",
             "/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/collect_train", "*/*"),
            ("t5_640_batch/collect_val",
             "/root/rivermind-data/uav_rgb/t5-640-batch-20261204-0205/collect_val", "*/*")):
        for manifest_path in sorted(glob.glob(os.path.join(root, pattern, "episode_manifest.json"))):
            manifest = json.load(open(manifest_path, encoding="utf-8"))
            if manifest.get("terminal_reason") == "agent_stop":
                continue
            ep_dir = os.path.dirname(manifest_path)
            rows = load_jsonl(os.path.join(ep_dir, "actions.jsonl"))
            counts = collections.Counter(row.get("action_expert") for row in rows)
            collection_failures.append({
                "dataset": name,
                "key": os.path.relpath(ep_dir, root),
                "path": ep_dir,
                "terminal_reason": manifest.get("terminal_reason"),
                "num_steps": manifest.get("num_steps"),
                "requested_steps": manifest.get("requested_steps"),
                "stopped_by_agent": manifest.get("stopped_by_agent"),
                "completed": manifest.get("completed"),
                "collision_rows": sum(1 for row in rows if row.get("collision")),
                "action_counts": {ACTION_NAMES[i]: int(counts.get(i, 0)) for i in range(4)},
                "last_row_action": rows[-1].get("action_executed") if rows else None,
                "stop_positive": sum(1 for row in rows if row.get("stop_requested")),
                "interpretation": "采集终止原因，不等于任务失败；collision=碰撞截断，"
                                  "budget_exhausted=未喊停跑满预算",
            })
    entries.append({
        "kind": "closed_loop_failure",
        "name": "task73-v1-cfsitl direct_dino 75-step",
        "path": historical["actions_path"],
        "eval_path": historical["eval_path"],
        "n_steps": historical["n_steps"],
        "terminal_reason": historical["terminal_reason"],
        "success": historical["vln_eval"].get("sr"),
        "ne_mean_m": historical["vln_eval"].get("ne_mean_m"),
        "action_counts": historical["action_counts"],
        "lr_reversals": historical["sequence_metrics"]["lr_reversals"],
        "pairs": historical["sequence_metrics"]["pairs"],
        "path_length_m": historical["pose"]["path_length_m"],
        "end_distance_to_goal_m": historical["pose"]["end_distance_to_goal_m"],
        "selection_bias": "collect_val sample used during v1 model selection; smoke only",
        "offline_replay_crosscheck": {
            "memory_path": (replay or {}).get("memory_path"),
            "all_stored_summaries_match_recomputed": (replay.get("memory") or {}).get(
                "all_stored_summaries_match_recomputed"),
            "mode_counts": {mode: item["action_counts"]
                            for mode, item in ((replay.get("memory") or {}).get("modes") or {}).items()},
            "caveat": "replay 是离线单帧/记忆干预，不是反事实闭环；见 replay_crosscheck",
        } if replay else None,
        "missing_evidence": [
            "原 trace 没有 raw_action_logits / argmax_index / stop_prob（实际文件是 DirectDinoResult 字段）；"
            "logits 由 audit replay 对同一批已保存帧离线重算，见 replay_crosscheck",
            "没有真实飞控确认；cf_sitl trace 只证明仿真执行器回报",
            "单集，不能外推总体成功率",
        ],
    })
    degenerate = {}
    for name, data in datasets.items():
        if data.get("episodes_all_safe"):
            degenerate[name] = {
                "episodes": data["episodes_all_safe"],
                "frames": data["frames_all_safe"],
                "keys": data["all_safe_episode_keys"],
                "interpretation": "整集 40 步全 SAFE_NEUTRAL（safe-spawn 分支），没有任何前飞/偏航动作；"
                                  "不是任务失败，但动作多样性为 0，不能用于动作学习",
            }
    return {
        "schema": "alvln.failure_track_index.v1",
        "generated_at": now_iso(),
        "entries": entries,
        "collection_failures": collection_failures,
        "degenerate_action_episodes": degenerate,
        "notes": [
            "t5-full-1155 旧 schema 没有 terminal_reason/completed/stopped_by_agent 字段，"
            "因此不把其 40 步固定预算集列为失败轨迹。",
            "t5-full-1155/test 未读取。",
        ],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="ALVLN 动作链路离线只读复核")
    parser.add_argument("--repo", default="/root/claude-code-backup-20261028/code/uav_rgb")
    parser.add_argument("--data-root", default="/root/rivermind-data/uav_rgb")
    parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                      "action_stats.json"))
    parser.add_argument("--failure-out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                              "failure_track_index.json"))
    parser.add_argument("--skip-label-checks", action="store_true")
    args = parser.parse_args(argv)

    root = args.data_root
    specs = [
        ("t5_640_batch/collect_train",
         os.path.join(root, "t5-640-batch-20261204-0205/collect_train"), "*/*/actions.jsonl", "train"),
        ("t5_640_batch/collect_val",
         os.path.join(root, "t5-640-batch-20261204-0205/collect_val"), "*/*/actions.jsonl", "val"),
        ("t5_full_1155/train",
         os.path.join(root, "t5-full-1155/train"), "*/actions.jsonl", "train"),
        ("t5_full_1155/val",
         os.path.join(root, "t5-full-1155/val"), "*/actions.jsonl", "val"),
    ]
    datasets = {}
    for name, data_root, pattern, split in specs:
        datasets[name] = scan_dataset(name, data_root, pattern, split, not args.skip_label_checks)

    hist_dir = os.path.join(root, "task73-v1-cfsitl-Yqw7XH/episode/sage3d_839992/tr_1_0")
    historical = historical_analysis(
        os.path.join(hist_dir, "actions.jsonl"),
        os.path.join(hist_dir, "direct_dino_trace.jsonl"),
        os.path.join(hist_dir, "trace.jsonl"),
        os.path.join(hist_dir, "episode_manifest.json"),
        os.path.join(root, "task73-v1-cfsitl-Yqw7XH/episode/vln_eval.json"),
    )
    model_actions = load_jsonl(os.path.join(hist_dir, "actions.jsonl"))
    historical["metadata_provenance"] = metadata_provenance(
        root, json.load(open(os.path.join(hist_dir, "episode_manifest.json"), encoding="utf-8")))
    audit_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    replay = replay_crosscheck(
        os.path.join(audit_root, "STATISTICS/task73_memory_replay.json"),
        os.path.join(audit_root, "STATISTICS/task73_language_replay.json"),
        os.path.join(hist_dir, "actions.jsonl"))
    expert = expert_comparison(
        os.path.join(root, "t5-640-batch-20261204-0205/collect_val/sage3d_839992/tr_1_1"),
        model_actions)
    payload = {
        "schema": "alvln.action_audit.v1",
        "generated_at": now_iso(),
        "inputs": {
            "repo": args.repo,
            "data_root": root,
            "t5_full_test_read": False,
            "historical_dir": hist_dir,
            "expert_dir": expert["expert_dir"],
        },
        "enum_checks": static_enum_checks(args.repo),
        "uart_checks": uart_mapping_checks(args.repo),
        "datasets": datasets,
        "historical_75_step": historical,
        "replay_crosscheck": replay,
        "expert_comparison": expert,
        "discretization_note": "所有动作标签/执行值本来就是整数枚举 0..3；未做阈值离散化。"
                               "dyaw_deg、位移、时间、延迟等连续量在 75 步表中原值保留。",
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=1)
        handle.write("\n")
    failures = build_failure_index(datasets, historical, replay)
    with open(args.failure_out, "w", encoding="utf-8") as handle:
        json.dump(failures, handle, ensure_ascii=False, indent=1)
        handle.write("\n")
    print(json.dumps({
        "out": args.out,
        "failure_out": args.failure_out,
        "datasets": {name: {"episodes": data["episodes"], "frames": data["frames"],
                            "counts": data["action_counts"],
                            "lr_reversals": data["sequence_metrics"]["lr_reversals"],
                            "pairs": data["sequence_metrics"]["pairs"]}
                     for name, data in datasets.items()},
        "historical": {"counts": historical["action_counts"],
                       "switches": historical["sequence_metrics"]["switches"],
                       "reversals": historical["sequence_metrics"]["lr_reversals"]},
        "enum_ok": payload["enum_checks"]["all_int_enums_consistent"],
        "uart_ok": payload["uart_checks"]["all_roundtrip_ok"],
    }, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
