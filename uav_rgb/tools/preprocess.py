#!/usr/bin/env python3
"""把 collect.py 产出的 episode 目录预处理成 C++ 训练器可直接读的 UAVR 二进制数据集。

输入（每个 episode 目录）：
  episode_manifest.json   episode_id/scene_id/seed/split/version/camera
  actions.jsonl           每步 step/action_expert(0..3)/...
  rgb_%05d.png            320x240 RGB 原始帧（step 对应文件名）
输出：
  <out>/dataset.uavr      格式见 tools/DATASET_FORMAT.md（meta JSON 在文件尾部）

分辨率由 --size WxH 显式指定，默认 160x120（320x240 的一半，保持 4:3 不失真）；
--size 128x128 会把 4:3 画面压扁成正方形，仅作对照。实际 H/W 写进文件头与 meta。

split 由每个 episode manifest 的 split 决定，并按 scene_id 强制隔离：
同一 scene_id 不允许同时出现在 train/val/test（帧级随机拆分会造成泄漏）。
打包时按 manifest 记录的 split_policy/geometry_version 复算并校验（冻结数据不回落
当前 salt），实际策略/方案/salt/每 split 样本数/geometry gid 全部写进 meta 供审计。
map-hash:* / diag* 诊断性划分默认拒绝，必须显式 --allow-diagnostic-split。

碰撞步（actions.jsonl 的 collision=true）：默认保留，但把标记写进 meta 的
collision_flags（N 个 '0'/'1'，C++ 读端用 LoadOptions.drop_collision 过滤）。
--drop-collision 在打包时直接跳过这些步，并在 report 里打印丢弃步数与占比。

教师自己没过线的集（--exclude-failed-teacher，默认关）：策略是教师（executed_by=teacher）、没有 waypoint 的集，
oracle.jsonl 里 pose_gt.x 的最大值小于「最远柱 x + 1.0 m」就整集跳过，并打印跳过几集。这些集的后半段标签是撞柱前后的挣扎，
不是示范。带 waypoint 的任务、DAgger 学生自采集、缺 scene.json 柱子或 oracle 的集不适用，不跳。

深度分带目标默认读 episode 的深度文件（collect.py --save-depth）。--depth-source analytic 不读深度文件，由 actions.jsonl 的
pose_before / yaw_before、manifest.vehicle 对应的相机安装位姿与同目录 scene.json 的柱子真值解析算（现有数据不用重采）；
只支持 e1_mini 的柱阵 / forest episode，waypoint 任务与 3DGS episode 报错；忽略机体 roll/pitch。

用法：
  .venv-tools/bin/python tools/preprocess.py --out /tmp/ds /tmp/ep0 /tmp/ep1
  python3 tools/preprocess.py --drop-collision --out /tmp/ds /tmp/ep0  # 丢碰撞步
  python3 tools/preprocess.py --size 128x128 --out /tmp/ds128 /tmp/ep0   # 压扁对照
  python3 tools/preprocess.py --help
"""
import argparse
import hashlib
import importlib
import json
import math
import os
import struct
import sys
import tempfile
from datetime import datetime, timezone

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "sim", "tools"))
import split_manifest as sm  # noqa: E402
import campus  # noqa: E402
import asset_campus  # noqa: E402
import instruction as instr  # noqa: E402
import scene_forest  # noqa: E402
import nav_cond  # noqa: E402  航向码（--cond heading-code）：与闭环同一个函数

# 当前允许打包的几何族版本（不加 --allow-frozen-geometry 时）。3dgs.* 按前缀放行（collect_3dgs 写）。
# 旧柱阵版本（v3/v4）、campus.v1 要显式 --allow-frozen-geometry。
KNOWN_GEOMETRY_VERSIONS = (sm.SPLIT_SALT, campus.VERSION, asset_campus.VERSION,
                           scene_forest.GEOMETRY_VERSION_FOREST)
# 口径键：任何模式下一个包只能有一种值（含「部分缺」也不行）。hold/窗口语义/动力学不同意味着
# 同一个动作标签对应的位移不同（Gazebo hold 1.0 前飞 0.25 m/步，3DGS hold 0.5 约 0.12 m），混了无法归因。
# action_latency_s（collect.py --action-latency，W1-0）：派发时刻固定到观测戳 + L 的数据，动作生效时长是 hold − L，
# 与不固定的旧数据、与不同 L 的数据每步位移都不同；旧集没有这个键（None），部分缺也拒绝，所以新旧不能混包。
STRICT_KEYS = ("window_from", "hold_s", "dynamics_profile", "action_latency_s")
# 族身份键：默认同样必须一致；--allow-mixed-geometry（跨族合并实验，如柱阵+森林、Gazebo+3DGS）才放开，
# meta 按族记录计数/salt/口径，各族仍按各自的 split_salt 复算 split（同几何同 split 的泄漏门照常）。
FAMILY_KEYS = ("geometry_version", "appearance_version", "split_policy", "split_salt",
               "task_version", "stop_radius", "success_criterion", "goal_radius",
               "teacher_version")
# 相机口径：混包时允许「部分集缺字段」（3DGS pilot 没写），但两种不同的非空值仍不能混。
CAMERA_KEY = "camera_profile"

# 必须与 src/include/uavrgb/text.hpp 的 kTextLen 一致：不足补 <pad>，超长由两端报错。
TEXT_LEN = 9

# UAVRAUX1 侧车（dataset.aux，DATASET_FORMAT.md §6）：双帧的上一帧下标、prev-action、
# 深度分带目标。dataset.uavr 本身字节不变，旧读端不受影响。
AUX_MAGIC = b"UAVRAUX1"
AUX_HEADER = struct.Struct("<8sQIHHBBH")  # magic N flags depth_h depth_w K unknown reserved = 28 B
AUX_HEADER_SIZE = 128
AUX_UNKNOWN = 255
# 分带上界（m）：0.3/0.5/0.8/1.2/1.8/2.5/4，第 8 带 = ≥4 m（ALGO 报告 §2 P2）。
DEPTH_BAND_EDGES_M = (0.3, 0.5, 0.8, 1.2, 1.8, 2.5, 4.0)
DEPTH_CLASSES = len(DEPTH_BAND_EDGES_M) + 1
# 机体包络半径：sim/dynamics/e1_mini.json collision_envelope.radius_from_center（E1 实机）。
DEFAULT_ENVELOPE_RADIUS_M = 0.102
DEFAULT_HFOV_DEG = 60.0  # manifest 没写 fx 时按 Gazebo 相机 60° 水平视场推焦距
# 网格 = 模型第三层特征图（H/8 × W/8），与 1x1 辅助头逐格对齐。
DEPTH_GRID_DOWN = 8
# --depth-source（W1-8）：file = 读 episode 的深度文件（缺省，行为与以前逐字节相同）；
# analytic = 由 pose_before / yaw_before、相机安装位姿与 scene.json 的柱子真值解析算（analytic_depth_bands）。
DEPTH_SOURCES = ("file", "analytic")
DEFAULT_DEPTH_SOURCE = "file"
VLN_BEARING_SOURCES = ("recorded", "direct", "subgoal")
DEFAULT_VLN_BEARING_SOURCE = "recorded"
ANALYTIC_RAYS = 3  # 每格每个方向 3 条子射线，3×3 = 9 条取最小
# 相机相对机体中心的安装位置（前向 m，上方 m）= sim/dynamics/e1_mini.json camera_mount.xyz 的 x 与 z；
# y = 0、pitch = 0 也由 test_preprocess_analytic_depth 锁住。只列已知相机安装的机型，其余机型 analytic 报错。
CAMERA_MOUNT_BY_VEHICLE = {"e1_mini": (0.045, 0.015)}

try:
    import numpy as np
    from PIL import Image
except ImportError as exc:  # --help 之外的真跑才依赖这两个包
    sys.exit("需要 numpy/Pillow：%s（用 .venv-tools/bin/python 运行）" % exc)

MAGIC = b"UAVR"
VERSION = 1
# <4s HH I HH BBBB QQQ I -> 48 字节，小端、无对齐填充
HEADER = struct.Struct("<4sHHIHHBBBBQQQI")
HEADER_SIZE = HEADER.size
DTYPE_UINT8 = 1
OBS_C = 3
# 默认 160x120：正好是 320x240 的一半，保持 4:3 不失真。
DEFAULT_SIZE = (160, 120)
ACTION_NAMES = ["SAFE_NEUTRAL", "FORWARD_SLOW", "YAW_LEFT", "YAW_RIGHT"]
SPLITS = ("train", "val", "test")
RESAMPLE = (Image.Resampling.BILINEAR if hasattr(Image, "Resampling")
            else Image.BILINEAR)


def die(msg):
    sys.exit("preprocess: %s" % msg)


def _subgoal_modules():
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)
    return {
        "scene": importlib.import_module("sim.3dgs.scene"),
        "collision": importlib.import_module("sim.3dgs.collision"),
        "planner": importlib.import_module("sim.3dgs.planner"),
        "eval": importlib.import_module("sim.3dgs.eval_3dgs"),
        "vln": importlib.import_module("sim.3dgs.vln"),
    }


def _subgoal_context(ep_dir, context_cache):
    scene_path = os.path.join(ep_dir, "scene.json")
    if not os.path.isfile(scene_path):
        die("%s: --vln-bearing-source subgoal 需要 scene.json" % ep_dir)
    modules = _subgoal_modules()
    try:
        scene = modules["scene"].load_scene(scene_path)
    except (OSError, ValueError) as exc:
        die("%s: subgoal 读取 3DGS scene 失败：%s" % (scene_path, exc))
    scene["dir"] = os.path.dirname(scene["ply_path"])
    try:
        with open(scene_path, "rb") as f:
            scene_sha = hashlib.sha256(f.read()).hexdigest()
    except OSError as exc:
        die("%s: subgoal 读取 scene.json 哈希失败：%s" % (scene_path, exc))
    key = (scene["name"], scene["ply_path"], scene_sha)
    if key not in context_cache:
        try:
            occ = modules["collision"].from_scene(scene)
            occ_planner = modules["planner"].OccPlanner(occ)
            radius = modules["eval"].reach_radius_of(scene)
        except (OSError, ValueError) as exc:
            die("%s: subgoal 构造运行时碰撞 planner 失败：%s" % (scene_path, exc))
        context_cache[key] = (occ_planner, radius, scene, modules)
    return context_cache[key]


def _subgoal_trace(ep_dir, man, actions_path):
    trace_ref = man.get("trace_ref")
    if not isinstance(trace_ref, str) or not trace_ref:
        die("%s: subgoal bearing 需要 trace_ref" % actions_path)
    trace_path = os.path.join(ep_dir, trace_ref)
    try:
        f = open(trace_path, encoding="utf-8")
    except OSError as exc:
        die("%s: subgoal bearing 读取 trace 失败：%s" % (trace_path, exc))
    by_step = {}
    with f:
        try:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError as exc:
                    die("%s 第 %d 行: trace JSON 解析失败（%s）" % (trace_path, lineno, exc))
                if not isinstance(row, dict):
                    die("%s 第 %d 行: trace 必须是 JSON 对象" % (trace_path, lineno))
                step, timestamp = row.get("step"), row.get("t")
                if (isinstance(step, bool) or not isinstance(step, int) or step < 0
                        or isinstance(timestamp, bool) or not isinstance(timestamp, (int, float))
                        or not math.isfinite(timestamp)):
                    die("%s 第 %d 行: trace step/t 非法" % (trace_path, lineno))
                by_step.setdefault(step, []).append(row)
        except OSError as exc:
            die("%s: trace 读取失败：%s" % (trace_path, exc))
    if not by_step:
        die("%s: trace.jsonl 为空，不能重建 subgoal bearing" % trace_path)
    return by_step


def _replay_initial_speed(man, first_row, scene, actions_path):
    recorded_velocity = first_row.get("velocity_before")
    if recorded_velocity is not None:
        if (not isinstance(recorded_velocity, (list, tuple)) or len(recorded_velocity) < 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                       for v in recorded_velocity[:2])):
            die("%s: step 0 velocity_before 必须是有限的 [vx,vy,...]" % actions_path)
        return math.hypot(float(recorded_velocity[0]), float(recorded_velocity[1]))

    if man.get("dynamics_backend") != "cf_sitl":
        die("%s: subgoal step 0 缺少 velocity_before，且 dynamics_backend 不是 cf_sitl，无法精确重放起飞速度"
            % actions_path)
    dynamics_meta = man.get("dynamics_params")
    if not isinstance(dynamics_meta, dict):
        die("%s: subgoal step 0 缺少 dynamics_params，无法重放起飞速度" % actions_path)
    params_path = dynamics_meta.get("params_file")
    proc_path = dynamics_meta.get("sitl_proc")
    seed = man.get("seed")
    lib_version = dynamics_meta.get("lib_version")
    spawn = (man.get("scene") or {}).get("spawn")
    pose = first_row.get("pose_before")
    yaw_before = first_row.get("yaw_before")
    if (not isinstance(params_path, str) or not os.path.isfile(params_path)
            or not isinstance(proc_path, str) or not os.path.isfile(proc_path)
            or isinstance(seed, bool) or not isinstance(seed, int)
            or isinstance(lib_version, bool) or not isinstance(lib_version, int)
            or not isinstance(spawn, dict) or not all(k in spawn for k in ("x", "y", "z", "yaw_deg"))
            or not isinstance(pose, dict) or not all(k in pose for k in ("x", "y", "z"))
            or yaw_before is None or isinstance(yaw_before, bool)):
        die("%s: step 0 缺少可复现 CF-SITL 的 seed、参数、进程、spawn 或首帧位姿" % actions_path)
    try:
        with open(params_path, "rb") as f:
            params_sha = hashlib.sha256(f.read()).hexdigest()
        if params_sha != dynamics_meta.get("params_sha256"):
            die("%s: CF-SITL 参数文件 SHA256 与 manifest 不一致" % actions_path)
        dynamics = importlib.import_module("sim.3dgs.dynamics")
        params = dynamics.CfSitlParams.from_json(params_path, lib_version=lib_version)
        if (params.values_sha256 != dynamics_meta.get("params_values_sha256")
                or params.profile() != man.get("dynamics_profile")):
            die("%s: CF-SITL 参数 profile 与 manifest 不一致" % actions_path)
        replay_scene = dict(scene)
        replay_scene["spawn"] = dict(spawn)
        sim = dynamics.CfSitlDynamics(replay_scene, params, seed=seed, proc=proc_path)
        try:
            state = sim.reset(float(spawn["x"]), float(spawn["y"]), float(spawn["yaw_deg"]), episode=0)
        finally:
            sim.close()
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        die("%s: CF-SITL step 0 起飞重放失败：%s" % (actions_path, exc))
    try:
        xy_error = math.hypot(state["x"] - float(pose["x"]), state["y"] - float(pose["y"]))
        z_error = abs(state["z"] - float(pose["z"]))
        yaw_error = abs((state["yaw_deg"] - float(yaw_before) + 180.0) % 360.0 - 180.0)
    except (TypeError, ValueError, KeyError) as exc:
        die("%s: CF-SITL 重放首帧位姿不可比对：%s" % (actions_path, exc))
    if max(xy_error, z_error) > 1e-4 or yaw_error > 1e-4:
        die("%s: CF-SITL 起飞重放与 step 0 pose_before/yaw_before 不匹配 "
            "(xy=%.6gm,z=%.6gm,yaw=%.6gdeg)，不能重建速度"
            % (actions_path, xy_error, z_error, yaw_error))
    return math.hypot(float(state["vx"]), float(state["vy"]))


def _subgoal_speed_mps(step, row, trace_by_step, first_speed_mps, actions_path, lineno):
    if step == 0:
        return first_speed_mps
    prior = trace_by_step.get(step - 1)
    if not prior:
        die("%s 第 %d 行 (step %d): trace 缺少前一动作窗口" % (actions_path, lineno, step))
    final = max(prior, key=lambda item: float(item["t"]))
    timestamp_ns = row.get("timestamp_ns")
    pose = row.get("pose_before")
    position, velocity = final.get("pos"), final.get("vel")
    if (isinstance(timestamp_ns, bool) or not isinstance(timestamp_ns, int)
            or not isinstance(pose, dict) or not all(k in pose for k in ("x", "y"))
            or not isinstance(position, (list, tuple)) or len(position) < 2
            or not isinstance(velocity, (list, tuple)) or len(velocity) < 2):
        die("%s 第 %d 行 (step %d): 缺少 timestamp_ns、pose_before 或 trace pos/vel" % (actions_path, lineno, step))
    try:
        values = [float(timestamp_ns) * 1e-9, float(final["t"]),
                  float(pose["x"]), float(pose["y"]),
                  float(position[0]), float(position[1]),
                  float(velocity[0]), float(velocity[1])]
    except (TypeError, ValueError, KeyError):
        die("%s 第 %d 行 (step %d): trace 时间、位姿或速度不是数值" % (actions_path, lineno, step))
    if not all(math.isfinite(v) for v in values):
        die("%s 第 %d 行 (step %d): trace 时间、位姿或速度不是有限数值" % (actions_path, lineno, step))
    if abs(values[0] - values[1]) > 0.02 or math.hypot(values[2] - values[4], values[3] - values[5]) > 1e-3:
        die("%s 第 %d 行 (step %d): 前一窗口末尾 trace 与当前 pose_before/timestamp 不对齐"
            % (actions_path, lineno, step))
    return math.hypot(values[6], values[7])


def diag_split(gid, salt):
    """同族留出诊断用的 split：按 geometry_gid 的哈希切成 70/15/15。

    只用于回答「模型在同族留出地图上能不能学」，**不是常规划分**：
    它无视拓扑族归属，会把同一族的图分到 train/val/test 三边。常规训练仍用
    split_for_scene，混用会让「跨族」结论失效。
    """
    h = int(hashlib.sha256(("%s:%s" % (salt, gid)).encode()).hexdigest()[:8], 16)
    bucket = h % 100
    return "train" if bucket < 70 else ("val" if bucket < 85 else "test")


# --exclude-failed-teacher 的成功线 = 最远柱 x + 1.0 m，与 collect.GOAL_MARGIN_M / eval_closed_loop 的 goal_x 同一口径
# （max_x 取 oracle pose_gt.x）。这里不 import collect：它带着 gz/cf_sil 等一串依赖；test_preprocess_failed_teacher 锁两处相等。
FAILED_TEACHER_GOAL_MARGIN_M = 1.0
# load_episode 的返回哨兵：教师没过线而整集跳过。与碰撞整集丢弃的 None 区分，scan 分开计数、meta 分开记。
SKIP_FAILED_TEACHER = "failed_teacher"
# --drop-late-and-stall（W1-13 A2/A3）：停顿判据与 sim/tools/collect.py 的 is_stall_gap 同源（test_preprocess_timing_filter 锁相等）。
CAMERA_PERIOD_S = 0.1
NOMINAL_STEP_PERIOD_S = 0.9
STALL_MARGIN_S = 0.2
STALL_TOL_S = 1e-6


def is_stall_obs_gap(obs_gap_s, hold=None):
    """相邻观测间隔 obs_gap_s（秒）是否超过 名义步周期（hold − 0.1 s，默认 0.9 s）+ 0.2 s 余量。"""
    nom = NOMINAL_STEP_PERIOD_S if hold is None else max(CAMERA_PERIOD_S, round(float(hold) - CAMERA_PERIOD_S, 9))
    return obs_gap_s is not None and obs_gap_s > nom + STALL_MARGIN_S + STALL_TOL_S


def _pillar_lineno(raw_text, idx=None):
    pos = raw_text.find('"pillars"')
    if pos < 0:
        return 1
    if idx is not None:
        arr = raw_text.find("[", pos)
        if arr >= 0:
            depth, in_str, seen, i = 0, False, -1, arr + 1
            while i < len(raw_text):
                ch = raw_text[i]
                if in_str:
                    if ch == "\\":
                        i += 1
                    elif ch == '"':
                        in_str = False
                elif ch == '"':
                    in_str = True
                elif ch == "{":
                    if depth == 0:
                        seen += 1
                        if seen == idx:
                            return raw_text.count("\n", 0, i) + 1
                    depth += 1
                elif ch == "}":
                    depth -= 1
                elif ch == "]" and depth == 0:
                    break
                i += 1
    return raw_text.count("\n", 0, pos) + 1


def _read_goal_pillar_xs(scene_path):
    """读取 scene.json 的柱子 x 列表；文件不存在或无柱子返回 None，文件损坏或字段非法直接 die。"""
    try:
        with open(scene_path, encoding="utf-8") as f:
            raw_text = f.read()
    except FileNotFoundError:
        return None
    except OSError as exc:
        die("%s 第 1 行: 读取失败（%s）" % (scene_path, exc))
    try:
        doc = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        die("%s 第 %d 行: JSON 解析失败（%s）" % (scene_path, exc.lineno, exc.msg))
    if not isinstance(doc, dict):
        die("%s 第 1 行: 顶层必须是 JSON 对象（实际 %s）" % (scene_path, type(doc).__name__))
    pillars = doc.get("pillars")
    if pillars is None:
        return None
    if not isinstance(pillars, list):
        die("%s 第 %d 行: pillars 必须是列表（实际 %r）" % (scene_path, _pillar_lineno(raw_text), pillars))
    if not pillars:
        return None
    xs = []
    for k, p in enumerate(pillars):
        if not isinstance(p, dict) or "x" not in p or isinstance(p["x"], bool):
            die("%s 第 %d 行: pillars[%d].x 缺失或类型非法（%r）"
                % (scene_path, _pillar_lineno(raw_text, k), k, p))
        try:
            px = float(p["x"])
        except (TypeError, ValueError):
            die("%s 第 %d 行: pillars[%d].x=%r 不是数值"
                % (scene_path, _pillar_lineno(raw_text, k), k, p["x"]))
        if not math.isfinite(px):
            die("%s 第 %d 行: pillars[%d].x=%r 不是有限数值"
                % (scene_path, _pillar_lineno(raw_text, k), k, p["x"]))
        xs.append(px)
    return xs


def _read_oracle_max_x(oracle_path):
    """读取 oracle.jsonl 的最大 pose_gt.x；文件不存在或无 pose_gt.x 返回 None，文件损坏或类型非法直接 die。"""
    try:
        f = open(oracle_path, encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        die("%s 第 1 行: 读取失败（%s）" % (oracle_path, exc))
    max_x = None
    with f:
        try:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except ValueError as exc:
                    die("%s 第 %d 行: JSON 解析失败（%s）" % (oracle_path, lineno, exc))
                if not isinstance(rec, dict):
                    die("%s 第 %d 行: 必须是 JSON 对象（实际 %s）" % (oracle_path, lineno, type(rec).__name__))
                pose_gt = rec.get("pose_gt")
                if pose_gt is None:
                    continue
                if not isinstance(pose_gt, dict):
                    die("%s 第 %d 行: pose_gt 必须是对象或 null（实际 %r）" % (oracle_path, lineno, pose_gt))
                raw_x = pose_gt.get("x")
                if raw_x is None:
                    continue
                if isinstance(raw_x, bool):
                    die("%s 第 %d 行: pose_gt.x 不能是布尔值（实际 %r）" % (oracle_path, lineno, raw_x))
                try:
                    xv = float(raw_x)
                except (TypeError, ValueError):
                    die("%s 第 %d 行: pose_gt.x=%r 不是数值" % (oracle_path, lineno, raw_x))
                if not math.isfinite(xv):
                    die("%s 第 %d 行: pose_gt.x=%r 不是有限数值" % (oracle_path, lineno, raw_x))
                if max_x is None or xv > max_x:
                    max_x = xv
        except OSError as exc:
            die("%s 第 1 行: 读取失败（%s）" % (oracle_path, exc))
    return max_x


def teacher_crossed_goal(ep_dir, man, executed_by):
    """B1：教师自采集是否越过成功线。True = 越过；False = 没越过（oracle 最大 x < 最远柱 x + 1.0）；None = 不适用。

    不适用（不跳，原样打包）：executed_by 不是 teacher（DAgger 学生自采，轨迹是学生的，不是教师示范）；带 waypoint 的任务
    （成功判据是到点，不是过线）；缺 scene.json / pillars，或 oracle.jsonl 不存在/为空/不含 pose_gt.x（没有依据，
    不能按「没过线」丢整集）。文件存在但 JSON 损坏或字段类型非法则直接 die 报错。
    """
    if executed_by != "teacher" or man.get("waypoint") is not None:
        return None
    pillar_xs = _read_goal_pillar_xs(os.path.join(ep_dir, "scene.json"))
    if not pillar_xs:
        return None
    max_x = _read_oracle_max_x(os.path.join(ep_dir, man.get("oracle_ref") or "oracle.jsonl"))
    if max_x is None:
        return None
    return max_x >= max(pillar_xs) + FAILED_TEACHER_GOAL_MARGIN_M


def _read_actions_jsonl(actions_path):
    """读取 actions.jsonl，返回 (rows, line_nos)；语法错误、非对象行或空文件报错并指明文件与行号。"""
    try:
        f = open(actions_path, encoding="utf-8")
    except OSError as exc:
        die("读取 %s 第 1 行失败：%s" % (actions_path, exc))
    rows, line_nos = [], []
    with f:
        try:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except ValueError as exc:
                    die("%s 第 %d 行: JSON 解析失败（%s）" % (actions_path, lineno, exc))
                if not isinstance(rec, dict):
                    die("%s 第 %d 行: 必须是 JSON 对象（实际 %s）"
                        % (actions_path, lineno, type(rec).__name__))
                rows.append(rec)
                line_nos.append(lineno)
        except OSError as exc:
            die("读取 %s 第 1 行失败：%s" % (actions_path, exc))
    if not rows:
        die("%s 第 1 行: actions.jsonl 为空" % actions_path)
    return rows, line_nos


def _require_action_int(val, actions_path, lineno, field, step):
    if isinstance(val, bool) or not isinstance(val, int) or val not in range(len(ACTION_NAMES)):
        die("%s 第 %d 行 (step %d): %s=%r 必须是 0..3 的整数"
            % (actions_path, lineno, step, field, val))
    return val


def _cond_by_step(ordered_step_exec):
    """按连续 step 段计算每步的 (prev_action, heading_code)。

    源 actions.jsonl 步号连续时整集是一段（含后续被 --drop-collision / --drop-late-and-stall 丢掉的步）；
    若源文件自身步号有缺口（step - 1 不在文件中），缺失步的真实执行动作未知，两种条件统一在缺口处断链重置为 0，
    随后从该步起按新连续段调 nav_cond.heading_codes 重新累计。
    """
    out, seg = {}, []
    for item in ordered_step_exec:
        if seg and item[0] != seg[-1][0] + 1:
            _fill_cond_segment(seg, out)
            seg = []
        seg.append(item)
    if seg:
        _fill_cond_segment(seg, out)
    return out


def _fill_cond_segment(seg, out):
    execs = [ex for _, ex in seg]
    for i, ((step, _), code) in enumerate(zip(seg, nav_cond.heading_codes(execs))):
        out[step] = (0 if i == 0 else execs[i - 1], code)


def load_episode(ep_dir, drop_collision=False, exclude_collision_episodes=False,
                 split_salt=None, allow_frozen=False, allow_diagnostic=False,
                 exclude_failed_teacher=False, stats=None, drop_late_and_stall=False,
                 vln_bearing_source=DEFAULT_VLN_BEARING_SOURCE,
                 subgoal_context_cache=None):
    """读 manifest + actions.jsonl，只建立样本索引，不碰像素（内存友好）。

    exclude_collision_episodes=True 时，只要该集有 collision=true 就返回 None
    （整集丢弃）。碰撞后的专家标签不可信，T2 的 SAFE 硬约束也不允许 SAFE+碰撞。
    exclude_failed_teacher=True 时，教师自采集没过成功线（teacher_crossed_goal 为 False）返回 SKIP_FAILED_TEACHER；
    不适用的集（None）照常打包，数量记进 stats["failed_teacher_na"]（stats 是调用方给的 dict，可不给）。
    碰撞开关先判：既有碰撞又没过线的集记在碰撞计数里，不重复记。
    split_salt 非空 = --split-by-map 诊断构建；allow_diagnostic 才允许 map-hash/diag*。
    """
    man_path = os.path.join(ep_dir, "episode_manifest.json")
    try:
        with open(man_path, encoding="utf-8") as f:
            man = json.load(f)
    except (OSError, ValueError) as exc:
        die("读取 %s 失败：%s（输入应为 collect.py 产物）" % (man_path, exc))

    split = man.get("split")
    if split not in SPLITS:
        die("%s: split=%r 非法（应为 %s）" % (man_path, split, "/".join(SPLITS)))
    policy = man.get("split_policy")
    if policy is not None and policy not in sm.SPLIT_POLICIES:
        if not sm.is_diagnostic_scheme(policy):
            die("%s: split_policy=%r 未知（支持 %s）"
                % (man_path, policy, "/".join(sm.SPLIT_POLICIES)))
        if not allow_diagnostic:
            die("%s: split_policy=%r 是诊断性划分，需显式 --allow-diagnostic-split"
                % (man_path, policy))
    scene_id = man.get("scene_id")
    if scene_id is None:
        die("%s: 缺 scene_id（scene 隔离 split 必需）" % man_path)
    gid = man.get("geometry_gid")
    if gid is not None and (not isinstance(gid, str) or not gid):
        die("%s: geometry_gid 必须是非空字符串（实际 %r）" % (man_path, gid))
    # collect.py 采集中断时会写 error 并把半截 episode 留在磁盘上；
    # 不能让没采完的 episode 静默进数据集（它会伪装成一条正常的短 episode）。
    if man.get("error"):
        die("%s: 采集失败（%s），不能打包" % (man_path, man["error"]))
    # 评测集会在碰撞处提前结束；它看起来像一条正常短 episode，但标签只到碰撞点，
    # 直接进训练会污染数据。训练数据必须逐集跑满。
    if man.get("stopped_on_collision"):
        die("%s: stopped_on_collision=true（闭环评测产物），不能当训练数据打包"
            % man_path)
    validity = man.get("validity")
    if not isinstance(validity, dict) or not all(
            validity.get(k) for k in ("camera_verified", "physics_verified",
                                      "episode_executed")):
        die("%s: validity 缺失或未全 true（%r），不能打包" % (man_path, validity))
    # v2/v3 的 geometry_gid 天然不同，只查 gid 交集查不出两套几何混包。
    gver = man.get("geometry_version")
    # 只认当前 campus 版本或资产校园版本：v1 的 480 集已冻结并打包，改布局后同
    # seed 是另一张图，允许 v1 通过等于允许两套几何混包。（2026-11-04 升 v2）
    # allow_frozen=True 用于对冻结数据做诊断（同族留出/重打包）：此时不再要求等于
    # 当前版本，改由 build_meta 断言全包版本一致——真正要守的是「不混包」，不是「必须最新」。
    if not allow_frozen and gver not in KNOWN_GEOMETRY_VERSIONS and not (
            isinstance(gver, str) and gver.startswith("3dgs.")):
        die("%s: geometry_version=%r 不在当前族版本 %s 内（旧几何数据不能混进新数据集）"
            % (man_path, gver, list(KNOWN_GEOMETRY_VERSIONS) + ["3dgs.*"]))
    # 最后一道防泄漏门：split 必须等于几何 gid/地图按记录策略应属的 split。只查
    # 「同 gid 跨 split」挡不住单集包内被改过的 manifest（没有对照集，一致性检查
    # 永远通过）。同族留出诊断会按 gid 哈希重新划分，这条门按定义不成立，显式跳过；
    # 下方 scan() 的 gid->split 唯一性检查仍然生效，不会让同图跨 split。
    if gid is not None:
        if split_salt:
            split = diag_split(gid, split_salt)
        elif sm.is_diagnostic_scheme(policy):
            pass  # 诊断 manifest 自带 split，没有可复算的标准方案
        else:
            try:
                want = sm.split_for_scene(man)
            except ValueError as exc:
                die("%s: 无法按记录的策略复算 split：%s" % (man_path, exc))
            if split != want:
                die("%s: split=%s 与 geometry_gid=%s 按记录策略应属的 split=%s 不一致（manifest 被改动？）"
                    % (man_path, split, gid, want))
    elif split_salt:
        die("%s: --split-by-map 需要每集都有 geometry_gid（诊断划分按 gid 哈希）"
            % man_path)
    # 标签只能来自教师。forward=盲策略对照、student=学生自采，它们的标签是
    # 「被测对象」而不是监督信号；这类集 validity 也全 true，不拦就会静默进训练集，
    # 而 audit 的 label_recompute 只复算 plan_action，不会发现。
    teacher = man.get("teacher")
    if teacher not in ("plan_action", "expert_action", "synthetic"):
        die("%s: teacher=%r 不是教师标签（forward/student 产物不能当训练数据打包）"
            % (man_path, teacher))
    # DAgger 自采集（collect_3dgs --policy student / collect_parallel --policy student）：动作由学生执行，
    # 但 action_expert 仍是教师标签，允许进入；executed_by/dagger_round/beta 写进 episodes 表供溯源。
    # 老 manifest 没有这几项 = 教师自采（round 0、β=1）。
    executed_by = man.get("executed_by", "teacher")
    if executed_by not in ("teacher", "student"):
        die("%s: executed_by=%r 既不是 teacher 也不是 student" % (man_path, executed_by))
    dagger_round = man.get("dagger_round", 0)
    beta = man.get("beta", 1.0)
    if not isinstance(dagger_round, int) or dagger_round < 0:
        die("%s: dagger_round 必须是非负整数（实际 %r）" % (man_path, dagger_round))
    if not isinstance(beta, (int, float)) or not (0.0 <= float(beta) <= 1.0):
        die("%s: beta 必须在 [0,1]（实际 %r）" % (man_path, beta))
    instruction = man.get("instruction")
    if instruction is not None and not isinstance(instruction, str):
        die("%s: instruction 必须是字符串（实际 %r）" % (man_path, instruction))
    vln_obj = man.get("vln") if isinstance(man.get("vln"), dict) else {}
    vln_text = vln_obj.get("text")
    if vln_text is not None:
        if not isinstance(vln_text, str):
            die("%s: vln.text 必须是字符串（实际 %r）" % (man_path, vln_text))
        vln_text = vln_text.strip() or None
    waypoint = man.get("waypoint")
    stop_radius_m = float(man.get("stop_radius") or man.get("goal_radius") or 1.0)
    if vln_bearing_source not in VLN_BEARING_SOURCES:
        die("未知的 vln_bearing_source=%r（支持 %s）" % (vln_bearing_source, "/".join(VLN_BEARING_SOURCES)))
    direct_wx = direct_wy = None
    if vln_bearing_source in ("direct", "subgoal"):
        if (not isinstance(waypoint, dict) or "x" not in waypoint or "y" not in waypoint
                or isinstance(waypoint["x"], bool) or isinstance(waypoint["y"], bool)):
            die("%s: --vln-bearing-source %s 需要 manifest.waypoint 含数值 x/y（实际 %r）"
                % (man_path, vln_bearing_source, waypoint))
        try:
            direct_wx, direct_wy = float(waypoint["x"]), float(waypoint["y"])
        except (TypeError, ValueError):
            die("%s: --vln-bearing-source %s 的 waypoint x/y 不是数值（实际 %r）"
                % (man_path, vln_bearing_source, waypoint))
        if not (math.isfinite(direct_wx) and math.isfinite(direct_wy)):
            die("%s: --vln-bearing-source %s 的 waypoint x/y 不是有限数值（实际 %r）"
                % (man_path, vln_bearing_source, waypoint))
    task_version = man.get("task_version")
    target_color = man.get("target_color")
    camera = man.get("camera") or {}
    src_w = int(camera.get("width") or 320)
    src_h = int(camera.get("height") or 240)

    actions_path = os.path.join(ep_dir, man.get("actions_ref") or "actions.jsonl")
    rows, line_nos = _read_actions_jsonl(actions_path)
    expected = man.get("num_steps")
    if isinstance(expected, int) and not isinstance(expected, bool) and len(rows) != expected:
        die("%s 第 %d 行: actions.jsonl %d 行 != manifest num_steps %d（文件被截断？）"
            % (actions_path, line_nos[-1], len(rows), expected))
    if stats is not None:
        stats.setdefault("input_split_episodes", {})[split] = (
            stats.get("input_split_episodes", {}).get(split, 0) + 1)
    if exclude_collision_episodes and any(r.get("collision") is True for r in rows):
        if stats is not None:
            stats.setdefault("filtered_split_example", {}).setdefault(split, actions_path)
        return None
    if exclude_failed_teacher:
        crossed = teacher_crossed_goal(ep_dir, man, executed_by)
        if crossed is None:
            if stats is not None:
                stats["failed_teacher_na"] = stats.get("failed_teacher_na", 0) + 1
        elif not crossed:
            if stats is not None:
                stats.setdefault("filtered_split_example", {}).setdefault(
                    split, os.path.join(ep_dir, man.get("oracle_ref") or "oracle.jsonl"))
            return SKIP_FAILED_TEACHER

    subgoal_planner = subgoal_radius = first_speed_mps = None
    subgoal_trace = subgoal_vln = None
    subgoal_scene = None
    if vln_bearing_source == "subgoal":
        if vln_obj.get("route_contract") == "sage.multi_stage.v2":
            die("%s: subgoal bearing 目前只支持单目标 waypoint episode" % man_path)
        if subgoal_context_cache is None:
            subgoal_context_cache = {}
        subgoal_planner, subgoal_radius, subgoal_scene, subgoal_modules = _subgoal_context(
            ep_dir, subgoal_context_cache)
        subgoal_vln = subgoal_modules["vln"]
        subgoal_trace = _subgoal_trace(ep_dir, man, actions_path)
        first_rows = [row for row in rows if row.get("step") == 0]
        if len(first_rows) != 1:
            die("%s: subgoal bearing 要求恰好有一个 step 0 以恢复初始速度" % actions_path)
        first_speed_mps = _replay_initial_speed(
            man, first_rows[0], subgoal_scene, actions_path)

    samples, dropped = [], 0
    # 逐行直接校验自身 step / action_expert / action_executed（旧数据无 action_executed 键时退回 action_expert）。
    by_step, parsed = {}, []
    for row, lineno in zip(rows, line_nos):
        raw_step = row.get("step")
        if isinstance(raw_step, bool) or not isinstance(raw_step, int) or raw_step < 0:
            die("%s 第 %d 行: step=%r 必须是非负整数" % (actions_path, lineno, raw_step))
        step = raw_step
        if step in by_step:
            die("%s 第 %d 行: step %d 重复" % (actions_path, lineno, step))
        if "action_expert" not in row:
            die("%s 第 %d 行 (step %d): 缺 action_expert" % (actions_path, lineno, step))
        action = _require_action_int(row["action_expert"], actions_path, lineno, "action_expert", step)
        executed = (_require_action_int(row["action_executed"], actions_path, lineno, "action_executed", step)
                    if "action_executed" in row else action)
        by_step[step] = row
        parsed.append((step, lineno, row, action, executed))

    ordered = sorted(parsed, key=lambda item: item[0])
    cond_at = _cond_by_step([(step, executed) for step, _, _, _, executed in ordered])
    depth_format = man.get("depth_format")
    for step, lineno, row, action, _executed in ordered:
        prev_row = by_step.get(step - 1)
        prev_action, heading_code = cond_at[step]
        depth = row.get("depth_file")
        if depth is not None:
            if depth_format not in DEPTH_LOADERS:
                die("%s: 有 depth_file 但 manifest.depth_format=%r 不认识（支持 %s）"
                    % (man_path, depth_format, "/".join(DEPTH_LOADERS)))
            depth = os.path.join(ep_dir, depth)
            if not os.path.isfile(depth):
                die("缺深度帧：%s（actions.jsonl 的 depth_file 指向不存在的文件）" % depth)
        # 碰撞步的 action_expert 是专家在撞墙后的错误标签，过滤是标签清洗而不是丢样本。
        # 必须是真正的 bool：bool("false") 是 True，字符串会让过滤彻底失效。
        collision = row.get("collision", False)
        if not isinstance(collision, bool):
            die("%s 第 %d 行 (step %d): collision 必须是 true/false（实际 %r）"
                % (actions_path, lineno, step, collision))
        if drop_collision and collision:
            dropped += 1
            continue
        if drop_late_and_stall:
            late = row.get("late_dispatch")
            if late is not None and not isinstance(late, bool):
                die("%s 第 %d 行 (step %d): late_dispatch 必须是 true/false/null（实际 %r）"
                    % (actions_path, lineno, step, late))
            obs_gap = row.get("obs_gap_s")
            if obs_gap is not None:
                if isinstance(obs_gap, bool) or not isinstance(obs_gap, (int, float)) or not math.isfinite(obs_gap):
                    die("%s 第 %d 行 (step %d): obs_gap_s 必须是有限数值或 null（实际 %r）"
                        % (actions_path, lineno, step, obs_gap))
            elif "obs_gap_s" not in row and prev_row is not None:
                cur_ts, prev_ts = row.get("rgb_ts"), prev_row.get("rgb_ts")
                if isinstance(cur_ts, int) and isinstance(prev_ts, int) and cur_ts > 0 and prev_ts > 0:
                    obs_gap = (cur_ts - prev_ts) / 1e9
            is_late = late is True
            is_stall = is_stall_obs_gap(obs_gap, hold=man.get("hold_s"))
            if is_late or is_stall:
                if stats is not None:
                    stats["late_dropped"] = stats.get("late_dropped", 0) + int(is_late)
                    stats["stall_dropped"] = stats.get("stall_dropped", 0) + int(is_stall)
                    stats["timing_dropped"] = stats.get("timing_dropped", 0) + 1
                continue
        png = os.path.join(ep_dir, "rgb_%05d.png" % step)
        if not os.path.isfile(png):
            die("缺帧：%s（actions.jsonl 与 rgb_*.png 不同步）" % png)
        stop_val = None
        if "stop_expert" in row and row["stop_expert"] is not None:
            if not isinstance(row["stop_expert"], bool):
                die("%s 第 %d 行 (step %d): stop_expert 必须是 bool" % (actions_path, lineno, step))
            stop_val = int(row["stop_expert"])
        elif "stop_requested" in row and row["stop_requested"] is not None:
            if not isinstance(row["stop_requested"], bool):
                die("%s 第 %d 行 (step %d): stop_requested 必须是 bool" % (actions_path, lineno, step))
            stop_val = int(row["stop_requested"])
        bb_val = row.get("bearing_bin")
        ng_val = row.get("near_goal")
        if bb_val is not None:
            if isinstance(bb_val, bool) or not isinstance(bb_val, int) or not (0 <= bb_val <= 8):
                die("%s 第 %d 行 (step %d): bearing_bin=%r 须为 0..8 整数" % (actions_path, lineno, step, bb_val))
        if ng_val is not None:
            if isinstance(ng_val, bool):
                ng_val = int(ng_val)
            elif not isinstance(ng_val, int) or ng_val not in (0, 1):
                die("%s 第 %d 行 (step %d): near_goal=%r 须为 0/1 或 bool" % (actions_path, lineno, step, ng_val))
        if vln_bearing_source == "direct":
            pb, yb = row.get("pose_before"), row.get("yaw_before")
            if (not isinstance(pb, dict) or "x" not in pb or "y" not in pb
                    or isinstance(pb["x"], bool) or isinstance(pb["y"], bool)
                    or yb is None or isinstance(yb, bool)):
                die("%s 第 %d 行 (step %d): --vln-bearing-source direct 需要 pose_before{x,y} 与 yaw_before"
                    "（实际 pose_before=%r, yaw_before=%r）" % (actions_path, lineno, step, pb, yb))
            try:
                px, py, yaw_deg = float(pb["x"]), float(pb["y"]), float(yb)
            except (TypeError, ValueError):
                die("%s 第 %d 行 (step %d): --vln-bearing-source direct 的位姿不是数值"
                    "（pose_before=%r, yaw_before=%r）" % (actions_path, lineno, step, pb, yb))
            if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(yaw_deg)):
                die("%s 第 %d 行 (step %d): --vln-bearing-source direct 的位姿不是有限数值"
                    "（pose_before=%r, yaw_before=%r）" % (actions_path, lineno, step, pb, yb))
            bb_val = nav_cond.bearing_bin_xy(math.radians(yaw_deg), (px, py), (direct_wx, direct_wy))
            ng_val = int(math.hypot(px - direct_wx, py - direct_wy) <= stop_radius_m)
            dropout_bearing_bin = bb_val
        elif vln_bearing_source == "subgoal":
            pb, yb = row.get("pose_before"), row.get("yaw_before")
            if (not isinstance(pb, dict) or "x" not in pb or "y" not in pb
                    or isinstance(pb["x"], bool) or isinstance(pb["y"], bool)
                    or yb is None or isinstance(yb, bool)):
                die("%s 第 %d 行 (step %d): --vln-bearing-source subgoal 需要 pose_before{x,y} 与 yaw_before"
                    "（实际 pose_before=%r, yaw_before=%r）" % (actions_path, lineno, step, pb, yb))
            try:
                px, py, yaw_deg = float(pb["x"]), float(pb["y"]), float(yb)
            except (TypeError, ValueError):
                die("%s 第 %d 行 (step %d): --vln-bearing-source subgoal 的位姿不是数值"
                    "（pose_before=%r, yaw_before=%r）" % (actions_path, lineno, step, pb, yb))
            if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(yaw_deg)):
                die("%s 第 %d 行 (step %d): --vln-bearing-source subgoal 的位姿不是有限数值"
                    "（pose_before=%r, yaw_before=%r）" % (actions_path, lineno, step, pb, yb))
            speed_mps = _subgoal_speed_mps(
                step, row, subgoal_trace, first_speed_mps, actions_path, lineno)
            bb_val, ng_val = subgoal_vln.subgoal_bearing_bin(
                subgoal_planner, math.radians(yaw_deg), (px, py), (direct_wx, direct_wy),
                speed_mps, subgoal_radius)
            dropout_bearing_bin = nav_cond.bearing_bin_xy(
                math.radians(yaw_deg), (px, py), (direct_wx, direct_wy))
        elif (bb_val is None or ng_val is None) and isinstance(waypoint, dict):
            pb, yb = row.get("pose_before"), row.get("yaw_before")
            if isinstance(pb, dict) and yb is not None and "x" in pb and "y" in pb and "x" in waypoint and "y" in waypoint:
                px, py = float(pb["x"]), float(pb["y"])
                wx, wy = float(waypoint["x"]), float(waypoint["y"])
                if bb_val is None:
                    bb_val = nav_cond.bearing_bin_xy(math.radians(float(yb)), (px, py), (wx, wy))
                if ng_val is None:
                    ng_val = int(math.hypot(px - wx, py - wy) <= stop_radius_m)
            dropout_bearing_bin = None
        else:
            dropout_bearing_bin = None
        samples.append({"png": png, "label": action, "step": step,
                        "collision": collision, "prev_action": prev_action,
                        "heading_code": heading_code,
                        "stop_target": stop_val,
                        "bearing_bin": bb_val,
                        "dropout_bearing_bin": dropout_bearing_bin,
                        "near_goal": ng_val,
                        "depth": depth, "depth_format": depth_format,
                        # 位姿只给 --depth-source analytic 用（缺也不在这里报错：file 路径不需要）
                        "pose_before": row.get("pose_before"), "yaw_before": row.get("yaw_before")})

    if not samples and stats is not None:
        stats.setdefault("filtered_split_example", {}).setdefault(split, actions_path)

    return {
        "dir": os.path.abspath(ep_dir),
        "camera_fx": camera.get("fx"),
        "episode_id": man.get("episode_id"),
        "scene_id": scene_id,
        "seed": man.get("seed", 0),
        "version": str(man.get("version", "")),
        "split": split,
        "geometry_gid": gid,
        "geometry_version": gver,
        **{key: man.get(key) for key in sm.PROVENANCE_KEYS},
        # 记录型 salt：冻结数据重打包必须按它复算，不能回落当前 SPLIT_SALT。
        "split_salt": man.get("split_salt"),
        "teacher": man.get("teacher"),
        "teacher_version": man.get("teacher_version"),
        "planner": man.get("planner"),
        # A* 教师近平局口径（collect.py --tiebreak；旧 manifest 没有 = legacy）。只透传，不参与门禁：
        # visible 标签与 legacy 标签在 DISTILL 量到的 ~0.7% 帧上不同，训练数据溯源要能分开。
        "teacher_tiebreak": man.get("teacher_tiebreak"),
        "executed_by": executed_by,
        "dagger_round": dagger_round,
        "beta": float(beta),
        "renderer_backend": (man.get("renderer") or {}).get("backend"),
        "scene_json": ("scene.json"
                       if os.path.isfile(os.path.join(ep_dir, "scene.json")) else None),
        "instruction": instruction,
        "vln_text": vln_text,
        "task_version": task_version,
        "target_color": target_color,
        "waypoint": man.get("waypoint"),
        "stop_radius": man.get("stop_radius"),
        "vehicle": man.get("vehicle"),  # 只给 --depth-source analytic 查相机安装位姿用，不进 meta
        "window_from": man.get("window_from"),
        "hold_s": man.get("hold_s"),
        "action_latency_s": man.get("action_latency_s"),
        "src_w": src_w,
        "src_h": src_h,
        "samples": samples,
        "dropped": dropped,
    }


def _check_uniform_keys(episodes, allow_mixed=False, allow_mixed_dynamics=False):
    """同一数据集不能混 observation/dispatch、不同 hold 或不同任务版本，否则
    eval.json / 训练日志里的数字无法归因。缺字段的旧数据与有字段的数据也不能混。

    allow_mixed=True 只放开族身份键（FAMILY_KEYS）；口径键（STRICT_KEYS）仍必须一致，
    camera_profile 允许部分缺、不允许两种值。
    allow_mixed_dynamics=True 只放开 dynamics_profile 的「两种值」（DAgger 并集：round0 lib v1 + 新轮次 v3.1，
    标签来自 A* 只依赖位姿，混的是状态分布）；部分集缺该字段仍拒绝，meta.dynamics_profiles 记全部值。
    """
    for key in STRICT_KEYS + (CAMERA_KEY,) + FAMILY_KEYS:
        vals = {ep.get(key) for ep in episodes if ep.get(key) is not None}
        missing = any(ep.get(key) is None for ep in episodes)
        if allow_mixed and key in FAMILY_KEYS:
            continue
        if allow_mixed_dynamics and key == "dynamics_profile" and len(vals) > 1 and not missing:
            print("preprocess: 警告：dynamics_profile 混包 %s（--allow-mixed-dynamics）" % sorted(vals))
            continue
        if len(vals) > 1:
            die("episode 的 %s 不一致: %s（不同口径不能混包%s）"
                % (key, sorted(str(v) for v in vals),
                   "" if allow_mixed or key not in FAMILY_KEYS
                   else "；跨族合并实验请显式 --allow-mixed-geometry"))
        if vals and missing:
            if allow_mixed and key == CAMERA_KEY:
                print("preprocess: 警告：部分 episode 缺 %s（混包模式放行；缺字段的集相机口径未知）"
                      % key, file=sys.stderr)
                continue
            die("部分 episode 缺 %s，不能与有该字段的数据混包%s"
                % (key, "" if allow_mixed or key not in FAMILY_KEYS
                   else "；跨族合并实验请显式 --allow-mixed-geometry"))


def _check_nonempty_splits(episodes, skip_stats, allow_empty_split):
    """train / val 在输入中存在集目录但被整集或行级过滤清空时默认报错，防止训练退化或校准崩溃。"""
    if allow_empty_split:
        return
    in_splits = skip_stats.get("input_split_episodes", {})
    kept = {s: 0 for s in SPLITS}
    for ep in episodes:
        kept[ep["split"]] += ep["num_samples"]
    examples = skip_stats.get("filtered_split_example", {})
    for sp in ("train", "val"):
        if in_splits.get(sp, 0) > 0 and kept[sp] == 0:
            ex = examples.get(sp)
            where = "%s 第 1 行: " % ex if ex else ""
            die("%ssplit=%s 的 %d 个输入集被过滤跳空（剩余 0 个样本），"
                "会导致训练退化或校准失败；确需放行请显式加 --allow-empty-split"
                % (where, sp, in_splits[sp]))


def scan(ep_dirs, drop_collision=False, exclude_collision_episodes=False,
         split_salt=None, allow_frozen=False, allow_diagnostic=False, allow_mixed=False,
         allow_mixed_dynamics=False, exclude_failed_teacher=False, skip_stats=None,
         drop_late_and_stall=False, allow_empty_split=False,
         vln_bearing_source=DEFAULT_VLN_BEARING_SOURCE):
    """加载全部 episode 索引，并检查 scene_id 的 split 唯一性。

    返回值的 skipped 只数碰撞整集丢弃（--exclude-collision-episodes，含义不变）；--exclude-failed-teacher 的跳过数
    放进调用方给的 skip_stats["failed_teacher"]，不适用的集数放进 skip_stats["failed_teacher_na"]。
    """
    episodes, scene_split, gid_split, total, dropped = [], {}, {}, 0, 0
    skipped = failed_teacher = emptied = 0
    if skip_stats is None:
        skip_stats = {}
    subgoal_context_cache = {}
    seen_dirs = set()
    for d in ep_dirs:
        # 同一目录经两个 glob/软链传两次会静默双打包，同一批样本被算两遍。
        real = os.path.realpath(d)
        if real in seen_dirs:
            die("重复的 episode 目录：%s（同一集只能打包一次）" % real)
        seen_dirs.add(real)
        ep = load_episode(d, drop_collision, exclude_collision_episodes, split_salt,
                          allow_frozen, allow_diagnostic, exclude_failed_teacher, skip_stats,
                          drop_late_and_stall=drop_late_and_stall,
                          vln_bearing_source=vln_bearing_source,
                          subgoal_context_cache=subgoal_context_cache)
        if ep == SKIP_FAILED_TEACHER:
            failed_teacher += 1
            continue
        if ep is None:
            skipped += 1
            continue
        if not ep["samples"]:
            dropped += ep["dropped"]
            emptied += 1
            continue
        sid = ep["scene_id"]
        if sid in scene_split and scene_split[sid] != ep["split"]:
            die("scene_id=%r 同时出现在 split=%s 与 %s（必须按场景隔离）"
                % (sid, scene_split[sid], ep["split"]))
        scene_split[sid] = ep["split"]
        gid = ep["geometry_gid"]
        if gid is not None:
            if gid in gid_split and gid_split[gid] != ep["split"]:
                die("几何组 %s 同时出现在 split=%s 与 %s（同几何必须同 split）"
                    % (gid, gid_split[gid], ep["split"]))
            gid_split[gid] = ep["split"]
        ep["sample_start"] = total
        ep["num_samples"] = len(ep["samples"])
        if episodes and (ep["src_w"], ep["src_h"]) != (episodes[0]["src_w"], episodes[0]["src_h"]):
            die("输入 episode 的相机尺寸不一致：%s"
                % sorted({(e["src_w"], e["src_h"]) for e in episodes + [ep]}))
        total += ep["num_samples"]
        dropped += ep["dropped"]
        episodes.append(ep)
    if skipped:
        print("preprocess: 跳过整集 %d 个（--exclude-collision-episodes）" % skipped)
    if emptied:
        print("preprocess: 跳过整集 %d 个（行级过滤后剩余 0 步）" % emptied)
    skip_stats["emptied_by_step_filter"] = emptied
    if exclude_failed_teacher:
        # 开关打开时跳过 0 集也打印：日志里没有这一行不能和「跳过 0 集」混为一谈。
        na = skip_stats.get("failed_teacher_na", 0)
        print("preprocess: 跳过整集 %d 个（--exclude-failed-teacher：oracle 最大 x < 最远柱 x + %.1f m）%s"
              % (failed_teacher, FAILED_TEACHER_GOAL_MARGIN_M,
                 "；%d 集不适用（带 waypoint / 非教师执行 / 缺 scene.json 柱子或 oracle），未跳" % na if na else ""))
        skip_stats["failed_teacher"] = failed_teacher
    if total == 0:
        die("没有可写样本")
    _check_nonempty_splits(episodes, skip_stats, allow_empty_split)
    _check_uniform_keys(episodes, allow_mixed, allow_mixed_dynamics)
    # L0：指令要么全有、要么全无。部分集有指令会让「文本是否可用」变成静默偏置。
    have = [bool(ep.get("instruction") and ep["instruction"].strip()) for ep in episodes]
    if any(have) and not all(have):
        die("instruction 只覆盖部分 episode（%d/%d 集缺）"
            % (have.count(False), len(have)))
    return episodes, total, dropped, skipped


def _uniform(episodes, key):
    """所有 episode 同值才返回该值；调用方已在 scan 里拒绝不一致。"""
    vals = {ep.get(key) for ep in episodes if ep.get(key) is not None}
    return next(iter(vals)) if len(vals) == 1 else None


def _uniform_all(episodes, key):
    """同 _uniform，但「部分缺」也算不一致：混包时族身份键只有一族有值不能写成全包的值。"""
    vals = {ep.get(key) for ep in episodes}
    return next(iter(vals)) if len(vals) == 1 else None


def _require_uniform(episodes, key):
    """同 _uniform，但发现不一致直接 die。

    allow_frozen 放开了「必须等于当前版本」这道门，防止混包就落在这里：
    一个包里只能有一种几何版本，不管是哪一版。
    """
    vals = {ep.get(key) for ep in episodes if ep.get(key) is not None}
    if len(vals) > 1:
        die("%s 不一致：%s（一个数据集只能含一种几何，冻结版本也不行）"
            % (key, sorted(vals)))
    return next(iter(vals)) if vals else None


def family_facts(episodes):
    """按 geometry_version 分族：每族的集数/样本数/salt/口径。单族包也记（一项），混包时逐族看。"""
    # 键名不能与 C++ 读端按子串查找的顶层/逐集键重名（"episodes"/"split_salt"/"split"…）：
    # dataset.cpp 用 meta.find("\"episodes\"") 定位数组，嵌套对象里出现同名键会让它读错位置。
    fams = {}
    for ep in episodes:
        fam = fams.setdefault(str(ep.get("geometry_version")), {"n_episodes": 0, "n_samples": 0})
        fam["n_episodes"] += 1
        fam["n_samples"] += ep["num_samples"]
    for ver, fam in fams.items():
        eps = [ep for ep in episodes if str(ep.get("geometry_version")) == ver]
        try:
            _policy, scheme, salt = _split_facts_one_family(eps)
        except ValueError:   # 诊断构建（--split-by-map）下未知版本无 salt 可复算：只记计数
            scheme, salt = None, None
        fam.update({"family_split_scheme": scheme, "family_split_salt": salt,
                    **{key: _uniform(eps, key) for key in
                       ("appearance_version", "task_version", "hold_s", "camera_profile")}})
    return fams


def split_facts(episodes, split_scheme=None, allow_mixed=False):
    """返回 (split_policy, split_scheme, split_salt)：记录实际用的划分。

    split_scheme 非空 = --split-by-map 诊断构建；否则按 manifest 记录的策略/版本
    推导。salt 取记录值，冻结数据不能回落当前 SPLIT_SALT（会改 split）。
    allow_mixed：逐族推导，要求每族都是 geometry_gid 方案（C++ 读端只认一个 split_scheme，
    且逐 gid 校验同几何同 split）；各族 salt 不同时 meta.split_salt 为空、逐族 salt 在 geometry_versions 里。
    """
    if split_scheme:
        return split_scheme, split_scheme, split_scheme.partition(":")[2] or None
    if not allow_mixed:
        return _split_facts_one_family(episodes)
    versions = sorted({str(ep.get("geometry_version")) for ep in episodes})
    facts = {ver: _split_facts_one_family([ep for ep in episodes
                                           if str(ep.get("geometry_version")) == ver])
             for ver in versions}
    bad = {ver: scheme for ver, (_p, scheme, _s) in facts.items() if scheme != "geometry_gid"}
    if bad:
        die("跨族混包要求每族都按 geometry_gid 划分，实际：%s" % bad)
    salts = {salt for _p, _s, salt in facts.values()}
    return "geometry_gid", "geometry_gid", (next(iter(salts)) if len(salts) == 1 else None)


def _split_facts_one_family(episodes):
    policy = _uniform(episodes, "split_policy")
    gver = _require_uniform(episodes, "geometry_version")
    recorded_salt = _uniform(episodes, "split_salt")
    if sm.is_diagnostic_scheme(policy):
        return policy, policy, recorded_salt
    all_gids = all(ep.get("geometry_gid") for ep in episodes)
    if policy == "campus_map_v1":
        scheme = "campus_map_v1"
    elif policy == "campus_assets_map_v1":
        scheme = "campus_assets_map_v1"
    elif policy == "geometry_gid" or (policy is None and gver and all_gids):
        scheme = "geometry_gid"
    else:
        scheme = "scene_id"
    salt = None
    if scheme != "scene_id":
        salt = recorded_salt or sm.split_salt_for(
            {"split_policy": policy, "geometry_version": gver})
    return policy or scheme, scheme, salt


def build_meta(episodes, total, size, dropped=0, split_scheme=None,
               collision_filter=None, allow_mixed=False, aux_info=None, cond=None,
               vln_bearing_source=DEFAULT_VLN_BEARING_SOURCE):
    src_w, src_h = episodes[0]["src_w"], episodes[0]["src_h"]
    families = family_facts(episodes)
    if allow_mixed and len(families) > 1:
        # 不能回落 SPLIT_SALT，也不能写成 uavrgb.geom.*（train_student_with_video 等按前缀认柱阵）。
        geometry_version = "mixed:" + "+".join(sorted(families))
        pick = _uniform_all   # 族身份/任务口径键：只有一族有值时顶层不能冒充全包
    else:
        geometry_version = _require_uniform(episodes, "geometry_version") or sm.SPLIT_SALT
        pick = _uniform
    out_w, out_h = size
    preserve = out_w * src_h == out_h * src_w  # 交叉相乘判断目标是否与原图同纵横比
    counts = {s: 0 for s in SPLITS}
    class_counts = {s: [0] * len(ACTION_NAMES) for s in SPLITS}
    for ep in episodes:
        counts[ep["split"]] += ep["num_samples"]
        for s in ep["samples"]:
            class_counts[ep["split"]][s["label"]] += 1
    scenes = {}
    for ep in episodes:
        scenes[ep["scene_id"]] = ep["split"]
    groups = {}
    for ep in episodes:
        gid = ep.get("geometry_gid")
        if not gid:
            continue
        if groups.setdefault(gid, ep["split"]) != ep["split"]:
            die("几何组 %s 跨 split（%s 与 %s）"
                % (gid, groups[gid], ep["split"]))
    split_policy, split_scheme, split_salt = split_facts(episodes, split_scheme, allow_mixed)
    condition_meta = {}
    if cond == nav_cond.COND_HEADING_CODE:
        condition_meta = {"cond": nav_cond.DATASET_COND_TAG}
    elif cond == nav_cond.COND_VLN_NAV:
        condition_meta = {"cond": nav_cond.DATASET_VLN_COND_TAG,
                          "vln_bearing_source": vln_bearing_source}
        if vln_bearing_source == "subgoal":
            contract = dict(_subgoal_modules()["vln"].SUBGOAL_BEARING_CONTRACT)
            contract.update({
                "trace_velocity": "last trace sample from previous action window",
                "first_step_velocity": "recorded velocity_before or deterministic CF-SITL reset replay",
                "first_step_replay_check": "pose_before and yaw_before within 1e-4 of replay",
                "search_dropout_mask_source": "direct waypoint bearing",
            })
            condition_meta["vln_bearing_contract"] = contract
    meta = {
        "schema": "uavrgb.dataset.v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "images": {"layout": "NCHW", "dtype": "uint8",
                   "height": out_h, "width": out_w, "channels": OBS_C},
        "labels": {"dtype": "uint8", "num_classes": len(ACTION_NAMES),
                   "names": ACTION_NAMES, "source": "actions.jsonl:action_expert"},
        "resize": {"method": "bilinear", "from": [src_w, src_h],
                   "to": [out_w, out_h],
                   "aspect": "preserve" if preserve else "squash"},
        "split_policy": split_policy,
        # 实际使用的分配函数；map-hash:* / diag* 是诊断构建，读端默认拒绝。
        "split_scheme": split_scheme,
        # 复算 split 用的 salt（campus 按固定地图族归属，没有 salt）。
        "split_salt": split_salt,
        # 每 split 样本数（splits）之外，再落一份几何组归属，审计不必重跑哈希。
        "split_groups": [{"geometry_gid": gid, "split": sp}
                         for gid, sp in sorted(groups.items())],
        # 碰撞过滤会改变各 split 的样本集（尤其 test）：记录策略，跨 run 才可解释。
        "collision_filter": collision_filter,
        # 口径字段：eval/训练/audit 从数据集本身就能看出 observation/dispatch 与任务版本。
        # 混包（--allow-mixed-geometry）时 geometry_version 写 mixed:<族+族>，逐族计数/salt/口径见 geometry_versions；
        # 族间不一致的口径字段（appearance/task_version/stop_radius…）在顶层为 null。
        "geometry_version": geometry_version,
        "mixed_geometry": bool(allow_mixed and len(families) > 1),
        "geometry_versions": families,
        "appearance_version": pick(episodes, "appearance_version"),
        "success_criterion": pick(episodes, "success_criterion"),
        "goal_radius": pick(episodes, "goal_radius"),
        "window_from": _uniform(episodes, "window_from"),
        "hold_s": _uniform(episodes, "hold_s"),
        # --action-latency 的 L：只在这批数据带它时写键（旧数据集 meta 逐位不变）；scan 已保证全包同值或全无。
        **({"action_latency_s": _uniform(episodes, "action_latency_s")}
           if _uniform(episodes, "action_latency_s") is not None else {}),
        # 包里出现过的全部动力学档（通常 1 个；--allow-mixed-dynamics 的 DAgger 并集会有 2 个）。
        "dynamics_profiles": sorted({ep.get("dynamics_profile") for ep in episodes} - {None}),
        # 3DGS 数据：记录渲染后端与每集 scene.json，自动评测据此走 eval_3dgs。
        "renderer_backend": _uniform(episodes, "renderer_backend"),
        "scene_json": _uniform(episodes, "scene_json"),
        "task_version": pick(episodes, "task_version"),
        "stop_radius": pick(episodes, "stop_radius"),
        # 逐样本碰撞标记（'1' = collision=true），供 C++ 读端 LoadOptions.drop_collision
        # 在不重新打包的情况下过滤；--drop-collision 打包时已丢弃的步不在这里。
        "collision_flags": "".join("1" if s["collision"] else "0"
                                   for ep in episodes for s in ep["samples"]),
        "collision_dropped": dropped,
        # UAVRAUX1 侧车摘要（新增 meta 字段不升版本，DATASET_FORMAT.md §5）；权威信息在侧车头里。
        # 键名不能含 "episodes"/split_* 子串（C++ 读端按子串定位）。
        "aux_sidecar": aux_info,
        # --cond heading-code（W1-9）：侧车里 prev_action 那一列是航向码而不是上一步动作；评测端闸门读这个键判断模型训练时的条件类型。
        # 只在 heading-code 时写键（默认 meta 逐位不变；没有这个键 = prev-action 语义）。
        **condition_meta,
        "splits": counts,
        # 每 split 的每类样本数：T3 的「四类 recall >0」需要先确认 val/test 有 support。
        "class_counts": class_counts,
        "num_samples": total,
        "scenes": [{"scene_id": sid, "split": sp}
                   for sid, sp in sorted(scenes.items())],
        "episodes": [{
            "episode_id": ep["episode_id"],
            "scene_id": ep["scene_id"],
            "seed": ep["seed"],
            "version": ep["version"],
            "split": ep["split"],
            "geometry_gid": ep["geometry_gid"],
            # airsim_to_uavr 直接构造 episode dict，没有这两键；必须用 get。
            "geometry_version": ep.get("geometry_version"),
            **{key: ep.get(key) for key in sm.PROVENANCE_KEYS},
            "teacher": ep.get("teacher"),
            # DAgger 溯源（airsim_to_uavr 等直接构造的 episode dict 没有：按教师自采补默认）
            "executed_by": ep.get("executed_by", "teacher"),
            "dagger_round": ep.get("dagger_round", 0),
            "beta": ep.get("beta", 1.0),
            "teacher_tiebreak": ep.get("teacher_tiebreak"),
            "task_version": ep.get("task_version"),
            "instruction": ep.get("instruction"),
            **({"vln_instruction": ep["vln_text"]} if ep.get("vln_text") else {}),
            **({"teacher_version": ep["teacher_version"]} if ep.get("teacher_version") is not None else {}),
            "target_color": ep.get("target_color"),
            # 扁平字段：C++ meta 扫描器假定 episode 项内无嵌套对象。
            "waypoint_x": (ep.get("waypoint") or {}).get("x"),
            "waypoint_y": (ep.get("waypoint") or {}).get("y"),
            "stop_radius": ep.get("stop_radius"),
            "window_from": ep.get("window_from"),
            "hold_s": ep.get("hold_s"),
            **({"action_latency_s": ep["action_latency_s"]} if ep.get("action_latency_s") is not None else {}),
            "num_steps": ep["num_samples"],
            "sample_start": ep["sample_start"],
            "sample_count": ep["num_samples"],
            "source_dir": ep["dir"],
        } for ep in episodes],
    }
    return meta


def load_frame(path, src_w, src_h, size, crop=None, src_expected=None):
    """PNG -> 目标 size RGB uint8，HWC -> CHW（NCHW 数据集布局）。

    crop=(left, top, right, bottom) 裁剪；src_w/src_h 指裁剪后的尺寸。
    src_expected=(w,h) 是**裁剪前**的源图尺寸，给了就强制校验。
    没有它时裁剪会让尺寸校验变成恒真式（裁完永远是 crop 盒子的尺寸），
    错尺寸的源图会被静默打包成黑边样本，所以用 crop 的调用方必须给。
    """
    out_w, out_h = size
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            if src_expected is not None and im.size != src_expected:
                die("%s: 源图尺寸 %dx%d 与预期 %dx%d 不一致"
                    % (path, im.size[0], im.size[1], src_expected[0], src_expected[1]))
            if crop is not None:
                im = im.crop(crop)
            if im.size != (src_w, src_h):
                die("%s: 帧尺寸 %dx%d 与 manifest 相机 %dx%d 不一致"
                    % (path, im.size[0], im.size[1], src_w, src_h))
            im = im.resize((out_w, out_h), RESAMPLE)
            arr = np.asarray(im, dtype=np.uint8)
    except OSError as exc:
        die("解码 %s 失败：%s" % (path, exc))
    if arr.shape != (out_h, out_w, OBS_C):
        die("%s: 缩放后形状 %r 非 (%d,%d,%d)" % (path, arr.shape, out_h, out_w, OBS_C))
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def write_dataset(out_dir, episodes, total, size, dropped=0, crop=None,
                  src_expected=None, split_scheme=None, collision_filter=None,
                  allow_mixed=False, aux_info=None, cond=None,
                  vln_bearing_source=DEFAULT_VLN_BEARING_SOURCE):
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "dataset.uavr")
    out_w, out_h = size

    meta_bytes = json.dumps(build_meta(episodes, total, size, dropped, split_scheme,
                                       collision_filter, allow_mixed, aux_info, cond,
                                       vln_bearing_source=vln_bearing_source),
                            ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    # C++ 读端（dataset.cpp）按子串定位 "episodes" 数组与 split_* 标量，不是完整 JSON 解析：
    # "episodes" 只能出现一次，split_*/collision_flags 的第一次出现必须是顶层（在 episodes 数组之前），
    # 否则读端静默读错（2026-11-07 逐族计数表里的 "episodes" 键实测让读端报「episodes[] 为空」）。
    ep_at = meta_bytes.find(b'"episodes":')
    if meta_bytes.count(b'"episodes":') != 1:
        die("meta 里 \"episodes\" 出现 %d 次（C++ 读端按子串查找，必须恰好 1 次）"
            % meta_bytes.count(b'"episodes":'))
    for key in ("split_policy", "split_scheme", "split_salt", "collision_flags"):
        at = meta_bytes.find(('"%s":' % key).encode("utf-8"))
        if at < 0 or at > ep_at:
            die("meta 顶层 \"%s\" 必须出现在 episodes 数组之前（C++ 读端取第一次出现）" % key)
    images_off = HEADER_SIZE
    images_len = total * OBS_C * out_h * out_w
    labels_off = images_off + images_len
    meta_off = labels_off + total

    # 唯一临时名：两个进程写同一个 --out 时不会共写一个文件，finally 保证
    # Ctrl-C / 异常都会清掉（旧版只捕 SystemExit/OSError，Ctrl-C 会留下整份 .tmp）。
    tmp_path = None
    try:
        # 放在 try 里：分区满/无权限时也要走下面的 die，而不是甩一段 traceback。
        fd, tmp_path = tempfile.mkstemp(dir=out_dir, prefix=".dataset.", suffix=".tmp")
        with os.fdopen(fd, "wb") as f:
            f.write(HEADER.pack(MAGIC, VERSION, HEADER_SIZE, total,
                                out_h, out_w, OBS_C,
                                DTYPE_UINT8, DTYPE_UINT8, 0,
                                images_off, labels_off, meta_off, len(meta_bytes)))
            for ep in episodes:
                for s in ep["samples"]:
                    frame = load_frame(s["png"], ep["src_w"], ep["src_h"], size,
                                       ep.get("crop", crop),
                                       ep.get("src_expected", src_expected))
                    f.write(frame.tobytes(order="C"))
            labels = bytearray()
            for ep in episodes:
                labels.extend(s["label"] for s in ep["samples"])
            f.write(bytes(labels))
            f.write(meta_bytes)
        os.replace(tmp_path, out_path)  # 原子落盘，失败不留半截数据集
        tmp_path = None
    except OSError as exc:
        die("写 %s 失败：%s" % (out_path, exc))
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            os.remove(tmp_path)

    return out_path, meta_bytes


def instruction_rows(episodes):
    """先算好并校验全部指令行，避免 dataset.uavr 已替换后才发现侧车写不了。"""
    rows = []
    for ep in episodes:
        text = ep["instruction"].strip()
        ids = instr.tokenize(text)
        if len(ids) > TEXT_LEN:
            die("%s: 指令 %r 有 %d 个 token，超过 TEXT_LEN=%d"
                % (ep["dir"], text, len(ids), TEXT_LEN))
        rows.append({
            "episode_id": ep["episode_id"],
            "instruction": text,
            "sample_start": ep["sample_start"],
            "sample_count": ep["num_samples"],
            "text_ids": ids,
        })
    return rows


def write_instructions(out_dir, rows):
    """旁路写 instructions.jsonl；tmp + rename，失败不留半截/不截断旧文件。"""
    path = os.path.join(out_dir, "instructions.jsonl")
    # mkstemp：固定 ".tmp" 名在并发打包同一 --out 时会互相截断。
    fd, tmp = tempfile.mkstemp(prefix=".instructions.", suffix=".tmp", dir=out_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
    except OSError as exc:
        if os.path.exists(tmp):
            os.remove(tmp)
        die("写 %s 失败：%s" % (path, exc))
    return path


# ---- UAVRAUX1 侧车：上一帧链 / prev-action / 深度分带目标 ----
# 加载器统一输出 float32 米：+inf = 「前方没东西」（有效，落最远带），nan = 未知（255，损失屏蔽）。
# 0 的语义按 manifest.depth_format 区分（它同时决定解码方式，不另按扩展名猜）。

def _load_depth_png16_mm(path):
    """collect.py --save-depth：16 位灰度 PNG，毫米。写端把 inf（20 m 远裁剪内没打到）和负值编成 0、
    >65.535 m 截到 65535（sim/tools/test_save_depth.py）——所以 0 = 天空/超远 → +inf，是最远带的监督。"""
    with Image.open(path) as im:
        arr = np.asarray(im)
    if arr.dtype != np.uint16:
        die("%s: 深度 PNG 不是 16 位（dtype=%s）" % (path, arr.dtype))
    depth = arr.astype(np.float32) / 1000.0
    depth[arr == 0] = np.inf
    return depth


def _load_depth_npy_m(path):
    """collect_3dgs.py --save-depth：float32 米；0（alpha 空洞，渲染没覆盖）/负/非有限 → 未知 nan。"""
    arr = np.load(path)
    if arr.ndim != 2:
        die("%s: 深度 npy 应为二维（实际 shape=%r）" % (path, arr.shape))
    depth = arr.astype(np.float32)
    depth[~np.isfinite(depth) | (depth <= 0)] = np.nan
    return depth


DEPTH_LOADERS = {"png16_mm": _load_depth_png16_mm, "npy_float32_m": _load_depth_npy_m}


def cell_min_depth(depth, grid):
    """(src_h, src_w) 深度 → (dh, dw) 每格最小已知深度。

    nan（未知）不参与 min；+inf（没东西）参与：整格只有 inf → inf（最远带），整格全 nan → nan（255）。
    """
    dh, dw = grid
    src_h, src_w = depth.shape
    known = ~np.isnan(depth)
    filled = np.where(known, depth, np.inf).astype(np.float32)
    if src_h % dh == 0 and src_w % dw == 0:
        blocks = (dh, src_h // dh, dw, src_w // dw)
        out = filled.reshape(blocks).min(axis=(1, 3))
        any_known = known.reshape(blocks).any(axis=(1, 3))
    else:
        out = np.empty((dh, dw), dtype=np.float32)
        any_known = np.empty((dh, dw), dtype=bool)
        ys = (np.arange(dh + 1) * src_h) // dh
        xs = (np.arange(dw + 1) * src_w) // dw
        for r in range(dh):
            for c in range(dw):
                out[r, c] = filled[ys[r]:ys[r + 1], xs[c]:xs[c + 1]].min()
                any_known[r, c] = known[ys[r]:ys[r + 1], xs[c]:xs[c + 1]].any()
    out[~any_known] = np.nan
    return out


def dilate_by_envelope(cells, focal_px, cell_px, radius_m):
    """按机体包络膨胀：深度 z 的格把 z 扩散到像素半径 f·r/z（换算成格）内的邻格，取 min。

    这就是「E1 包络膨胀」：近处障碍在图上要按机身半径加宽，模型学的是「这格飞过去会碰」，
    而不是「这格有像素」。cells 为 (N, dh, dw)：nan = 未知、+inf = 没东西，两者都不向外膨胀
    （半径 0 / 无定义），但都会被邻近的近处格覆盖。
    """
    if radius_m <= 0 or focal_px <= 0:
        return cells
    out = cells.copy()
    with np.errstate(all="ignore"):
        rad = focal_px * radius_m / cells / cell_px  # 每格的膨胀半径（格）
    finite = np.isfinite(rad)
    if not finite.any():
        return out
    n, dh, dw = cells.shape
    # 偏移上界按网格截断：|dy|≥dh 或 |dx|≥dw 的偏移落不到任何格，结果不变；不截断时一个
    # 极近的格（3DGS 深度 1e-6 m）会让循环走 (2·1.8e6+1)² 次，preprocess 卡死不报错。
    rmax = min(int(np.ceil(np.nanmax(rad[finite]))), max(dh, dw) - 1)
    for dy in range(-rmax, rmax + 1):
        for dx in range(-rmax, rmax + 1):
            if dy == 0 and dx == 0:
                continue
            dist = (dy * dy + dx * dx) ** 0.5
            src = np.where(finite & (rad >= dist), cells, np.nan)
            # src[:, y, x] 影响 out[:, y+dy, x+dx]
            ys, ye = max(0, -dy), min(dh, dh - dy)
            xs, xe = max(0, -dx), min(dw, dw - dx)
            if ys >= ye or xs >= xe:
                continue
            tgt = out[:, ys + dy:ye + dy, xs + dx:xe + dx]
            out[:, ys + dy:ye + dy, xs + dx:xe + dx] = np.fmin(tgt, src[:, ys:ye, xs:xe])
    return out


def depth_bands(cells):
    """每格深度 → 分带 0..K-1（≥最后一个上界含 +inf = K-1）；nan → AUX_UNKNOWN。"""
    bands = np.searchsorted(np.asarray(DEPTH_BAND_EDGES_M, dtype=np.float32),
                            np.nan_to_num(cells, nan=np.inf), side="right").astype(np.uint8)
    bands[np.isnan(cells)] = AUX_UNKNOWN
    return bands


def aux_payload(episodes, size, envelope_radius_m, cond=nav_cond.COND_PREV_ACTION,
                depth_source=DEFAULT_DEPTH_SOURCE, vln_search_dropout=0.0):
    """算 prev_index / prev_action / 深度分带 / 可选 stop_target & nav_cond；
    返回 (prev_index, prev_action, depth 或 None, grid, stop_target 或 None, nav_cond_col 或 None)。"""
    if depth_source not in DEPTH_SOURCES:
        die("未知的 depth_source=%r（支持 %s）" % (depth_source, "/".join(DEPTH_SOURCES)))
    out_w, out_h = size
    grid = (out_h // DEPTH_GRID_DOWN, out_w // DEPTH_GRID_DOWN)
    flat = [(ep, s) for ep in episodes for s in ep["samples"]]
    n = len(flat)
    prev_index = np.arange(n, dtype=np.uint32)
    prev_action = np.zeros(n, dtype=np.uint8)
    want_vln = (cond == nav_cond.COND_VLN_NAV)
    stop_target = np.zeros(n, dtype=np.uint8) if want_vln else None
    nav_cond_col = np.zeros(n, dtype=np.uint8) if want_vln else None
    for ep in episodes:
        by_step = {s["step"]: ep["sample_start"] + i for i, s in enumerate(ep["samples"])}
        for i, s in enumerate(ep["samples"]):
            g = ep["sample_start"] + i
            prev_index[g] = by_step.get(s["step"] - 1, g)
            prev_action[g] = s["heading_code"] if cond == nav_cond.COND_HEADING_CODE else s["prev_action"]
            if want_vln:
                if s["stop_target"] is None or s["bearing_bin"] is None or s["near_goal"] is None:
                    die("%s (step %d): --cond vln-nav 需要 stop_requested/stop_expert 与目标方位（waypoint 或 bearing_bin/near_goal）"
                        % (ep["dir"], s["step"]))
                bb = s["bearing_bin"]
                dropout_bb = s.get("dropout_bearing_bin")
                if dropout_bb is None:
                    dropout_bb = bb
                if (vln_search_dropout > 0.0 and ep.get("split") == "train"
                        and s["stop_target"] == 0 and s["near_goal"] == 0
                        and s["label"] == 2
                        and (dropout_bb in (1, 2, 3, 4, 5, 6) or s["prev_action"] == 0)):
                    # 目标偏离正前（1..6）或初始悬停起转（prev_action==0）且教师左转扫描时，按确定性哈希置为 BEARING_UNKNOWN(8)；
                    # prev_action==0 放大至 1.8 倍概率压制制动帧悬停偏置，确保 step 0 收到 SEARCH(8) 立即旋转扫描。
                    drop_p = min(1.0, vln_search_dropout * 1.8) if s["prev_action"] == 0 else vln_search_dropout
                    u = int(hashlib.sha256(f"{ep['scene_id']}:{ep['seed']}:{s['step']}".encode()).hexdigest()[:8], 16) / float(1 << 32)
                    if u < drop_p:
                        bb = nav_cond.BEARING_UNKNOWN
                stop_target[g] = s["stop_target"]
                nav_cond_col[g] = nav_cond.encode_vln_nav(s["prev_action"], bb, s["near_goal"])
    if depth_source == "analytic":
        return prev_index, prev_action, analytic_depth_bands(episodes, grid, envelope_radius_m), grid, stop_target, nav_cond_col
    have = [s["depth"] is not None for _, s in flat]
    if not any(have):
        return prev_index, prev_action, None, grid, stop_target, nav_cond_col
    if not all(have):
        die("深度文件部分缺失（%d/%d 个样本有 depth_file）：一个包要么全有深度要么全无"
            % (sum(have), n))
    depth = np.empty((n, grid[0], grid[1]), dtype=np.uint8)
    chunk = 1024  # 分块做包络膨胀，内存按块算
    for start in range(0, n, chunk):
        part = flat[start:start + chunk]
        cells = np.empty((len(part), grid[0], grid[1]), dtype=np.float32)
        for k, (ep, s) in enumerate(part):
            d = DEPTH_LOADERS[s["depth_format"]](s["depth"])
            if d.shape != (ep["src_h"], ep["src_w"]):
                die("%s: 深度尺寸 %r 与相机 %dx%d 不一致"
                    % (s["depth"], d.shape, ep["src_w"], ep["src_h"]))
            cells[k] = cell_min_depth(d, grid)
        focals = np.array([episode_focal_px(ep) for ep, _ in part], dtype=np.float64)
        for focal in np.unique(focals):
            sel = focals == focal
            cells[sel] = dilate_by_envelope(cells[sel], float(focal), part[0][0]["src_w"] / grid[1],
                                            envelope_radius_m)
        depth[start:start + len(part)] = depth_bands(cells)
    return prev_index, prev_action, depth, grid, stop_target, nav_cond_col


def episode_focal_px(ep):
    """episode 的水平焦距（px）：manifest camera.fx，缺省按 DEFAULT_HFOV_DEG 由 src_w 反推。"""
    fx = ep.get("camera_fx")
    return float(fx) if fx else (ep["src_w"] / 2.0) / np.tan(np.radians(DEFAULT_HFOV_DEG / 2))


# ---- --depth-source analytic：由位姿与柱子真值解析算深度分带（W1-8） ----
#
# 相机在机体中心前方、上方 CAMERA_MOUNT_BY_VEHICLE 处，朝向 = 机头（yaw_before，度，逆时针为正，0 = +x），水平安装。
# 每格（H/8 × W/8，源图按格均分）取 rays×rays 条子射线（落在子块中心），与每根柱子（scene.json 的轴对齐方盒，或 forest 的竖直圆柱）
# 和地面（z = 0）求交；深度 = 沿光轴的深度（Gazebo 深度相机的 z-深度，等于水平射线距离 r·cosφ），格内取最小。
# 命中点高度超过柱顶的射线不算打到柱子（相机低于柱顶，看不到顶面）；整格没打到任何东西 = +inf（最远带，与文件路径里
# 「深度 0 = 天空/超远」同义）。解析深度没有「未知」，不产生 255。
# shortcut: 忽略机体 roll/pitch。慢速前进时倾角 < 10°（e1_mini.json camera_mount 备注），没有量化它对分带的影响；
# 对拍里若地面格或柱边缘格显示系统偏差，再把 roll/pitch 带进相机朝向。
def _pillar_hit_t(ox, oy, oz, dx, dy, dz, p):
    """一根柱子的最近命中参数 t（射线 o + t·d，d 的前向分量为 1，所以 t 就是沿光轴的深度）；没命中 +inf，起点在柱内记 0。
    方盒（scene.json 的 x/y/z 是中心，size 是边长）：三维 slab；圆柱（有 radius，forest 树干）：闭圆柱（侧面 + 顶底圆盘面）。
    高度区间取 z ± size[2]/2：越过柱顶且未打到顶面的射线命中不了。"""
    zc, zh = float(p["z"]), float(p["size"][2]) / 2.0
    with np.errstate(divide="ignore", invalid="ignore"):
        if p.get("radius") is not None:
            r2 = float(p["radius"]) ** 2
            rx, ry = ox - float(p["x"]), oy - float(p["y"])
            inside_xy = (rx * rx + ry * ry) <= r2
            inside = inside_xy & (oz >= zc - zh) & (oz <= zc + zh)
            a = dx * dx + dy * dy
            b = rx * dx + ry * dy
            disc = b * b - a * (rx * rx + ry * ry - r2)
            ok_side = (a > 0.0) & (disc >= 0.0)
            root = np.sqrt(np.where(ok_side, disc, 0.0))
            ok_side &= (-b + root) / a >= 0.0
            t_side = np.maximum((-b - root) / a, 0.0)
            z_hit = oz + dz * t_side
            ok_side &= (z_hit >= zc - zh) & (z_hit <= zc + zh)
            best = np.where(ok_side, t_side, np.inf)
            for z_cap in (zc - zh, zc + zh):
                t_cap = (z_cap - oz) / dz
                ok_cap = (dz != 0.0) & (t_cap >= 0.0) & (((rx + dx * t_cap) ** 2 + (ry + dy * t_cap) ** 2) <= r2)
                best = np.minimum(best, np.where(ok_cap, t_cap, np.inf))
            return np.where(inside, 0.0, best)
        else:
            lo = np.full(dx.shape, -np.inf)
            hi = np.full(dx.shape, np.inf)
            hx, hy = float(p["size"][0]) / 2.0, float(p["size"][1]) / 2.0
            for o, d, c, h in ((ox, dx, float(p["x"]), hx), (oy, dy, float(p["y"]), hy), (oz, dz, zc, zh)):
                t1, t2 = (c - h - o) / d, (c + h - o) / d
                near, far = np.minimum(t1, t2), np.maximum(t1, t2)
                parallel = d == 0.0   # 与这对面平行：起点在板内不限制，在板外永远不相交
                inside = abs(o - c) <= h
                near = np.where(parallel, -np.inf if inside else np.inf, near)
                far = np.where(parallel, np.inf if inside else -np.inf, far)
                lo, hi = np.maximum(lo, near), np.minimum(hi, far)
            ok = (lo <= hi) & (hi >= 0.0)
            t = np.maximum(lo, 0.0)
    return np.where(ok, t, np.inf)


def analytic_ray_depth(pose, pillars, focal_px, src_wh, grid, mount, rays=ANALYTIC_RAYS, want_pid=False):
    """一张图的子射线深度。pose = (x, y, z, yaw_deg)：机体中心，world 系（x 前、y 左），yaw 逆时针为正；
    pillars = scene.json 的 pillars；src_wh = 源图 (宽, 高)；grid = (dh, dw)；mount = (相机前向 m, 相机上方 m)。
    返回 (depth, pid)：depth 为 (dh·rays, dw·rays) float64，沿光轴的深度（m），+inf = 没打到任何东西；
    pid 只在 want_pid 时给（否则 None），int32：≥ 0 = 第几根柱子，−1 = 地面，−2 = 没打到。
    网格 15×20、rays = 16 时就是 320×240 源图的逐像素中心稠密渲染（对拍脚本用它给不一致格归类）。"""
    src_w, src_h = src_wh
    dh, dw = grid
    nv, nu = dh * rays, dw * rays
    xr = ((np.arange(nu) + 0.5) * (src_w / nu) - src_w / 2.0) / focal_px   # 归一化图像坐标，右为正
    yd = ((np.arange(nv) + 0.5) * (src_h / nv) - src_h / 2.0) / focal_px   # 下为正
    x, y, z, yaw = pose
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    ox, oy, oz = x + mount[0] * c, y + mount[0] * s, z + mount[1]
    # 射线方向 = 前 − xr·左 + 上·(−yd)，前 = (c, s)、左 = (−s, c)，前向分量为 1
    shape = (nv, nu)
    dx = np.broadcast_to(c + xr * s, shape)
    dy = np.broadcast_to(s - xr * c, shape)
    dz = np.broadcast_to((-yd)[:, None], shape)
    best = np.full(shape, np.inf)
    pid = np.full(shape, -2, dtype=np.int32)
    if oz > 0.0:
        down = dz < 0.0   # 负仰角（地平线以下）才会落地
        with np.errstate(divide="ignore", invalid="ignore"):
            best = np.where(down, -oz / dz, np.inf)
        pid[down] = -1
    for k, p in enumerate(pillars):
        t = _pillar_hit_t(ox, oy, oz, dx, dy, dz, p)
        nearer = t < best
        best = np.where(nearer, t, best)
        if want_pid:
            pid = np.where(nearer, k, pid).astype(np.int32)
    return best, (pid if want_pid else None)


def analytic_cell_depth(pose, pillars, focal_px, src_wh, grid, mount, rays=ANALYTIC_RAYS):
    """(dh, dw) float32：每格 rays×rays 条子射线的最小深度，+inf = 整格没打到任何东西。形状与语义同 cell_min_depth
    （只是没有 nan：解析深度没有「未知」）。参数同 analytic_ray_depth。"""
    depth, _ = analytic_ray_depth(pose, pillars, focal_px, src_wh, grid, mount, rays)
    dh, dw = grid
    return depth.reshape(dh, rays, dw, rays).min(axis=(1, 3)).astype(np.float32)


def analytic_episode_inputs(ep):
    """--depth-source analytic 的逐集前置检查：不支持的集、缺输入的集都在写任何输出之前报错。返回 (mount, pillars)。"""
    where = ep["dir"]
    if ep.get("waypoint") is not None:
        die("%s: --depth-source analytic 不支持 waypoint 任务（场景里有柱子之外的目标物，scene.json 的柱子不是完整几何）；"
            "请用 --depth-source file" % where)
    gver = ep.get("geometry_version")
    if ep.get("renderer_backend") is not None or (isinstance(gver, str) and gver.startswith("3dgs.")):
        die("%s: --depth-source analytic 不支持 3DGS episode（深度来自高斯渲染，没有柱子真值）；请用 --depth-source file" % where)
    vehicle = ep.get("vehicle")
    if vehicle not in CAMERA_MOUNT_BY_VEHICLE:
        die("%s: manifest.vehicle=%r，--depth-source analytic 只认 %s（相机安装位姿只对这些机型已知）"
            % (where, vehicle, "/".join(CAMERA_MOUNT_BY_VEHICLE)))
    path = os.path.join(where, "scene.json")
    try:
        with open(path, encoding="utf-8") as f:
            pillars = json.load(f).get("pillars")
    except (OSError, ValueError, AttributeError) as exc:
        die("%s: --depth-source analytic 需要同目录的 scene.json（柱子真值），读取失败：%s" % (where, exc))
    if not isinstance(pillars, list) or not pillars:
        die("%s: scene.json 没有 pillars（解析深度只算柱子与地面，空场景没有核对依据）" % path)
    for k, p in enumerate(pillars):
        try:
            for key in ("x", "y", "z"):
                float(p[key])
            if len([float(v) for v in p["size"]]) < 3:
                raise ValueError("size 不足 3 个数")
            if p.get("radius") is not None:
                float(p["radius"])
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            die("%s: scene.json pillars[%d] 缺 x/y/z/size 或格式不对（%s）：%r" % (path, k, exc, p))
    return CAMERA_MOUNT_BY_VEHICLE[vehicle], pillars


def _analytic_pose(ep, s):
    """样本的 (x, y, z, yaw_deg)：actions.jsonl 的 pose_before{x,y,z}（动作前、与该帧同一时刻的机体位姿）与 yaw_before。"""
    pose, yaw = s.get("pose_before"), s.get("yaw_before")
    try:
        out = (float(pose["x"]), float(pose["y"]), float(pose["z"]), float(yaw))
        if all(math.isfinite(v) for v in out):
            return out
    except (KeyError, TypeError, ValueError):
        pass
    die("%s step %d: --depth-source analytic 需要 actions.jsonl 的 pose_before{x,y,z} 与 yaw_before（有限数值），"
        "实际 pose_before=%r yaw_before=%r" % (ep["dir"], s["step"], pose, yaw))


def analytic_depth_bands(episodes, grid, envelope_radius_m):
    """--depth-source analytic：每个样本的位姿 + 该集 scene.json 的柱子真值 → 深度分带 (n, dh, dw) uint8，
    样本顺序同 aux_payload 的 flat。算出每格最小深度之后与文件路径同一套：按该集 camera.fx 的焦距做包络膨胀 → depth_bands。"""
    checked = [(ep,) + analytic_episode_inputs(ep) for ep in episodes]   # 先全部检查，再开始算
    parts = []
    for ep, mount, pillars in checked:
        if not ep["samples"]:
            continue
        focal = float(episode_focal_px(ep))
        src_wh = (ep["src_w"], ep["src_h"])
        cells = np.empty((len(ep["samples"]), grid[0], grid[1]), dtype=np.float32)
        for k, s in enumerate(ep["samples"]):
            cells[k] = analytic_cell_depth(_analytic_pose(ep, s), pillars, focal, src_wh, grid, mount)
        parts.append(depth_bands(dilate_by_envelope(cells, focal, ep["src_w"] / grid[1], envelope_radius_m)))
    if not parts:
        return np.empty((0, grid[0], grid[1]), dtype=np.uint8)
    return np.concatenate(parts)


def write_aux_sidecar(out_dir, uavr_path, prev_index, prev_action, depth, grid,
                      envelope_radius_m, stop_target=None, nav_cond_col=None):
    """写 <out>/dataset.aux（UAVRAUX1，tmp + rename）；头里绑定 dataset.uavr 的 SHA256。"""
    n = len(prev_index)
    with open(uavr_path, "rb") as f:
        uavr_sha = hashlib.sha256(f.read()).digest()
    has_depth = depth is not None
    has_stop = stop_target is not None
    has_nav = nav_cond_col is not None
    flags = (1 if has_depth else 0) | (2 if has_stop else 0) | (4 if has_nav else 0)
    payload = prev_index.astype("<u4").tobytes() + prev_action.tobytes()
    if has_depth:
        payload += depth.tobytes(order="C")
    if has_stop:
        payload += stop_target.astype(np.uint8).tobytes()
    if has_nav:
        payload += nav_cond_col.astype(np.uint8).tobytes()
    header = AUX_HEADER.pack(AUX_MAGIC, n, flags,
                             grid[0] if has_depth else 0, grid[1] if has_depth else 0,
                             DEPTH_CLASSES, AUX_UNKNOWN, 0)
    header += uavr_sha + hashlib.sha256(payload).digest()
    header += struct.pack("<7f", *DEPTH_BAND_EDGES_M)
    header += struct.pack("<fI", envelope_radius_m, 0)
    assert len(header) == AUX_HEADER_SIZE
    path = os.path.join(out_dir, "dataset.aux")
    fd, tmp = tempfile.mkstemp(prefix=".dataset.aux.", suffix=".tmp", dir=out_dir)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(header)
            f.write(payload)
        os.replace(tmp, path)
    except OSError as exc:
        if os.path.exists(tmp):
            os.remove(tmp)
        die("写 %s 失败：%s" % (path, exc))
    return path


def parse_size(text):
    try:
        w, h = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("尺寸格式应为 WxH，如 160x120")
    if not (1 <= w <= 4096 and 1 <= h <= 4096):
        raise argparse.ArgumentTypeError("W/H 需在 1..4096")
    # make_cnn 要求 H/W 是 8 的倍数；在这里挡住，别让几十分钟的预处理白跑。
    if w % 8 != 0 or h % 8 != 0:
        raise argparse.ArgumentTypeError("W/H 必须是 8 的倍数（模型下采样要求），如 160x120")
    return w, h


def main():
    p = argparse.ArgumentParser(
        description="episode 目录 -> UAVR 二进制数据集（尺寸/纵横比显式，按 scene_id 隔离 split）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--out", required=True, help="输出目录（写 dataset.uavr）")
    p.add_argument("--size", type=parse_size, default=DEFAULT_SIZE, metavar="WxH",
                   help="输出分辨率；160x120 保持 4:3，128x128 会压扁画面（对照实验）")
    p.add_argument("--drop-collision", action="store_true",
                   help="跳过 collision=true 的步（专家撞墙后的标签本身是错的）")
    p.add_argument("--drop-late-and-stall", action="store_true",
                   help="跳过迟到步（late_dispatch=true）与停顿步（obs_gap_s 超过 名义步周期 + 0.2 s；旧行缺 obs_gap_s 时按相邻 rgb_ts 算）；"
                        "默认关（输出逐字节不变），打开时 meta.collision_filter 记 drop_late_and_stall 与丢弃计数（W1-13 A2/A3）")
    p.add_argument("--exclude-collision-episodes", action="store_true",
                   help="整集丢弃含 collision 步的 episode（T2 硬约束）")
    p.add_argument("--exclude-failed-teacher", action="store_true",
                   help="整集丢弃教师自己没过成功线的 episode：executed_by=teacher、无 waypoint，且 oracle pose_gt.x 的最大值 "
                        "< 最远柱 x + 1.0 m；带 waypoint / DAgger 学生自采 / 缺 scene.json 柱子或 oracle 的集不适用、不跳。"
                        "打开时 meta.collision_filter 多记 exclude_failed_teacher / failed_teacher_skipped / "
                        "failed_teacher_goal_margin_m（默认关，不加键）")
    p.add_argument("--allow-empty-split", action="store_true",
                   help="【诊断专用】允许输入中存在的 train 或 val 分区经整集/行级过滤后剩余 0 个样本（默认报错拒绝）")
    p.add_argument("--allow-frozen-geometry", action="store_true",
                   help="【诊断专用】允许冻结版本（如 campus.v1）打包；仍强制全包版本一致")
    p.add_argument("--split-by-map", metavar="SALT", default=None,
                   help="【诊断专用】按 geometry_gid 哈希 70/15/15 重划 split，"
                        "无视拓扑族归属。只用于回答「同族留出能不能学」，"
                        "混进常规实验会让跨族结论失效；必须配 --allow-diagnostic-split")
    p.add_argument("--allow-diagnostic-split", action="store_true",
                   help="显式允许 map-hash:*/diag* 诊断性划分（读端默认拒绝）")
    p.add_argument("--allow-mixed-geometry", action="store_true",
                   help="【跨族合并实验】允许不同几何族（柱阵/森林/3DGS）混包：只放开族身份字段"
                        "（geometry/appearance/split_salt/task_version…），hold_s/window_from/"
                        "dynamics_profile 仍必须一致；meta.geometry_versions 记每族计数与 salt")
    p.add_argument("--allow-mixed-dynamics", action="store_true",
                   help="【DAgger 并集】允许两种 dynamics_profile 混包（round0 旧库 + 新轮次新库；标签来自 A* 只依赖位姿）："
                        "stdout 告警一行，meta.dynamics_profiles 记全部值；部分集缺字段仍拒绝")
    p.add_argument("--envelope-radius", type=float, default=DEFAULT_ENVELOPE_RADIUS_M,
                   metavar="M", help="深度分带目标的包络膨胀半径（m），E1 机体 0.102；0 = 不膨胀")
    p.add_argument("--cond", choices=nav_cond.COND_CHOICES, default=nav_cond.COND_PREV_ACTION,
                   help="侧车 dataset.aux 条件列：prev-action / heading-code / vln-nav")
    p.add_argument("--vln-bearing-source", choices=VLN_BEARING_SOURCES, default=DEFAULT_VLN_BEARING_SOURCE,
                   help="--cond vln-nav 时目标方位来源：recorded=采集记录；direct=当前位姿到 waypoint 的直线方位；"
                        "subgoal=按运行时 Occupancy A*、速度 lookahead 与 scene.reach_radius_m 重建")
    p.add_argument("--vln-search-dropout", type=float, default=0.0,
                   help="--cond vln-nav 时将 train 分区视野外左转步按该比例映射为 BEARING_UNKNOWN(8)，训练搜索扫描行为")
    p.add_argument("--depth-source", choices=DEPTH_SOURCES, default=DEFAULT_DEPTH_SOURCE,
                   help="深度分带目标的来源。file = 读 episode 的深度文件（collect.py --save-depth；缺省，输出与以前逐字节相同）；"
                        "analytic = 不读深度文件，由 actions.jsonl 的 pose_before/yaw_before、manifest.vehicle 对应的相机安装位姿"
                        "（只认 e1_mini）与同目录 scene.json 的柱子真值解析算，现有数据不用重采；waypoint 任务与 3DGS episode 报错；"
                        "忽略机体 roll/pitch。打开时 meta.aux_sidecar 多记 depth_source（默认 file 不加键）")
    p.add_argument("episodes", nargs="+", help="一个或多个 collect.py episode 目录")
    args = p.parse_args()
    if args.split_by_map and not args.allow_diagnostic_split:
        p.error("--split-by-map 生成 map-hash:* 诊断划分，需显式 --allow-diagnostic-split")
    if not (0 <= args.envelope_radius < 10):
        p.error("--envelope-radius 须在 [0,10) m")
    if args.vln_bearing_source != DEFAULT_VLN_BEARING_SOURCE and args.cond != nav_cond.COND_VLN_NAV:
        p.error("--vln-bearing-source 仅适用于 --cond vln-nav")

    skip_stats = {}
    episodes, total, dropped, skipped = scan(
        args.episodes, args.drop_collision, args.exclude_collision_episodes,
        args.split_by_map, args.allow_frozen_geometry, args.allow_diagnostic_split,
        args.allow_mixed_geometry, args.allow_mixed_dynamics,
        args.exclude_failed_teacher, skip_stats,
        drop_late_and_stall=args.drop_late_and_stall,
        allow_empty_split=args.allow_empty_split,
        vln_bearing_source=args.vln_bearing_source)
    if args.cond == nav_cond.COND_HEADING_CODE:
        with_waypoint = [ep["dir"] for ep in episodes if ep.get("waypoint") is not None]
        if with_waypoint:
            die("--cond heading-code 只用于柱阵/长课程任务（航向设定值 H 恒为 0）；%d 集带 waypoint（H 未定义），例：%s"
                % (len(with_waypoint), with_waypoint[0]))
    split_scheme = "map-hash:%s" % args.split_by_map if args.split_by_map else None
    collision_filter = {
        "drop_collision_steps": bool(args.drop_collision),
        "exclude_collision_episodes": bool(args.exclude_collision_episodes),
        "excluded_episodes": skipped,
    }
    if args.exclude_failed_teacher:
        # 只在开关打开时加键：默认关的数据集 meta 逐字节不变。键名不含 "episodes"/split_（C++ 读端按子串定位）。
        collision_filter.update({
            "exclude_failed_teacher": True,
            "failed_teacher_skipped": skip_stats.get("failed_teacher", 0),
            "failed_teacher_goal_margin_m": FAILED_TEACHER_GOAL_MARGIN_M,
        })
    if args.drop_late_and_stall:
        # 只在开关打开时加键：默认关的数据集 meta 逐字节不变。键名不含 "episodes"/split_（C++ 读端按子串定位）。
        collision_filter.update({
            "drop_late_and_stall": True,
            "late_dropped": skip_stats.get("late_dropped", 0),
            "stall_dropped": skip_stats.get("stall_dropped", 0),
            "timing_dropped": skip_stats.get("timing_dropped", 0),
        })
    # 先校验侧车内容，再替换 dataset.uavr；有指令时先删旧侧车。
    # 这样侧车写失败时结果是「新数据集、没有侧车」（文本模型会显式报错），
    # 而不是「新数据集 + 旧侧车」被 C++ 按同集区间静默绑定。
    rows = (instruction_rows(episodes)
            if any(ep.get("instruction") and ep["instruction"].strip() for ep in episodes)
            else [])
    stale = os.path.join(args.out, "instructions.jsonl")
    if rows and os.path.exists(stale):
        os.remove(stale)
    # 侧车先算后写：深度文件坏了要在替换 dataset.uavr 之前报错。旧 dataset.aux 先删——
    # 它绑定的是旧 uavr 的 SHA，留着只会让读端报「SHA 不匹配」。
    prev_index, prev_action, depth, grid, stop_target, nav_cond_col = aux_payload(
        episodes, args.size, args.envelope_radius, cond=args.cond,
        depth_source=args.depth_source, vln_search_dropout=args.vln_search_dropout)
    stale_aux = os.path.join(args.out, "dataset.aux")
    if os.path.exists(stale_aux):
        os.remove(stale_aux)
    aux_info = {"file": "dataset.aux", "format": AUX_MAGIC.decode(), "depth": depth is not None,
                "depth_grid": list(grid) if depth is not None else None,
                "band_edges_m": list(DEPTH_BAND_EDGES_M),
                "envelope_radius_m": args.envelope_radius}
    if stop_target is not None:
        aux_info["stop_target"] = True
    if nav_cond_col is not None:
        aux_info["nav_cond"] = True
    if args.depth_source != DEFAULT_DEPTH_SOURCE:
        # 只在非缺省来源时加键：默认 file 的数据集 meta 逐字节不变。
        aux_info["depth_source"] = args.depth_source
    out_path, meta_bytes = write_dataset(args.out, episodes, total, args.size, dropped,
                                         split_scheme=split_scheme,
                                         collision_filter=collision_filter,
                                         allow_mixed=args.allow_mixed_geometry,
                                         aux_info=aux_info, cond=args.cond,
                                         vln_bearing_source=args.vln_bearing_source)
    apath = write_aux_sidecar(args.out, out_path, prev_index, prev_action, depth, grid,
                              args.envelope_radius, stop_target=stop_target, nav_cond_col=nav_cond_col)
    vln_rows = [{"episode_id": ep["episode_id"], "instruction": ep["vln_text"],
                 "sample_start": ep["sample_start"], "sample_count": ep["num_samples"]}
                for ep in episodes if ep.get("vln_text")]
    vln_ipath = os.path.join(args.out, "vln_instructions.jsonl")
    if vln_rows:
        with open(vln_ipath, "w", encoding="utf-8") as vf:
            for r in vln_rows:
                vf.write(json.dumps(r, ensure_ascii=False) + "\n")
    elif os.path.exists(vln_ipath):
        os.remove(vln_ipath)
    first = int((prev_index == np.arange(len(prev_index), dtype=np.uint32)).sum())
    print("wrote %s (prev chain: %d first/self frames; depth bands: %s)"
          % (apath, first, ("%dx%d grid, unknown %.1f%%%s" % (
              grid[0], grid[1], 100.0 * float((depth == AUX_UNKNOWN).mean()),
              ", source analytic" if args.depth_source == "analytic" else ""))
              if depth is not None else "none"))
    # 3DGS 数据集把 scene.json 放到 <out>/scene.json，自动评测/换机复现不必回找 episode。
    scene_paths = [os.path.join(ep["dir"], "scene.json") for ep in episodes
                   if ep.get("scene_json")]
    if scene_paths and len(scene_paths) == len(episodes) and all(
            os.path.isfile(p) for p in scene_paths):
        shas = set()
        for p in scene_paths:
            with open(p, "rb") as f:
                shas.add(hashlib.sha256(f.read()).hexdigest())
        if len(shas) == 1:
            with open(scene_paths[0], encoding="utf-8") as f:
                scene = json.load(f)
            for key in ("ply", "ply_path"):
                ply = scene.get(key)
                if isinstance(ply, str) and not os.path.isabs(ply):
                    scene[key] = os.path.abspath(
                        os.path.join(os.path.dirname(scene_paths[0]), ply))
            dst = os.path.join(args.out, "scene.json")
            with open(dst, "w", encoding="utf-8") as f:
                json.dump(scene, f, ensure_ascii=False, indent=2)
            print("wrote %s (3DGS scene)" % dst)
        else:
            print("警告: episodes 的 scene.json 不一致，未复制到数据集根目录",
                  file=sys.stderr)
    if rows:
        ipath = write_instructions(args.out, rows)
        print("wrote %s (%d instructions)" % (ipath, len(rows)))
    else:
        if os.path.exists(stale):
            os.remove(stale)
            print("removed stale %s（新数据集没有指令）" % stale)
    meta = json.loads(meta_bytes.decode("utf-8"))
    out_w, out_h = args.size
    aspect = meta["resize"]["aspect"]

    print("episodes: %d  samples: %d  scenes: %d"
          % (len(episodes), total, len(meta["scenes"])))
    print("splits: train=%d val=%d test=%d"
          % (meta["splits"]["train"], meta["splits"]["val"], meta["splits"]["test"]))
    print("split: policy=%s scheme=%s salt=%s"
          % (meta["split_policy"], meta["split_scheme"], meta["split_salt"]))
    for split in SPLITS:
        cc = meta["class_counts"][split]
        print("  %-5s %s" % (split, dict(zip(ACTION_NAMES, cc))))
    seen = total + dropped
    print("collision: dropped %d of %d steps (%.1f%%), kept %d"
          % (dropped, seen, 100.0 * dropped / seen if seen else 0.0, total))
    if args.drop_late_and_stall:
        print("timing: dropped %d steps (late=%d, stall=%d)"
              % (skip_stats.get("timing_dropped", 0),
                 skip_stats.get("late_dropped", 0),
                 skip_stats.get("stall_dropped", 0)))
    for ep in episodes:
        print("  episode_id=%s scene_id=%s split=%s steps=%d sample_start=%d"
              % (ep["episode_id"], ep["scene_id"], ep["split"],
                 ep["num_samples"], ep["sample_start"]))
    print("resize: bilinear %dx%d RGB -> %dx%d NCHW uint8 (aspect=%s)"
          % (episodes[0]["src_w"], episodes[0]["src_h"], out_w, out_h, aspect))
    print("wrote %s (%d bytes, meta %d bytes)"
          % (out_path, os.path.getsize(out_path), len(meta_bytes)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
