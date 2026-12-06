#!/usr/bin/env python3
"""3DGS 闭环评估所需的纯几何与统计汇总函数（旧 Gazebo 运行器已移除）。"""
import math
import statistics

import nav_cond

GOAL_MARGIN_M = 1.0
REACH_RADIUS = 1.5
WAYPOINT_RADIUS = 1.5
STABLE_SPEED_MPS = 0.05
METRIC_VERSION = "sim09.v2"
FRAME_GAP_FLAG_FACTOR = 1.2
ACTION_NAMES = ("SAFE_NEUTRAL", "FORWARD_SLOW", "YAW_LEFT", "YAW_RIGHT")


def check_eval_cond(requested, ckpt_cond, prev_dim, explicit=False):
    return nav_cond.check_student_cond(requested, ckpt_cond, prev_dim, explicit=explicit)


def percentile(xs, p):
    if not xs:
        return None
    ordered = sorted(xs)
    k = max(0, min(len(ordered) - 1, int(math.ceil(p / 100.0 * len(ordered))) - 1))
    return round(float(ordered[k]), 3)


def wilson_ci(successes, n, z=1.96):
    if not n:
        return None
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def trajectory_xy(oracle):
    return [
        (float(o["pose_gt"]["x"]), float(o["pose_gt"]["y"]))
        for o in oracle
        if isinstance(o, dict) and isinstance(o.get("pose_gt"), dict)
        and "x" in o["pose_gt"] and "y" in o["pose_gt"]
    ]


def path_length_m(points):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))


def shortcut_path(path, segment_free):
    if len(path) < 3:
        return list(path)
    out, i = [path[0]], 0
    while i < len(path) - 1:
        j = i + 1
        while j + 1 < len(path) and segment_free(path[i], path[j + 1]):
            j += 1
        out.append(path[j])
        i = j
    return out


def _crossing_t(a, b, goal_x=None, waypoint=None, radius=None):
    if isinstance(waypoint, dict) and radius is not None:
        cx, cy, r = float(waypoint["x"]), float(waypoint["y"]), float(radius)
        fx, fy = a[0] - cx, a[1] - cy
        if math.hypot(fx, fy) <= r:
            return 0.0
        dx, dy = b[0] - a[0], b[1] - a[1]
        qa, qb, qc = dx * dx + dy * dy, 2.0 * (fx * dx + fy * dy), fx * fx + fy * fy - r * r
        if qa <= 0.0:
            return None
        disc = qb * qb - 4.0 * qa * qc
        if disc < 0.0:
            return None
        t = (-qb - math.sqrt(disc)) / (2.0 * qa)
        return t if 0.0 <= t <= 1.0 else None
    if goal_x is None:
        return None
    gx = float(goal_x)
    if a[0] >= gx:
        return 0.0
    if b[0] < gx or b[0] == a[0]:
        return None
    return (gx - a[0]) / (b[0] - a[0])


def truncate_at_goal(points, goal_x=None, waypoint=None, radius=None):
    if len(points) < 2:
        return list(points)
    for i, (a, b) in enumerate(zip(points, points[1:])):
        t = _crossing_t(a, b, goal_x, waypoint, radius)
        if t is not None:
            out = list(points[: i + 1])
            if t > 0.0:
                out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
            return out
    return list(points)


def goal_path_length_m(traj, goal_x=None, waypoint=None, radius=None):
    if not traj:
        return None
    return path_length_m(truncate_at_goal(traj, goal_x, waypoint, radius))


def first_goal_step(oracle, goal_x=None, waypoint=None, radius=None):
    for i, o in enumerate(oracle):
        pg = o.get("pose_gt") if isinstance(o, dict) else None
        if not (isinstance(pg, dict) and pg.get("x") is not None):
            continue
        if waypoint is not None and pg.get("y") is not None:
            if math.hypot(float(pg["x"]) - waypoint["x"], float(pg["y"]) - waypoint["y"]) <= radius:
                return i + 1
            continue
        if goal_x is not None and float(pg["x"]) >= goal_x:
            return i + 1
    return None


def spl_of(success, path_m, shortest_m):
    if path_m is None or shortest_m is None:
        return None
    denom = max(float(path_m), float(shortest_m))
    if denom <= 0.0:
        return float(bool(success))
    return float(bool(success)) * float(shortest_m) / denom


def _src(a):
    return a.get("src") or ""


def summarize_episode(actions, oracle, goal_x, waypoint=None, waypoint_radius=WAYPOINT_RADIUS,
                      stop_radius=None, goal_radius=None, timed_out=False, coast_window_s=None,
                      shortest_path_m=None, corridor_half_width=None, hold=None):
    goal_radius_stop = float(stop_radius) if stop_radius is not None else None
    metric_version = METRIC_VERSION if coast_window_s is None else f"{METRIC_VERSION}.coast{coast_window_s:g}s"
    if not actions:
        return {
            "steps": 0, "collision": False, "stuck": False, "false_forward": False,
            "success": False, "stop_success": False, "max_x": None,
            "waypoint_min_dist": None, "final_waypoint_dist": None, "stopped": False,
            "infer_ms": [], "reach_ever": False, "final_in_radius": False,
            "stop_action_issued": False, "collision_free": True, "stuck_free": True,
            "task_success": False, "stable_termination": None, "timed_out": bool(timed_out),
            "metric_version": metric_version, "y_max_m": None, "corridor_violation": False,
            "goal_radius_reach": REACH_RADIUS, "goal_radius_stop": goal_radius_stop,
            "path_length_m": None, "shortest_path_m": shortest_path_m, "spl": None, "steps_to_goal": None,
        }
    collision = any(bool(a.get("collision")) and _src(a) != "stuck" for a in actions)
    stuck = any(bool(a.get("collision")) and "stuck" in _src(a) for a in actions)
    false_forward = any(
        bool(a.get("collision")) and _src(a) != "stuck" and int(a.get("action_executed", -1)) == 1
        for a in actions
    )
    final_speed = oracle[-1].get("speed_mps") if oracle and isinstance(oracle[-1], dict) else None
    stable_termination = bool(float(final_speed) < STABLE_SPEED_MPS) if final_speed is not None else None
    xs = [float(o["pose_gt"]["x"]) for o in oracle if isinstance(o.get("pose_gt"), dict) and "x" in o["pose_gt"]]
    ys = [abs(float(o["pose_gt"]["y"])) for o in oracle if isinstance(o.get("pose_gt"), dict) and "y" in o["pose_gt"]]
    max_x, y_max = (max(xs) if xs else None), (max(ys) if ys else None)
    corridor_violation = bool(corridor_half_width is not None and y_max is not None and y_max > float(corridor_half_width))
    wp_min = wp_final = nearest_i = None
    if isinstance(waypoint, dict):
        ds = [
            (i, math.hypot(o["pose_gt"]["x"] - waypoint["x"], o["pose_gt"]["y"] - waypoint["y"]))
            for i, o in enumerate(oracle)
            if isinstance(o.get("pose_gt"), dict) and "x" in o["pose_gt"] and "y" in o["pose_gt"]
        ]
        if ds:
            nearest_i, wp_min = min(ds, key=lambda pair: pair[1])
            wp_final = ds[-1][1]
    stopped = int(actions[-1].get("action_executed", -1)) == 0
    stop_action_issued = bool(
        nearest_i is not None and any(
            int(a.get("action_executed", -1)) == 0 for a in actions[max(0, nearest_i - 2) : nearest_i + 3]
        )
    )
    radius = REACH_RADIUS if goal_radius is None else float(goal_radius)
    if stop_radius is not None:
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("goal_radius 必须有限且为正")
        success = bool(not collision and wp_min is not None and wp_min <= radius)
        stop_success = bool(not collision and wp_final is not None and wp_final <= radius)
    else:
        reached = wp_min is None or wp_min <= waypoint_radius
        success = bool(not collision and max_x is not None and max_x >= goal_x and reached and not corridor_violation)
        stop_success = success
    collision_free = not collision
    reach_ever = bool(collision_free and wp_min is not None and wp_min <= REACH_RADIUS)
    final_in_radius = bool(collision_free and wp_final is not None and goal_radius_stop is not None and wp_final <= goal_radius_stop)
    task_success = bool(reach_ever and final_in_radius and stop_action_issued and collision_free and not timed_out)
    goal_region = {
        "goal_x": goal_x,
        "waypoint": waypoint if stop_radius is not None else None,
        "radius": radius if stop_radius is not None else None,
    }
    p_i = goal_path_length_m(trajectory_xy(oracle), **goal_region)
    infer = [float(a["infer_ms"]) for a in actions if a.get("infer_ms") is not None]
    return {
        "steps": len(actions), "collision": collision, "stuck": stuck, "false_forward": false_forward,
        "success": success, "stop_success": stop_success, "max_x": max_x,
        "waypoint_min_dist": wp_min, "final_waypoint_dist": wp_final, "stopped": stopped,
        "infer_ms": infer, "reach_ever": reach_ever, "final_in_radius": final_in_radius,
        "stop_action_issued": stop_action_issued, "collision_free": collision_free, "stuck_free": not stuck,
        "task_success": task_success, "stable_termination": stable_termination, "timed_out": bool(timed_out),
        "metric_version": metric_version, "y_max_m": y_max, "corridor_violation": corridor_violation,
        "goal_radius_reach": REACH_RADIUS, "goal_radius_stop": goal_radius_stop,
        "path_length_m": p_i, "shortest_path_m": shortest_path_m, "spl": spl_of(success, p_i, shortest_path_m),
        "steps_to_goal": first_goal_step(oracle, **goal_region),
    }


def aggregate(episodes, requested=None, attempted=None, failed_count=0, skipped_count=0):
    done = [e for e in episodes if e.get("steps", 0) > 0]
    n = len(done)
    attempted = n if attempted is None else attempted
    infer_all = [ms for e in done for ms in e["infer_ms"]]
    infer_warm = [ms for e in done for ms in e["infer_ms"][1:]]
    dist = {name: 0 for name in ACTION_NAMES}
    for e in done:
        for k, v in e.get("actions", {}).items():
            if 0 <= k < len(ACTION_NAMES):
                dist[ACTION_NAMES[k]] += v

    def rate(key):
        return (sum(1 for e in done if e.get(key)) / n) if n else None

    successes = sum(1 for e in done if e.get("success"))
    spls = [float(e["spl"]) for e in done if e.get("spl") is not None]
    return {
        "episodes_done": n,
        "success_rate": rate("success"),
        "corridor_violations": sum(1 for e in done if e.get("corridor_violation")),
        "spl": (sum(spls) / len(spls)) if spls else None,
        "spl_n": len(spls),
        "requested_spl": (sum(spls) / requested) if requested and spls and len(spls) == n else None,
        "requested_success_rate": (successes / requested) if requested else None,
        "completion_rate": (n / attempted) if attempted else None,
        "execution_rate": (n / requested) if requested else None,
        "failed_count": failed_count,
        "skipped_count": skipped_count,
        "unique_gids": len({e["geometry_gid"] for e in done if e.get("geometry_gid") is not None}),
        "wilson_ci": {"success": wilson_ci(successes, n), "requested": wilson_ci(successes, requested) if requested else None},
        "stop_success_rate": rate("stop_success"),
        "reach_ever_rate": rate("reach_ever"),
        "final_in_radius_rate": rate("final_in_radius"),
        "stop_action_issued_rate": rate("stop_action_issued"),
        "task_success_rate": rate("task_success"),
        "collision_free_rate": rate("collision_free"),
        "stuck_free_rate": rate("stuck_free"),
        "stable_termination_rate": (
            sum(1 for e in done if e.get("stable_termination")) / sum(1 for e in done if e.get("stable_termination") is not None)
            if any(e.get("stable_termination") is not None for e in done) else None
        ),
        "collision_rate": rate("collision"),
        "stuck_rate": rate("stuck"),
        "false_forward_rate": rate("false_forward"),
        "inference_ms": {
            "p50": percentile(infer_warm, 50), "p95": percentile(infer_warm, 95), "n_warm": len(infer_warm),
            "cold_first_ms": [round(e["infer_ms"][0], 3) for e in done if e["infer_ms"]],
            "p50_all": percentile(infer_all, 50), "p95_all": percentile(infer_all, 95),
        },
        "action_distribution": dist,
    }
