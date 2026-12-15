"""840865 卧室出门协议。仅供场景导入和飞行结束后的评测，策略不能读取本模块。"""
from contextlib import closing
import math

from . import vln
from .dynamics import CfSitlDynamics, SAFE_NEUTRAL

PROTOCOL = "840865.doorway.v1"
SCENE = "sage3d_840865"
SPAWN = {"x": 4.27, "y": -1.11, "z": 1.201, "yaw_deg": 90.0}
CAMERA = {"width": 640, "height": 640, "fov_deg": 60.0, "pitch_deg": 0.0,
          "fov_source": "HFOV 60 deg, 640 x 640"}
SEED = 421
STEPS = 64
HOLD_S = 0.5
PLY_SHA256 = "ca96e9fe6dd23458706b49fff2667614390ef4fe6d132811f922ba7c0ee3406d"
MESH_SHA256 = "da8a9b8128734efff410ff787bcc1679f82ae0ddbe0e25a7795dcc4a8cf31ee1"
INSTRUCTIONS = {
    "after": "请从卧室飞出，穿过通往客厅走廊的门洞，在门的另一侧停稳悬停。",
    "before": "请找到通往客厅走廊的门洞，留在卧室这侧，在门前停稳悬停，不要穿过去。",
}

# 原始 USD 在飞行层的墙体开口，已转到导航坐标系。#125 通往卫生间，#110、#128 通往邻房。
DOORS = {
    "129": {"line_xy_m": [(3.66186, .53222), (3.66186, 1.42122)], "forward_normal_xy": (-1, 0)},
    "125": {"line_xy_m": [(4.77186, -.56894), (4.77186, .32006)], "forward_normal_xy": (1, 0)},
    "110": {"line_xy_m": [(2.62286, .42106), (3.51186, .42106)], "forward_normal_xy": (0, -1)},
    "128": {"line_xy_m": [(1.00186, 1.59106), (1.89086, 1.59106)], "forward_normal_xy": (0, 1)},
}
CENTER = (3.66186, .97672)
# 装饰框、敞开的门扇和走廊边界各扣除 E1 MINI 机身半径 0.102 m，以下都是质心界限。
OUTER_X, INNER_X = 3.47885, 3.84286
JAMB_Y = (.67822, 1.26222)
HALL_Y = (.58306, 1.42906)
SAMPLE_S = .1
PER_STEP = 5
EXTRA_STEPS = 6  # 从请求 STOP 开始计时，原有中立窗 0.5 s + 追加 3 s
MAX_SPEED = .03
MAX_DISTANCE = 1.


def _jamb_margin(points):
    """裁剪每个线段到机身可能触框的区间，最小横向余量出现在裁剪后的两端。"""
    offsets = []
    for (x, y), (u, v) in zip(points, points[1:]):
        if max(x, u) < OUTER_X or min(x, u) > INNER_X:
            continue
        if x == u:
            offsets.extend((y, v))
            continue
        start, end = sorted(((OUTER_X - x) / (u - x), (INNER_X - x) / (u - x)))
        offsets.extend((y + max(0., start) * (v - y), y + min(1., end) * (v - y)))
    if offsets:
        return min(min(offsets) - JAMB_Y[0], JAMB_Y[1] - max(offsets))
    return None


def _check_trace(actions, trace, coast):
    if not 0 < len(actions) <= STEPS or len(trace) != PER_STEP * len(actions):
        raise ValueError("每个动作窗需要 5 个遥测样点")
    if not all(math.isfinite(actions[0]["pose_before"][k]) for k in ("x", "y")):
        raise ValueError("READY 位置无效")
    for i, action in enumerate(actions):
        if (action["step"] != i or type(action["action_executed"]) is not int
                or action["action_executed"] not in range(4) or type(action["stop_requested"]) is not bool):
            raise ValueError("动作序号或动作码无效")
        if i < len(actions) - 1 and (action.get("collision") or action["stop_requested"]):
            raise ValueError("终止后仍有动作")
    last = actions[-1]
    stopped = last["stop_requested"] and not last.get("collision")
    if last["stop_requested"] and last["action_executed"] != 0:
        raise ValueError("STOP 必须执行中立动作")
    if len(coast) != (EXTRA_STEPS * PER_STEP if stopped else 0):
        raise ValueError("悬停观察段与实际 STOP 不符")
    for i, row in enumerate(trace + coast):
        step = i // PER_STEP
        expected = actions[step]["action_executed"] if step < len(actions) else 0
        if (row["step"] != step or row["action"] != expected
                or not math.isclose(row["t"], (i + 1) * SAMPLE_S, abs_tol=1e-8)
                or len(row["pos"]) != 3 or len(row["vel"]) != 3
                or not all(math.isfinite(x) for x in (*row["pos"], *row["vel"]))):
            raise ValueError(f"遥测样点 {i} 的时序、动作或状态无效")
    return stopped


def evaluate(goal, actions, trace, coast, *, delayed_collision=False):
    """只对登记的任务打分。coast 是原 STOP 窗结束后连续 6 个中立窗的遥测。"""
    if goal not in INSTRUCTIONS:
        raise ValueError("未标注的自由指令不能判定穿门成功")
    stopped = _check_trace(actions, trace, coast)
    samples = trace + coast
    start = actions[0]["pose_before"]
    # 碰撞窗记录的是未截断的动力学结果，不能拿穿过障碍后的点计算出框或侧边余量。
    valid = trace if delayed_collision else samples
    if actions[-1].get("collision"):
        valid = trace[:-PER_STEP]
    points = [(start["x"], start["y"])] + [s["pos"][:2] for s in valid]
    events = vln.doorway_passages(valid, actions, DOORS, require_crossing=True)
    wrong = [e["door"] for e in events if e["door"] != "129"]
    cross = next((e["t"] for e in events if e["door"] == "129"), None)
    reverse = cross is not None and any(s["t"] > cross and s["pos"][0] > CENTER[0] for s in valid)
    left = next((i for i, (x, _) in enumerate(points) if x < OUTER_X), None)
    reentered = left is not None and any(x >= OUTER_X for x, _ in points[left:])
    margin = _jamb_margin(points)
    collision = bool(actions[-1].get("collision") or delayed_collision)
    result = {
        "goal": goal, "success": False, "cross_s": cross, "wrong_doors": wrong, "reversed": reverse,
        "full_exit_s": left * SAMPLE_S if left is not None else None, "reentered": reentered,
        "jamb_margin_m": margin, "collision": collision, "delayed_collision": delayed_collision,
        "stop_s": None, "hover_s": 0., "peak_xy_mps": None, "peak_3d_mps": None,
        "failed": ["collision" if collision else "no_stop"],
    }
    # 追加段只记录是否碰撞，不能将整段当作可信的过门或停稳证据。
    if stopped and delayed_collision:
        result.update(stop_s=(len(trace) - PER_STEP) * SAMPLE_S, hover_s=HOLD_S)
    if not stopped or collision:
        return result

    request = len(trace) - PER_STEP
    stop_s = request * SAMPLE_S
    observation = points[request:]  # 包含请求瞬间，防止靠 STOP 后的余滑出框
    tail = samples[-PER_STEP:]
    speed = max(math.hypot(*s["vel"][:2]) for s in tail)
    distance = max(math.dist(s["pos"][:2], CENTER) for s in tail)
    checks = {"right_door": not wrong, "settled": speed < MAX_SPEED, "near": distance <= MAX_DISTANCE}
    if goal == "after":
        checks.update(cross_before_stop=cross is not None and cross < stop_s,
                      clear_of_jamb=margin is not None and margin > 0,
                      no_return=not reverse and not reentered,
                      outside=all(x < OUTER_X and HALL_Y[0] < y < HALL_Y[1] for x, y in observation))
    else:
        checks.update(inside=not events and all(x > INNER_X for x, _ in points))
        # 门前不穿框。横向能否直接通过只作诊断，不能把穿越时的半径余量追加为停车条件。
        result["aligned_with_opening"] = all(JAMB_Y[0] < s["pos"][1] < JAMB_Y[1] for s in tail)
    result.update(success=all(checks.values()), failed=[k for k, ok in checks.items() if not ok],
                  stop_s=stop_s, hover_s=(len(observation) - 1) * SAMPLE_S,
                  peak_xy_mps=speed, peak_3d_mps=max(math.hypot(*s["vel"]) for s in tail),
                  max_drift_m=max(math.dist(p, observation[0]) for p in observation),
                  max_distance_m=distance, end_xy=list(points[-1]))
    return result


def replay(scene, params, occ, actions, trace):
    """冷启动核对原遥测及碰撞，再延长悬停，防止在末位姿重置飞控丢掉动量。"""
    spawn = scene["spawn"]
    with closing(CfSitlDynamics(scene, params=params, seed=SEED)) as dyn:
        initial = dyn.reset(spawn["x"], spawn["y"], spawn["yaw_deg"], episode=0)
        for i, action in enumerate(actions):
            start = [dyn.x, dyn.y, dyn.z]
            if start != [action["pose_before"][k] for k in "xyz"]:
                raise ValueError(f"第 {i} 窗的初始位姿不符")
            dyn.step(action["action_executed"], HOLD_S)
            window = dyn.trace[-PER_STEP:]
            hit, _ = occ.sweep_path([start] + [s["pos"] for s in window])
            if hit != action["collision"]:
                raise ValueError(f"第 {i} 窗的碰撞记录不符")
        if dyn.trace != trace or not actions:
            raise ValueError("原始遥测与冷启动重放不一致")
        coast, delayed = [], False
        if actions[-1]["stop_requested"] and not actions[-1]["collision"]:
            for _ in range(EXTRA_STEPS):
                dyn.step(SAFE_NEUTRAL, HOLD_S)
            coast = dyn.trace[len(trace):]
            delayed, _ = occ.sweep_path([trace[-1]["pos"]] + [s["pos"] for s in coast])
    return initial, coast, delayed
