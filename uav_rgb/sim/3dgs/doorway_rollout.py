"""门洞自采的环境端。仅在飞行结束后复演 STOP，真值和分支结果不得传给策略。"""
from contextlib import closing
import math

from . import doorway as door, dynamics, run_doorway as run
from .collect_3dgs import ANOMALY_BACK_VX, ANOMALY_BACK_WINDOWS

SCENE_SHA256 = "7daff296195651071ebd82113dce223e0de057d1827f96e1960329f1cf770f61"
FIRMWARE_SHA256 = "e79f9fc656c0781597e53a7a8e866c6b1eb4ff117ac3eac9ff43c276bac08728"
TAKEOFF_TICKS = 6090  # 固定固件、起飞高度、seed 和 episode，每次复位再核对。
SUCCESS = {"after": "A", "before": "B"}
world = occ = params = None


def load(scene_file):
    """主进程和每个物理工作进程独立校验，不继承渲染器或飞控进程。"""
    global world, occ, params
    scene, identity = run.load_apartment(scene_file)
    if (identity["geometry_gid"] != "c8e12ade08798e73" or identity["split"] != "train"
            or identity["scene_json_sha256"] != SCENE_SHA256):
        raise ValueError("门洞训练场景与登记不符")
    if run.collect._sha256(dynamics.CF_SITL_PROC) != FIRMWARE_SHA256:
        raise ValueError("CF-SITL 固件摘要与登记不符")
    config = dynamics.CfSitlParams.from_json()
    if config.profile() != "cf_sitl_v1:1bc8fedf:lib31":
        raise ValueError("CF-SITL 参数与登记不符")
    grid = run.collision.from_scene(scene, collision_model="v2")
    if grid.source != "mesh" or grid.n_occupied != 11494:
        raise ValueError("门洞碰撞网格与登记不符")
    world, occ, params = scene, grid, config
    return world


def cost(windows):
    """一次冷启动及其全部动作窗的 1 ms 物理步数，包含传入的 STOP 和余滑窗。"""
    if type(windows) is not int or not 0 <= windows <= door.STEPS + door.EXTRA_STEPS:
        raise ValueError("物理窗数越界")
    return TAKEOFF_TICKS + windows * round(door.HOLD_S / dynamics.SITL_DT_S)


class Flight:
    def __init__(self, spawn):
        if world is None:
            raise RuntimeError("请先加载门洞场景")
        if (not all(math.isfinite(spawn[k]) for k in ("x", "y", "z", "yaw_deg"))
                or spawn["z"] != door.SPAWN["z"] or not occ.spawn_ok(spawn["x"], spawn["y"], spawn["z"])):
            raise ValueError("起飞位置或朝向无效")
        self.spawn = dict(spawn)
        self.actions = []
        self.back_streak = 0
        self.dyn = door.CfSitlDynamics(dict(world, spawn=self.spawn), params=params, seed=door.SEED)
        try:
            self.initial = self.dyn.reset(spawn["x"], spawn["y"], spawn["yaw_deg"], episode=0)
            if not math.isclose(self.dyn.takeoff_s, TAKEOFF_TICKS * dynamics.SITL_DT_S, abs_tol=1e-8):
                raise RuntimeError("起飞步数与固定预算不符")
        except BaseException:
            self.dyn.close()
            raise

    def step(self, command, stop=False):
        if type(command) is not int or command not in range(4) or type(stop) is not bool:
            raise ValueError("动作或 STOP 标记无效")
        if stop and command != door.SAFE_NEUTRAL:
            raise ValueError("STOP 必须执行中立动作")
        k = len(self.actions)
        if k >= door.STEPS or k and (self.actions[-1]["collision"] or self.actions[-1]["stop_requested"]):
            raise ValueError("终止后不能继续执行动作")
        start = [self.dyn.x, self.dyn.y, self.dyn.z]
        state = self.dyn.step(command, door.HOLD_S)
        # 与原采集器一致，按窗末航向投影，转弯后的横向惯性不算倒飞。
        forward = state["vx"] * math.cos(state["yaw"]) + state["vy"] * math.sin(state["yaw"])
        backward = command == dynamics.FORWARD_SLOW and forward < -ANOMALY_BACK_VX
        self.back_streak = self.back_streak + 1 if backward else 0
        if self.back_streak >= ANOMALY_BACK_WINDOWS:
            raise RuntimeError(f"物理异常，前进指令下连续倒飞 {self.back_streak} 窗，step={k}")
        points = self.dyn.trace[k * door.PER_STEP:]
        if len(points) != door.PER_STEP or any(p["step"] != k or p["action"] != command for p in points):
            raise RuntimeError("采样动作与飞控实执不一致")
        hit, _ = occ.sweep_path([start] + [p["pos"] for p in points])
        self.actions.append(dict(pose_before=dict(zip("xyz", start)), step=k, action_executed=command,
                                 stop_requested=stop, collision=bool(hit)))
        return bool(hit)

    def snapshot(self):
        return self.spawn, self.initial, self.actions.copy(), self.dyn.trace.copy()

    def close(self):
        self.dyn.close()
        if self.dyn.proc.returncode != 0:
            raise RuntimeError(f"CF-SITL 异常退出，返回码 {self.dyn.proc.returncode}")


def _stop_at(snapshot, k, goal=None):
    spawn, initial, actions, trace = snapshot
    with closing(Flight(spawn)) as flight:
        dyn = flight.dyn
        flight.actions = actions[:k]
        for action in flight.actions:
            dyn.step(action["action_executed"], door.HOLD_S)
        if flight.initial != initial or dyn.trace != trace[:k * door.PER_STEP]:
            raise RuntimeError("冷启动复演与主轨迹前缀不符")
        hit = flight.step(door.SAFE_NEUTRAL, stop=True)
        if flight.actions[-1]["pose_before"] != actions[k]["pose_before"]:
            raise RuntimeError("STOP 起点与主轨迹不符")
        stopped = dyn.trace.copy()
        for _ in range(0 if hit else door.EXTRA_STEPS):
            dyn.step(door.SAFE_NEUTRAL, door.HOLD_S)
        coast = dyn.trace[len(stopped):]
    late = bool(coast and occ.sweep_path([stopped[-1]["pos"]] + [s["pos"] for s in coast])[0])
    ticks = cost(k + 1 + len(coast) // door.PER_STEP)
    goals = SUCCESS if goal is None else (goal,)
    passed = [SUCCESS[g] for g in goals
              if door.evaluate(g, flight.actions, stopped, coast, delayed_collision=late)["success"]]
    if len(passed) > 1:
        raise RuntimeError("同一 STOP 不得在门的两侧同时成功")
    if hit or late:
        return ("C" if hit else "L"), ticks
    return (passed[0] if passed else "-"), ticks


def branches(snapshot, goal=None):
    """枚举首碰前各次 STOP，含首碰窗。圈外只评来源句。步数含主轨迹。"""
    _, _, actions, trace = snapshot
    if goal is not None and goal not in SUCCESS:
        raise ValueError("未知的门洞目标")
    if any(a["stop_requested"] for a in actions):
        raise ValueError("枚举的运动主轨迹不能含 STOP")
    door._check_trace(actions, trace, [])
    results = [_stop_at(snapshot, k, goal) for k in range(len(actions))]
    return "".join(status for status, _ in results), cost(len(actions)) + sum(ticks for _, ticks in results)


def greedy(snapshot, goal):
    """只核验实飞的一句。返回原评分和额外复演步数，主轨迹由调用方另计。"""
    spawn, initial, actions, trace = snapshot
    ready, coast, late = door.replay(dict(world, spawn=spawn), params, occ, actions, trace)
    if ready != initial:
        raise RuntimeError("冷启动复演的 READY 与主轨迹不符")
    result = door.evaluate(goal, actions, trace, coast, delayed_collision=bool(late))
    return result, cost(len(actions) + len(coast) // door.PER_STEP)
