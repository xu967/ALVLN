"""离线还原门洞请求与观察段。只有原登记、录像、冷复演和独立评分一致才显示成绩。"""
import hashlib
import json
import math
from pathlib import Path

from . import doorway, run_doorway as run

EXECUTORS = ("doorway_rgb", "doorway_student")


def applies(man):
    return (man.get("executed_by") in EXECUTORS or man.get("teacher") in EXECUTORS
            or (man.get("vln") or {}).get("protocol") == doorway.PROTOCOL)


def has_recording(folder):
    """清单丢失时也不能把门洞录像按普通任务打分。"""
    path = Path(folder)
    if (path / "coast.jsonl").is_file():
        return True
    if path.name not in (*doorway.INSTRUCTIONS, "manual"):
        return False
    for name in ("requests.json", "vln_eval.json"):
        source = path.parent / name
        if not source.is_file():
            continue
        data = json.loads(source.read_bytes())
        if isinstance(data, dict) and data.get("protocol") == doorway.PROTOCOL:
            return True
    return False


def requires_verification(folder, man):
    # 旧版正式录像与开发批次共用 doorway_rgb，只有正式回合直接放在登记文件旁。
    path = Path(folder)
    return ("protocol" in (man.get("vln") or {}) or path.name in (*doorway.INSTRUCTIONS, "manual")
            or (path.parent / "requests.json").exists() or (path.parent / "vln_eval.json").exists())


def check_renderer(man, renderer):
    if man["renderer"]["backend"] != "gsplat" or renderer.backend != "gsplat":
        raise ValueError("门洞录像必须使用真实 3DGS 渲染器")
    if any(getattr(renderer, k) != doorway.CAMERA[k] for k in ("width", "height", "fov_deg")):
        raise ValueError("门洞回放镜头与原镜头不符")


def check_capture(i, action, bgr):
    expected = round(i * doorway.HOLD_S * 1e9)
    times = [action.get(k) for k in ("timestamp_ns", "rgb_ts", "pose_ts")]
    if (any(type(t) is not int or t != expected for t in times) or action.get("rgb_ok") is not True
            or action.get("frame") != f"rgb_{i:05d}.png" or bgr is None
            or bgr.shape != (doorway.CAMERA["height"], doorway.CAMERA["width"], 3)
            or hashlib.sha256(bgr[:, :, ::-1].tobytes()).hexdigest() != action.get("rgb_sha256")):
        raise ValueError(f"第 {i} 窗决策 RGB 缺失、时序或摘要不符")


def _request(folder, man, scene_sha):
    requests, report = [json.loads((folder.parent / name).read_bytes())
                        for name in ("requests.json", "vln_eval.json")]
    for data in (requests, report):
        if (data["protocol"] != doorway.PROTOCOL or data["seed"] != doorway.SEED
                or data["n_requested"] != len(data["episodes"])):
            raise ValueError("门洞协议、种子或请求数量不符")
    if report["scene_sha256"] != scene_sha or report["mesh_sha256"] != doorway.MESH_SHA256:
        raise ValueError("门洞报告与回放场景不符")
    original = [(r["goal"], r["instruction"]) for r in requests["episodes"]]
    results = [(r["goal"], r["instruction"]) for r in report["episodes"]]
    if original != results or len({g for g, _ in original}) != len(original):
        raise ValueError("门洞登记与结果不一一对应")
    rows = [r for r in report["episodes"] if r.get("dir") == folder.name]
    if len(rows) != 1 or rows[0].get("error"):
        raise ValueError("找不到唯一的有效门洞回合")
    row = rows[0]
    goal, text = row["goal"], row["instruction"]
    task = man.get("vln")
    if not isinstance(task, dict):
        raise ValueError("门洞录像缺少语言任务")
    if (folder.name != (goal or "manual") or text != task["text"] or text != task["supplied_text"]
            or not text.strip() or task["blind_rgb"] or task.get("protocol", doorway.PROTOCOL) != doorway.PROTOCOL):
        raise ValueError("门洞目录、指令或输入模式不符")
    if goal is not None and doorway.INSTRUCTIONS.get(goal) != text:
        raise ValueError("指令与登记门侧不符")
    modern = "protocol" in task
    if man["executed_by"] == "doorway_student" and not modern:
        raise ValueError("门洞学生没有免摘要的旧版录像协议")
    expected_manual = goal is None or not modern
    if modern != ("recording_sha256" in row) or task["manual_demo"] is not expected_manual:
        raise ValueError("门洞录像协议标记、摘要或自由指令标志不符")
    if "rejection" in row or (modern and row.get("controller") != man["executed_by"]):
        raise ValueError("门洞录像的执行者与授权报告不符")
    if man["executed_by"] == "doorway_student" and (row.get("authorization") != "move" or "intent" in row):
        raise ValueError("学生录像须有移动授权，不能指定门侧")
    if modern and row["recording_sha256"] != run.recording_hashes(folder):
        raise ValueError("门洞录像文件摘要不符")
    return row


def _check_manifest(man, scene_sha, params):
    source, camera = man["scene"], man["camera"]
    if (source["scene_json_sha256"] != scene_sha or source["ply_sha256"] != doorway.PLY_SHA256
            or source["name"] != doorway.SCENE or source["spawn"] != doorway.SPAWN):
        raise ValueError("仅支持登记的 840865 主位门洞回放")
    expected = dict(seed=doorway.SEED, episode_id=0, hold_s=doorway.HOLD_S,
                    split_policy="diag-vln-eval", dynamics_backend="cf_sitl", collision_model="v2")
    if man.get("executed_by") not in EXECUTORS or any(man.get(k) != v for k, v in expected.items()):
        raise ValueError("门洞运行条件与登记不符")
    if (man.get("teacher") != man["executed_by"] or man.get("planner") is not None
            or man.get("beta") != 0 or man.get("dagger_round") != 0 or man.get("n_expert_executed")):
        raise ValueError("门洞回放的控制器身份或教师介入记录不符")
    checks = ("camera_verified", "physics_verified", "episode_executed")
    if man.get("error") or man.get("dynamics_anomaly") or not all(man["validity"].get(k) is True for k in checks):
        raise ValueError("门洞相机、动作或动力学校验失败")
    if (camera["mount"] != params.camera_mount or camera["mount"] != man["dynamics_params"]["camera_mount"]
            or camera["level_horizon"]
            or any(camera[k] != doorway.CAMERA[k] for k in ("width", "height", "fov_deg"))):
        raise ValueError("门洞镜头参数与登记不符")


def check_flight(man, actions, trace, coast):
    """录像和四格共用一次终止检查。滑行迟碰不改写采集时的 STOP。"""
    stopped = doorway._check_trace(actions, trace, coast)
    if any(type(a.get("collision")) is not bool for a in actions):
        raise ValueError("门洞动作缺少有效的碰撞标志")
    hit = actions[-1]["collision"]
    if not (hit or stopped) and len(actions) != doorway.STEPS:
        raise ValueError("门洞未 STOP 也未碰撞，动作窗不足登记预算")
    reason = "agent_stop" if stopped else "budget_exhausted"
    if hit:
        reason = "collision"
    flags = dict(stopped_by_agent=stopped, completed=not hit, stopped_on_collision=hit,
                 truncated_on_collision=False, stop_on_request=True)
    if (any(man.get(k) is not v for k, v in flags.items()) or man.get("terminal_reason") != reason
            or man.get("num_steps") != len(actions) or man.get("requested_steps") != doorway.STEPS):
        raise ValueError("门洞终止标志、步数或动作预算与实际执行不符")
    return stopped


def _caption(row, actions, trace, coast, delayed):
    goal = row["goal"]
    collision = delayed or actions[-1]["collision"]
    if goal is None:
        if row["success"] is not None:
            raise ValueError("自由指令不能登记为成功或失败")
        state = "AGENT STOP" if row["stopped"] else "NO STOP"
        return ("COLLISION" if collision else state) + " | UNSCORED MANUAL DEMO"
    score = doorway.evaluate(goal, actions, trace, coast, delayed_collision=delayed)
    if any(k not in row or row[k] != value for k, value in score.items()):
        raise ValueError("门洞评分与实际轨迹不符")
    if collision:
        return "COLLISION | " + ("AFTER STOP" if delayed else "IN FLIGHT")
    if score["success"]:
        return f"SUCCESS | {goal.upper()} | {score['hover_s']:.1f}s observed"
    return "FAILED | " + ", ".join(score["failed"])


def _check_rule(row, actions, *, modern):
    if row.get("intent") not in ("before", "after", "stay") or "authorization" in row:
        raise ValueError("门洞执行意图或授权记录不符")
    for action in actions:
        if action.get("intent") != row["intent"]:
            raise ValueError("门洞执行意图不符")
        proposed = action.get("action_proposed", None if modern else action["action_executed"])
        if type(proposed) is not int or proposed != action["action_executed"]:
            raise ValueError("门洞控制器提议与执行动作不一致")
        if modern and (action.get("door_phase") in ("stay", "stop")) != action["stop_requested"]:
            raise ValueError("门洞控制器阶段与停止记录不符")


def _check_decisions(man, row, actions):
    foreign = ("action_expert", "stop_expert", "action_intervention", "stop_source")
    if any(a.get(k) is not None for a in actions for k in foreign):
        raise ValueError("门洞自主飞行不能混入教师标签或其他策略的干预")
    if man["executed_by"] == "doorway_rgb":
        return _check_rule(row, actions, modern="protocol" in man["vln"])
    previous = 4  # PREV_ACTION_NONE。离线回放无需导入训练框架。
    for action in actions:
        if "intent" in action or "door_phase" in action:
            raise ValueError("学生动作不能包含规则控制器的意图或阶段")
        proposed, prob = action.get("action_proposed"), action.get("stop_prob")
        scores = action.get("action_logits")
        if (not isinstance(scores, list) or len(scores) != 4
                or any(type(s) not in (int, float) or not math.isfinite(s) for s in scores)):
            raise ValueError("学生动作分数无效")
        if (type(action.get("previous")) is not int or action["previous"] != previous
                or type(proposed) is not int or proposed != scores.index(max(scores))
                or type(prob) not in (float, int) or not 0 <= prob <= 1):
            raise ValueError("学生的动作历史、动作提议或停止概率无效")
        stop = prob >= .5
        if action["stop_requested"] != stop or action["action_executed"] != (0 if stop else proposed):
            raise ValueError("学生提议、STOP 和执行动作不一致")
        previous = action["action_executed"]


def _frames(ready, trace, coast):
    # 日志的 step 是刚执行完的窗口，展示时刻应标记即将执行的动作。
    return [dict(state, step=i // doorway.PER_STEP) for i, state in enumerate([ready, *trace, *coast])]


def freeze_lines(lines, frames, observed):
    result = [lines[0], "FREEZE | " + lines[1], *lines[2:]]
    if observed:
        tail = frames[-doorway.PER_STEP:]
        peak = max(math.hypot(*row["vel"][:2]) for row in tail)
        # 即使五位小数仍可能跨过阈值。用原始峰值判断，仅说明速度这一项。
        speed = "PASS" if peak < doorway.MAX_SPEED else "FAIL"
        result[-1] = f"last {doorway.HOLD_S:.1f}s peak XY {peak:.5f} m/s | speed {speed}"
    return result


def preview_frames(occ, man, actions, trace, coast):
    """开发批次没有正式登记。仅还原已记录的动作与余滑，不从目录名推断目标。"""
    doorway._check_trace(actions, trace, coast)
    start = [actions[0]["pose_before"][k] for k in "xyz"]
    ready = dict(t=0., pos=start, quat=man["initial_body_quat_wxyz"], vel=None)
    frames = _frames(ready, trace, coast)
    hit = None
    if occ.raw.size:
        hit, _ = run.first_contact(occ, [s["pos"] for s in frames])
    return frames, hit


def verified_frames(folder, scene, occ, man, actions, trace):
    """返回含 READY 的回放帧、首碰区间右端下标、核验后的字幕和登记目标。"""
    folder = Path(folder)
    apartment, identity = run.load_apartment(scene["path"])
    params = run.CfSitlParams.from_json()
    try:
        _check_manifest(man, identity["scene_json_sha256"], params)
        row = _request(folder, man, identity["scene_json_sha256"])
        coast = [json.loads(line) for line in (folder / "coast.jsonl").read_bytes().splitlines()]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"门洞登记或录像文件不完整，无法核验 {folder.name}（{exc}）") from exc
    stopped = check_flight(man, actions, trace, coast)
    if (occ.collision_model != "v2" or row.get("steps") != len(actions) or row.get("stopped") is not stopped
            or row.get("terminal_reason") != man["terminal_reason"]):
        raise ValueError("门洞动作或终止原因不符")
    _check_decisions(man, row, actions)
    initial, replayed, delayed = doorway.replay(apartment, params, occ, actions, trace)
    if (replayed != coast or delayed != row["delayed_collision"] or list(initial["quat"]) != man["initial_body_quat_wxyz"]
            or row["collision"] != bool(delayed or actions[-1]["collision"])):
        raise ValueError("门洞初态、观察段或碰撞与冷复演不符")
    caption = _caption(row, actions, trace, coast, delayed)
    ready = dict(t=0., pos=initial["pose"], quat=initial["quat"], vel=initial["velocity"])
    frames = _frames(ready, trace, coast)
    hit = None
    if row["collision"]:
        hit, _ = run.first_contact(occ, [s["pos"] for s in frames])
        if hit is None:
            raise ValueError("无法定位门洞首碰")
    return frames, hit, caption, row["goal"]


def map_lines(goal):
    if goal is None:
        return {}
    return {key: doorway.DOORS[key]["line_xy_m"] for key in ("129", "125")}
