"""固定公寓穿门评测。使用带门扇的独立副本，保留原始决策画面和停车后连续遥测。

    IMPORT_STEPS=doorway IMPORT_OUT=<场景副本根目录> $D/envs/usd-venv/bin/python tools/scene_import_sage3d.py 840865
    $D/envs/vlm-venv/bin/python -m sim.3dgs.run_doorway --scene <场景副本根目录>/sage3d_840865/scene.json \
        --vlm-model <UAV-PUR-4B目录> --depth-model <depth-anything-v2根目录> --task pair --out <新目录>

从仓库根运行，D 为项目数据目录。导入需要 pxr，飞行需要 gsplat、transformers 和 CF_SITL_PROC。
--task after / before 使用已登记的出门或门前指令。--instruction 自由输入不自动打分。
--student <student.pt> 试用学习策略，替代 --depth-model。保留原有范围授权，原地请求零步结束。
不支持按米指定行程或去其他目的地，拒绝的请求会写入报告，不启动飞行。
"""
import argparse
from functools import partial
import json
import math
from pathlib import Path
import sys
import time

from . import collect_3dgs as collect
from . import collision, doorway, renderer, scene as scene_io, vln
from .dynamics import CfSitlParams

TRANSFORM = [[-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
COLLISION = {"source": "mesh", "envelope": "e1_mini", "voxel_m": .1, "z_slice": [1.001, 1.401]}
RENDER = {"sh_degree": 3, "supersample": 2, "ut_eval3d": True, "near_plane_m": .2,
          "max_scale_m": .8, "max_aniso": 25., "min_large_opacity": .25}


def load_apartment(path):
    scene = scene_io.load_scene(str(path))
    config = dict(scene["collision"])
    mesh = Path(scene["dir"]) / config.pop("geometry")
    if (scene["name"] != doorway.SCENE or scene["spawn"] != doorway.SPAWN
            or scene["ground_z"] != .001 or scene["nav_to_world"] != TRANSFORM
            or scene["max_steps"] != doorway.STEPS or scene["step_s"] != doorway.HOLD_S
            or scene["camera"] != doorway.CAMERA or scene["render"] != RENDER or config != COLLISION
            or any(scene.get(k) for k in ("routes", "route", "waypoint", "multi_stage_routes", "pair_protocol"))):
        raise ValueError("请用 IMPORT_STEPS=doorway 生成登记的 840865 无路线场景")
    identity = collect.scene_identity(scene)
    identity["scene_json_sha256"] = collect._sha256(path)
    if identity["ply_sha256"] != doorway.PLY_SHA256 or collect._sha256(mesh) != doorway.MESH_SHA256:
        raise ValueError("高斯或带门构件的碰撞网格 SHA-256 不匹配")
    return scene, identity


def requests(task, instruction):
    if task == "pair":
        return list(doorway.INSTRUCTIONS.items())
    if task is None:
        return [(None, instruction)]
    return [(task, doorway.INSTRUCTIONS[task])]


def recording_hashes(folder):
    names = ("episode_manifest.json", "actions.jsonl", "trace.jsonl", "coast.jsonl")
    return {name: collect._sha256(folder / name) for name in names}


def first_contact(occ, positions, start_index=0):
    """返回命中段右端的下标和该段首个判碰点。右端遥测可能已经穿过障碍。"""
    for i in range(start_index + 1, len(positions)):
        hit, point = occ.sweep(positions[i - 1], positions[i])
        if hit:
            return i, point
    return None, None


def path_metrics(occ, origin, trace, coast, *, collision, delayed_collision):
    """旧字段保留完整遥测。有效里程和体素中心距离只统计到首次判碰点，含该点。"""
    positions = [origin] + [s["pos"] for s in trace + coast]
    lengths = [math.dist(a[:2], b[:2]) for a, b in zip(positions, positions[1:])]
    clearances = [occ.clearance(*p) for p in positions]
    path, nearest = sum(lengths), min(clearances)
    valid_path, valid_nearest = path, nearest
    if collision or delayed_collision:
        # 冷重放已核对前序窗口。迟碰从 STOP 窗末点起查，不能漏掉首段滑行。
        start = len(trace) if delayed_collision else len(trace) - doorway.PER_STEP
        i, point = first_contact(occ, positions, start)
        if i is None:
            raise ValueError("碰撞记录与轨迹扫掠不符")
        to_hit = math.dist(positions[i - 1][:2], point[:2])
        valid_path = sum(lengths[:i - 1] + [to_hit])
        valid_nearest = min(min(clearances[:i]), occ.clearance(*point))
    return {"path_m": path, "min_voxel_center_m": nearest,
            "valid_path_m": valid_path, "valid_min_voxel_center_m": valid_nearest}


def motion_metrics(actions, distances):
    # 旧报表的每米计数用完整遥测。新口径只计至首碰，不能悄悄改旧列的分母。
    motion = vln._action_diagnostics(actions, distances["path_m"])
    valid_m = distances["valid_path_m"]
    for key in ("action_switches", "safe_steps"):
        count = motion[key]
        motion[f"valid_{key}_per_m"] = count / valid_m if count is not None and valid_m > 1e-9 else None
    return motion


def rule_request(vision, text):
    from proto.doorway import DoorwayPolicy

    policy = DoorwayPolicy(vision, text)
    if policy.intent == "other":
        return None, dict(intent=policy.intent, intent_scores=policy.intent_scores,
                          rejection=policy.intent_scores["rejection"])
    return policy, {"intent": policy.intent}


def student_request(language, encoder, model, text):
    from proto.doorway_student import StudentPolicy

    # 授权只决定是否允许移动。模型从单条用户原话独立预测动作及 STOP。
    language.validate_sentence(text)
    intent, scores = language.instruction(text)
    if intent == "stay":
        return None, {"authorization": "stay"}
    if intent not in ("after", "before"):
        return None, dict(authorization="rejected", rejection=scores["rejection"], intent_scores=scores)
    return StudentPolicy(encoder, model, language.sentence(text)), {"authorization": "move"}


def load_controller(args, report):
    from proto.doorway_vision import DoorwayLanguage, DoorwayVision, language_digest

    if args.student is None:
        return partial(rule_request, DoorwayVision(args.vlm_model, args.depth_model))
    from proto.doorway_student import backbone, load_model

    report["student_sha256"] = collect._sha256(args.student)
    report["language_sha256"] = language_digest(args.vlm_model)
    encoder, report["vision_sha256"] = backbone()
    model = load_model(args.student, report["language_sha256"], report["vision_sha256"]).cuda()
    if collect._sha256(args.student) != report["student_sha256"]:
        raise ValueError("加载期间学生权重变化")
    return partial(student_request, DoorwayLanguage(args.vlm_model), encoder, model)


def fly(scene, identity, occ, camera, params, controller, folder, text, goal, *, video=False):
    start = time.perf_counter()
    policy, info = controller(text)
    instruction_ms = (time.perf_counter() - start) * 1000
    if policy is None:
        reason = "instruction_rejected" if "rejection" in info else "stationary_request"
        return {**info, "instruction_ms": instruction_ms, "terminal_reason": reason,
                "steps": 0, "collision": None, "stopped": False, "success": False if goal is not None else None}

    episode = dict(scene, vln={"text": text, "supplied_text": text, "protocol": doorway.PROTOCOL,
                               "manual_demo": goal is None, "blind_rgb": False})
    man, error = collect.run_episode(
        episode, str(folder), camera, occ, params, policy, doorway.STEPS, doorway.HOLD_S,
        identity=identity, split=identity["split"], split_policy="diag-vln-eval",
        seed=doorway.SEED, episode_id=0, dynamics="cf_sitl", stop_on_collision=True, stop_on_request=True,
    )
    if error or man["error"] or not all(man["validity"][k] for k in ("camera_verified", "physics_verified")):
        raise RuntimeError(error or man["error"] or "相机或动力学验证失败")
    actions, trace = [[json.loads(line) for line in (folder / f).read_text().splitlines()]
                      for f in ("actions.jsonl", "trace.jsonl")]
    initial, coast, delayed = doorway.replay(episode, params, occ, actions, trace)
    collect._write_jsonl(folder / "coast.jsonl", coast)
    metrics = path_metrics(occ, initial["pose"], trace, coast,
                           collision=actions[-1]["collision"], delayed_collision=delayed)
    latency = [a["infer_ms"] for a in actions]
    result = {**info, "dir": folder.name, "controller": policy.name, "instruction_ms": instruction_ms,
              "recording_sha256": recording_hashes(folder),
              "steps": len(actions), "terminal_reason": man["terminal_reason"],
              "success": None, "collision": bool(delayed or actions[-1]["collision"]),
              "stopped": bool(man["stopped_by_agent"]), "delayed_collision": delayed,
              **metrics,
              "first_infer_ms": latency[0], "infer_p95_ms": collect._percentile(latency, 95),
              "over_budget": sum(v > doorway.HOLD_S * 1000 for v in latency),
              **motion_metrics(actions, metrics)}
    if goal is not None:
        result.update(doorway.evaluate(goal, actions, trace, coast, delayed_collision=delayed))
    if video:
        try:
            from .video import compose_onboard_replay

            result["replay"] = compose_onboard_replay(folder, camera, scene, man, actions, trace + coast)
        except Exception as exc:
            # 编码器独立于飞行。保留已核验的成绩，命令仍需向调用者报告输出失败。
            result["replay_error"] = f"{type(exc).__name__}: {exc}"
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--vlm-model", required=True, type=Path)
    controller = parser.add_mutually_exclusive_group(required=True)
    controller.add_argument("--depth-model", type=Path, help="发布控制器的单目测距模型目录")
    controller.add_argument("--student", type=Path, help="研究用的门洞学生权重 student.pt")
    parser.add_argument("--video", action="store_true", help="保存 10 Hz 机载姿态回放，含 STOP 后的实际观察段")
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--task", choices=(*doorway.INSTRUCTIONS, "pair"))
    task.add_argument("--instruction", help="自由文本，无独立标签，不计成功率")
    args = parser.parse_args(argv)
    if args.instruction is not None and not args.instruction.strip():
        parser.error("指令不能为空")
    if args.out.exists():
        parser.error("--out 必须是新目录，避免混用旧轨迹")
    args.out.mkdir(parents=True)
    episodes = [{"goal": goal, "instruction": text, "success": None}
                for goal, text in requests(args.task, args.instruction)]
    report = {"protocol": doorway.PROTOCOL, "n_requested": len(episodes), "seed": doorway.SEED,
              "scene": str(args.scene), "vlm_model": str(args.vlm_model),
              "depth_model": str(args.depth_model) if args.depth_model else None,
              "student": str(args.student) if args.student else None,
              "episodes": episodes}
    collect._write_json_atomic(str(args.out / "requests.json"), report)
    try:
        scene, identity = load_apartment(args.scene)
        report.update(scene_sha256=identity["scene_json_sha256"], mesh_sha256=doorway.MESH_SHA256)
        occ = collision.from_scene(scene, collision_model="v2")
        sp = scene["spawn"]
        if not occ.spawn_ok(sp["x"], sp["y"], sp["z"]):
            raise ValueError("起飞净空不足")
        camera = renderer.make_renderer(scene)
        params = CfSitlParams.from_json()
        make_policy = load_controller(args, report)
        if load_apartment(args.scene)[1] != identity:
            raise ValueError("模型加载期间场景发生变化")
    except Exception as exc:  # 资源或环境错误也留在请求分母内。
        for row in episodes:
            row["error"] = f"{type(exc).__name__}: {exc}"
    else:
        for row in episodes:
            try:
                folder = args.out / (row["goal"] or "manual")
                row.update(fly(scene, identity, occ, camera, params, make_policy, folder,
                               row["instruction"], row["goal"], video=args.video))
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
    for row in episodes:
        for key in ("error", "replay_error"):
            if key in row:
                print(row[key], file=sys.stderr)
    report["n_failed"] = sum("error" in row for row in episodes)
    report["n_rejected"] = sum("rejection" in row for row in episodes)
    report["n_replay_failed"] = sum("replay_error" in row for row in episodes)
    report["n_success"] = sum(row["success"] is True for row in episodes) if args.task else None
    if args.task == "pair":
        report["pair_success"] = report["n_success"] == len(episodes)
    collect._write_json_atomic(str(args.out / "vln_eval.json"), report)
    print(json.dumps(report, ensure_ascii=False))
    return int(bool(report["n_failed"] or report["n_replay_failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
