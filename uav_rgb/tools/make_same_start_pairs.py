#!/usr/bin/env python3
"""同起点换目标任务：检验闭环里是不是指令在决定飞去哪。

只用开发航线中原始位姿和起点物体完全相同的任务，保留原关系句与原始路径。每个起点最多一对。
一对任务起点相同、目标圈不相交，不读指令的策略最多做对其中一个。

  make   写一份只含这些任务的 scene.json，交给 run_vln 按普通任务评测（不用 --counterfactual）
  score  读 run_vln 的输出目录，按对汇总；再以每对的 own 目标比「给正确指令」和「改给同起点的另一句」，出 McNemar 的 p 值

  $DATA_ROOT/uav_rgb/3dgs-venv/bin/python tools/make_same_start_pairs.py make \
      --scene $DATA_ROOT/uav_rgb/3dgs-scenes/sage3d_839992/scene.json \
      --out $DATA_ROOT/uav_rgb/datasets/same-start-pairs-v3/sage3d_839992 --skip 25
  python3 tools/make_same_start_pairs.py score <run_vln 的输出目录> [...]
"""
import argparse
import hashlib
import importlib
import json
import math
import os
import re
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
from proto.route_split import DEV_END, STUDENT_END, train_routes

collision = importlib.import_module("sim.3dgs.collision")
planner_mod = importlib.import_module("sim.3dgs.planner")
scene_mod = importlib.import_module("sim.3dgs.scene")
reach_radius_of = importlib.import_module("sim.3dgs.eval_3dgs").reach_radius_of

# ---------------------------------------------------------------- 配置区
PAIRS = 10                    # 每场景上限。真实共用起点不足时按实际对数报告
SPLIT = "train"
PAIR_TYPE = "Relative_Relationship"  # 固定关系句，避免更换目标时一起更换句式
GOAL_GAP_M = 1.0              # 两个目标圈之间至少隔这么远；圈不相交才谈得上「只做对一个」
# 新任务的放行规则，数值与 tools/scene_import_sage3d.py 给原航线用的相同
CLEAR_MARGIN_M = 0.095        # 沿路最小净空 >= 机体半径 + 这个余量
MIN_START_GOAL_M = 2.0        # 起点到目标的直线距离下限，否则一出生就在到达圈里
# ----------------------------------------------------------------


def _xy(point):
    return float(point["x"]), float(point["y"])


def tasks_of(scene, skip=STUDENT_END):
    """先按原始 train 航线顺序切分，再选句。两侧共用此池，避免从封存区借句。"""
    if not STUDENT_END <= skip < DEV_END:
        raise ValueError(f"--skip 必须在 [{STUDENT_END}, {DEV_END}) 内")
    names = train_routes(scene)
    if len(names) != len(set(names)):
        raise ValueError("train 航线名重复，无法追溯来源")
    allowed = set(names[skip:DEV_END])
    routes = [r for r in scene["routes"] if r["name"] in allowed and r["sage"]["split"] == SPLIT]
    tasks = []
    for route in routes:
        instructions = route["sage"].get("instructions") or []
        index = next((n for n, ins in enumerate(instructions) if ins.get("instruction_type") == PAIR_TYPE
                      and (ins.get("text") or "").strip() and ins.get("start") and ins.get("end")), None)
        if index is None:
            print(f"{route['name']} 缺少有效 {PAIR_TYPE} 指令，跳过", file=sys.stderr)
            continue
        tasks.append({"route": route, "instruction_index": index, "instruction": instructions[index]})
    return tasks


def _compatible(task, other, radius):
    a, b = task["instruction"], other["instruction"]
    if not a.get("start") or a["start"] != b.get("start") or a["end"] == b["end"]:
        return False
    if task["route"]["spawn"] != other["route"]["spawn"] or a["text"].strip() == b["text"].strip():
        return False
    distance = math.dist(_xy(task["route"]["waypoint"]), _xy(other["route"]["waypoint"]))
    return distance >= 2 * radius + GOAL_GAP_M


def _reachable(planner, route, radius):
    spawn, goal = route["spawn"], route["waypoint"]
    distance = math.dist(_xy(spawn), _xy(goal))
    if distance < MIN_START_GOAL_M or distance <= radius:
        return False
    check = planner_mod.route_check(planner, spawn, goal, margin_m=CLEAR_MARGIN_M)
    return check["feasible"] and check["clear_ok"]


def other_goal(planner, task, pool, radius):
    """起点不变，优先取原始路程接近的任务。两侧都须通过当前碰撞口径的可达性检查。"""
    candidates = [other for other in pool if _compatible(task, other, radius)]
    if not candidates or not _reachable(planner, task["route"], radius):
        return None
    own_m = task["route"]["sage"]["astar_path_m"]
    candidates.sort(key=lambda other: abs(other["route"]["sage"]["astar_path_m"] - own_m))
    return next((other for other in candidates if _reachable(planner, other["route"], radius)), None)


def pair_routes(number, task, other):
    """保留原场景的路径和目标标注。共用较大的预算，避免步数上限泄露目标。"""
    budget = max(task["route"]["max_steps"], other["route"]["max_steps"])
    routes = []
    for side, item in (("own", task), ("other", other)):
        route = item["route"]
        routes.append(dict(route, name=f"p{number:02d}_{side}", max_steps=budget,
                           source_route=route["name"], source_instruction_index=item["instruction_index"],
                           sage=dict(route["sage"], instructions=[item["instruction"]])))
    return routes


def select_pairs(planner, tasks, radius, limit):
    used_starts, routes = set(), []
    for task in tasks:
        if len(routes) == 2 * limit:
            break
        start = tuple(sorted(task["route"]["spawn"].items()))
        if start in used_starts:
            continue
        other = other_goal(planner, task, tasks, radius)
        if other is not None:
            routes.extend(pair_routes(len(routes) // 2, task, other))
            used_starts.add(start)
    return routes


def pairs_scene(source, source_dir, routes):
    """只含成对任务的 scene.json。场景文件改用绝对路径，这份 json 就可以放在别的目录。"""
    geometry = dict(source["collision"])
    if "geometry" in geometry:
        geometry["geometry"] = os.path.join(source_dir, geometry["geometry"])
    first = routes[0]
    return dict(source, pair_protocol="same_start.v3", routes=routes, multi_stage_routes=[],
                ply=os.path.join(source_dir, source["ply"]),
                collision=geometry, spawn=dict(first["spawn"]), waypoint=dict(first["waypoint"]),
                max_steps=first["max_steps"])


def make(args):
    out_path = os.path.join(args.out, "scene.json")
    if os.path.exists(out_path):
        sys.exit(f"{out_path} 已存在")
    if args.pairs < 1:
        sys.exit("--pairs 必须大于零")
    scene = scene_mod.load_scene(args.scene)
    tasks = tasks_of(scene, args.skip)
    planner = planner_mod.OccPlanner(collision.from_scene(scene, collision_model="v2"))
    routes = select_pairs(planner, tasks, reach_radius_of(scene), args.pairs)
    if not routes:
        sys.exit(f"{args.scene}: 没有符合条件的同起点任务对")

    with open(args.scene, encoding="utf-8") as f:
        source = json.load(f)
    os.makedirs(args.out, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(pairs_scene(source, scene["dir"], routes), f, ensure_ascii=False, indent=1)
    print(f"写出 {out_path}：实际 {len(routes) // 2} 对，上限 {args.pairs} 对")


def _task_id(row):
    scene, route = row.get("scene"), row.get("route_name")
    if not scene or not isinstance(route, str) or not re.fullmatch(r"p[0-9]+_(own|other)", route):
        raise ValueError(f"无法归对的任务 {scene}/{route}")
    return scene, route


def _check_requests(requests, results):
    """只对有清单的新运行核对实验条件，旧记录留给历史重算。"""
    starts = {}
    for item in requests:
        scene, route = _task_id(item)
        key = scene, route.rsplit("_", 1)[0]
        controls = ("start_pose", "seed", "step_budget")
        state = tuple(item.get(field) for field in controls)
        if starts.setdefault(key, state) != state:
            raise ValueError(f"{key} 两侧的起点、物理种子或预算不同")
        row = results[scene, route]
        if row and any(item[field] != row.get(field) for field in (*controls, "key") if field in item):
            raise ValueError(f"{scene}/{route} 的执行记录与请求不符")


def _read_pairs(run_dir):
    """新报告按请求清单校验，旧报告从已飞和崩溃记录还原。场景中的未请求航线不计分。"""
    with open(os.path.join(run_dir, "vln_eval.json"), encoding="utf-8") as f:
        report = json.load(f)
    with open(os.path.join(run_dir, "episodes.jsonl"), encoding="utf-8") as f:
        flown = [json.loads(line) for line in f]
    failed = report["failures"]
    actual = [*flown, *failed]
    requested = [_task_id(row) for row in report.get("requests", actual)]
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("请求清单为空或任务重复")
    results = {_task_id(row): row for row in flown}
    results.update((_task_id(row), None) for row in failed)
    if len(results) != len(actual) or set(requested) != results.keys():
        raise ValueError("结果重复、缺失或包含未请求的任务")
    _check_requests(report.get("requests", []), results)
    overall = report.get("overall") or {}
    for key, count in (("n_requested", len(requested)), ("n", len(flown)), ("n_failed", len(failed))):
        if overall.get(key, count) != count:
            raise ValueError(f"报告 {key} 与实际数量 {count} 不一致")
    pairs = {}
    for scene, route in requested:
        number, side = route.rsplit("_", 1)
        pairs.setdefault((scene, number), {})[side] = results[scene, route]
    for key, pair in pairs.items():
        if pair.keys() != {"own", "other"}:
            raise ValueError(f"{key} 缺少配对任务，检查 --limit 与 --skip")
    return report, pairs


def pair_results(run_dir):
    """保留汇总工具使用的布尔值接口，显式记录的崩溃集记失败。"""
    _, pairs = _read_pairs(run_dir)
    return {key: {side: bool(row and row["success"]) for side, row in pair.items()}
            for key, pair in pairs.items()}


def stopped_inside(run_dir, row, goal_xy, radius):
    """这一集是不是没撞、自己停下、停在 goal_xy 的到达圈里。判定与 vln.episode_metrics 的成功相同，只是目标可以换。"""
    if not row["stopped"] or row["collision"]:
        return False
    with open(os.path.join(run_dir, row["scene"], os.path.basename(row["dir"]), "oracle.jsonl"), encoding="utf-8") as f:
        pose = json.loads(f.readlines()[-1])["pose_gt"]
    return math.dist((pose["x"], pose["y"]), goal_xy) <= radius


def _scene_goals(path, requested, hashes):
    with open(path, "rb") as f:
        data = f.read()
    scene = json.loads(data)
    expected = hashes.get(scene["name"])
    if expected and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{path} 在飞行后发生变化，不能用另一份目标标注计分")
    for route in scene["routes"]:
        key = scene["name"], route["name"]
        if key in requested:
            yield key, (_xy(route["waypoint"]), reach_radius_of(scene))


def _effects(run_dir, report, pairs):
    """两侧结果供描述统计，显式标出 own，检验时每对只取这一个方向。"""
    requested = {(scene, f"{number}_{side}") for (scene, number), pair in pairs.items() for side in pair}
    hashes = {r["scene"]: r.get("scene_sha256") for r in report.get("requests", [])}
    entries = [entry for path in report["scenes"] for entry in _scene_goals(path, requested, hashes)]
    goals = dict(entries)
    if len(goals) != len(entries) or goals.keys() != requested:
        raise ValueError("请求任务的航线标注重复或缺失")
    for (scene, number), pair in pairs.items():
        for side, partner in (("own", "other"), ("other", "own")):
            mine, other = pair[side], pair[partner]
            goal = goals[scene, f"{number}_{side}"]
            hit = bool(mine and mine["success"])
            stray = bool(other and stopped_inside(run_dir, other, *goal))
            yield side, hit, stray


def instruction_effect(run_dir):
    """每对按 own、other 返回 (本句成功，换句仍停在原目标)，不依赖文件行序。"""
    report, pairs = _read_pairs(run_dir)
    return [(hit, stray) for _, hit, stray in _effects(run_dir, report, pairs)]


def mcnemar_p(only_first, only_second):
    """双侧精确 McNemar 检验的 p 值。两个参数是两种条件结果不同的那些对：只有第一种成功的对数、只有第二种成功的对数。"""
    differ = only_first + only_second
    tail = sum(math.comb(differ, k) for k in range(min(only_first, only_second) + 1)) / 2 ** differ
    return min(1.0, 2 * tail)


def score(args):
    print("对数\t原任务SR\t换目标SR\t两个都成功\t任务数\t正确指令成功\t换指令仍到原目标\tMcNemar_p"
          "\t仅原句成功\t仅换句成功\t崩溃数\t目录")
    for run_dir in args.run_dir:
        report, pairs = _read_pairs(run_dir)
        effect = list(_effects(run_dir, report, pairs))
        own = [(hit, stray) for side, hit, stray in effect if side == "own"]
        only_own = sum(hit and not stray for hit, stray in own)
        only_swap = sum(stray and not hit for hit, stray in own)
        p = mcnemar_p(only_own, only_swap)
        n = len(pairs)
        own_sr = sum(hit for hit, _ in own) / n
        other_sr = sum(hit for side, hit, _ in effect if side == "other") / n
        both = sum(all(row and row["success"] for row in pair.values()) for pair in pairs.values()) / n
        right = sum(hit for _, hit, _ in effect)
        stray = sum(swapped for _, _, swapped in effect)
        print(f"{n}\t{own_sr:.3f}\t{other_sr:.3f}\t{both:.3f}\t{len(effect)}\t{right}\t{stray}\t{p:.8g}"
              f"\t{only_own}\t{only_swap}\t{len(report['failures'])}\t{run_dir}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    m = sub.add_parser("make", help="写成对任务的 scene.json")
    m.add_argument("--scene", required=True, help="SAGE-3D 导入的 scene.json")
    m.add_argument("--out", required=True, help="输出目录，里面写 scene.json")
    m.add_argument("--pairs", type=int, default=PAIRS, help="每个场景的对数上限")
    m.add_argument("--skip", type=int, default=STUDENT_END, help="两侧均跳过的 train 航线数")
    m.set_defaults(run=make)
    s = sub.add_parser("score", help="按对汇总 run_vln 的结果")
    s.add_argument("run_dir", nargs="+", help="run_vln --out 的目录")
    s.set_defaults(run=score)
    args = p.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
