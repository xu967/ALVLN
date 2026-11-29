#!/usr/bin/env python3
"""同起点换目标任务：检验闭环里是不是指令在决定飞去哪。

SAGE 的航线各有各的起点，没有两条从同一个位姿出发，run_vln --counterfactual swap 在这些场景上找不到交换对象。
这里给每个起点另配一个任务：起点位姿照抄原航线，目标和指令借自同场景的另一条航线。
一对任务起点相同、目标圈不相交，不读指令的策略最多做对其中一个。

  make   写一份只含这些任务的 scene.json，交给 run_vln 按普通任务评测（不用 --counterfactual）
  score  读 run_vln 的输出目录，按对汇总

  $DATA_ROOT/uav_rgb/3dgs-venv/bin/python tools/make_same_start_pairs.py make \
      --scene $DATA_ROOT/uav_rgb/3dgs-scenes/sage3d_839992/scene.json \
      --out $DATA_ROOT/uav_rgb/datasets/same-start-pairs-v1/sage3d_839992
  python3 tools/make_same_start_pairs.py score <run_vln 的输出目录> [...]
"""
import argparse
import importlib
import json
import math
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
collision = importlib.import_module("sim.3dgs.collision")
geodesic = importlib.import_module("sim.3dgs.geodesic")
planner_mod = importlib.import_module("sim.3dgs.planner")
scene_mod = importlib.import_module("sim.3dgs.scene")
vln = importlib.import_module("sim.3dgs.vln")
reach_radius_of = importlib.import_module("sim.3dgs.eval_3dgs").reach_radius_of

# ---------------------------------------------------------------- 配置区
PAIRS = 10                    # 每个场景做几对；起点按航线顺序取，与闭环对照里 --limit 10 选中的是同一批
SPLIT = "train"               # 起点和借来的目标都出自这个 SAGE split
SEED = 0                      # 每条航线用哪一句指令，与 run_vln --seed 0 的选法相同
GOAL_GAP_M = 1.0              # 两个目标圈之间至少隔这么远；圈不相交才谈得上「只做对一个」
# 新任务的放行规则，数值与 tools/scene_import_sage3d.py 给原航线用的相同
CLEAR_MARGIN_M = 0.095        # 沿路最小净空 >= 机体半径 + 这个余量
MIN_START_GOAL_M = 2.0        # 起点到目标的直线距离下限，否则一出生就在到达圈里
REF_STEP_M = 0.25             # 参考路径的点距
# ----------------------------------------------------------------


def _xy(point):
    return float(point["x"]), float(point["y"])


def tasks_of(scene):
    """SPLIT 里每条单目标航线一个任务：航线，加上 run_vln 会选中的那句指令。"""
    picked = vln.one_per_route(vln.episodes(scene, splits=[SPLIT]), SEED)
    routes = scene["routes"]
    return [{"route": routes[ep["route_index"]],
             "instruction": routes[ep["route_index"]]["sage"]["instructions"][ep["instruction_index"]]}
            for ep in picked if not ep.get("route_contract")]


def other_goal(planner, task, pool, radius):
    """给一个起点挑另一个目标：到得了，目标圈与原目标不相交，路程与原任务最接近（两个任务难度才可比）。

    返回 (被借用的任务, route_check 结果)；一个合格的都没有时返回 None。
    """
    spawn, goal = task["route"]["spawn"], task["route"]["waypoint"]
    own_path_m = task["route"]["sage"]["astar_path_m"]
    candidates = [other for other in pool
                  if other["instruction"]["end"] != task["instruction"]["end"]
                  and math.dist(_xy(other["route"]["waypoint"]), _xy(goal)) >= 2 * radius + GOAL_GAP_M
                  and math.dist(_xy(other["route"]["waypoint"]), _xy(spawn)) >= MIN_START_GOAL_M]
    # 从起点出发算一次全图最短路，就知道到每个候选目标有多远；逐个跑 A* 要慢两个数量级。
    from_start = geodesic.goal_field(planner, _xy(spawn))

    def path_gap_m(other):
        return abs(from_start.path_m[planner.cell(*_xy(other["route"]["waypoint"]))] - own_path_m)

    for other in sorted(candidates, key=path_gap_m):
        check = planner_mod.route_check(planner, spawn, other["route"]["waypoint"], margin_m=CLEAR_MARGIN_M)
        if check["feasible"] and check["clear_ok"]:
            return other, check
    return None


def pair_routes(number, task, other, check):
    """一对任务的两条航线。原任务只留选中的那句指令；换目标任务的步数预算和参考路径按新路径重算。"""
    route = task["route"]
    own = dict(route, name=f"p{number:02d}_own", sage=dict(route["sage"], instructions=[task["instruction"]]))
    # vln 要求参考路径的首尾离起点和目标不超过 5 cm；A* 的路径点在格子中心，两头补上真实坐标。
    path = [_xy(route["spawn"]), *check["path"], _xy(other["route"]["waypoint"])]
    swapped = {
        "name": f"p{number:02d}_other",
        "spawn": dict(route["spawn"]),
        "waypoint": dict(other["route"]["waypoint"]),
        "max_steps": int(check["steps_estimate"]),
        "ref_path": [[round(x, 4), round(y, 4)] for x, y in vln.resample_polyline(path, step_m=REF_STEP_M)],
        "note": f"起点取自 {route['name']}，目标和指令取自 {other['route']['name']}，A* {check['path_m']} m",
        "sage": {"split": SPLIT, "astar_path_m": check["path_m"], "turn_deg": check["turn_deg"],
                 "min_clearance_m": check["min_clearance_m"], "instructions": [other["instruction"]]},
    }
    return own, swapped


def pairs_scene(source, source_dir, routes):
    """只含成对任务的 scene.json。场景文件改用绝对路径，这份 json 就可以放在别的目录。"""
    geometry = dict(source["collision"])
    if "geometry" in geometry:
        geometry["geometry"] = os.path.join(source_dir, geometry["geometry"])
    first = routes[0]
    return dict(source, routes=routes, multi_stage_routes=[], ply=os.path.join(source_dir, source["ply"]),
                collision=geometry, spawn=dict(first["spawn"]), waypoint=dict(first["waypoint"]),
                max_steps=first["max_steps"])


def make(args):
    out_path = os.path.join(args.out, "scene.json")
    if os.path.exists(out_path):
        sys.exit(f"{out_path} 已存在")
    scene = scene_mod.load_scene(args.scene)
    planner = planner_mod.OccPlanner(collision.from_scene(scene))
    radius = reach_radius_of(scene)
    tasks = tasks_of(scene)

    routes = []
    for task in tasks:
        if len(routes) == 2 * args.pairs:
            break
        found = other_goal(planner, task, tasks, radius)
        if found is None:
            print(f"{task['route']['name']}: 没有合格的另一个目标，跳过", file=sys.stderr)
            continue
        own, swapped = pair_routes(len(routes) // 2, task, *found)
        routes += [own, swapped]
        print(f"{own['name'][:3]}  {task['route']['name']:>7s} {own['sage']['astar_path_m']:5.1f} m → "
              f"{own['sage']['instructions'][0]['end']:28s} | {found[0]['route']['name']:>7s} "
              f"{swapped['sage']['astar_path_m']:5.1f} m → {swapped['sage']['instructions'][0]['end']}")
    if len(routes) < 2 * args.pairs:
        sys.exit(f"{args.scene}: 只凑出 {len(routes) // 2} 对，不足 {args.pairs}")

    with open(args.scene, encoding="utf-8") as f:
        source = json.load(f)
    os.makedirs(args.out, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(pairs_scene(source, scene["dir"], routes), f, ensure_ascii=False, indent=1)
    print(f"写出 {out_path}：{args.pairs} 对")


def pair_results(run_dir):
    """{(场景, 对号): {"own": 成功?, "other": 成功?}}。跑崩的集不在 episodes.jsonl 里，按没成功算。"""
    with open(os.path.join(run_dir, "vln_eval.json"), encoding="utf-8") as f:
        crashed = json.load(f)["failures"]
    with open(os.path.join(run_dir, "episodes.jsonl"), encoding="utf-8") as f:
        flown = [json.loads(line) for line in f]
    pairs = {}
    for row in [*flown, *crashed]:
        number, kind = row["route_name"].rsplit("_", 1)
        pairs.setdefault((row["scene"], number), {})[kind] = bool(row.get("success"))
    return pairs


def score(args):
    print("对数\t原任务SR\t换目标SR\t两个都成功\t目录")
    for run_dir in args.run_dir:
        pairs = list(pair_results(run_dir).values())
        own = sum(pair["own"] for pair in pairs) / len(pairs)
        other = sum(pair["other"] for pair in pairs) / len(pairs)
        both = sum(pair["own"] and pair["other"] for pair in pairs) / len(pairs)
        print(f"{len(pairs)}\t{own:.3f}\t{other:.3f}\t{both:.3f}\t{run_dir}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    m = sub.add_parser("make", help="写成对任务的 scene.json")
    m.add_argument("--scene", required=True, help="SAGE-3D 导入的 scene.json")
    m.add_argument("--out", required=True, help="输出目录，里面写 scene.json")
    m.add_argument("--pairs", type=int, default=PAIRS)
    m.set_defaults(run=make)
    s = sub.add_parser("score", help="按对汇总 run_vln 的结果")
    s.add_argument("run_dir", nargs="+", help="run_vln --out 的目录")
    s.set_defaults(run=score)
    args = p.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
