#!/usr/bin/env python3
"""把 train.py（locator 模式）的闭环对照结果排成文档里用的表。只读已经落盘的文件。

  table  一个或几个运行目录（几个种子）-> Markdown 表：SR、撞墙率、每米动作切换次数；几个种子时写「均值（最小–最大）」
  why    定位罗盘某一组的 run_vln 输出目录 -> 选对目标的有几集、选对时的 SR、定位误差；加 --episodes 逐集列出

  python3 tools/closed_loop_report.py table $D/exp-locator-full-seed{0,1,2}-20261129
  python3 tools/closed_loop_report.py why $D/exp-locator-full-seed0-20261129/locator/seen_test --episodes
"""
import argparse
import importlib
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pair_results = importlib.import_module("tools.make_same_start_pairs").pair_results

# ---------------------------------------------------------------- 配置区
# 表里的行和列：train.py 的 _closed_loop_plan 里的臂名、组名 -> 文档里的叫法。运行目录里没有的臂和组不出现。
# seen_train 和 locator_zero 是 11 月 29 日傍晚之前那三遍才有的：前者是学生练过的前 10 条航线，后者与 no_bearing 逐集相同。
ARMS = {
    "teacher": "教师（A* + 真值位姿）",
    "gt_bearing": "学生 + 真值方位",
    "locator": "**学生 + 定位罗盘**",
    "locator_x3c": "X3-C 终点短语与邻物",
    "locator_x3d": "X3-D 类别与实例",
    "locator_true_goal": "消融：目标给真值，只靠定位",
    "locator_no_odometry": "消融：不做航位推算",
    "locator_near09": "消融：停机半径 0.9 m",
    "locator_hold2": "消融：连续两步到达才停",
    "locator_abstain": "消融：先验差小于阈值时弃权（方位未知）",
    "locator_zero": "学生 + 定位罗盘，空指令",
    "no_bearing": "学生，没有方位",
    "compass": "学生 + 隐式罗盘",
    "compass_zero": "学生 + 隐式罗盘，空指令",
}
GROUPS = {
    "fresh": "前 4 个场地，第 26–40 条航线",
    "holdout": "前 4 个场地，第 56–70 条航线",
    "final": "前 4 个场地，第 71 条之后（旧正式候选）",
    "seen_train": "前 4 个场地，学生练过的航线",
    "seen_test": "前 4 个场地，SAGE 测试航线",
    "unseen": "后 3 个场地",
    "pairs": "同起点任务对",
}
TABLES = {
    "sr": "SR",
    "osr": "途中到达率 OSR",
    "spl": "SPL",
    "ndtw": "nDTW",
    "ne_mean_m": "平均终点误差 (m)",
    "collision_rate": "撞墙率",
    "action_switches_per_m": "每米动作切换次数",
}
REACH_M = 1.0      # why 用：选中的目标离真目标在这以内，飞到它那里也算成功
# ----------------------------------------------------------------


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def overall(run, arm, group):
    """这条臂在这组任务上的总体指标；没跑过就是空字典。"""
    path = os.path.join(run, arm, group, "vln_eval.json")
    if not os.path.isfile(path):
        return {}
    return _overall(read_json(path), path)


def _overall(doc, path):
    row = doc["overall"]
    if row is None:
        raise ValueError(f"{path} 没有正式评分，不能合并到闭环表")
    if "osr" not in row and "oracle_sr" in row:
        row["osr"] = row["oracle_sr"]
    return row


def both_rate(run, arm):
    """同起点任务对里两个都成功的比例；这条臂没跑任务对时为 None。"""
    path = os.path.join(run, arm, "pairs")
    if not os.path.isfile(os.path.join(path, "vln_eval.json")):
        return None
    pairs = list(pair_results(path).values())
    if not pairs:
        return None
    return sum(pair.get("own", False) and pair.get("other", False) for pair in pairs) / len(pairs)


def cell(values):
    """一格：一个种子写数值，几个种子写「均值（最小–最大）」，一个都没有写 –。"""
    values = [value for value in values if value is not None]
    if not values:
        return "–"
    if len(values) == 1:
        return f"{values[0]:.3f}"
    return f"{sum(values) / len(values):.3f}（{min(values):.3f}–{max(values):.3f}）"


def check_protocols(runs):
    """校验协议和请求清单，返回本次出表用的各组指标。"""
    rows = {}
    protocols, locator_protocols, requests, maps = set(), set(), {}, {}
    for run, arm, group in ((r, a, g) for r in runs for a in ARMS for g in GROUPS):
        path = os.path.join(run, arm, group, "vln_eval.json")
        if not os.path.isfile(path):
            continue
        doc = read_json(path)
        rows[run, arm, group] = _overall(doc, path)
        fields = ("metric_version", "collision_model", "level_horizon", "arc_turn", "hold_s", "stop_mode")
        protocols.add(tuple(doc.get(field) for field in fields))
        items = doc.get("requests")
        if requests.setdefault((run, group), items) != items:
            raise ValueError(f"{run}/{arm}/{group} 请求清单与其他臂不一致")
        if not arm.startswith("locator"):
            continue
        locator_protocols.add(doc.get("locator_protocol", "legacy"))
        sources = doc.get("locator_maps")
        if maps.setdefault(group, sources) != sources:
            raise ValueError(f"{run}/{arm}/{group} 使用的地图先验或目标表不同")
    if len(protocols) > 1 or len(locator_protocols) > 1:
        raise ValueError("评测协议或定位器训练切分不同，请分别出表")
    return rows


def print_table(runs, key, rows=None):
    if rows is None:
        rows = check_protocols(runs)
    arms = [arm for arm in ARMS if any(a == arm and row for (_, a, _), row in rows.items())]
    groups = [group for group in GROUPS if any(g == group and row for (_, _, g), row in rows.items())]
    episodes = [max(row.get("n_requested", row.get("n", 0)) for (_, _, g), row in rows.items() if g == group)
                for group in groups]
    head = [f"{GROUPS[group]} ({n})" for group, n in zip(groups, episodes)]
    if key == "sr":
        head.append("任务对两个都成功")
    print(f"\n{TABLES[key]}\n")
    print("| 臂 | " + " | ".join(head) + " |")
    print("| --- |" + " ---: |" * len(head))
    for arm in arms:
        cells = [cell([rows.get((run, arm, group), {}).get(key) for run in runs]) for group in groups]
        if key == "sr":
            cells.append(cell([both_rate(run, arm) for run in runs]))
        print(f"| {ARMS[arm]} | " + " | ".join(cells) + " |")


def table(args):
    rows = check_protocols(args.run)
    seeds = "，".join(os.path.basename(os.path.normpath(run)) for run in args.run)
    print(f"{len(args.run)} 个运行目录：{seeds}")
    for key in TABLES:
        print_table(args.run, key, rows)


def chosen_goal_xy(said):
    """定位罗盘选中的目标的世界坐标：它估计的位姿，加上它报的「目标在我前方、左方多少米」。"""
    x, y, yaw_deg = said["pose_est"]
    ahead, left = said["goal_vec_m"]
    yaw = math.radians(yaw_deg)
    return x + ahead * math.cos(yaw) - left * math.sin(yaw), y + ahead * math.sin(yaw) + left * math.cos(yaw)


def object_class(name):
    """目标名 -> 类名：去掉结尾的 _<编号>。多个物体挤在同一坐标时（a/b）取第一个。"""
    return re.sub(r"_\d+$", "", str(name).split("/")[0])


def same_class(wanted, chosen):
    """选中的目标里有没有和真目标同一类的物体。同类歧义是选错目标的主要来源（M2-7 记录）。"""
    return object_class(wanted) in {object_class(name) for name in (chosen or "").split("/") if name}


def explain(run_dir, row):
    """一集的归因：选中的目标离真目标多远，定位差多少，怎么结束的。row 是 episodes.jsonl 的一行。

    没有 grounding_trace.jsonl 的臂（teacher/gt_bearing/no_bearing）没法做选目标和定位的归因，返回 None。
    """
    episode_dir = os.path.join(run_dir, row["scene"], os.path.basename(row["dir"]))
    trace_path = os.path.join(episode_dir, "grounding_trace.jsonl")
    if not os.path.isfile(trace_path):
        return None
    task = read_json(os.path.join(episode_dir, "episode_manifest.json"))
    trace = read_jsonl(trace_path)
    # 两份逐步记录按 step 对齐，不靠行号：任一侧多一行/少一行都不会把「这步的估计」配到「那步的真值」。
    truth = {item["step"]: item for item in read_jsonl(os.path.join(episode_dir, "actions.jsonl"))
             if "step" in item and "pose_before" in item}
    pairs = [(said, truth[said["step"]]) for said in trace if said.get("step") in truth]
    off_m = sorted(math.hypot(said["pose_est"][0] - true["pose_before"]["x"], said["pose_est"][1] - true["pose_before"]["y"])
                   for said, true in pairs if said.get("pose_est") is not None)
    candidates = row.get("goal_candidates") or []
    rank = next((i for i, item in enumerate(candidates, 1) if row["goal_object"] in item["objects"]), None)
    if candidates and not row.get("abstained"):
        xy = candidates[0]["x"], candidates[0]["y"]
    else:
        xy = next((chosen_goal_xy(item) for item in trace
                   if item.get("goal_vec_m") is not None and item.get("pose_est") is not None), None)
    waypoint = task.get("waypoint")
    goal_off_m = math.dist(xy, (waypoint["x"], waypoint["y"])) if xy and waypoint else None
    ending = "success" if row["success"] else "collision" if row["collision"] else "wrong_stop" if row["stopped"] else "no_stop"
    chosen = row.get("chosen_goal") or next((said["chosen_goal"] for said in trace if said.get("chosen_goal")), None)
    return {"scene": row["scene"], "route": row["route_name"], "type": row["type"], "ending": ending,
            "goal_off_m": goal_off_m, "goal_right": goal_off_m is not None and goal_off_m <= row.get("reach_radius_m", REACH_M),
            "has_candidates": bool(candidates), "instance_rank": rank,
            "wanted": row["goal_object"], "chosen": chosen,
            "same_class": bool(chosen) and same_class(row["goal_object"], chosen),
            "position_off_m": off_m[len(off_m) // 2] if off_m else None}


def won(rows):
    return sum(row["ending"] == "success" for row in rows)


def print_summary(run_dir, rows):
    judged = [row for row in rows if row["goal_off_m"] is not None]
    right = [row for row in judged if row["goal_right"]]
    wrong = [row for row in judged if not row["goal_right"]]
    same = [row for row in wrong if row["same_class"]]
    unknown = len(rows) - len(judged)
    position = sorted(row["position_off_m"] for row in rows if row["position_off_m"] is not None)
    where = f"{position[len(position) // 2]:.2f} m" if position else "–（trace 没有位姿估计，这条臂不比定位）"
    unknown_note = f"；{unknown} 集没有选目标信息（这条臂只报方位）" if unknown else ""
    print(f"\n{run_dir}")
    print(f"  {len(rows)} 集，成功 {won(rows)}；选对目标 {len(right)} 集，其中成功 {won(right)}；"
          f"选错 {len(wrong)} 集，其中成功 {won(wrong)}、同类物体 {len(same)} 集"
          f"{f'（占错的 {len(same) / len(wrong):.0%}）' if wrong else ''}{unknown_note}；"
          f"定位误差（每集取中位数，再取各集的中位数）{where}")
    ranked = [row["instance_rank"] for row in rows if row["has_candidates"]]
    if ranked:
        print(f"  目标表含标注实例 ID 的首选 {ranked.count(1)}/{len(ranked)}，"
              f"前三项 {sum(rank in (1, 2, 3) for rank in ranked)}/{len(ranked)}")
    for scene in sorted({row["scene"] for row in rows}):
        here = [row for row in rows if row["scene"] == scene]
        endings = {kind: sum(row["ending"] == kind for row in here) for kind in ("success", "collision", "wrong_stop", "no_stop")}
        print(f"    {scene}: {len(here)} 集 {endings}，选对目标 {sum(row['goal_right'] for row in here)}，"
              f"同类物体 {sum(row['same_class'] and row['goal_off_m'] is not None and not row['goal_right'] for row in here)}")


def print_episodes(rows):
    for row in rows:
        apart = "  –  " if row["goal_off_m"] is None else f"{row['goal_off_m']:5.2f}"
        mark = "  同类" if row["same_class"] and row["goal_off_m"] is not None and not row["goal_right"] else ""
        position = "  –  " if row["position_off_m"] is None else f"{row['position_off_m']:4.2f}"
        print(f"    {row['scene'][-6:]} {row['route']:>10s} {row['ending']:10s} 选中的目标离真目标 {apart} m{mark}  "
              f"定位 {position} m  {row['type']:22s} 要 {row['wanted']}，选 {row['chosen']}")


def why(args):
    for run_dir in args.run:
        if read_json(os.path.join(run_dir, "vln_eval.json")).get("manual_demo"):
            raise ValueError("自由输入没有标注终点，不能计算选点成功率")
        told = [explain(run_dir, row) for row in read_jsonl(os.path.join(run_dir, "episodes.jsonl"))]
        rows = [row for row in told if row is not None]
        if len(rows) != len(told):
            print(f"\n{run_dir}\n  {len(told) - len(rows)} 集没有 grounding_trace.jsonl，无法做选目标/定位归因（这条臂只报结局）")
        print_summary(run_dir, rows)
        if args.episodes:
            print_episodes(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("table", help="几个种子的闭环对照表")
    t.add_argument("run", nargs="+", help="train.py 的运行目录，一个种子一个")
    t.set_defaults(go=table)
    w = sub.add_parser("why", help="定位罗盘逐集归因")
    w.add_argument("run", nargs="+", help="run_vln --out 的目录，如 <运行目录>/locator/seen_train")
    w.add_argument("--episodes", action="store_true", help="逐集列出")
    w.set_defaults(go=why)
    args = p.parse_args()
    args.go(args)


if __name__ == "__main__":
    main()
