"""圈外迁移检查。自主飞行按请求验收，采样路径只用于诊断有无成功停点。"""
from collections import Counter


REGIONS = ("far", "side")
MARKS = {"after": "A", "before": "B"}
REQUESTS = {("greedy", goal, 0) for goal in MARKS} | {
    ("sample", goal, rep) for goal in MARKS for rep in range(4)
}


def _check_flight(row):
    actions = row["actions"]
    if not 1 <= len(actions) <= 64 or any(type(a) is not int or a not in range(4) for a in actions):
        raise ValueError("实执必须为 1 至 64 窗的四种运动")
    if type(row["steps"]) is not int or row["steps"] <= 0:
        raise ValueError("物理步数必须为正整数")
    if row["kind"] == "sample":
        status = row["status"]
        if len(status) != len(actions) or not set(status) <= set("ABCL-"):
            raise ValueError("每个实执窗必须有对应的 STOP 验收结果")
        return

    result, stop = row["result"], row["stop"]
    if result["goal"] != row["goal"] or type(stop) is not bool or (stop and actions[-1] != 0):
        raise ValueError("贪心请求与验收目标或 STOP 实执不符")
    flags = ("success", "collision", "delayed_collision", "reversed", "reentered")
    if any(type(result[key]) is not bool for key in flags):
        raise ValueError("验收结果中的成功、碰撞和回穿标记须为布尔值")
    if result["success"] and (not stop or result["collision"]):
        raise ValueError("未停机或碰撞的请求不能成功")
    if result["delayed_collision"] and not (stop and result["collision"]):
        raise ValueError("迟碰必须计为 STOP 后碰撞")
    if not stop and not result["collision"] and len(actions) != 64:
        raise ValueError("未终止的贪心请求不能计为超时")


def _roster(rows):
    views, seen = {}, set()
    for row in rows:
        view, group, region = row["view"], row["group"], row["region"]
        request = row["kind"], row["goal"], row["rep"]
        if type(row["rep"]) is not int or request not in REQUESTS or (view, request) in seen:
            raise ValueError("请求类型、目标或重复编号不合法，或请求重复")
        if views.setdefault(view, [region, group]) != [region, group]:
            raise ValueError("同一朝向的位置或区域发生变化")
        seen.add((view, request))
        _check_flight(row)
    regions = Counter(region for region, _ in views.values())
    if regions != {"far": 36, "side": 36} or len(seen) != 72 * len(REQUESTS):
        raise ValueError("远端和侧向各须有 36 个朝向，每个朝向两句各贪心一次、采样四次")
    counts = Counter((region, group) for region, group in views.values())
    if set(counts.values()) != {2} or len({group for _, group in counts}) != 36:
        raise ValueError("圈外须有 36 个不同位置，每处两个朝向且属同一区域")
    return views


def _greedy(rows):
    flights = [r for r in rows if r["kind"] == "greedy"]
    results = [r["result"] for r in flights]
    successes = {goal: set() for goal in MARKS}
    reversals, windows = 0, 0
    for row in flights:
        if row["result"]["success"]:
            successes[row["goal"]].add(row["view"])
        # STOP 窗和首碰窗不属于完整的导航运动，不能跨请求拼接动作。
        actions = row["actions"]
        if row["stop"] or row["result"]["collision"]:
            actions = actions[:-1]
        windows += len(actions)
        reversals += sum((a, b) in ((2, 3), (3, 2)) for a, b in zip(actions, actions[1:]))

    return dict(requests=len(flights), pairs=len(flights) // 2, both=len(successes["after"] & successes["before"]),
                after=len(successes["after"]), before=len(successes["before"]),
                stops=sum(r["stop"] for r in flights),
                settled=sum(r["stop"] and not r["result"]["collision"] and "settled" not in r["result"]["failed"]
                            for r in flights),
                timeouts=sum(not r["stop"] and not r["result"]["collision"] for r in flights),
                collisions=sum(r["collision"] for r in results),
                delayed_collisions=sum(r["delayed_collision"] for r in results),
                wrong_crossings=sum(r["goal"] == "before" and r["cross_s"] is not None for r in results),
                wrong_doors=sum(bool(r["wrong_doors"]) for r in results),
                reversed=sum(r["reversed"] for r in results), reentered=sum(r["reentered"] for r in results),
                turn_reversals=reversals, navigation_windows=windows, steps=sum(r["steps"] for r in flights))


def _coverage(rows, goal):
    # 即使另一句在同一路径也能停对，诊断仍只计当初采样的那一句。
    paths = [r for r in rows if r["kind"] == "sample" and r["goal"] == goal]
    solved = [r for r in paths if MARKS[goal] in r["status"]]
    return dict(positions=len({r["group"] for r in solved}), views=len({r["view"] for r in solved}),
                paths=len(solved), total_paths=len(paths), steps=sum(r["steps"] for r in paths))


def summary(rows):
    """核对单模型的 144 条贪心请求和 576 条采样路径，再按位置、朝向和路径计数。"""
    rows = list(rows)
    report = dict(roster=_roster(rows), steps=sum(r["steps"] for r in rows), greedy=_greedy(rows))
    for region in REGIONS:
        subset = [r for r in rows if r["region"] == region]
        report[region] = {goal: _coverage(subset, goal) for goal in MARKS}
        report[region]["greedy"] = _greedy(subset)
    return report


def admitted(initial, candidate):
    """只判探索覆盖门槛，不能据此宣称自主双成或语言改善运动。"""
    if initial["roster"] != candidate["roster"]:
        raise ValueError("初值和候选的圈外位置与朝向必须一致")
    for region in REGIONS:
        coverage = candidate[region]
        if min(coverage[goal]["positions"] for goal in MARKS) < 2:
            return False
        if coverage["after"]["positions"] <= initial[region]["after"]["positions"]:
            return False
    return True
