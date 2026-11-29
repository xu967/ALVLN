#!/usr/bin/env python3
"""测地方位标签：每个目标算一次全图最短路，之后任意位姿都能查到「下一段该往哪飞」。

闭环里 vln.subgoal_bearing_bin 每一步对一个目标跑一次 A*。造监督数据时是几千个位姿乘几十个目标，
逐对跑 A* 太慢，所以这里对每个目标只跑一次 Dijkstra（goal_field），位姿沿父指针取出前面一小段路径，
再交给同一个 OccPlanner.aim_point。邻接规则、代价和瞄准点都与 A* 那条路相同；两边只在等代价路径的
取舍上不同，方位桶因此有少量差异（test_geodesic.py 量过）。
"""
import heapq
import math
from typing import NamedTuple

import numpy as np

from . import vln
from .planner import _MOVES

# aim_point 最远看到 los_max 米处的路径点；多取 1 米给它兜底用的纯追踪胡萝卜。
PATH_AHEAD_M = vln.SUBGOAL_BEARING_CONTRACT["los_max_m"] + 1.0


class GoalField(NamedTuple):
    cost: np.ndarray      # [nx, ny] 到目标的最优代价（A* 口径：软余量格更贵）；到不了为 inf
    path_m: np.ndarray    # [nx, ny] 沿这条最优路的几何路程，米
    parent: np.ndarray    # [nx, ny, 2] 路上的下一格；目标格和到不了的格为 -1


def goal_field(planner, goal_xy):
    """从目标格出发的 Dijkstra。规则照搬 planner.astar：8 邻接、不斜穿角点、走进一格的代价是 步长 × (1 + 软余量代价)。

    占据格不向外扩展，但会得到父指针：机体漂进膨胀带时仍能查到出去的路（astar 把起点强制视为自由，同一个意思）。
    目标在占据里或栅格外时，全图到不了。
    """
    blocked, soft_cost = planner.hard, planner.cost
    nx, ny = blocked.shape
    cost = np.full((nx, ny), math.inf)
    path_m = np.full((nx, ny), math.inf)
    parent = np.full((nx, ny, 2), -1, dtype=np.int32)
    goal = planner.cell(*goal_xy)
    if not (0 <= goal[0] < nx and 0 <= goal[1] < ny) or blocked[goal]:
        return GoalField(cost, path_m, parent)
    cost[goal] = path_m[goal] = 0.0
    heap = [(0.0, goal)]
    while heap:
        here_cost, (i, j) = heapq.heappop(heap)
        if here_cost > cost[i, j]:
            continue
        enter_cost = 1.0 + soft_cost[i, j]
        for di, dj, step in _MOVES:
            ni, nj = i + di, j + dj
            if not (0 <= ni < nx and 0 <= nj < ny):
                continue
            if di and dj and (blocked[ni, j] or blocked[i, nj]):
                continue
            new_cost = here_cost + step * enter_cost
            if new_cost >= cost[ni, nj]:
                continue
            cost[ni, nj] = new_cost
            path_m[ni, nj] = path_m[i, j] + step * planner.voxel
            parent[ni, nj] = (i, j)
            if not blocked[ni, nj]:
                heapq.heappush(heap, (new_cost, (ni, nj)))
    return GoalField(cost, path_m, parent)


def path_ahead(planner, field, start_xy, ahead_m=PATH_AHEAD_M):
    """从 start 所在的格沿父指针走向目标，返回前 ahead_m 米的格中心 [(x, y), ...]；到不了返回 None。"""
    i, j = planner.cell(*start_xy)
    nx, ny = field.cost.shape
    if not (0 <= i < nx and 0 <= j < ny) or not math.isfinite(field.cost[i, j]):
        return None
    start_m = field.path_m[i, j]
    path = [planner.xy(i, j)]
    while start_m - field.path_m[i, j] < ahead_m and field.parent[i, j, 0] >= 0:
        i, j = (int(v) for v in field.parent[i, j])
        path.append(planner.xy(i, j))
    return path


def bearing_label(planner, field, pos_xy, yaw_rad, goal_xy, speed_mps, reach_radius_m):
    """(方位桶, 是否到达, 剩余路程 m)，前两项的定义与 vln.subgoal_bearing_bin 相同；到不了目标返回 None。"""
    px, py = float(pos_xy[0]), float(pos_xy[1])
    gx, gy = float(goal_xy[0]), float(goal_xy[1])
    path = path_ahead(planner, field, (px, py))
    if path is None:
        return None
    remaining_m = float(field.path_m[planner.cell(px, py)])
    if math.hypot(px - gx, py - gy) <= float(reach_radius_m):
        return vln.bearing_bin(yaw_rad, (px, py), (gx, gy)), 1, remaining_m
    contract = vln.SUBGOAL_BEARING_CONTRACT
    lookahead = contract["lookahead_base_m"] + contract["lookahead_speed_gain_s"] * float(speed_mps)
    aim = planner.aim_point(path, px, py, lookahead=lookahead, los_max=contract["los_max_m"],
                            hard_los_max=min(contract["hard_los_max_m"], lookahead))
    return vln.bearing_bin(yaw_rad, (px, py), aim), 0, remaining_m
