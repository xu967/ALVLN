#!/usr/bin/env python3
"""测地方位标签（sim/3dgs/geodesic.py）与运行时 A* 方位的对拍。纯 numpy，不需要 GPU。

  $DATA_ROOT/uav_rgb/3dgs-venv/bin/python sim/3dgs/test_geodesic.py
"""
import importlib
import math
import os
import random
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
collision = importlib.import_module("sim.3dgs.collision")
geodesic = importlib.import_module("sim.3dgs.geodesic")
planner_mod = importlib.import_module("sim.3dgs.planner")
vln = importlib.import_module("sim.3dgs.vln")

GOAL = (10.0, 0.0)
RADIUS = 1.0


def two_wall_planner():
    """两堵错开的墙：x=5 挡住 y∈[-3,1]，x=8 挡住 y∈[-1,3]，从左到右要走 S 形。"""
    walls = [(5.0, y) for y in np.linspace(-3.0, 1.0, 21)] + [(8.0, y) for y in np.linspace(-1.0, 3.0, 21)]
    means = np.array([(x, y, 2.0) for x, y in walls])
    occ = collision.Occupancy(means, np.tile([0.01, 0.2, 0.3], (len(means), 1)), None, np.full(len(means), 0.95),
                              z_range=(1.65, 2.35), voxel_m=0.1, body_radius_m=0.102, body_half_height_m=0.028,
                              pad_m=4.0)
    return planner_mod.OccPlanner(occ)


def free_poses(planner, n, seed):
    """n 个落在自由格里的随机 (x, y, yaw)。"""
    rng = random.Random(seed)
    free = np.argwhere(~planner.hard)
    poses = []
    for i, j in (free[rng.randrange(len(free))] for _ in range(n)):
        x, y = planner.xy(int(i), int(j))
        poses.append((x + rng.uniform(-0.04, 0.04), y + rng.uniform(-0.04, 0.04), rng.uniform(-math.pi, math.pi)))
    return poses


def astar_cost(planner, path):
    cells = [planner.cell(x, y) for x, y in path]
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) * (1.0 + planner.cost[b]) for a, b in zip(cells, cells[1:]))


class GeodesicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.planner = two_wall_planner()
        cls.field = geodesic.goal_field(cls.planner, GOAL)

    def test_field_cost_equals_astar_cost(self):
        for x, y, _ in free_poses(self.planner, 60, seed=1):
            path = self.planner.plan((x, y), GOAL)
            self.assertIsNotNone(path)
            self.assertAlmostEqual(self.field.cost[self.planner.cell(x, y)], astar_cost(self.planner, path), places=9)

    def test_labels_agree_with_runtime_bearing(self):
        poses = free_poses(self.planner, 200, seed=2)
        same_bin = 0
        for x, y, yaw in poses:
            speed = 0.3 * ((x * 7.0) % 1.0)
            label = geodesic.bearing_label(self.planner, self.field, (x, y), yaw, GOAL, speed, RADIUS)
            runtime = vln.subgoal_bearing_bin(self.planner, yaw, (x, y), GOAL, speed, RADIUS)
            self.assertEqual(label[1], runtime[1], "到达标志必须逐个相同")
            apart = (label[0] - runtime[0]) % 8
            self.assertLessEqual(min(apart, 8 - apart), 1, "两条等代价路径的瞄准点最多差一个桶")
            same_bin += label[0] == runtime[0]
        # 空旷处等代价的 8 邻接路径很多，A* 与 Dijkstra 各取一条，瞄准点会落进相邻的桶。
        # 这个夹具几乎全是空地，是最坏情况（实测 161/200）；真实公寓 839992 上是 354/393。
        self.assertGreaterEqual(same_bin, 0.75 * len(poses))

    def test_remaining_path_is_longer_than_the_straight_line_behind_a_wall(self):
        label = geodesic.bearing_label(self.planner, self.field, (2.0, 0.0), 0.0, GOAL, 0.0, RADIUS)
        self.assertGreater(label[2], 8.5)          # 直线 8 m，绕两堵墙更长
        self.assertEqual(label[1], 0)
        self.assertIn(label[0], (1, 2), "第一堵墙要从 +y 端绕，瞄准点在左前")

    def test_path_ahead_starts_at_own_cell_and_is_truncated(self):
        path = geodesic.path_ahead(self.planner, self.field, (2.0, 0.0))
        self.assertEqual(path[0], self.planner.xy(*self.planner.cell(2.0, 0.0)))
        length = sum(math.dist(a, b) for a, b in zip(path, path[1:]))
        self.assertLessEqual(length, geodesic.PATH_AHEAD_M + 0.15)
        self.assertGreaterEqual(length, geodesic.PATH_AHEAD_M)

    def test_goal_inside_a_wall_is_unreachable_everywhere(self):
        field = geodesic.goal_field(self.planner, (5.0, 0.0))
        self.assertFalse(np.isfinite(field.cost).any())
        self.assertIsNone(geodesic.bearing_label(self.planner, field, (2.0, 0.0), 0.0, (5.0, 0.0), 0.0, RADIUS))

    def test_pose_in_the_inflated_band_still_gets_a_label(self):
        i, j = next((int(i), int(j)) for i, j in np.argwhere(self.planner.hard)
                    if math.isfinite(self.field.cost[i, j]))
        x, y = self.planner.xy(i, j)
        self.assertTrue(self.planner.blocked_at(x, y))
        self.assertIsNotNone(geodesic.bearing_label(self.planner, self.field, (x, y), 0.0, GOAL, 0.0, RADIUS))


if __name__ == "__main__":
    unittest.main()
