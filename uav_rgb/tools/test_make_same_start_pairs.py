#!/usr/bin/env python3
"""tools/make_same_start_pairs.py 的单测。纯 numpy，不需要 GPU 和真实场景。

  python3 tools/test_make_same_start_pairs.py
"""
import importlib
import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pairs = importlib.import_module("tools.make_same_start_pairs")
collision = importlib.import_module("sim.3dgs.collision")
planner_mod = importlib.import_module("sim.3dgs.planner")
vln = importlib.import_module("sim.3dgs.vln")

RADIUS = 1.0
SPAWN = {"x": 2.0, "y": 0.0, "z": 2.0, "yaw_deg": 0.0}


def one_wall_planner():
    """一堵 x=5、y∈[-3,1] 的墙，栅格范围 x∈[1,9]、y∈[-7,5]。从 (2,0) 去墙后面要绕墙的 +y 端。"""
    means = np.array([(5.0, y, 2.0) for y in np.linspace(-3.0, 1.0, 21)])
    occ = collision.Occupancy(means, np.tile([0.01, 0.2, 0.3], (len(means), 1)), None, np.full(len(means), 0.95),
                              z_range=(1.65, 2.35), voxel_m=0.1, body_radius_m=0.102, body_half_height_m=0.028,
                              pad_m=4.0)
    return planner_mod.OccPlanner(occ)


def task(name, goal_xy, end, path_m=None):
    route = {"name": name, "spawn": dict(SPAWN), "waypoint": {"x": goal_xy[0], "y": goal_xy[1], "z": 2.0},
             "max_steps": 60, "ref_path": [[SPAWN["x"], SPAWN["y"]], list(goal_xy)],
             "sage": {"split": "train", "astar_path_m": path_m, "instructions": [
                 {"instruction_type": "Area-based", "start": "door", "end": end, "text": f"go to the {end}"},
                 {"instruction_type": "Attribute-based", "start": "door", "end": end, "text": f"find the {end}"}]}}
    return {"route": route, "instruction": route["sage"]["instructions"][0]}


class OtherGoalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.planner = one_wall_planner()
        own_check = planner_mod.route_check(cls.planner, SPAWN, {"x": 8.0, "y": 0.0})
        cls.own = task("own", (8.0, 0.0), "lamp", path_m=own_check["path_m"])
        cls.sofa = task("far_side", (8.0, 4.0), "sofa")      # 绕过墙才到，路程和原任务差不多
        cls.tv = task("near_side", (3.0, 4.0), "tv")         # 不用绕墙，路程短一截
        cls.pool = [
            cls.own,
            task("beside_own_goal", (8.0, 0.5), "vase"),     # 目标圈和原目标相交
            task("same_object", (8.0, -4.0), "lamp"),        # 同一个物体名，换句话说的还是一个目标
            task("at_start", (3.0, 0.5), "box"),             # 离起点不到 2 米
            task("in_wall", (5.0, 0.0), "wall_art"),         # 目标在墙里，到不了
            cls.tv,
            cls.sofa,
        ]

    def test_takes_reachable_disjoint_goal_with_closest_path_length(self):
        other, check = pairs.other_goal(self.planner, self.own, self.pool, RADIUS)
        self.assertIs(other, self.sofa)
        self.assertTrue(check["feasible"] and check["clear_ok"])
        self.assertLess(abs(check["path_m"] - self.own["route"]["sage"]["astar_path_m"]), 1.5)

    def test_shorter_own_task_gets_the_shorter_goal(self):
        short_own = task("own", (8.0, 0.0), "lamp", path_m=4.2)
        other, _ = pairs.other_goal(self.planner, short_own, self.pool, RADIUS)
        self.assertIs(other, self.tv)

    def test_no_eligible_goal_returns_none(self):
        self.assertIsNone(pairs.other_goal(self.planner, self.own, self.pool[:5], RADIUS))

    def test_pair_shares_start_and_gets_its_own_budget_and_reference_path(self):
        other, check = pairs.other_goal(self.planner, self.own, self.pool, RADIUS)
        own, swapped = pairs.pair_routes(3, self.own, other, check)
        self.assertEqual((own["name"], swapped["name"]), ("p03_own", "p03_other"))
        self.assertEqual(swapped["spawn"], own["spawn"])
        self.assertEqual(swapped["waypoint"], other["route"]["waypoint"])
        self.assertEqual(own["max_steps"], 60)
        self.assertEqual(swapped["max_steps"], check["steps_estimate"])
        self.assertEqual(own["sage"]["instructions"], [self.own["instruction"]])
        self.assertEqual(swapped["sage"]["instructions"], [other["instruction"]])
        # run_vln 只认首尾贴着起点和目标的参考路径，不合格的会被悄悄丢掉，nDTW 就没有了。
        self.assertIsNotNone(vln._matching_reference_path(swapped, swapped["ref_path"]))


class SceneFileTests(unittest.TestCase):
    def test_tasks_take_one_instruction_per_route_of_the_split(self):
        train, test = task("tr_1", (8.0, 4.0), "sofa")["route"], task("ti_1", (3.0, 4.0), "tv")["route"]
        test["sage"]["split"] = "test_Instruction_Unseen"
        tasks = pairs.tasks_of({"name": "s", "routes": [test, train]})
        self.assertEqual([t["route"]["name"] for t in tasks], ["tr_1"])
        self.assertIn(tasks[0]["instruction"], train["sage"]["instructions"])

    def test_scene_points_at_source_files_and_starts_with_first_route(self):
        source = {"name": "s", "ply": "scene.ply", "collision": {"source": "mesh", "geometry": "mesh.ply"},
                  "routes": ["old"], "multi_stage_routes": ["old"], "spawn": {}, "waypoint": {}, "max_steps": 1}
        first = task("p00_own", (8.0, 4.0), "sofa")["route"]
        scene = pairs.pairs_scene(source, "/data/s", [first, first])
        self.assertEqual(scene["ply"], "/data/s/scene.ply")
        self.assertEqual(scene["collision"], {"source": "mesh", "geometry": "/data/s/mesh.ply"})
        self.assertEqual((scene["spawn"], scene["waypoint"], scene["max_steps"]),
                         (first["spawn"], first["waypoint"], first["max_steps"]))
        self.assertEqual((len(scene["routes"]), scene["multi_stage_routes"]), (2, []))
        self.assertEqual(source["collision"]["geometry"], "mesh.ply")


class ScoreTests(unittest.TestCase):
    def test_crashed_episode_counts_as_failed_half_of_its_pair(self):
        flown = [{"scene": "s", "route_name": "p00_own", "success": True},
                 {"scene": "s", "route_name": "p00_other", "success": True},
                 {"scene": "s", "route_name": "p01_own", "success": True},
                 {"scene": "t", "route_name": "p00_own", "success": False},
                 {"scene": "t", "route_name": "p00_other", "success": True}]
        crashed = [{"scene": "s", "route_name": "p01_other", "error": "RuntimeError: boom"}]
        with tempfile.TemporaryDirectory() as run_dir:
            with open(os.path.join(run_dir, "episodes.jsonl"), "w", encoding="utf-8") as f:
                f.writelines(json.dumps(row) + "\n" for row in flown)
            with open(os.path.join(run_dir, "vln_eval.json"), "w", encoding="utf-8") as f:
                json.dump({"failures": crashed}, f)
            result = pairs.pair_results(run_dir)
        self.assertEqual(result, {("s", "p00"): {"own": True, "other": True},
                                  ("s", "p01"): {"own": True, "other": False},
                                  ("t", "p00"): {"own": False, "other": True}})

    def test_instruction_effect_scores_the_other_sentence_against_this_goal(self):
        # 三对任务都从原点出发，own 的目标在 (5, 0)，other 的目标在 (0, 5)。
        #   p00 两句都飞到了各自的目标：跟着指令走。
        #   p01 两句都停在 own 的目标：没读指令。
        #   p02 own 那一集撞了，other 那一集跑崩了没有记录。
        stops = {"p00_own": (5.0, 0.2), "p00_other": (0.3, 5.0), "p01_own": (5.0, 0.0), "p01_other": (4.5, 0.0), "p02_own": (5.0, 0.0)}
        goals = {"own": (5.0, 0.0), "other": (0.0, 5.0)}
        with tempfile.TemporaryDirectory() as run_dir:
            routes = [{"name": f"p{number:02d}_{kind}", "waypoint": {"x": goals[kind][0], "y": goals[kind][1]}}
                      for number in range(3) for kind in ("own", "other")]
            with open(os.path.join(run_dir, "scene.json"), "w", encoding="utf-8") as f:
                json.dump({"name": "s", "reach_radius_m": RADIUS, "routes": routes}, f)
            with open(os.path.join(run_dir, "vln_eval.json"), "w", encoding="utf-8") as f:
                json.dump({"scenes": [os.path.join(run_dir, "scene.json")], "failures": []}, f)
            rows = []
            for name, (x, y) in stops.items():
                os.makedirs(os.path.join(run_dir, "s", name))
                with open(os.path.join(run_dir, "s", name, "oracle.jsonl"), "w", encoding="utf-8") as f:
                    f.write(json.dumps({"pose_gt": {"x": 0.0, "y": 0.0}}) + "\n" + json.dumps({"pose_gt": {"x": x, "y": y}}) + "\n")
                goal = goals[name.rsplit("_", 1)[1]]
                collided = name == "p02_own"
                rows.append({"scene": "s", "route_name": name, "dir": f"/elsewhere/s/{name}", "stopped": True, "collision": collided,
                             "success": not collided and float(np.hypot(x - goal[0], y - goal[1])) <= RADIUS})
            with open(os.path.join(run_dir, "episodes.jsonl"), "w", encoding="utf-8") as f:
                f.writelines(json.dumps(row) + "\n" for row in rows)
            effect = pairs.instruction_effect(run_dir)
        self.assertEqual(effect, [(True, False), (True, False),      # p00：自己的指令成功，换一句就不在这儿了
                                  (True, True), (False, False),      # p01：own 的目标换不换指令都到；other 的目标怎么都不到
                                  (False, False), (False, False)])   # p02：撞了的不算停在目标；没有记录的按否算

    def test_mcnemar_is_the_exact_two_sided_binomial_test(self):
        self.assertEqual(pairs.mcnemar_p(0, 0), 1.0)
        self.assertEqual(pairs.mcnemar_p(3, 3), 1.0)
        self.assertAlmostEqual(pairs.mcnemar_p(5, 0), 2 / 2 ** 5)
        self.assertAlmostEqual(pairs.mcnemar_p(0, 5), 2 / 2 ** 5)
        self.assertAlmostEqual(pairs.mcnemar_p(9, 1), 2 * (1 + 10) / 2 ** 10)


if __name__ == "__main__":
    unittest.main()
