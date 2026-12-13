#!/usr/bin/env python3
"""tools/make_same_start_pairs.py 的单测。纯 numpy，不需要 GPU 和真实场景。

  python3 tools/test_make_same_start_pairs.py
"""
import contextlib
import importlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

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
    if path_m is None:
        path_m = float(np.hypot(goal_xy[0] - SPAWN["x"], goal_xy[1]))
    route = {"name": name, "spawn": dict(SPAWN), "waypoint": {"x": goal_xy[0], "y": goal_xy[1], "z": 2.0},
             "max_steps": 60, "ref_path": [[SPAWN["x"], SPAWN["y"]], list(goal_xy)],
             "sage": {"split": "train", "astar_path_m": path_m, "instructions": [
                 {"instruction_type": "Relative_Relationship", "start": "door", "end": end, "text": f"go to the {end}"},
                 {"instruction_type": "Attribute-based", "start": "door", "end": end, "text": f"find the {end}"}]}}
    return {"route": route, "instruction_index": 0, "instruction": route["sage"]["instructions"][0]}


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
        other = pairs.other_goal(self.planner, self.own, self.pool, RADIUS)
        self.assertIs(other, self.sofa)

    def test_shorter_own_task_gets_the_shorter_goal(self):
        short_own = task("own", (8.0, 0.0), "lamp", path_m=4.2)
        other = pairs.other_goal(self.planner, short_own, self.pool, RADIUS)
        self.assertIs(other, self.tv)

    def test_no_eligible_goal_returns_none(self):
        self.assertIsNone(pairs.other_goal(self.planner, self.own, self.pool[:5], RADIUS))

    def test_wrong_start_or_unreachable_own_is_rejected(self):
        far = task("elsewhere", (8.0, 4.0), "sofa")
        far["route"]["spawn"]["yaw_deg"] = 15.0
        wrong = task("same_pose", (8.0, 4.0), "sofa")
        wrong["instruction"]["start"] = "staircase"
        self.assertIsNone(pairs.other_goal(self.planner, self.own, [far, wrong], RADIUS))
        self.assertIsNone(pairs.other_goal(self.planner, task("blocked", (5.0, 0.0), "lamp"), [self.sofa], RADIUS))

    def test_one_pair_per_real_start_preserves_both_paths_and_shares_budget(self):
        long_task = task("long", (8.0, 4.0), "sofa")
        long_task["route"]["max_steps"] = 99
        routes = pairs.select_pairs(self.planner, [self.own, long_task, self.tv], RADIUS, 10)
        own, swapped = routes
        self.assertEqual((own["name"], swapped["name"]), ("p00_own", "p00_other"))
        self.assertEqual(swapped["spawn"], own["spawn"])
        self.assertEqual((own["max_steps"], swapped["max_steps"]), (99, 99))
        self.assertEqual(self.own["route"]["max_steps"], 60)
        for result, source in zip(routes, (self.own, long_task)):
            self.assertEqual(result["source_route"], source["route"]["name"])
            self.assertEqual(result["source_instruction_index"], 0)
            self.assertEqual(result["sage"]["instructions"], [source["instruction"]])
            self.assertEqual(result["ref_path"], source["route"]["ref_path"])
            self.assertIsNotNone(vln._matching_reference_path(result, result["ref_path"]))


class SceneFileTests(unittest.TestCase):
    def test_both_sides_use_only_development_routes_and_original_relationship_sentences(self):
        routes = [task(f"tr_{i}", (8.0, 4.0), "sofa")["route"] for i in range(60)]
        test = task("ti_1", (3.0, 4.0), "tv")["route"]
        test["sage"]["split"] = "test_Instruction_Unseen"
        routes[25]["sage"]["instructions"].reverse()
        routes[26]["sage"]["instructions"].pop(0)
        scene = {"name": "s", "routes": [test, *routes]}
        warning = io.StringIO()
        with contextlib.redirect_stderr(warning):
            tasks = pairs.tasks_of(scene)
        self.assertIn("tr_26", warning.getvalue())
        self.assertEqual([t["route"]["name"] for t in tasks], [f"tr_{i}" for i in range(25, 55) if i != 26])
        self.assertEqual(tasks[0]["instruction_index"], 1)
        self.assertEqual(tasks[0]["instruction"], routes[25]["sage"]["instructions"][1])
        for skip in (0, 24, 55):
            with self.assertRaises(ValueError):
                pairs.tasks_of(scene, skip=skip)

    def test_scene_points_at_source_files_and_starts_with_first_route(self):
        source = {"name": "s", "ply": "scene.ply", "collision": {"source": "mesh", "geometry": "mesh.ply"},
                  "routes": ["old"], "multi_stage_routes": ["old"], "spawn": {}, "waypoint": {}, "max_steps": 1}
        first = task("p00_own", (8.0, 4.0), "sofa")["route"]
        scene = pairs.pairs_scene(source, "/data/s", [first, first])
        self.assertEqual(scene["pair_protocol"], "same_start.v3")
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
                json.dump({"scenes": [os.path.join(run_dir, "scene.json")],
                           "failures": [{"scene": "s", "route_name": "p02_other", "error": "boom"}]}, f)
            rows = []
            for name, (x, y) in stops.items():
                folder = Path(run_dir, "s", name)
                folder.mkdir(parents=True)
                poses = [{"x": 0.0, "y": 0.0}, {"x": x, "y": y}]
                (folder / "oracle.jsonl").write_text("".join(json.dumps({"pose_gt": p}) + "\n" for p in poses))
                goal = goals[name.rsplit("_", 1)[1]]
                collided = name == "p02_own"
                rows.append({"scene": "s", "route_name": name, "dir": f"/elsewhere/s/{name}", "stopped": True, "collision": collided,
                             "success": not collided and float(np.hypot(x - goal[0], y - goal[1])) <= RADIUS})
            with open(os.path.join(run_dir, "episodes.jsonl"), "w", encoding="utf-8") as f:
                f.writelines(json.dumps(row) + "\n" for row in rows)
            effect = pairs.instruction_effect(run_dir)
        self.assertEqual(effect, [(True, False), (True, False),      # p00：自己的指令成功，换一句就不在这儿了
                                  (True, True), (False, False),      # p01：own 的目标换不换指令都到；other 的目标怎么都不到
                                  (False, False), (False, False)])   # p02：撞了的不算停在目标；明确跑崩的按否算

    def test_limited_run_counts_only_requested_pairs_and_tests_only_own(self):
        # 场景有 40 对，仅飞 20 对。原始任务 8 次成功、换目标 4 次，只有第 0 对双成功。
        with tempfile.TemporaryDirectory() as out:
            root = Path(out)
            scene = root / "scene.json"
            routes = [{"name": f"p{i:02d}_{side}", "waypoint": {"x": x, "y": 0.0}}
                      for i in range(40) for side, x in (("other", -5.0), ("own", 5.0))]
            scene.write_text(json.dumps({"name": "s", "reach_radius_m": 1, "routes": routes}))
            rows = []
            for i in range(20):
                rows.append(self._stop(root, i, "own", 5 if i < 8 else 0))
                rows.append(self._stop(root, i, "other", self._other_x(i)))
            report = {"scenes": [str(scene)], "failures": [], "overall": {"n_requested": 40}}
            (root / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)))
            for manifest in ({}, {"requests": rows[1::2] + rows[::2]}):
                (root / "vln_eval.json").write_text(json.dumps({**report, **manifest}))
                self.assertEqual(self._score(out)[:11],
                                 ["20", "0.400", "0.200", "0.050", "40", "12", "2", "0.03125", "6", "0", "0"])

            for row in rows:
                row["scene_sha256"] = "stale"
            (root / "vln_eval.json").write_text(json.dumps({**report, "requests": rows}))
            with self.assertRaisesRegex(ValueError, "飞行后发生变化"):
                self._score(out)

    @staticmethod
    def _score(out):
        capture = io.StringIO()
        with contextlib.redirect_stdout(capture):
            pairs.score(SimpleNamespace(run_dir=[out]))
        return capture.getvalue().splitlines()[1].split("\t")

    @staticmethod
    def _other_x(i):
        if i in (0, 8, 9, 10):
            return -5
        return 5 if i in (1, 2) else 0

    @staticmethod
    def _stop(root, i, side, x):
        name = f"p{i:02d}_{side}"
        path = root / "s" / name
        path.mkdir(parents=True)
        (path / "oracle.jsonl").write_text(json.dumps({"pose_gt": {"x": x, "y": 0}}))
        return {"scene": "s", "route_name": name, "dir": str(path), "stopped": True, "collision": False,
                "success": x == (5 if side == "own" else -5)}

    def test_rejects_missing_duplicate_unpaired_or_unknown_requests_and_count_mismatch(self):
        own = {"scene": "s", "route_name": "p00_own", "success": True}
        other = {**own, "route_name": "p00_other"}
        cases = [
            ([own], {}), ([own, own, other], {}), ([own, {**other, "route_name": "p00_fake"}], {}),
            ([own, other], {"requests": [own, own]}), ([own, other], {"requests": [own]}),
            ([own], {"requests": [own, other]}), ([own, other], {"failures": [other]}),
            ([own, other], {"overall": {"n_requested": 4}}),
            ([own, other], {"requests": [{**own, "seed": 1}, {**other, "seed": 2}]}),
            ([own, other], {"requests": [{**own, "seed": 1}, {**other, "seed": 1}]}),
        ]
        with tempfile.TemporaryDirectory() as out:
            for rows, report in cases:
                self._assert_invalid(out, rows, report)

    def _assert_invalid(self, out, rows, report):
        root = Path(out)
        (root / "vln_eval.json").write_text(json.dumps({"failures": [], **report}))
        (root / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        with self.assertRaises(ValueError):
            pairs.pair_results(out)

    def test_mcnemar_is_the_exact_two_sided_binomial_test(self):
        self.assertEqual(pairs.mcnemar_p(0, 0), 1.0)
        self.assertEqual(pairs.mcnemar_p(3, 3), 1.0)
        self.assertAlmostEqual(pairs.mcnemar_p(5, 0), 2 / 2 ** 5)
        self.assertAlmostEqual(pairs.mcnemar_p(0, 5), 2 / 2 ** 5)
        self.assertAlmostEqual(pairs.mcnemar_p(9, 1), 2 * (1 + 10) / 2 ** 10)


if __name__ == "__main__":
    unittest.main()
