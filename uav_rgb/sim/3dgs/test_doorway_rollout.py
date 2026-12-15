"""用合成动力学核对冷复演、来源句隔离和物理预算，沿用真实的门洞评分器。"""
from contextlib import closing
from importlib import import_module
import math
import pickle
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

roll = import_module("sim.3dgs.doorway_rollout")
door = roll.door
SPAWN = dict(door.SPAWN, x=4.2, y=.9)


class Motion:
    """一窗前进恰好出框，其余动作悬停。"""
    def __init__(self, scene, params, seed):
        self.z = scene["spawn"]["z"]
        self.trace = []
        self.proc = SimpleNamespace(returncode=None)
        self.takeoff_s = 6.09
        self.velocity = dict(vx=0., vy=0., yaw=0.)

    def reset(self, x, y, yaw, episode):
        self.x, self.y = x, y
        return {"pose": (x, y, self.z)}

    def step(self, command, dt):
        k = len(self.trace) // 5
        for _ in range(5):
            self.x -= .2 if command == 1 else 0
            self.trace.append(dict(step=k, action=command, t=(len(self.trace) + 1) / 10,
                                   pos=[self.x, self.y, self.z], vel=[0., 0., 0.]))
        return self.velocity

    def close(self):
        self.proc.returncode = 0


class TestRollout(unittest.TestCase):
    def setUp(self):
        self.grid = Mock()
        self.grid.spawn_ok.return_value = True
        self.grid.sweep_path.return_value = (False, None)
        self.enterContext(patch.multiple(roll, world={}, occ=self.grid))
        self.enterContext(patch.object(door, "CfSitlDynamics", Motion))

    def motion(self, *commands):
        flight = self.enterContext(closing(roll.Flight(SPAWN)))
        for command in commands:
            if flight.step(command):
                break
        return pickle.loads(pickle.dumps(flight.snapshot()))

    def test_opposite_goals_share_physics_only_during_training(self):
        snap = self.motion(1, 0)
        ticks = 7090 + 9590 + 10090
        self.assertEqual(roll.branches(snap), ("BA", ticks))
        for goal, expected in (("after", "-A"), ("before", "B-")):
            with patch.object(door, "evaluate", wraps=door.evaluate) as evaluate:
                self.assertEqual(roll.branches(snap, goal), (expected, ticks))
                self.assertEqual([c.args[0] for c in evaluate.call_args_list], [goal, goal])
        with self.assertRaises(ValueError):
            roll.branches(snap, "other")

    def test_first_collision_still_allows_stop_before_that_action(self):
        self.grid.sweep_path.side_effect = lambda points: (points[-1][0] < 3.5, None)
        snap = self.motion(1, 2)
        self.assertEqual(roll.branches(snap), ("B", 6590 + 9590))
        result, ticks = roll.greedy(snap, "after")
        self.assertEqual((result["failed"], ticks), (["collision"], 6590))

    def test_stop_collision_skips_coast_but_late_collision_pays_all_six_windows(self):
        snap = self.motion(0)
        self.grid.sweep_path.return_value = (True, None)
        self.assertEqual(roll.branches(snap), ("C", 6590 + 6590))
        self.grid.sweep_path.side_effect = lambda points: (len(points) == 31, None)
        self.assertEqual(roll.branches(snap), ("L", 6590 + 9590))
        with closing(roll.Flight(SPAWN)) as flight:
            self.assertFalse(flight.step(0, stop=True))
            result, ticks = roll.greedy(flight.snapshot(), "before")
        self.assertTrue(result["delayed_collision"])
        self.assertFalse(result["success"])
        self.assertEqual(ticks, 9590)

    def test_last_window_stop_and_timeout_are_distinct(self):
        with closing(roll.Flight(SPAWN)) as flight:
            for _ in range(63):
                flight.step(0)
            flight.step(0, stop=True)
            snap = flight.snapshot()
            with self.assertRaises(ValueError):
                flight.step(0)
        result, ticks = roll.greedy(snap, "before")
        self.assertEqual((result["success"], result["stop_s"], ticks), (True, 31.5, 41090))
        with self.assertRaises(ValueError):
            roll.branches(snap)
        timeout = self.motion(*([0] * 64))
        result, ticks = roll.greedy(timeout, "before")
        self.assertEqual((result["failed"], ticks), (["no_stop"], 38090))
        self.assertEqual(roll.branches(timeout)[0], "B" * 64)

    def test_rejects_mismatched_reset_or_prefix(self):
        snap = self.motion(1, 0)
        snap[3][0]["pos"][0] += .01
        with self.assertRaisesRegex(RuntimeError, "前缀"):
            roll.branches(snap)
        snap = self.motion(1)
        snap[1].clear()
        with self.assertRaisesRegex(RuntimeError, "READY"):
            roll.greedy(snap, "before")
        with self.assertRaisesRegex(RuntimeError, "前缀"):
            roll.branches(snap)

    def test_invalid_action_never_reaches_dynamics(self):
        flight = self.enterContext(closing(roll.Flight(SPAWN)))
        for cmd, stop in ((True, False), (4, False), (1, True), (0, 1)):
            with self.assertRaises(ValueError):
                flight.step(cmd, stop)
        self.assertFalse(flight.dyn.trace)
        self.grid.sweep_path.return_value = (True, None)
        self.assertTrue(flight.step(0))
        with self.assertRaises(ValueError):
            flight.step(0)
        for n in (-1, True, 71):
            with self.assertRaises(ValueError):
                roll.cost(n)

    def test_changed_takeoff_closes_process(self):
        dyn = Motion({"spawn": SPAWN}, None, 421)
        dyn.takeoff_s += .01
        with patch.object(door, "CfSitlDynamics", return_value=dyn), self.assertRaisesRegex(RuntimeError, "起飞"):
            roll.Flight(SPAWN)
        self.assertEqual(dyn.proc.returncode, 0)

    def test_only_consecutive_backward_motion_under_forward_aborts(self):
        with closing(roll.Flight(SPAWN)) as flight:
            flight.dyn.velocity.update(vx=-.4, vy=0., yaw=math.pi / 2)
            flight.step(1)
            flight.step(1)  # 侧滑不计入倒飞。
            flight.dyn.velocity.update(vy=-.2)
            flight.step(1)
            flight.step(2)
            flight.step(1)
            with self.assertRaisesRegex(RuntimeError, "倒飞"):
                flight.step(1)

    def test_validate_environment_before_flight(self):
        identity = dict(split="train", geometry_gid="c8e12ade08798e73", scene_json_sha256=roll.SCENE_SHA256)
        self.enterContext(patch.object(roll.run, "load_apartment", return_value=({}, identity)))
        digest = self.enterContext(patch.object(roll.run.collect, "_sha256", return_value="other"))
        with self.assertRaisesRegex(ValueError, "固件"):
            roll.load("scene.json")
        identity["split"] = "val"
        with self.assertRaisesRegex(ValueError, "场景"):
            roll.load("scene.json")
        digest.assert_called_once()
