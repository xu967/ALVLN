"""在 CPU 上隔离相机、飞行与验收，核对策略实际看到的内容和计费边界。"""
from concurrent.futures import Future
from hashlib import sha256
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from proto import doorway_sampling as sampling


class Flight:
    def __init__(self, spawn):
        self.spawn = spawn
        self.dyn = self
        self.actions = []
        self.closed = False

    def camera_viewmat(self, nav_to_world):
        return self.spawn["pixel"] + len(self.actions)

    def step(self, action, stop):
        hit = len(self.actions) + 1 == self.spawn.get("collision_at")
        if not self.actions and "override" in self.spawn:
            action = self.spawn["override"]
        self.actions.append(dict(action_executed=action, stop_requested=stop, collision=hit))
        return hit

    def snapshot(self):
        return self.spawn, {"pose": [99, 98, 97]}, self.actions.copy(), [a["action_executed"] for a in self.actions]

    def close(self):
        self.closed = True


class Policy:
    def __init__(self):
        self.calls = []

    def step(self, image, sentence, previous, state, *, language_motion):
        self.calls.append((image[:, 0, 0].tolist(), sentence[:, 0].tolist(), previous.tolist(),
                           state, language_motion, torch.is_grad_enabled()))
        # 运动均匀。贪心时出门句先普通中立再停，留室句首窗即停。
        k = state or 0
        stop = -((sentence[:, 0] == 10) & (k == 0)).float()
        return torch.zeros(len(image), 4), stop, k + 1


class ImmediatePool:
    @staticmethod
    def submit(function, *args):
        job = Future()
        job.set_result(function(*args))
        return job


class TestDoorwaySampling(unittest.TestCase):
    def setUp(self):
        self.flights = []
        self.enterContext(patch.object(sampling.roll, "Flight", side_effect=self._start))
        self.branches = self.enterContext(patch.object(sampling.roll, "branches", side_effect=self._grade))
        self.greedy = self.enterContext(patch.object(sampling.roll, "greedy", return_value=({"success": True}, 777)))
        self.camera = Mock()
        self.camera.render_rgb_tensor.side_effect = lambda pixel: torch.full((1, 1, 3), pixel, dtype=torch.uint8)
        words = torch.tensor([[10.], [20.]]).expand(2, 2560)
        self.sampler = sampling.Sampler(self.camera, lambda rgb: rgb[0, 0, 0].float().expand(25, 768),
                                        words, ImmediatePool())
        self.policy = Policy()
        self.views = [dict(view=f"Ff00{i}", group="Ff00", region="far", spawn={"pixel": 10 + i * 10})
                      for i in range(2)]
        self.uniform = np.full((2, 64), .625)

    def _start(self, spawn):
        flight = Flight(spawn)
        self.flights.append(flight)
        return flight

    @staticmethod
    def _grade(snapshot, goal):
        size = len(snapshot[2])
        marks = {None: "AB", "after": "A-", "before": "-B"}[goal]
        return (marks * 32)[:size], 900 * size

    def test_sampling_uses_actual_motion_and_never_renders_after_first_collision(self):
        self.views[0]["spawn"].update(collision_at=1)
        self.views[1]["spawn"].update(collision_at=3, override=3)
        self.uniform[1, 0] = .375
        rows, images, online, timing = self.sampler.collect(
            self.policy, False, self.views, [1, 0], self.uniform, "train", 7)
        self.assertEqual([r["actions"] for r in rows], [[2], [3, 2, 2]])
        self.assertEqual([r["status"] for r in rows], ["A", "ABA"])
        self.assertTrue(all(r["collision"] and not r["stop"] and r["rep"] == 7 for r in rows))
        self.assertEqual([c.args[1] for c in self.branches.call_args_list], [None, None])
        self.assertEqual(self.policy.calls, [
            ([10, 20], [20, 10], [4, 4], None, False, False),
            ([0, 21], [20, 10], [2, 3], 1, False, False),
            ([0, 22], [20, 10], [0, 2], 2, False, False),
        ])
        self.assertEqual(self.camera.render_rgb_tensor.call_count, 4)
        self.assertEqual(images[0, 1:].count_nonzero(), 0)
        self.assertEqual(online[1, 0].tolist(), [0, 0, 0, 0, -1])
        self.assertEqual((timing["windows"], timing["steps"]), (4, 3600))
        self.assertTrue(all(f.closed for f in self.flights))
        self.greedy.assert_not_called()

    def test_diagnostic_finishes_all_64_motions_and_only_grades_the_source(self):
        rows, _, _, timing = self.sampler.collect(self.policy, True, self.views, [0, 1], self.uniform, "sample", 3)
        self.assertEqual([c.args[1] for c in self.branches.call_args_list], ["after", "before"])
        self.assertEqual([r["status"] for r in rows], ["A-" * 32, "-B" * 32])
        self.assertEqual(timing["windows"], 128)
        self.assertTrue(all(r["actions"] == [2] * 64 and not r["stop"] and not r["collision"] for r in rows))
        self.assertEqual(self.policy.calls[-1], ([73, 83], [10, 20], [2, 2], 63, True, False))

    def test_greedy_neutral_is_not_stop_and_new_flights_start_empty(self):
        args = self.policy, True, self.views, [0, 1], None, "greedy", 0
        rows, _, _, timing = self.sampler.collect(*args)
        self.assertEqual([r["actions"] for r in rows], [[0, 0], [0]])
        self.assertEqual([a["stop_requested"] for a in self.flights[0].actions], [False, True])
        self.assertTrue(all(r["stop"] and r["result"]["success"] for r in rows))
        self.assertEqual([c.args[1] for c in self.greedy.call_args_list], ["before", "after"])
        self.assertEqual(timing["steps"], sum(sampling.roll.cost(n) + 777 for n in (1, 2)))
        self.branches.assert_not_called()
        self.assertEqual(self.sampler.collect(*args)[0], rows)
        self.assertEqual(self.policy.calls[0], self.policy.calls[2])

    def test_invalid_collection_is_rejected_before_takeoff(self):
        bad = [("greedy", [0, 1], self.uniform), ("train", [0, 1], None), ("sample", [0, 1], None),
               ("other", [0, 1], self.uniform), ("train", [0], self.uniform), ("train", [-1, 0], self.uniform),
               ("train", [0, 2], self.uniform), ("train", [0, True], self.uniform),
               ("train", [0, 1], self.uniform[:, :-1]), ("sample", [0, 1], self.uniform.tolist())]
        for value in (float("nan"), float("inf"), -.1, 1.):
            invalid = self.uniform.copy()
            invalid[-1, -1] = value
            bad.append(("sample", [0, 1], invalid))
        for kind, sources, uniform in bad:
            with self.subTest(kind=kind, sources=sources), self.assertRaises(ValueError):
                self.sampler.collect(self.policy, True, self.views, sources, uniform, kind, 0)
        self.assertFalse(self.flights)

    def test_misaligned_stop_branches_fail_after_closing_flights(self):
        self.branches.side_effect = lambda snapshot, goal: ("-", 1)
        with self.assertRaisesRegex(ValueError, "停机分支"):
            self.sampler.collect(self.policy, True, self.views, [0, 1], self.uniform, "train", 0)
        self.assertTrue(all(f.closed for f in self.flights))

    def test_motion_cdf_boundaries_and_greedy_stop(self):
        move = torch.zeros(4, 4)
        stop = torch.tensor([-1., 0., 2., -3.])
        uniform = np.array([0., .25, .5, .75])
        self.assertEqual(sampling.commands(move, stop, uniform), ([0, 1, 2, 3], [False] * 4))
        move[:, 3] = 1.
        self.assertEqual(sampling.commands(move, stop, None), ([3, 0, 0, 3], [False, True, True, False]))
        self.assertEqual(sampling.commands(move, stop, uniform), ([0, 1, 2, 3], [False] * 4))
        self.assertEqual(sampling.commands(move, stop, np.full(4, .6)), ([3] * 4, [False] * 4))
        for invalid in (move, stop):
            with self.assertRaisesRegex(ValueError, "分数"):
                invalid.flatten()[0] = float("nan")
                sampling.commands(move, stop, uniform)
            invalid.flatten()[0] = 0.

    def test_streams_are_reproducible_and_batch_order_is_irrelevant(self):
        sources, draws = sampling.draws(2, 7, 24)
        self.assertEqual((set(sources), len(sources), draws.shape), ({0, 1}, 24, (24, 64)))
        self.assertTrue(np.all((draws >= 0) & (draws < 1)))
        for stream, batch in ((1, 7), (3, 7), (2, 8)):
            self.assertFalse(np.array_equal(sampling.draws(stream, batch, 24)[1], draws))
        again, repeated = sampling.draws(2, 7, 24)
        self.assertEqual(again, sources)
        np.testing.assert_array_equal(repeated, draws)

    def test_signed_registry_holds_out_whole_positions_before_training(self):
        rows = []
        for region, size in (("near", 16), ("far", 24), ("side", 24)):
            for i in range(size):
                group = f"F{region[0]}{i:02d}"
                rows.extend(dict(group=group, region=region, view=group + v, role="fit") for v in "01")
        path = Mock()
        raw = json.dumps(rows[::-1]).encode()
        path.read_bytes.return_value = raw
        with patch.object(sampling, "FIT_SHA", sha256(raw).hexdigest()):
            near, outer = sampling.views(path)
            path.read_bytes.return_value = raw + b" "
            with self.assertRaisesRegex(ValueError, "清单"):
                sampling.views(path)
        self.assertEqual((len(near), len(outer)), (24, 72))
        held = "Fn04 Fn01 Fn09 Fn14 Ff12 Ff06 Ff19 Ff16 Ff01 Ff21 Fs11 Fs22 Fs20 Fs12 Fs04 Fs07".split()
        allowed = [r for r in rows if r["group"] not in held]
        self.assertEqual(near + outer, sorted(allowed, key=lambda r: (r["region"] != "near", r["view"])))
        rows[0]["role"] = "dev"
        raw = json.dumps(rows).encode()
        path.read_bytes.return_value = raw
        with patch.object(sampling, "FIT_SHA", sha256(raw).hexdigest()), self.assertRaisesRegex(ValueError, "划分"):
            sampling.views(path)


if __name__ == "__main__":
    unittest.main()
