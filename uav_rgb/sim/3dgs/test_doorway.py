"""用等间距的合成遥测把过线、整机出框和停稳分开验证。"""
import importlib
import unittest

door = importlib.import_module("sim.3dgs.doorway")


def flight(xs=(4.2, 4.0, 3.8, 3.7, 3.5, 3.2), y=.9, stop=True):
    def sample(i, x):
        return {"t": i / 10, "step": (i - 1) // 5, "pos": [x, y, 1.2],
                "vel": [0., 0., 0.], "action": 1 if i <= 5 else 0}

    actions = [{"pose_before": {"x": xs[0], "y": y}, "step": 0, "action_executed": 1, "stop_requested": False},
               {"pose_before": {"x": xs[-1], "y": y}, "step": 1, "action_executed": 0, "stop_requested": stop}]
    trace = [sample(i, x) for i, x in enumerate(xs[1:], 1)]
    trace.extend(sample(i, xs[-1]) for i in range(6, 11))
    coast = [sample(i, xs[-1]) for i in range(11, 41)] if stop else []
    return actions, trace, coast


class TestDoorway(unittest.TestCase):
    def test_cross_then_hover_and_matched_negative(self):
        passed = door.evaluate("after", *flight())
        self.assertTrue(passed["success"])
        self.assertAlmostEqual(passed["cross_s"], .31907)
        self.assertEqual(passed["stop_s"], .5)
        self.assertEqual(passed["hover_s"], 3.5)
        self.assertFalse(door.evaluate("before", *flight())["success"])
        before = flight([4.3] * 6)
        self.assertTrue(door.evaluate("before", *before)["success"])
        self.assertFalse(door.evaluate("after", *before)["success"])
        offset = door.evaluate("before", *flight([4.3] * 6, y=.65))
        self.assertTrue(offset["success"])
        self.assertFalse(offset["aligned_with_opening"])
        self.assertFalse(door.evaluate("before", *flight([4.9] * 6))["success"])

    def test_coasting_across_the_line_after_stop_fails(self):
        actions, trace, coast = flight([4.2] * 6)
        for row in trace[5:] + coast:
            row["pos"][0] = 3.2
        result = door.evaluate("after", actions, trace, coast)
        self.assertFalse(result["success"])
        self.assertGreater(result["cross_s"], result["stop_s"])

    def test_returning_into_trim_mid_hover_fails_even_if_both_endpoints_clear(self):
        for x in (3.47885, 3.51, 3.8):
            actions, trace, coast = flight()
            coast[9]["pos"][0] = x
            result = door.evaluate("after", actions, trace, coast)
            self.assertFalse(result["success"])
            self.assertTrue(result["reentered"])

    def test_touch_reversal_and_wrong_door(self):
        touch = flight([4.2, 4., 3.66186, 3.7, 4., 4.1])
        self.assertIsNone(door.evaluate("after", *touch)["cross_s"])
        self.assertFalse(door.evaluate("before", *touch)["success"])
        back = flight([4.2, 3.6, 3.9, 3.7, 3.5, 3.2])
        self.assertFalse(door.evaluate("after", *back)["success"])
        actions, trace, coast = flight()
        coast[0]["pos"][1] = .3
        result = door.evaluate("after", actions, trace, coast)
        self.assertIn("110", result["wrong_doors"])
        self.assertFalse(result["success"])

    def test_touch_then_real_cross_uses_second_segment(self):
        rows = flight([4.2, 3.66186, 3.85, 3.8, 3.56, 3.2])
        result = door.evaluate("after", *rows)
        self.assertTrue(result["success"])
        self.assertAlmostEqual(result["cross_s"], .3 + .1 * (3.8 - 3.66186) / .24)

    def test_sliding_off_the_door_line_is_not_a_crossing(self):
        actions, trace, _ = flight([4., 3.66186, 3.66186, 3.5, 3.4, 3.2], stop=False)
        for row in trace[1:]:
            row["pos"][1] = 1.5
        self.assertIsNone(door.evaluate("after", actions, trace, [])["cross_s"])

    def test_invalid_ready_and_action(self):
        for bad in ({"pose_before": {"x": float("nan"), "y": .9}}, {"action_executed": True}):
            actions, trace, coast = flight()
            actions[0].update(bad)
            with self.assertRaises(ValueError):
                door.evaluate("after", actions, trace, coast)

    def test_swept_body_and_corridor_bounds(self):
        self.assertFalse(door.evaluate("after", *flight(y=.67822))["success"])
        actions, trace, coast = flight([4.2, 4., 3.3, 3.25, 3.2, 3.2])
        trace[0]["pos"][1] = .49
        self.assertLess(door.evaluate("after", actions, trace, coast)["jamb_margin_m"], 0)
        for row in coast[-5:]:
            row["pos"][1] = .55
        trace[0]["pos"][1] = .9
        self.assertFalse(door.evaluate("after", actions, trace, coast)["success"])

    def test_collision_and_no_stop(self):
        self.assertFalse(door.evaluate("after", *flight(stop=False))["success"])
        self.assertFalse(door.evaluate("after", *flight(), delayed_collision=True)["success"])
        actions, trace, _ = flight(stop=False)
        actions[0]["collision"] = True
        report = door.evaluate("after", actions[:1], trace[:5], [])
        for k in ("cross_s", "full_exit_s", "jamb_margin_m"):
            self.assertIsNone(report[k])

    def test_whole_tail_speed_and_distance(self):
        actions, trace, coast = flight()
        coast[-5]["vel"][0] = .03
        self.assertFalse(door.evaluate("after", actions, trace, coast)["success"])
        coast[-5]["vel"] = [.01, 0., .04]
        result = door.evaluate("after", actions, trace, coast)
        self.assertTrue(result["success"])
        self.assertGreater(result["peak_3d_mps"], .03)
        coast[-2]["pos"][0] = 2.6
        self.assertFalse(door.evaluate("after", actions, trace, coast)["success"])

    def test_rejects_unlabelled_and_incomplete_evidence(self):
        actions, trace, coast = flight()
        for goal, extra in [("free", coast), ("after", coast[1:]), ("after", coast[::-1])]:
            with self.assertRaises(ValueError):
                door.evaluate(goal, actions, trace, extra)
        coast[-1]["vel"][0] = float("nan")
        with self.assertRaises(ValueError):
            door.evaluate("after", actions, trace, coast)

    def test_position_and_velocity_must_have_three_components(self):
        for field in ("pos", "vel"):
            for size in (0, 1, 2, 4):
                actions, trace, coast = flight()
                coast[-1][field] = [0.] * size
                with self.subTest(field=field, size=size), self.assertRaises(ValueError):
                    door.evaluate("after", actions, trace, coast)

    def test_delayed_collision_never_credits_a_crossing_during_the_invalid_coast(self):
        actions, trace, coast = flight([4.2] * 6)
        for sample in coast:
            sample["pos"][0] = 3.2
        result = door.evaluate("after", actions, trace, coast, delayed_collision=True)
        self.assertFalse(result["success"])
        self.assertEqual(result["failed"], ["collision"])
        self.assertIsNone(result["cross_s"])
        self.assertIsNone(result["full_exit_s"])
        self.assertIsNone(result["peak_xy_mps"])


if __name__ == "__main__":
    unittest.main()
