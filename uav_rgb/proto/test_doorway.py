"""不用模型权重，直接检查穿门策略的观测边界和动作历史。"""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from proto import doorway as pilot


def frame(i):
    return np.random.default_rng(i).integers(15, 236, (640, 640, 3), dtype=np.uint8)


def distance(width=0, center=320, clear=2.):
    result = np.full((640, 640), clear, dtype=np.float32)
    result[:, center - width // 2:center + width // 2] = 10.
    return result


def panel(x=320, color=(48, 50, 52)):
    rgb = np.full((640, 640, 3), 210, np.uint8)
    rgb[:, x - 20:x + 20] = color
    return rgb


def stripe(width, *, clipped=False, color=(48, 50, 52)):
    rgb = np.full((640, 640, 3), 210, np.uint8)
    left = 640 - width if clipped else 220
    rgb[:, left:left + width] = color
    return rgb


def build(intent="after"):
    vision = Mock()
    vision.instruction.return_value = intent, [1., 0., 0., 0.]
    vision.panel_score.return_value = .99
    vision.hall_score.return_value = .99
    vision.distance.return_value = distance(120)
    return pilot.DoorwayPolicy(vision, "测试指令"), vision


class TestDoorwayPolicy(unittest.TestCase):
    def test_one_reverse_turn_only_if_it_reduces_the_overshoot(self):
        for sign, action, opposite in ((1, pilot.RIGHT, pilot.LEFT), (-1, pilot.LEFT, pilot.RIGHT)):
            for offset, expected in ((67, opposite), (47, pilot.FORWARD), (-66, pilot.FORWARD)):
                policy, vision = build()
                vision.distance.return_value = distance()
                for pos in (255, 103):
                    self.assertEqual(policy(panel(320 + sign * pos), None, None)[0], action)
                    policy.note_executed(action)
                self.assertEqual(policy(panel(320 - sign * offset), None, None)[0], expected)

    def test_centering_history_requires_two_executed_turns(self):
        for override in (pilot.LEFT, pilot.SAFE, pilot.FORWARD):
            policy, vision = build()
            vision.distance.return_value = distance()
            policy(panel(575), None, None)
            policy.note_executed(override)
            policy(panel(423), None, None)
            policy.note_executed(pilot.RIGHT)
            self.assertEqual(policy(panel(253), None, None)[0], pilot.FORWARD)

    def test_one_extra_stripe_cannot_authorize_a_reversal(self):
        for index in range(3):
            policy, vision = build()
            vision.distance.return_value = distance()
            images = [panel(575), panel(423), panel(253)]
            images[index][:, 300:320] = 48
            for image in images:
                action, _ = policy(image, None, None)
                policy.note_executed(action)
            self.assertEqual(action, pilot.FORWARD)

        policy, vision = build()
        vision.distance.return_value = distance()
        for image in (panel(575), panel(423)):
            action, _ = policy(image, None, None)
            policy.note_executed(action)
        ambiguous = panel(320)
        ambiguous[:, 232:274] = 48
        self.assertEqual(policy(ambiguous, None, None)[0], pilot.FORWARD)

    def test_reverse_only_within_calibrated_turn_count_and_angle(self):
        for n, offset, expected in ((5, 67, pilot.LEFT), (6, 67, pilot.FORWARD),
                                    (2, 52, pilot.FORWARD), (2, 53, pilot.LEFT)):
            policy, vision = build()
            vision.distance.return_value = distance()
            for x in range(423 + 20 * (n - 1), 422, -20):
                action, _ = policy(panel(x), None, None)
                self.assertEqual(action, pilot.RIGHT)
                policy.note_executed(action)
            self.assertEqual(policy(panel(320 - offset), None, None)[0], expected)

    def test_second_overshoot_does_not_start_a_turn_loop(self):
        policy, vision = build()
        vision.distance.return_value = distance()
        actions = []
        for x in (575, 423, 253, 65, 217, 387):
            action, _ = policy(panel(x), None, None)
            actions.append(action)
            policy.note_executed(action)
        self.assertEqual(actions, [pilot.RIGHT, pilot.RIGHT, pilot.LEFT, pilot.LEFT, pilot.LEFT, pilot.FORWARD])

    def test_destination_is_checked_before_selecting_a_side(self):
        from proto.doorway_vision import DoorwayVision

        door, stay = [1., 0., 0., 0.], [0., 1., 0., 0.]
        for dest, scope, side, expected in [
            ([.1, .05, .05, .8], None, None, "other"),
            ([.6, .05, .2, .15], None, None, "other"),
            (stay, None, None, "stay"),
            (door, stay, None, "stay"),
            (door, [.3, 0., .7, 0.], None, "other"),
            (door, door, [.8, .2, 0., 0.], "after"),
            (door, door, [.1, .9, 0., 0.], "before"),
            (door, door, [.35, .65, 0., 0.], "other"),
        ]:
            model = Mock()
            move = side is not None and max(side[:2]) > .7
            model._scores.side_effect = [dest, scope, side, stay, stay]
            intent, details = DoorwayVision.instruction(model, "一句指令")
            self.assertEqual(intent, expected)
            self.assertEqual(model._scores.call_count, 1 + (scope is not None) + (side is not None) + 2 * move)
            self.assertEqual([details[k] for k in ("destination", "scope", "side")], [dest, scope, side])

    def test_final_destination_checks_can_only_veto_movement(self):
        from proto.doorway_vision import DoorwayVision

        a, b, c = [1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]
        for side in (a, b):
            for checks, expected in (([a], "stay"), ([b, a], "stay"), ([b, c], "other")):
                model = Mock()
                model._scores.side_effect = [a, a, side, *checks]
                intent, _ = DoorwayVision.instruction(model, "核对最后悬停的位置")
                self.assertEqual(intent, expected)

    def test_metric_distance_is_outside_the_supported_task(self):
        from proto.doorway_vision import DoorwayVision

        for text in ("出门再飞两米", "门外 1.5 m 悬停", "前进二十厘米", "飞到门外半米停住",
                     "到门外五十公分停", "前进二分米", "出门后 4 dm 停", "出门飞４ＤＭ再停"):
            model = Mock()
            intent, scores = DoorwayVision.instruction(model, text)
            self.assertEqual((intent, scores["rejection"]), ("other", "unsupported_distance"))
            model._scores.assert_not_called()

    def test_empty_instruction_and_bad_sensor_inputs(self):
        with self.assertRaises(ValueError):
            pilot.DoorwayPolicy(Mock(), "   ")
        policy, vision = build()
        with self.assertRaises(ValueError):
            policy(frame(1), np.ones((640, 640)), None)
        with self.assertRaises(ValueError):
            policy(frame(1), None, object())
        for bad in (np.zeros((480, 640, 3), np.uint8), np.zeros((640, 640, 3), np.float32)):
            with self.assertRaises(ValueError):
                policy(bad, None, None)
        vision.distance.assert_not_called()

    def test_unsupported_and_stay_do_not_move(self):
        for intent, stop in [("stay", True), ("other", False)]:
            policy, vision = build(intent)
            self.assertEqual(policy(frame(1), None, None)[0], 0)
            self.assertEqual(policy.stop_requested, stop)
            vision.distance.assert_not_called()

    def test_entered_passage_does_not_restart_search(self):
        policy, vision = build()
        self.assertEqual(policy(frame(1), None, None)[0], 1)
        policy.note_executed(1)
        vision.distance.return_value = distance(64)
        self.assertEqual(policy(frame(2), None, None)[0], 1)
        vision.panel_score.assert_not_called()
        self.assertFalse(policy.stop_requested)

    def test_only_enter_an_opening_above_the_float32_clearance_limit(self):
        limit = np.float32(.80)
        for clear in (np.nextafter(limit, np.float32(0)), limit, np.nextafter(limit, np.float32(1))):
            policy, vision = build()
            vision.distance.return_value = distance(100, clear=clear)
            with self.subTest(clear=clear):
                self.assertEqual(policy(frame(1), None, None)[0] == pilot.FORWARD, clear > limit)

    def test_crossing_obeys_the_same_clearance_limit_as_entry(self):
        limit = np.float32(.80)
        for clear in (np.nextafter(limit, np.float32(0)), limit, np.nextafter(limit, np.float32(1))):
            policy, vision = build()
            self.assertEqual(policy(frame(1), None, None)[0], pilot.FORWARD)
            policy.note_executed(pilot.FORWARD)
            vision.distance.return_value = distance(64, clear=clear)
            expected = pilot.FORWARD if clear > limit else pilot.SAFE
            self.assertEqual(policy(frame(2), None, None)[0], expected, clear)
            self.assertFalse(policy.stop_requested)

    def test_aligned_but_obstructed_opening_cannot_fall_back_to_approach(self):
        for intent in ("before", "after"):
            for clear in (.80, .65):
                with self.subTest(intent=intent, clear=clear):
                    policy, vision = build(intent)
                    vision.distance.return_value = distance(clear=.90)
                    self.assertEqual(policy(panel(), None, None)[0], pilot.FORWARD)
                    policy.note_executed(pilot.FORWARD)
                    vision.distance.return_value = distance(100, clear=clear)
                    self.assertEqual(policy(stripe(67), None, None)[0], pilot.SAFE)
                    self.assertFalse(policy.stop_requested)

    def test_does_not_count_unexecuted_motion(self):
        policy, vision = build()
        for i in range(12):
            policy(frame(i), None, None)
            policy.note_executed(0)
        self.assertFalse(policy.stop_requested)
        self.assertEqual(policy.travel_m, 0.)
        vision.instruction.assert_called_once_with("测试指令")

    def test_dropped_or_frozen_frame_during_braking_cannot_confirm_stop(self):
        for bad in (frame(1), np.zeros_like(frame(1))):
            policy, vision = build("before")
            self.assertEqual(policy(frame(1), None, None)[0], 0)
            policy.note_executed(0)
            self.assertEqual(policy(bad, None, None)[0], 0)
            self.assertFalse(policy.stop_requested)
            self.assertEqual(policy(frame(3), None, None)[0], 0)
            self.assertFalse(policy.stop_requested)

    def test_uncertain_depth_or_lost_passage_never_blindly_advances(self):
        for bad in (distance(0), distance(90, 90), distance(100, clear=.5),
                    distance(100, clear=float("nan"))):
            policy, vision = build()
            policy(frame(1), None, None)
            policy.note_executed(1)
            vision.distance.return_value = bad
            self.assertEqual(policy(frame(2), None, None)[0], 0)
            self.assertFalse(policy.stop_requested)

    def test_wrong_room_and_blank_wall_trigger_search(self):
        policy, vision = build()
        vision.distance.return_value = distance()
        vision.panel_score.return_value = .01
        self.assertEqual(policy(frame(1), None, None)[0], 2)
        self.assertFalse(policy.stop_requested)

    def test_doorway_alignment_uses_the_image(self):
        for x, expected in [(130, 2), (510, 3)]:
            policy, vision = build()
            vision.distance.return_value = distance(100, x)
            self.assertEqual(policy(frame(1), None, None)[0], expected)
            self.assertEqual(vision.hall_score.call_count, int(x > 320))

    def test_spurious_right_opening_does_not_reverse_a_scan(self):
        policy, vision = build()
        vision.distance.return_value = distance(100, 510)
        vision.hall_score.return_value = .02
        policy.note_executed(pilot.LEFT)
        self.assertEqual(policy(frame(1), None, None)[0], pilot.LEFT)
        self.assertFalse(policy.stop_requested)

    def test_door_score_alone_cannot_trigger_approach(self):
        for image in (panel(color=(18, 6, 4)), panel(color=(170, 170, 170)), panel(140), panel(520)):
            policy, vision = build()
            vision.distance.return_value = distance()
            with patch.object(pilot, "vanishing_angle", return_value=None):
                action = policy(image, None, None)[0]
            self.assertIn(action, (pilot.LEFT, pilot.RIGHT))
            self.assertEqual(policy.phase, "find")

    def test_turn_budget_is_per_search_and_only_forward_resets_it(self):
        policy, vision = build()
        vision.distance.return_value = distance()
        vision.panel_score.return_value = .01
        for _ in range(pilot.MAX_TURNS):
            policy.note_executed(pilot.LEFT)
        self.assertEqual(policy(frame(1), None, None)[0], pilot.SAFE)
        policy.note_executed(pilot.SAFE)
        self.assertEqual(policy.turns, pilot.MAX_TURNS)
        policy.note_executed(pilot.FORWARD)
        self.assertEqual(policy.turns, 0)

    def test_current_near_obstacle_overrides_old_clear_frames(self):
        policy, vision = build()
        policy.phase = "approach"
        actions = []
        for i, clear in enumerate([2., 2., .10]):
            vision.distance.return_value = distance(clear=clear)
            actions.append(policy(frame(i), None, None)[0])
            policy.note_executed(actions[-1])
        self.assertEqual(actions[:2], [pilot.FORWARD] * 2)
        self.assertNotEqual(actions[2], pilot.FORWARD)

    def test_float32_depth_at_near_limit_cannot_advance(self):
        for clear, allowed in [(.29, False), (.30, False), (.31, True)]:
            policy, vision = build()
            policy.phase = "approach"
            vision.distance.return_value = distance(clear=clear)
            with self.subTest(clear=clear):
                self.assertEqual(policy(frame(1), None, None)[0] == pilot.FORWARD, allowed)

    def _approach_trace(self, images, *, third=.75, executed=pilot.FORWARD):
        policy, vision = build()
        policy.phase = "approach"
        actions, phases = [], []
        for i, (image, clear) in enumerate(zip(images, (.67, .52, third, .80))):
            vision.distance.return_value = distance(clear=clear)
            action, _ = policy(image, None, None)
            actions.append(action)
            phases.append(policy.last_decision["door_phase"])
            policy.note_executed(executed if i == 1 else action)
        return actions, phases

    def test_growing_edge_can_delay_the_turn_by_one_step(self):
        images = [stripe(75), stripe(89), stripe(56, clipped=True), stripe(37, clipped=True)]
        actions, phases = self._approach_trace(images)
        self.assertEqual(actions, [pilot.FORWARD] * 3 + [pilot.LEFT])
        self.assertEqual(phases, ["approach", "approach", "check_edge", "search"])
        for action in (pilot.SAFE, pilot.LEFT, pilot.RIGHT):
            self.assertNotIn("check_edge", self._approach_trace(images, executed=action)[1])
        for near in (.10, .30):
            self.assertNotEqual(self._approach_trace(images, third=near)[0][2], pilot.FORWARD)

    def test_early_range_rebound_does_not_consume_the_last_edge_check(self):
        # 同一路径变暗时测距提前反弹，门边仍连续完整、逐帧变宽。
        images = [stripe(w) for w in (67, 76, 91, 112)]
        actions, phases = self._approach_trace(images)
        self.assertEqual(actions, [pilot.FORWARD] * 4)
        self.assertEqual(phases, ["approach"] * 3 + ["check_edge"])
        images[2] = stripe(91, clipped=True)
        self.assertEqual(self._approach_trace(images)[1][-2:], ["check_edge", "search"])

    def test_current_growth_cannot_replace_incomplete_or_reversed_history(self):
        for first in (stripe(8), stripe(67, clipped=True), stripe(67, color=(80, 45, 22)), stripe(82)):
            images = [first, stripe(76), stripe(91), stripe(112)]
            self.assertEqual(self._approach_trace(images)[0][2:], [pilot.LEFT, pilot.LEFT])

    def test_missing_or_ambiguous_edges_cannot_delay_a_turn(self):
        images = [stripe(75), stripe(89), stripe(56, clipped=True)]
        for index, image in [(0, stripe(75, clipped=True)), (1, stripe(89, clipped=True)),
                             (0, stripe(75, color=(80, 45, 22))), (1, stripe(65)),
                             (2, stripe(160)), (2, stripe(6)), (2, stripe(56, color=(80, 45, 22)))]:
            case = images.copy()
            case[index] = image
            self.assertEqual(self._approach_trace(case)[0][2], pilot.LEFT)

    def _turn_at_border(self, spans, *, warmup=5, override=None, last_clear=.75):
        policy, vision = build()
        policy.phase = "approach"
        steps = [(1.42 - .15 * i, (270, 310 + i)) for i in range(warmup)]
        steps += list(zip((.67, .52, last_clear, .80), [*spans, (265, 305)]))
        result = []
        for i, (clear, (left, right)) in enumerate(steps):
            rgb = np.full((640, 640, 3), 210, np.uint8)
            rgb[:, left:right] = 48
            vision.distance.return_value = distance(clear=clear)
            action, _ = policy(rgb, None, None)
            result.append((action, policy.last_decision["door_phase"]))
            policy.note_executed(override if override is not None and i == warmup + 1 else action)
        return result[-2:]

    def test_clipped_edge_checks_one_step_only_in_cruise(self):
        left = [(83, 163), (31, 128), (0, 83)]
        right = [(640 - end, 640 - start) for start, end in left]
        for spans in (left, right):
            self.assertEqual(self._turn_at_border(spans),
                             [(pilot.FORWARD, "check_projection"), (pilot.LEFT, "search")])
            for warmup in (0, 4):
                self.assertEqual(self._turn_at_border(spans, warmup=warmup)[0][0], pilot.LEFT)
            for action in (pilot.SAFE, pilot.LEFT, pilot.RIGHT):
                self.assertNotEqual(self._turn_at_border(spans, override=action)[0][1], "check_projection")
            self.assertEqual(self._turn_at_border(spans, last_clear=.30)[0][0], pilot.LEFT)

    def test_projection_requires_one_continuous_stripe_and_a_bounded_range(self):
        for spans in (
            [(455, 539), (505, 608), (3, 59)],    # 画面另一侧出现新边
            [(455, 539), (505, 608), (0, 56)],
            [(455, 539), (505, 608), (581, 637)],  # 接近图框但仍完整
            [(455, 539), (505, 608), (610, 640)],  # 与此前的边不重叠
            [(505, 589), (475, 578), (550, 640)],  # 反向移动
            [(455, 539), (505, 615), (568, 640)],  # 估计下界太近
            [(455, 539), (505, 601), (568, 640)],  # 估计上界太远
        ):
            with self.subTest(spans=spans):
                self.assertEqual(self._turn_at_border(spans)[0], (pilot.LEFT, "search"))

    def test_before_does_not_advance_and_waits_for_a_fresh_stable_view(self):
        policy, vision = build("before")
        with patch.object(pilot, "pixel_motion", side_effect=[1., 12., 2., 1.]):
            for i in range(4):
                if i == 3:
                    vision.hall_score.return_value = .3
                self.assertEqual(policy(frame(i), None, None)[0], 0)
                policy.note_executed(0)
                self.assertFalse(policy.stop_requested)
            vision.hall_score.return_value = .99
            policy(frame(5), None, None)
            self.assertTrue(policy.stop_requested)

    def test_depth_rebound_cannot_erase_a_near_obstacle(self):
        policy, vision = build()
        policy.phase = "approach"
        with patch.object(pilot, "vanishing_angle", return_value=0.):
            for i, clearance in enumerate([1.1, .86, .68, .62, 1.6, 1.8, 2.1]):
                vision.distance.return_value = distance(clear=clearance)
                action = policy(frame(i), None, None)[0]
                policy.note_executed(action)
                if action == 2:
                    break
        self.assertEqual(action, 2)

    def test_panel_width_only_advances_the_turn_when_near(self):
        for clear, width, expected in [(.7, 180, 1), (.45, 159, 1), (.45, 160, 2), (.29, 0, 2)]:
            policy, vision = build()
            policy.phase = "approach"
            gray = np.full((640, 640, 3), 210, np.uint8)
            gray[:, 230:230 + width] = 40
            gray[0, 0] = 100
            vision.distance.return_value = distance(clear=clear)
            with self.subTest(width=width, clear=clear):
                self.assertEqual(policy(gray, None, None)[0], expected)
                self.assertEqual(policy.last_decision["edge_px"], width)

    def test_motion_requires_trackable_features(self):
        blank = np.zeros((640, 640), np.uint8)
        self.assertIsNone(pilot.pixel_motion(blank, blank))
        self.assertIsNone(pilot.vanishing_angle(blank))
        gray = frame(1)[:, :, 0].copy()
        self.assertAlmostEqual(pilot.pixel_motion(gray, np.roll(gray, 3, axis=1)), 3., delta=.2)


if __name__ == "__main__":
    unittest.main()
