#!/usr/bin/env python3
"""场地定位罗盘里不依赖 CLIP 的部分：位姿融合、航位推算、句向量和指令分类器。只用 CPU。

  $DATA_ROOT/uav_rgb/3dgs-venv/bin/python proto/test_locator.py
"""
import importlib
import os
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from proto import locator  # noqa: E402


class PoseFusionTests(unittest.TestCase):
    def test_first_frame_takes_the_best_match(self):
        pose, misses = locator.fuse(None, 0, np.array([[1.0, 2.0, 30.0], [9.0, 9.0, 0.0]]))
        self.assertEqual((pose.tolist(), misses), ([1.0, 2.0, 30.0], 0))

    def test_takes_the_best_match_inside_the_gate_and_moves_halfway(self):
        # 最像的一张在 5 m 外（看错了地方），第二张离估计 0.4 m、差 20°，采纳第二张。
        candidates = np.array([[5.0, 0.0, 0.0], [0.4, 0.0, 20.0], [0.2, 0.0, 0.0]])
        pose, misses = locator.fuse(np.array([0.0, 0.0, 0.0]), 2, candidates)
        np.testing.assert_allclose(pose, [0.2, 0.0, 10.0])
        self.assertEqual(misses, 0)

    def test_yaw_is_blended_across_the_wraparound(self):
        pose, _ = locator.fuse(np.array([0.0, 0.0, 175.0]), 0, np.array([[0.0, 0.0, -175.0]]))
        np.testing.assert_allclose(pose, [0.0, 0.0, -180.0])      # 175° 和 −175° 只差 10°，中点是 ±180°，不是 0°
        pose, _ = locator.fuse(np.array([0.0, 0.0, 175.0]), 0, np.array([[0.0, 0.0, -170.0]]))
        np.testing.assert_allclose(pose, [0.0, 0.0, -177.5])

    def test_outliers_are_ignored_until_they_persist(self):
        far = np.array([[5.0, 0.0, 0.0], [0.0, 0.0, 90.0]])          # 一张太远，一张朝向差太多
        pose, misses = np.array([0.0, 0.0, 0.0]), 0
        for expected_misses in range(1, locator.REINIT_AFTER):
            pose, misses = locator.fuse(pose, misses, far)
            self.assertEqual((pose.tolist(), misses), ([0.0, 0.0, 0.0], expected_misses))
        pose, misses = locator.fuse(pose, misses, far)                # 连续落空够久：承认跟丢，重新开始
        self.assertEqual((pose.tolist(), misses), ([5.0, 0.0, 0.0], 0))

    def test_dead_reckoning_moves_along_the_heading(self):
        forward_m, _ = locator.STEP_MOTION[1]
        np.testing.assert_allclose(locator.dead_reckon(np.array([1.0, 1.0, 90.0]), 1), [1.0, 1.0 + forward_m, 90.0], atol=1e-9)
        turned = locator.dead_reckon(np.array([0.0, 0.0, 170.0]), 2)
        self.assertAlmostEqual(turned[2], -175.5)                     # 170° 再左转 14.5°，折回 (−180, 180]
        self.assertGreater(locator.dead_reckon(np.array([0.0, 0.0, 0.0]), 3)[2], -15.0)

    def test_dead_reckoning_scales_with_the_action_hold(self):
        forward_m = locator.STEP_MOTION[1][0]
        turn_deg = locator.STEP_MOTION[2][1]
        twice = locator.dead_reckon(np.array([0.0, 0.0, 0.0]), 1, hold_s=2 * locator.HOLD_S)
        np.testing.assert_allclose(twice, [2 * forward_m, 0.0, 0.0], atol=1e-9)
        self.assertAlmostEqual(locator.dead_reckon(np.array([0.0, 0.0, 0.0]), 2, hold_s=2 * locator.HOLD_S)[2],
                               2 * turn_deg)


class LocatorPoseTests(unittest.TestCase):
    """Locator 的位姿这一半。CLIP 和图像库用替身：每帧检索到什么由测试给。"""

    def locator(self, odometry):
        made = object.__new__(locator.Locator)
        made.device, made.odometry = torch.device("cpu"), odometry
        made.pose, made.misses, made.goal, made.estimator = None, 0, None, None
        made.vision = lambda pixel_values: SimpleNamespace(last_hidden_state=torch.ones(1, 50, locator.compass.IMAGE_DIM))
        made.site = SimpleNamespace(candidates=lambda descriptor: self.found)
        return made

    def fly(self, odometry):
        rgb = np.zeros((48, 64, 3), dtype=np.uint8)
        made = self.locator(odometry)
        self.found = np.array([[0.0, 0.0, 0.0]])
        made(rgb)
        made.note_action(1)                                      # 前进一步
        self.found = np.array([[5.0, 5.0, 90.0]])                # 下一帧检索看错了地方
        return made(rgb)["pose"]

    def test_odometry_carries_the_pose_through_a_bad_match(self):
        forward_m, _ = locator.STEP_MOTION[1]
        np.testing.assert_allclose(self.fly(odometry=True), [forward_m, 0.0, 0.0], atol=1e-9)

    def test_without_odometry_every_frame_trusts_the_best_match(self):
        self.assertEqual(self.fly(odometry=False), [5.0, 5.0, 90.0])

    def test_pose_network_replaces_the_library_lookup(self):
        made = self.locator(odometry=True)
        made.vision = made.site = None                           # 用位姿网络时不碰 CLIP 和图像库
        made.estimator = lambda rgb: np.array([1.0, 2.0, 30.0])
        rgb = np.zeros((48, 64, 3), dtype=np.uint8)
        self.assertEqual(made(rgb)["pose"], [1.0, 2.0, 30.0])
        made.note_action(1)
        made.estimator = lambda rgb: np.array([9.0, 9.0, 0.0])   # 这一帧回归错了：离推算的位置太远，不采纳
        forward_m, _ = locator.STEP_MOTION[1]
        heading = np.radians(30.0)
        np.testing.assert_allclose(made(rgb)["pose"], [1.0 + forward_m * np.cos(heading), 2.0 + forward_m * np.sin(heading), 30.0])

    def test_library_descriptors_are_the_same_read_in_chunks(self):
        tokens = np.random.default_rng(0).normal(size=(7, 50, locator.compass.IMAGE_DIM)).astype(np.float16)
        rows = np.array([0, 2, 3, 6])
        with tempfile.TemporaryDirectory() as scene_dir:
            np.save(f"{scene_dir}/clip_image.npy", tokens)
            with mock.patch.object(locator, "LIBRARY_CHUNK", 3):          # 4 行分成 3 + 1 两块
                chunked = locator.library_descriptors(scene_dir, rows, torch.device("cpu"))
        self.assertTrue(torch.allclose(chunked, locator.describe(torch.as_tensor(tokens[rows]))))


class LocatorExperimentTests(unittest.TestCase):
    def make_locator(self, **kwargs):
        with mock.patch.object(locator.compass, "load_clip", return_value=(None, None, None)):
            made = locator.Locator("unused", device="cpu", **kwargs)
        made.encode_text = mock.Mock(return_value=torch.ones(1, 2))
        made.candidates = mock.Mock(return_value=np.array([[0.0, 0.0, 0.0]]))
        made.sites["scene"] = SimpleNamespace(
            goals=[{"x": 0.8, "y": 0.0, "objects": ["lamp_1"]}, {"x": 1.0, "y": 1.0, "objects": ["door_1"]}],
            pick_goal=mock.Mock(return_value=0), goal_posterior=mock.Mock())
        return made

    @mock.patch.object(locator.geodesic, "goal_field")
    @mock.patch.object(locator.geodesic, "bearing_label", return_value=(0, 1, 0.8))
    def test_radius_is_passed_to_bearing_label(self, label, _field):
        made = self.make_locator(near_radius_m=0.9)
        planner = object()
        made.start("scene", planner, "Go to the lamp.", (0.8, 0.0))
        self.assertEqual(made(None)["near"], 1)
        label.assert_called_once_with(planner, made.field, (0.0, 0.0), 0.0, (0.8, 0.0), locator.SPEED_MPS, 0.9)

    @mock.patch.object(locator.geodesic, "goal_field")
    @mock.patch.object(locator.geodesic, "bearing_label", return_value=(0, 0, 0.8))
    def test_default_radius_and_goal_selection(self, label, _field):
        made = self.make_locator()
        made.start("scene", object(), "Go to the lamp.")
        made.site.pick_goal.assert_called_once_with("Go to the lamp.", made.encode_text.return_value)
        made.site.goal_posterior.assert_not_called()
        self.assertEqual(made(None)["goal"], "lamp_1")
        self.assertEqual(label.call_args.args[-1], 0.7)

    @mock.patch.object(locator.geodesic, "goal_field")
    @mock.patch.object(locator.geodesic, "bearing_label", return_value=(2, 1, 0.2))
    def test_abstain_only_below_margin_and_resets_at_start(self, label, field):
        made = self.make_locator(abstain_margin=0.25)
        site = made.sites["scene"]
        site.goal_posterior.side_effect = [torch.tensor([0.6, 0.4]), torch.tensor([0.375, 0.625])]
        with mock.patch("builtins.print") as log:
            made.start("scene", object(), "Go to the lamp.")
            self.assertAlmostEqual(made.goal_margin, 0.2)
            for _ in range(2):
                out = made(None)
                self.assertEqual((out["bin"], out["near"], out["goal"]), (8, 0, None))
            field.assert_not_called()
            label.assert_not_called()
            log.assert_called_once()
            self.assertIn("0.2000 < 0.25", log.call_args.args[0])
            log.reset_mock()
            made.start("scene", object(), "Go to the door.")
            self.assertEqual(made.goal_margin, 0.25)
            out = made(None)
            self.assertEqual((out["bin"], out["near"], out["goal"]), (2, 1, "door_1"))
            log.assert_not_called()
        site.pick_goal.assert_not_called()

    @mock.patch.object(locator.geodesic, "goal_field")
    @mock.patch.object(locator.geodesic, "bearing_label", return_value=(2, 1, 0.2))
    def test_near_hold_confirms_on_second_locator_frame(self, _label, _field):
        runner = importlib.import_module("sim.3dgs.run_vln")
        goal_fn = runner.LocatorGoal(self.make_locator(), "scene", object(), "", (0.2, 0.0), near_hold=2)
        self.assertEqual(goal_fn(None, None), (2, 0))
        self.assertEqual(goal_fn(None, None), (2, 1))


class InstructionTests(unittest.TestCase):
    def test_sentence_feature_ignores_padding(self):
        tokens = torch.zeros(2, 4, locator.compass.TEXT_DIM)
        tokens[0, :2, 0], tokens[1, :2, 0] = 1.0, 1.0
        tokens[1, 2:, 1] = 50.0                                       # 第二句在补位处有垃圾值
        feature = locator.sentence_feature(tokens, torch.tensor([2, 2]))
        self.assertEqual(tuple(feature.shape), (2, 2 * locator.compass.TEXT_DIM))
        self.assertTrue(torch.allclose(feature[0], feature[1]))

    def test_goal_classifier_learns_from_sentences_and_falls_back_to_names(self):
        names = torch.eye(6)[[3, 4, 5]]                               # 3 个目标的名字，互不相同
        features = torch.eye(6)[[0, 0, 1, 1, 2, 2]] + 0.01
        goal = torch.tensor([0, 0, 1, 1, 2, 2])
        weight, bias = locator.fit_goal_classifier(features, goal, names)
        self.assertEqual((features @ weight * 20 + bias).argmax(1).tolist(), goal.tolist())
        again = locator.fit_goal_classifier(features, goal, names)
        self.assertTrue(torch.equal(weight, again[0]), "同样的输入要得到同样的权重")

        # 一句例句都没有：按名字匹配，说哪个名字就选哪个目标
        weight, bias = locator.fit_goal_classifier(features[:0], goal[:0], names)
        self.assertEqual((names @ weight * 20 + bias).argmax(1).tolist(), [0, 1, 2])

    def test_flown_sentence_is_taken_out_of_the_examples_before_picking(self):
        # 3 个目标。「odd」这句有一半像 0 号目标的例句，却标给了 2 号：只有背过它才会选 2 号。
        axis = torch.eye(8)
        site = object.__new__(locator.Site)
        site.sentences = ["a0", "a1", "b0", "b1", "c0", "odd"]
        site.routes = [("train", f"tr_{i}") for i in range(6)]
        site.features = torch.stack([axis[0], axis[0], axis[1], axis[1], axis[2], axis[6] + 0.5 * axis[0]])
        site.text_goal = torch.tensor([0, 0, 1, 1, 2, 2])
        site.seen = torch.ones(6, dtype=torch.bool)
        site.names = axis[[3, 4, 5]]
        site.classifier = locator.fit_goal_classifier(site.features, site.text_goal, site.names)
        odd = site.features[5:6]
        self.assertEqual(int(site.goal_of(odd)), 2)                       # 常备分类器背过这一句
        self.assertEqual(site.pick_goal("odd", odd), 0)                   # 拿掉它重训，就按它像谁来分
        self.assertEqual(site.pick_goal(" a0 ", site.features[0:1]), 0)   # 同一个目标还有别的例句，照样选对
        self.assertEqual(site.pick_goal("没见过的句子", axis[1:2]), 1)    # 不在例句里的句子直接用常备分类器

    def test_whole_route_is_taken_out_not_just_the_flown_sentence(self):
        # 「odd」「odd2」是同一条航线的两种说法，都标给 2 号。飞「odd」时只拿掉它自己，「odd2」会让分类器背出 2 号。
        axis = torch.eye(8)
        site = object.__new__(locator.Site)
        site.sentences = ["a0", "a1", "b0", "c0", "odd", "odd2"]
        site.routes = [("train", "tr_0"), ("train", "tr_1"), ("train", "tr_2"), ("train", "tr_3"),
                       ("train", "tr_9"), ("train", "tr_9")]
        site.features = torch.stack([axis[0], axis[0], axis[1], axis[2], axis[6] + 0.5 * axis[0], axis[6] + 0.4 * axis[0]])
        site.text_goal = torch.tensor([0, 0, 1, 2, 2, 2])
        site.seen = torch.ones(6, dtype=torch.bool)
        site.names = axis[[3, 4, 5]]
        site.classifier = locator.fit_goal_classifier(site.features, site.text_goal, site.names)
        self.assertEqual(site.held_for(" odd ").tolist(), [False, False, False, False, True, True])
        self.assertEqual(site.pick_goal("odd", site.features[4:5]), 0)

    def test_goal_posterior_uses_scaled_scores_and_held_out_classifier(self):
        site = object.__new__(locator.Site)
        site.sentences = ["lamp", "door", "clock"]
        site.routes = [("train", "tr_0"), ("train", "tr_1"), ("train", "tr_2")]
        site.seen = torch.tensor([True, True, False])
        site.features = torch.eye(3)
        site.text_goal = torch.arange(3)
        site.names = torch.eye(3)
        site.classifier = (torch.eye(3) / 10, torch.tensor([0.1, 0.2, 0.3]))
        feature = site.features[:1]
        self.assertTrue(torch.allclose(site.goal_posterior("clock", feature), torch.tensor([2.1, 0.2, 0.3]).softmax(0)))
        alternate = (torch.zeros(3, 3), torch.tensor([0.0, 1.0, 0.0]))
        with mock.patch.object(locator, "fit_goal_classifier", return_value=alternate) as fit:
            posterior = site.goal_posterior(" lamp ", feature)
        kept_features, kept_goal, _ = fit.call_args.args
        self.assertTrue(torch.equal(kept_features, site.features[1:2]))
        self.assertEqual(kept_goal.tolist(), [1])
        self.assertTrue(torch.equal(posterior, alternate[1].softmax(0)))

    def test_name_prompt_drops_instance_numbers(self):
        self.assertEqual(locator.name_prompt({"objects": ["downlights_16"]}), "Go to the downlights.")
        self.assertEqual(locator.name_prompt({"objects": ["plant_1", "plant_2", "multi_person_sofa_2"]}),
                         "Go to the multi person sofa and plant.")

if __name__ == "__main__":
    unittest.main()
