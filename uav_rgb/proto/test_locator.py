#!/usr/bin/env python3
"""场地定位罗盘里不依赖 CLIP 的部分：位姿融合、航位推算、句向量和指令分类器。只用 CPU。

  $DATA_ROOT/uav_rgb/3dgs-venv/bin/python proto/test_locator.py
"""
import hashlib
import importlib
import json
from pathlib import Path
import os
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from proto import goal_llm, locator  # noqa: E402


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
            goal_source="classifier", goal_scores=mock.Mock(return_value=torch.tensor([2.0, 1.0])))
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
        made.site.goal_scores.assert_called_once_with("Go to the lamp.", made.encode_text.return_value)
        self.assertEqual(made.goal_source, "classifier")
        self.assertEqual([row["score"] for row in made.goal_candidates], [2.0, 1.0])
        self.assertEqual(made(None)["goal"], "lamp_1")
        self.assertEqual(label.call_args.args[-1], 0.7)

    @mock.patch.object(locator.geodesic, "goal_field")
    @mock.patch.object(locator.geodesic, "bearing_label", return_value=(2, 1, 0.2))
    def test_abstain_only_below_margin_and_resets_at_start(self, label, field):
        made = self.make_locator(abstain_margin=0.25)
        site = made.sites["scene"]
        site.goal_scores.side_effect = [torch.tensor([0.6, 0.4]).log(), torch.tensor([0.375, 0.625]).log()]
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
        self.assertEqual(site.goal_scores.call_count, 2)

    @mock.patch.object(locator.geodesic, "goal_field")
    def test_x3d_selection_margin_and_replay_share_one_ranking(self, _field):
        made = self.make_locator(abstain_margin=0.1)
        site = object.__new__(locator.Site)
        site.goals = [{"x": float(i), "y": 0.0, "objects": [f"lamp_{i}"]} for i in range(4)]
        site.features = torch.zeros(0, 2)
        site.routes, site.sentences, site.seen = [], [], torch.zeros(0, dtype=torch.bool)
        site.classifier = (torch.zeros(2, 4), torch.tensor([9., 0., 0., 0.]))
        site.goal_source = "x3d"
        scores = torch.tensor([1., 3., 1., 5.])
        site.goal_llm = SimpleNamespace(scores=mock.Mock(return_value=scores))
        made.sites["scene"] = site

        made.start("scene", object(), "飞到门口的灯前")
        self.assertEqual(made.goal_source, "x3d")
        self.assertEqual(made.goal, site.goals[3])
        self.assertEqual([row["index"] for row in made.goal_candidates], [3, 1, 0])
        self.assertEqual(site.goal_llm.scores.call_count, 1)
        self.assertAlmostEqual(made.goal_margin, float(scores.softmax(0)[3] - scores.softmax(0)[1]))
        self.assertEqual(site.pick_goal("lamp", made.encode_text.return_value), 3)
        self.assertTrue(torch.equal(site.goal_posterior("lamp", made.encode_text.return_value), scores.softmax(0)))

    @mock.patch.object(locator.geodesic, "goal_field")
    def test_empty_catalog_does_not_reuse_last_selection(self, _field):
        made = self.make_locator()
        made.start("scene", object(), "Fly to the lamp")
        made.site.goals = []
        made.start("scene", object(), "Fly to the lamp")
        self.assertEqual((made.goal, made.goal_margin, made.goal_candidates, made.goal_source), (None, None, [], "none"))
        self.assertEqual(made.site.goal_scores.call_count, 1)

    def test_selector_conflict_is_rejected_before_loading_models(self):
        with mock.patch.object(locator.compass, "load_clip") as load, self.assertRaisesRegex(ValueError, "X3-C"):
            locator.Locator("unused", goal_llm_dir="model", goal_text_match=True)
        load.assert_not_called()

    def test_nonfinite_goal_scores_are_not_valid_choices(self):
        made = self.make_locator()
        made.sites["scene"].goal_scores.return_value = torch.tensor([float("nan"), 0.0])
        with self.assertRaisesRegex(ValueError, "分数"):
            made.start("scene", object(), "Fly to the lamp")

    @mock.patch.object(locator.geodesic, "goal_field")
    @mock.patch.object(locator.geodesic, "bearing_label", return_value=(2, 1, 0.2))
    def test_near_hold_confirms_on_second_locator_frame(self, _label, _field):
        runner = importlib.import_module("sim.3dgs.run_vln")
        goal_fn = runner.LocatorGoal(self.make_locator(), "scene", object(), "", (0.2, 0.0), near_hold=2)
        self.assertEqual(goal_fn(None, None), (2, 0))
        self.assertEqual(goal_fn(None, None), (2, 1))


class InstructionSplitTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / locator.compass.TRAIN_SCENES[0]
        self.root.mkdir()
        self.scene = {"name": self.root.name, "routes": [
            {"name": f"t{i}", "sage": {"split": "train"}} for i in range(73)]}
        self.scene["routes"].insert(2, {"name": "test", "sage": {"split": "test_Instruction_Unseen"}})
        routes = ["t0", "t24", "t24", "t25", "t25", "t39", "t40", "t54", "t55", "t70", "test"]
        instructions = [{"route": r, "split": "test_Instruction_Unseen" if r == "test" else "train", "text": f"sentence {i}"}
                        for i, r in enumerate(routes)]
        self.write_json("goals.json", [{"x": 1.0, "y": 2.0, "objects": ["chair_0"], "instructions": instructions}])
        for route in self.scene["routes"]:
            route["sage"]["instructions"] = [ins for ins in instructions if ins["route"] == route["name"]]
        self.save_scene()
        n = len(routes)
        np.savez(self.root / "clip_text.npz", tokens=np.ones((n, 1, 2)), length=np.ones(n, dtype=int),
                 goal=np.zeros(n, dtype=int), heldout=np.arange(n) == 2)

    def save_scene(self):
        self.write_json("scene.json", self.scene)
        source = self.root / "scene.json"
        self.write_json("meta.json", {"scene_json": str(source), "scene": self.scene["name"],
                                     "scene_json_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                                     "n_goals": 1, "n_instructions": 11})

    def write_json(self, name, value):
        (self.root / name).write_text(json.dumps(value), encoding="utf-8")

    def test_training_fresh_and_sealed_routes_are_disjoint(self):
        train, _, _, seen = locator.instruction_rows(self.root, "cpu")
        fresh, _, _, trainable = locator.instruction_rows(self.root, "cpu", development=True)
        self.assertEqual([ins["route"] for ins in train], ["t0", "t24", "t24"])
        self.assertEqual(seen.tolist(), [True, True, False])
        self.assertEqual([ins["route"] for ins in fresh], ["t25", "t25", "t39"])
        self.assertFalse(trainable.any())

    def test_new_apartment_does_not_need_text_cache(self):
        self.root = self.root.rename(self.root.with_name(locator.compass.UNSEEN_SCENES[0]))
        self.scene["name"] = self.root.name
        self.save_scene()
        (self.root / "clip_text.npz").unlink()
        train, _, _, _ = locator.instruction_rows(self.root, "cpu")
        self.assertEqual(train, [])
        report = locator.evaluate_site(self.root, "cpu", None, None, 1)
        self.assertEqual(report, {"heldout_sentences": 0, "bearing_samples": 0})

    @mock.patch.object(locator, "library_descriptors", return_value=torch.ones(2, 2))
    def test_candidates_expose_only_map_information(self, _descriptors):
        np.savez(self.root / "labels.npz", pose=np.zeros((2, 5)))
        with mock.patch.object(locator, "CLASSIFIER_STEPS", 0):
            site = locator.Site(self.root, "cpu", lambda texts: torch.ones(len(texts), 4))
        self.assertEqual(set(site.goals[0]), {"x", "y", "objects"})
        self.assertEqual(site.held_for("sentence 2").tolist(), [False, True, True])

    @mock.patch.object(locator, "site_planner", return_value=(None, 1.0))
    @mock.patch.object(locator, "bearing_counts", return_value=np.ones(5, dtype=int))
    @mock.patch.object(locator, "library_descriptors", return_value=torch.ones(1, 2))
    def test_offline_evaluation_uses_only_fresh_queries(self, _descriptors, _counts, _planner):
        np.savez(self.root / "labels.npz", pose=np.zeros((2, 5)), bearing_bin=np.zeros((2, 1)))
        with mock.patch.object(locator, "CLASSIFIER_STEPS", 0):
            report = locator.evaluate_site(self.root, "cpu", lambda texts: torch.ones(len(texts), 4),
                                           np.random.default_rng(0), 1)
        self.assertEqual(report["train_sentences"], 2)
        self.assertEqual(report["heldout_sentences"], 3)
        self.assertEqual(report["heldout_routes"], 2)

    def test_changed_scene_cannot_move_sealed_routes_into_training(self):
        self.write_json("meta.json", {"scene_json": str(self.root / "scene.json"), "scene_json_sha256": "stale"})
        with self.assertRaisesRegex(ValueError, "哈希"):
            locator.instruction_rows(self.root, "cpu")

    def test_cache_and_goal_table_must_agree(self):
        np.savez(self.root / "clip_text.npz", goal=np.array([99]))
        with self.assertRaisesRegex(ValueError, "缓存"):
            locator.instruction_rows(self.root, "cpu")


class ManualGoalTests(unittest.TestCase):
    def test_separate_landmark_from_destination_in_both_languages(self):
        self.assertEqual(goal_llm.destination_phrase("飞到茶桌旁的高脚椅前停下。"), ("高脚椅", True))
        self.assertEqual(goal_llm.destination_phrase("飞到高脚椅旁的茶桌前停下。"), ("茶桌", True))
        self.assertEqual(goal_llm.destination_phrase("去那扇门前悬停"), ("门", False))
        self.assertEqual(goal_llm.destination_phrase("Fly to the chair next to the desk."), ("chair", True))

    def test_manual_absence_and_unresolved_instances_do_not_start_a_flight(self):
        model = object.__new__(goal_llm.GoalLLM)
        model.kind_log_prob = mock.Mock(return_value=torch.tensor([-4., -1.]))
        self.assertRaisesRegex(ValueError, "未匹配", model._manual_kind, "飞到钢琴前", ["lamp"], {"lamp": 1})
        model.kind_log_prob.return_value = torch.tensor([-1., -4.])
        self.assertRaisesRegex(ValueError, "多处", model._manual_kind, "去灯旁边", ["lamp"], {"lamp": 2})
        self.assertEqual(model._manual_kind("去门旁的灯前停下", ["lamp"], {"lamp": 2}).tolist(), [-1.])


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
        site.goal_llm, site.text_tables = None, None
        site.sentences = ["a0", "a1", "b0", "b1", "c0", "odd"]
        site.routes = [("train", f"tr_{i}") for i in range(6)]
        site.features = torch.stack([axis[0], axis[0], axis[1], axis[1], axis[2], axis[6] + 0.5 * axis[0]])
        site.text_goal = torch.tensor([0, 0, 1, 1, 2, 2])
        site.seen = torch.ones(6, dtype=torch.bool)
        site.names = axis[[3, 4, 5]]
        site.classifier = locator.fit_goal_classifier(site.features, site.text_goal, site.names)
        odd = site.features[5:6]
        weight, bias = site.classifier
        self.assertEqual(int((odd @ weight * 20 + bias).argmax()), 2)    # 常备分类器背过这一句
        self.assertEqual(site.pick_goal("odd", odd), 0)                   # 拿掉它重训，就按它像谁来分
        self.assertEqual(site.pick_goal(" a0 ", site.features[0:1]), 0)   # 同一个目标还有别的例句，照样选对
        self.assertEqual(site.pick_goal("没见过的句子", axis[1:2]), 1)    # 不在例句里的句子直接用常备分类器

    def test_whole_route_is_taken_out_not_just_the_flown_sentence(self):
        # 「odd」「odd2」是同一条航线的两种说法，都标给 2 号。飞「odd」时只拿掉它自己，「odd2」会让分类器背出 2 号。
        axis = torch.eye(8)
        site = object.__new__(locator.Site)
        site.goal_llm, site.text_tables = None, None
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
        site.goal_llm, site.text_tables = None, None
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

    def test_x3c_recognizes_destination_and_nearby_object(self):
        text = "Carry the pillow from the sofa to the high chair next to the tea table."
        self.assertEqual(locator.goal_phrase.split_instruction(text), ("high chair", "tea table", "sofa"))

    def test_x3c_ranks_same_kind_by_neighbor_for_both_selection_and_abstention(self):
        site = object.__new__(locator.Site)
        site.goals = [{"x": x, "y": 0, "objects": [obj]}
                      for x, obj in [(0, "chair_1"), (5, "chair_2"), (6, "tea_table_1")]]
        site.features = torch.zeros(0, 2)
        site.routes, site.sentences, site.seen = [], [], torch.zeros(0, dtype=torch.bool)
        site.classifier = (torch.zeros(2, 3), torch.zeros(3))
        site.goal_llm = None
        site.encode_text = lambda texts: torch.ones(len(texts), 2)
        site.text_tables = locator.text_match_tables(site.goals, site.encode_text)
        query = "Fly to the chair next to the tea table."
        feature = site.encode_text([query])
        self.assertEqual(site.pick_goal(query, feature), 1)
        self.assertEqual(int(site.goal_posterior(query, feature).argmax()), 1)

    def test_name_prompt_drops_instance_numbers(self):
        self.assertEqual(locator.name_prompt({"objects": ["downlights_16"]}), "Go to the downlights.")
        self.assertEqual(locator.name_prompt({"objects": ["plant_1", "plant_2", "multi_person_sofa_2"]}),
                         "Go to the multi person sofa and plant.")

if __name__ == "__main__":
    unittest.main()
