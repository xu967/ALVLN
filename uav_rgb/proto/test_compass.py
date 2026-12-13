#!/usr/bin/env python3
"""罗盘的留出划分、目标相对位置和评分口径。只用 torch 的 CPU 张量，不加载 CLIP。

  $DATA_ROOT/uav_rgb/3dgs-venv/bin/python proto/test_compass.py
"""
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from proto import compass  # noqa: E402
from tools import make_compass_data  # noqa: E402

CPU = torch.device("cpu")


def write_scene(directory, n_poses=40, n_goals=20, texts_per_goal=10):
    """一个最小的场景目录：位姿都在原点、朝 +y；第 g 个目标在 (0, g + 1)；每个目标 10 句指令。"""
    pose = np.zeros((n_poses, 5), dtype=np.float32)
    pose[:, 3] = 90.0
    bearing = np.zeros((n_poses, n_goals), dtype=np.uint8)
    bearing[:, 0] = compass.UNREACHABLE                      # 第 0 个目标谁也到不了
    np.savez(f"{directory}/labels.npz", pose=pose, bearing_bin=bearing,
             near=np.zeros((n_poses, n_goals), dtype=np.uint8),
             path_m=np.ones((n_poses, n_goals), dtype=np.float32))
    np.save(f"{directory}/clip_image.npy", np.zeros((n_poses, 2, compass.IMAGE_DIM), dtype=np.float16))
    n_texts = n_goals * texts_per_goal
    np.savez(f"{directory}/clip_text.npz", tokens=np.zeros((n_texts, 3, compass.TEXT_DIM), dtype=np.float16),
             length=np.full(n_texts, 3), goal=np.repeat(np.arange(n_goals), texts_per_goal),
             heldout=np.array([compass.text_is_heldout(t, "train") for t in range(n_texts)]))
    root = Path(directory)
    routes, goals = [], []
    for g in range(n_goals):
        texts = [{"text": f"visit {g} variant {i}", "end": f"chair_{g}"} for i in range(texts_per_goal)]
        routes.append({"name": f"tr_{g}", "sage": {"split": "train", "instructions": texts},
                       "spawn": {"x": g, "y": 0}, "waypoint": {"x": g, "y": 1}, "ref_path": [[g, 0], [g, 1]]})
        goals.append({"x": 0.0, "y": g + 1.0, "objects": [f"chair_{g}"],
                      "instructions": [dict(row, route=f"tr_{g}", split="train") for row in texts]})
    source = root / "scene.json"
    source.write_text(json.dumps({"name": root.name, "routes": routes}))
    meta = {"scene_json": str(source), "scene": root.name, "scene_json_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "n_goals": n_goals, "n_instructions": n_texts}
    (root / "goals.json").write_text(json.dumps(goals))
    (root / "meta.json").write_text(json.dumps(meta))


class CompassRouteTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / compass.TRAIN_SCENES[0]
        self.root.mkdir()
        write_scene(self.root, n_goals=73, texts_per_goal=2)
        self.scene = compass.read_json(self.root / "scene.json")

    def test_legacy_cache_excludes_sealed_and_demotes_all_development_texts(self):
        scene = compass.SceneData(self.root, CPU)
        self.assertEqual(scene.map_prior, "legacy_all_routes")
        self.assertEqual(set(scene.text_goal.tolist()), set(range(55)))
        self.assertEqual(set(scene.text_goal[~scene.text_heldout].tolist()), set(range(25)))
        self.assertEqual(len(scene.goal_xy), 73)

    def test_unseen_apartment_is_never_trained(self):
        directory = self.root.parent / compass.UNSEEN_SCENES[0]
        directory.mkdir()
        write_scene(directory)
        self.assertTrue(compass.SceneData(directory, CPU).text_heldout.all())
        with self.assertRaisesRegex(ValueError, "训练场景"):
            compass.train(SimpleNamespace(scenes=directory.name))

    def test_missing_route_and_stale_indices_are_errors(self):
        path = self.root / "goals.json"
        goals = compass.read_json(path)
        row = goals[0]["instructions"][0]
        row.pop("route")
        path.write_text(json.dumps(goals))
        with self.assertRaisesRegex(ValueError, "航线"):
            compass.SceneData(self.root, CPU)
        row["route"] = "tr_0"
        path.write_text(json.dumps(goals))
        np.savez(self.root / "clip_text.npz", goal=np.zeros(146, dtype=int))
        with self.assertRaisesRegex(ValueError, "索引"):
            compass.SceneData(self.root, CPU)

    def test_new_library_drops_sealed_goals_texts_and_paths(self):
        goals = make_compass_data.load_goals(self.scene)
        self.assertEqual(len(goals), 55)
        self.assertEqual({ins["route"] for goal in goals for ins in goal["instructions"]},
                         {f"tr_{i}" for i in range(55)})
        planner = SimpleNamespace(hard=np.zeros((80, 2), dtype=bool), voxel=2.0, cell=lambda x, y: (int(x), int(y)))
        with mock.patch.object(make_compass_data.vln, "sage_ref_paths", side_effect=AssertionError("不能回读全包")):
            band = make_compass_data.route_band(planner, self.scene)
        self.assertTrue(band[54].all())
        self.assertFalse(band[55:].any())
        self.scene["routes"][0].pop("ref_path")
        with self.assertRaisesRegex(ValueError, "内嵌参考路径"):
            make_compass_data.route_band(planner, self.scene)

    def test_unapproved_scene_and_duplicate_names_fail_before_build(self):
        with self.assertRaisesRegex(ValueError, "开发场地"):
            make_compass_data.development_scene(dict(self.scene, name="sage3d_840818"))
        self.scene["routes"][-1]["name"] = self.scene["routes"][0]["name"]
        with self.assertRaisesRegex(ValueError, "航线名"):
            make_compass_data.development_scene(self.scene)


class CompassTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        directory = Path(cls.tmp.name) / compass.TRAIN_SCENES[0]
        directory.mkdir()
        write_scene(directory)
        cls.scene = compass.SceneData(directory, CPU)
        cls.generator = torch.Generator(device=CPU).manual_seed(0)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_training_samples_never_touch_heldout_poses_goals_or_texts(self):
        scene = self.scene
        pose, goal, text = scene.sample(4000, self.generator, ~scene.pose_val, ~scene.goal_heldout, ~scene.text_heldout)
        self.assertGreater(len(pose), 3000)
        self.assertFalse(scene.pose_val[pose].any())
        self.assertFalse(scene.goal_heldout[goal].any())
        self.assertFalse(scene.text_heldout[text].any())
        self.assertTrue((scene.text_goal[text] == goal).all(), "指令必须属于同一个目标")
        self.assertFalse((goal == 0).any(), "到不了的（位姿，目标）不出样本")

    def test_heldout_tiers_are_disjoint_from_training(self):
        scene = self.scene
        self.assertEqual(int(scene.pose_val.sum()), 4)            # 40 个位姿留 4 个
        self.assertEqual(scene.goal_heldout.nonzero().squeeze(1).tolist(), [5, 15])
        self.assertTrue(compass.text_is_heldout(0, "test_Instruction_Unseen"))
        self.assertTrue(compass.text_is_heldout(13, "train"))
        self.assertFalse(compass.text_is_heldout(14, "train"))
        pose, goal, _ = scene.sample(2000, self.generator, scene.pose_val, scene.goal_heldout,
                                     torch.ones_like(scene.text_heldout))
        self.assertTrue(scene.pose_val[pose].all() and scene.goal_heldout[goal].all())

    def test_empty_subset_gives_no_samples(self):
        scene = self.scene
        nothing = torch.zeros_like(scene.pose_val)
        pose, goal, text = scene.sample(10, self.generator, nothing, ~scene.goal_heldout, ~scene.text_heldout)
        self.assertEqual((len(pose), len(goal), len(text)), (0, 0, 0))

    def test_goal_vec_is_forward_left_in_the_body_frame(self):
        # 机体在原点朝 +y，目标 2 在 (0, 3)：正前方 3 米，左右为 0。
        vec = self.scene.goal_vec(torch.tensor([1]), torch.tensor([2]))
        self.assertTrue(torch.allclose(vec, torch.tensor([[3.0, 0.0]]), atol=1e-5))

    def test_score_counts_rear_bin_out_of_left_centre_right(self):
        truth = {"bearing": torch.tensor([0, 2, 6, 4, 0, 2]), "near": torch.tensor([1.0, 0, 0, 0, 0, 0]),
                 "path_m": torch.ones(6), "goal_vec": torch.zeros(6, 2)}
        pred = {"bin": torch.tensor([0, 1, 2, 4, 7, 2]), "near_prob": torch.tensor([0.9, 0.8, 0.1, 0.1, 0.1, 0.1]),
                "path_m": torch.full((6,), 3.0), "goal_vec": torch.ones(6, 2)}
        row = compass.score(pred, truth)
        self.assertAlmostEqual(row["bin_acc"], 3 / 6)             # 第 0、3、5 个桶完全相同
        self.assertAlmostEqual(row["bin_within_1"], 5 / 6)        # 只有 6 -> 2 差得远
        self.assertEqual(row["lcr_recall"], [0.5, 1.0, 0.0])      # 正前 1/2，左 2/2，右 0/1；正后那个不计
        self.assertEqual((row["near_precision"], row["near_recall"]), (0.5, 1.0))
        self.assertAlmostEqual(row["path_mae_m"], 2.0)

    def test_head_outputs_have_the_documented_shapes(self):
        head = compass.CompassHead(width=64, layers=1).eval()
        with torch.no_grad():
            out = head(torch.zeros(3, 2, compass.IMAGE_DIM), torch.zeros(3, 5, compass.TEXT_DIM), torch.tensor([5, 2, 1]))
        self.assertEqual({name: tuple(value.shape) for name, value in out.items()},
                         {"bearing": (3, 8), "near": (3, 1), "log_path": (3, 1), "goal_vec": (3, 2)})


if __name__ == "__main__":
    unittest.main()
