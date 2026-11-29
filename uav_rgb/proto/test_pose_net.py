#!/usr/bin/env python3
"""proto/pose_net.py 里不用显卡的部分：回归目标与误差、网络的形状和参数量。

  $DATA_ROOT/uav_rgb/3dgs-venv/bin/python proto/test_pose_net.py
"""
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from proto import pose_net  # noqa: E402


class PoseTargetTests(unittest.TestCase):
    center, scale = torch.tensor([1.0, -2.0]), torch.tensor(4.0)

    def test_target_and_pose_are_inverse_of_each_other(self):
        pose = torch.tensor([[3.0, 0.0, 170.0], [-1.0, -4.0, -90.0]])
        back = pose_net.pose_of(pose_net.target_of(pose, self.center, self.scale), self.center, self.scale)
        self.assertTrue(torch.allclose(back, pose, atol=1e-3))

    def test_errors_are_in_metres_and_degrees_across_the_wraparound(self):
        pose = torch.tensor([[1.0, -2.0, 175.0]])
        said = torch.tensor([[1.0, -1.0, -175.0]])                    # 偏 1 m，朝向差 10°（跨过 ±180°）
        off_m, off_deg = pose_net.pose_error(said, pose)
        self.assertAlmostEqual(float(off_m), 1.0, places=5)
        self.assertAlmostEqual(float(off_deg), 10.0, places=3)

    def test_test_and_dev_poses_never_overlap(self):
        index = torch.arange(100)
        self.assertEqual(int((pose_net.is_test(index) & pose_net.is_dev(index)).sum()), 0)
        self.assertEqual((int(pose_net.is_test(index).sum()), int(pose_net.is_dev(index).sum())), (10, 10))


class NetworkTests(unittest.TestCase):
    def test_three_sizes_match_the_documented_parameter_counts(self):
        images = torch.zeros(2, 3, pose_net.IMAGE_H, pose_net.IMAGE_W, dtype=torch.uint8)
        counts = []
        for width in pose_net.WIDTHS:
            model = pose_net.PoseNet(width).eval()
            self.assertEqual(tuple(model(pose_net.to_input(images)).shape), (2, 4))
            counts.append(sum(p.numel() for p in model.parameters()))
        for count, documented in zip(counts, (45_000, 320_000, 1_270_000)):       # 配置区写的三档
            self.assertLess(abs(count - documented) / documented, 0.05, counts)

    def test_saved_weights_give_the_same_pose_when_loaded_for_flight(self):
        torch.manual_seed(0)
        model = pose_net.PoseNet(6).eval()
        center, scale = torch.tensor([1.0, -2.0]), torch.tensor(4.0)
        rgb = np.random.default_rng(0).integers(0, 255, size=(pose_net.IMAGE_H, pose_net.IMAGE_W, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            torch.save({"width": 6, "weights": model.state_dict(), "center": center, "scale": scale}, f"{folder}/net.pt")
            estimate = pose_net.Estimator(f"{folder}/net.pt", torch.device("cpu"))(rgb)
        images = torch.from_numpy(rgb).permute(2, 0, 1)[None]          # 画面已经是网络输入的大小，缩放不改它
        with torch.no_grad():
            expected = pose_net.pose_of(model(pose_net.to_input(images)), center, scale)[0]
        self.assertEqual(estimate.shape, (3,))
        np.testing.assert_allclose(estimate, expected.numpy(), atol=1e-5)

    def test_light_jitter_only_applies_when_training(self):
        images = torch.full((4, 3, 8, 8), 128, dtype=torch.uint8)
        images[:, :, :4] = 64
        plain = pose_net.to_input(images)
        self.assertTrue(torch.equal(plain, pose_net.to_input(images)))
        jittered = pose_net.to_input(images, torch.Generator().manual_seed(0))
        self.assertFalse(torch.allclose(jittered, plain))
        self.assertFalse(torch.allclose(jittered[0], jittered[1]), "每幅图的扰动各不相同")


if __name__ == "__main__":
    unittest.main()
