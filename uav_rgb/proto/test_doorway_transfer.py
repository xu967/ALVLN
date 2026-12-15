"""训练端的冷启动、物理预算及零反馈批次。"""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from proto import doorway_transfer as transfer


class TestTransfer(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(421)
        self.model = transfer.DoorwayTransformer()
        self.words = torch.randn(2, 2560)
        self.rows = [dict(group="g", actions=[0, 1], status="BA", goal="after"),
                     dict(group="g", actions=[2], status="B", goal="before")]
        self.images = torch.randn(2, 64, 25, 768)
        self.scores = torch.zeros(2, 64, 5)
        self.scores[0, :2, -1] = self.scores[1, 0, -1] = -math.log(64)
        self.uniform = np.zeros((2, 64))
        self.uniform[0, 1] = .25
        self.uniform[1, 0] = .5

    def learn(self):
        batch = self.rows, self.images, self.scores, {}
        return transfer.learn(self.model, False, self.words, batch, self.uniform)

    def test_two_sides_update_once_and_ignore_padding_after_early_contact(self):
        transfer._same_start(self.rows, self.scores, self.rows, self.scores)
        stats = self.learn()
        self.assertEqual(stats["positions"], [1, 1])
        self.assertTrue(all(x > 0 for x in stats["gradient"]))
        self.assertEqual(stats["max_score_error"], 0)
        self.assertFalse(stats["zero_reward"])
        optimizer = torch.optim.Adam(self.model.parameters(), lr=transfer.LR)
        self.assertTrue(transfer._apply(optimizer, stats))
        self.assertGreater(self.model.move.weight.norm(), 0)
        self.assertGreater(self.model.stop.weight.norm(), 0)

    def test_zero_gradient_skips_adam_momentum_and_weight_decay(self):
        model = torch.nn.Linear(1, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.1)
        values = model(torch.ones(1, 1))
        self.assertTrue(transfer._apply(optimizer, transfer._gradients(model, values)))
        before = model.weight.detach().clone()
        zero = model(torch.ones(1, 1)) * 0
        self.assertFalse(transfer._apply(optimizer, transfer._gradients(model, zero)))
        self.assertTrue(torch.equal(before, model.weight))
        self.assertEqual(optimizer.state[model.weight]["step"], 1)

    def test_reject_changed_trajectory_or_same_scores_with_wrong_action(self):
        changed = [dict(self.rows[0], trace="changed"), self.rows[1]]
        with self.assertRaisesRegex(RuntimeError, "物理轨迹"):
            transfer._same_start(self.rows, self.scores, changed, self.scores)
        self.uniform[0, 1] = .24999999
        with self.assertRaisesRegex(RuntimeError, "采样动作"):
            self.learn()

    def test_both_arms_are_checked_before_either_optimizer_can_step(self):
        near = [dict(region="near")] * 24
        models = {arm: self.model for arm in ("A", "B")}
        first = {}, (self.rows, self.scores)
        second = {}, (self.rows, self.scores + 1)
        with patch.object(transfer, "_batch", side_effect=[first, second]), patch.object(transfer, "_apply") as step:
            with self.assertRaisesRegex(RuntimeError, "初始分数"):
                transfer._train(None, models, near, None)
        step.assert_not_called()

    def test_diagnostics_never_enter_training_and_cost_includes_each_cold_start(self):
        near = [dict(region="near")] * 23 + [dict(region="far")]
        with self.assertRaisesRegex(ValueError, "近门"):
            transfer._train(None, {}, near, None)
        self.assertEqual(transfer.MAX_PATH_STEPS, 65 * 6090 + (64 + 64 * 65 // 2 + 64 * 6) * 500)
        self.assertEqual(transfer.TRAIN_LIMIT, transfer.MAX_PATH_STEPS * 24 * transfer.BATCHES)

    def test_diagnostic_sources_are_balanced_and_independent_of_the_network(self):
        outer = [dict(view=str(i)) for i in range(72)]
        with TemporaryDirectory() as tmp, patch.object(transfer, "summary") as summarize:
            sampler = unittest.mock.Mock()
            sampler.collect.return_value = ([], None, None, {})
            transfer._diagnose(sampler, self.model, "B", outer, Path(tmp))
            summarize.assert_called_once_with([])
        calls = [call.args for call in sampler.collect.call_args_list]
        self.assertEqual(len(calls), 10)
        self.assertTrue(all(args[1] is False for args in calls))
        self.assertEqual([args[3][0] for args in calls], [0, 1] + [0] * 4 + [1] * 4)
        self.assertEqual([args[5] for args in calls], ["greedy"] * 2 + ["sample"] * 8)
        streams = {args[4].tobytes() for args in calls[2:]}
        self.assertEqual(len(streams), 8)


if __name__ == "__main__":
    unittest.main()
